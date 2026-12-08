use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Instant;

pub const BRICK_DIM: usize = 8;
pub const BRICK_VOXELS: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM; // 512
pub const DEFAULT_VOXEL_SIZE_MM: f32 = 0.15;
pub const NARROW_BAND_VOXELS: f32 = 3.0;

#[inline]
pub fn linear_idx(lx: usize, ly: usize, lz: usize) -> usize {
    (lx << 6) | (ly << 3) | lz
}

enum BrickClassify {
    Active([i32; 3], Box<[f32; BRICK_VOXELS]>),
    DeepInterior([i32; 3]),
}

/// Memory-efficient sparse narrow-band 8x8x8 SDF brick grid backed by `FxHashMap`.
#[derive(Clone)]
pub struct SparseFieldData {
    pub voxel_size_mm: f32,
    pub voxel_size_m: f32,
    pub narrow_band_m: f32,
    pub bbox_min_m: Vec3,
    pub bbox_max_m: Vec3,
    pub bricks: FxHashMap<[i32; 3], Box<[f32; BRICK_VOXELS]>>,
    pub interior_bricks: FxHashSet<[i32; 3]>,
    pub interior_brick_count: usize,
    pub total_domain_bricks: usize,
    pub build_elapsed_ms: f64,
}

impl SparseFieldData {
    /// Sample exact `sdf_fn` in parallel across active bounding-box 8x8x8 bricks,
    /// pruning uniform-sign exterior and deep-interior bricks automatically.
    pub fn from_sdf_fn<F>(
        sdf_fn: F,
        bbox_min_m: Vec3,
        bbox_max_m: Vec3,
        voxel_size_mm: f32,
        lipschitz: f32,
    ) -> Self
    where
        F: Fn(Vec3) -> f32 + Sync,
    {
        let t0 = Instant::now();
        let h_mm = voxel_size_mm.max(0.01);
        let h = h_mm * 1.0e-3;
        let narrow_band_m = NARROW_BAND_VOXELS * h;
        let brick_span = (BRICK_DIM as f32) * h;

        let bx_min = (bbox_min_m.x / brick_span).floor() as i32;
        let by_min = (bbox_min_m.y / brick_span).floor() as i32;
        let bz_min = (bbox_min_m.z / brick_span).floor() as i32;

        let bx_max = (bbox_max_m.x / brick_span).floor() as i32;
        let by_max = (bbox_max_m.y / brick_span).floor() as i32;
        let bz_max = (bbox_max_m.z / brick_span).floor() as i32;

        let nx = (bx_max - bx_min + 1).max(1) as usize;
        let ny = (by_max - by_min + 1).max(1) as usize;
        let nz = (bz_max - bz_min + 1).max(1) as usize;
        let total_domain_bricks = nx * ny * nz;

        let lip = lipschitz.max(1.0);
        // Half-diagonal of an 8x8x8 brick + narrow band safety margin
        let half_diag = 0.5 * 3.0_f32.sqrt() * brick_span;
        let r_cull = half_diag * lip + narrow_band_m + h;

        let classified: Vec<BrickClassify> = (0..total_domain_bricks)
            .into_par_iter()
            .filter_map(|flat| {
                let ix = flat / (ny * nz);
                let rem = flat % (ny * nz);
                let iy = rem / nz;
                let iz = rem % nz;
                let coord = [bx_min + (ix as i32), by_min + (iy as i32), bz_min + (iz as i32)];

                let b_origin = Vec3::new(
                    (coord[0] as f32) * brick_span,
                    (coord[1] as f32) * brick_span,
                    (coord[2] as f32) * brick_span,
                );
                let b_center = b_origin + Vec3::splat(0.5 * brick_span);
                let d_center = sdf_fn(b_center);
                if d_center > r_cull {
                    return None;
                }
                if d_center < -r_cull {
                    return Some(BrickClassify::DeepInterior(coord));
                }

                let mut vals = Box::new([0.0_f32; BRICK_VOXELS]);
                let mut v_min = f32::INFINITY;
                let mut v_max = f32::NEG_INFINITY;

                for lx in 0..BRICK_DIM {
                    let px = b_origin.x + ((lx as f32) + 0.5) * h;
                    for ly in 0..BRICK_DIM {
                        let py = b_origin.y + ((ly as f32) + 0.5) * h;
                        for lz in 0..BRICK_DIM {
                            let pz = b_origin.z + ((lz as f32) + 0.5) * h;
                            let d = sdf_fn(Vec3::new(px, py, pz));
                            vals[linear_idx(lx, ly, lz)] = d;
                            if d < v_min {
                                v_min = d;
                            }
                            if d > v_max {
                                v_max = d;
                            }
                        }
                    }
                }

                if v_min > narrow_band_m {
                    None
                } else if v_max < -narrow_band_m {
                    Some(BrickClassify::DeepInterior(coord))
                } else {
                    Some(BrickClassify::Active(coord, vals))
                }
            })
            .collect();

        let mut bricks = FxHashMap::default();
        let mut interior_bricks = FxHashSet::default();
        for item in classified {
            match item {
                BrickClassify::Active(c, b) => {
                    bricks.insert(c, b);
                }
                BrickClassify::DeepInterior(c) => {
                    interior_bricks.insert(c);
                }
            }
        }
        let interior_brick_count = interior_bricks.len();
        let build_elapsed_ms = t0.elapsed().as_secs_f64() * 1.0e3;

        Self {
            voxel_size_mm: h_mm,
            voxel_size_m: h,
            narrow_band_m,
            bbox_min_m,
            bbox_max_m,
            bricks,
            interior_bricks,
            interior_brick_count,
            total_domain_bricks,
            build_elapsed_ms,
        }
    }

    #[inline]
    pub fn voxel_value(&self, gx: i32, gy: i32, gz: i32) -> f32 {
        let bx = gx.div_euclid(BRICK_DIM as i32);
        let by = gy.div_euclid(BRICK_DIM as i32);
        let bz = gz.div_euclid(BRICK_DIM as i32);
        let coord = [bx, by, bz];
        if let Some(arr) = self.bricks.get(&coord) {
            let lx = gx.rem_euclid(BRICK_DIM as i32) as usize;
            let ly = gy.rem_euclid(BRICK_DIM as i32) as usize;
            let lz = gz.rem_euclid(BRICK_DIM as i32) as usize;
            arr[linear_idx(lx, ly, lz)]
        } else if self.interior_bricks.contains(&coord) {
            -self.narrow_band_m
        } else {
            self.narrow_band_m
        }
    }

    /// Trilinearly interpolate signed distance at 3D point `p` [m].
    #[inline]
    pub fn sample(&self, p: Vec3) -> f32 {
        let h = self.voxel_size_m;
        let u = p.x / h - 0.5;
        let v = p.y / h - 0.5;
        let w = p.z / h - 0.5;

        let x0 = u.floor() as i32;
        let y0 = v.floor() as i32;
        let z0 = w.floor() as i32;

        let tx = u - (x0 as f32);
        let ty = v - (y0 as f32);
        let tz = w - (z0 as f32);

        let c000 = self.voxel_value(x0, y0, z0);
        let c100 = self.voxel_value(x0 + 1, y0, z0);
        let c010 = self.voxel_value(x0, y0 + 1, z0);
        let c110 = self.voxel_value(x0 + 1, y0 + 1, z0);
        let c001 = self.voxel_value(x0, y0, z0 + 1);
        let c101 = self.voxel_value(x0 + 1, y0, z0 + 1);
        let c011 = self.voxel_value(x0, y0 + 1, z0 + 1);
        let c111 = self.voxel_value(x0 + 1, y0 + 1, z0 + 1);

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;

        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;

        c0 * (1.0 - tz) + c1 * tz
    }

    /// Outward finite-difference SDF normal vector at `p`.
    #[inline]
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let eps = 0.5 * self.voxel_size_m;
        let dx = self.sample(p + Vec3::X * eps) - self.sample(p - Vec3::X * eps);
        let dy = self.sample(p + Vec3::Y * eps) - self.sample(p - Vec3::Y * eps);
        let dz = self.sample(p + Vec3::Z * eps) - self.sample(p - Vec3::Z * eps);
        let g = Vec3::new(dx, dy, dz);
        let len = g.length();
        if len > 1.0e-12 {
            g / len
        } else {
            Vec3::ZERO
        }
    }

    /// Parallel sub-voxel linear occupancy integration of enclosed volume `[m^3]`.
    pub fn estimate_volume_m3(&self) -> f64 {
        let h = f64::from(self.voxel_size_m);
        let h_inv = 1.0 / h;
        let active_occ: f64 = self
            .bricks
            .par_iter()
            .map(|(_, arr)| {
                let mut sum = 0.0_f64;
                for &phi in arr.iter() {
                    let occ = (0.5 - f64::from(phi) * h_inv).clamp(0.0, 1.0);
                    sum += occ;
                }
                sum
            })
            .sum();
        let interior_occ = (self.interior_brick_count as f64) * (BRICK_VOXELS as f64);
        (active_occ + interior_occ) * h * h * h
    }

    pub fn active_brick_count(&self) -> usize {
        self.bricks.len()
    }

    pub fn memory_bytes(&self) -> usize {
        self.bricks.len() * (BRICK_VOXELS * std::mem::size_of::<f32>() + 24)
            + self.interior_bricks.len() * 16
    }

    pub fn dense_equivalent_bytes(&self) -> usize {
        self.total_domain_bricks * BRICK_VOXELS * std::mem::size_of::<f32>()
    }

    /// Serialize into a safe little-endian binary envelope (`PGSF` v1) for cross-crate transfer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_bytes = 64;
        let active_stride = 12 + BRICK_VOXELS * 4;
        let interior_stride = 12;
        let mut out = Vec::with_capacity(
            header_bytes
                + self.bricks.len() * active_stride
                + self.interior_bricks.len() * interior_stride,
        );
        out.extend_from_slice(b"PGSF");
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&self.voxel_size_mm.to_le_bytes());
        out.extend_from_slice(&self.voxel_size_m.to_le_bytes());
        out.extend_from_slice(&self.narrow_band_m.to_le_bytes());
        for c in [self.bbox_min_m.x, self.bbox_min_m.y, self.bbox_min_m.z] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in [self.bbox_max_m.x, self.bbox_max_m.y, self.bbox_max_m.z] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&(self.total_domain_bricks as u64).to_le_bytes());
        out.extend_from_slice(&(self.bricks.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.interior_bricks.len() as u64).to_le_bytes());

        for (&coord, vals) in &self.bricks {
            for axis in coord {
                out.extend_from_slice(&axis.to_le_bytes());
            }
            for &v in vals.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &coord in &self.interior_bricks {
            for axis in coord {
                out.extend_from_slice(&axis.to_le_bytes());
            }
        }
        out
    }

    /// Deserialize a `SparseFieldData` serialized via [`SparseFieldData::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 68 || &data[0..4] != b"PGSF" {
            return Err("Invalid SparseField binary header (expected PGSF)".to_string());
        }
        let mut off = 4usize;
        let read_u32 = |buf: &[u8], pos: &mut usize| -> Result<u32, String> {
            let s: [u8; 4] = buf
                .get(*pos..*pos + 4)
                .ok_or_else(|| "Unexpected EOF in PGSF stream".to_string())?
                .try_into()
                .map_err(|_| "Invalid u32 slice".to_string())?;
            *pos += 4;
            Ok(u32::from_le_bytes(s))
        };
        let read_i32 = |buf: &[u8], pos: &mut usize| -> Result<i32, String> {
            let s: [u8; 4] = buf
                .get(*pos..*pos + 4)
                .ok_or_else(|| "Unexpected EOF in PGSF stream".to_string())?
                .try_into()
                .map_err(|_| "Invalid i32 slice".to_string())?;
            *pos += 4;
            Ok(i32::from_le_bytes(s))
        };
        let read_f32 = |buf: &[u8], pos: &mut usize| -> Result<f32, String> {
            let s: [u8; 4] = buf
                .get(*pos..*pos + 4)
                .ok_or_else(|| "Unexpected EOF in PGSF stream".to_string())?
                .try_into()
                .map_err(|_| "Invalid f32 slice".to_string())?;
            *pos += 4;
            Ok(f32::from_le_bytes(s))
        };
        let read_u64 = |buf: &[u8], pos: &mut usize| -> Result<u64, String> {
            let s: [u8; 8] = buf
                .get(*pos..*pos + 8)
                .ok_or_else(|| "Unexpected EOF in PGSF stream".to_string())?
                .try_into()
                .map_err(|_| "Invalid u64 slice".to_string())?;
            *pos += 8;
            Ok(u64::from_le_bytes(s))
        };

        let ver = read_u32(data, &mut off)?;
        if ver != 1 {
            return Err(format!("Unsupported PGSF version {ver}"));
        }
        let voxel_size_mm = read_f32(data, &mut off)?;
        let voxel_size_m = read_f32(data, &mut off)?;
        let narrow_band_m = read_f32(data, &mut off)?;
        let bbox_min_m = Vec3::new(
            read_f32(data, &mut off)?,
            read_f32(data, &mut off)?,
            read_f32(data, &mut off)?,
        );
        let bbox_max_m = Vec3::new(
            read_f32(data, &mut off)?,
            read_f32(data, &mut off)?,
            read_f32(data, &mut off)?,
        );
        let total_domain_bricks = read_u64(data, &mut off)? as usize;
        let active_cnt = read_u64(data, &mut off)? as usize;
        let interior_cnt = read_u64(data, &mut off)? as usize;

        let mut bricks = FxHashMap::with_capacity_and_hasher(active_cnt, Default::default());
        for _ in 0..active_cnt {
            let coord = [
                read_i32(data, &mut off)?,
                read_i32(data, &mut off)?,
                read_i32(data, &mut off)?,
            ];
            let mut vals = Box::new([0.0_f32; BRICK_VOXELS]);
            for v in vals.iter_mut() {
                *v = read_f32(data, &mut off)?;
            }
            bricks.insert(coord, vals);
        }

        let mut interior_bricks =
            FxHashSet::with_capacity_and_hasher(interior_cnt, Default::default());
        for _ in 0..interior_cnt {
            let coord = [
                read_i32(data, &mut off)?,
                read_i32(data, &mut off)?,
                read_i32(data, &mut off)?,
            ];
            interior_bricks.insert(coord);
        }

        Ok(Self {
            voxel_size_mm,
            voxel_size_m,
            narrow_band_m,
            bbox_min_m,
            bbox_max_m,
            bricks,
            interior_bricks,
            interior_brick_count: interior_cnt,
            total_domain_bricks,
            build_elapsed_ms: 0.0,
        })
    }
}
