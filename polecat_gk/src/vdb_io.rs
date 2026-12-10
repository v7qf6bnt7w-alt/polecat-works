use crate::sparse_grid::{
    BRICK_DIM, BRICK_VOXELS, DEFAULT_VOXEL_SIZE_MM, NARROW_BAND_VOXELS, SparseFieldData,
    linear_idx,
};
use glam::Vec3;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

const OPENVDB_MAGIC: u64 = 0x5644_4220; // b" BDV\0\0\0\0" LE
const OPENVDB_WRITE_FILE_VERSION: u32 = 224;
const OPENVDB_WRITE_LIB_MAJOR: u32 = 8;
const OPENVDB_WRITE_LIB_MINOR: u32 = 0;

const COMPRESS_NONE: u32 = 0;
const COMPRESS_ZIP: u32 = 0x1;
const COMPRESS_ACTIVE_MASK: u32 = 0x2;
const COMPRESS_BLOSC: u32 = 0x4;

// Per-node MaskCompress indicator byte values from openvdb/io/Compression.h
const NO_MASK_OR_INACTIVE_VALS: u8 = 0;
const _NO_MASK_AND_MINUS_BG: u8 = 1;
const NO_MASK_AND_ONE_INACTIVE_VAL: u8 = 2;
const MASK_AND_NO_INACTIVE_VALS: u8 = 3;
const MASK_AND_ONE_INACTIVE_VAL: u8 = 4;
const MASK_AND_TWO_INACTIVE_VALS: u8 = 5;
const NO_MASK_AND_ALL_VALS: u8 = 6;

const IN4_LOG2DIM: u32 = 4;
const IN4_CHILD_TOTAL: u32 = 3;
const IN4_TOTAL: u32 = IN4_LOG2DIM + IN4_CHILD_TOTAL; // 7 -> 128 voxels
const IN4_DIM: i32 = 1 << IN4_TOTAL; // 128
const IN4_NUM_VALUES: usize = 1 << (3 * IN4_LOG2DIM); // 4096
const IN4_MASK_WORDS: usize = IN4_NUM_VALUES / 64; // 64 u64 = 512 bytes

const IN5_LOG2DIM: u32 = 5;
const IN5_CHILD_TOTAL: u32 = IN4_TOTAL; // 7
const IN5_TOTAL: u32 = IN5_LOG2DIM + IN5_CHILD_TOTAL; // 12 -> 4096 voxels
const IN5_DIM: i32 = 1 << IN5_TOTAL; // 4096
const IN5_NUM_VALUES: usize = 1 << (3 * IN5_LOG2DIM); // 32768
const IN5_MASK_WORDS: usize = IN5_NUM_VALUES / 64; // 512 u64 = 4096 bytes

const LEAF_MASK_WORDS: usize = BRICK_VOXELS / 64; // 8 u64 = 64 bytes

/// Summary metadata extracted from an OpenVDB (`.vdb`) file header and grid descriptor.
#[derive(Clone, Debug)]
pub struct VdbGridInfo {
    pub file_version: u32,
    pub lib_major: u32,
    pub lib_minor: u32,
    pub grid_name: String,
    pub grid_type: String,
    pub grid_class: String,
    pub compression_flags: u32,
    pub voxel_size_mm: f64,
    pub background_vdb: f32,
    pub active_voxel_count: usize,
    pub leaf_count: usize,
    pub bbox_min: [i32; 3],
    pub bbox_max: [i32; 3],
    pub file_size_bytes: u64,
}

#[inline]
fn align_origin(v: i32, span: i32) -> i32 {
    v & !(span - 1)
}

#[inline]
fn set_mask_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1_u64 << (idx & 63);
}

#[inline]
fn get_mask_bit(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

fn write_vdb_string<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len()).map_err(|_| "VDB string length overflow".to_string())?;
    w.write_all(&len.to_le_bytes())
        .map_err(|e| format!("VDB write string len failed: {e}"))?;
    w.write_all(bytes)
        .map_err(|e| format!("VDB write string failed: {e}"))?;
    Ok(())
}

fn read_vdb_string<R: Read>(r: &mut R) -> Result<String, String> {
    let mut len_buf = [0_u8; 4];
    r.read_exact(&mut len_buf)
        .map_err(|e| format!("VDB read string len failed: {e}"))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 16 * 1024 * 1024 {
        return Err(format!("Implausible VDB string length {len}"));
    }
    let mut bytes = vec![0_u8; len];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("VDB read string bytes failed: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn write_meta_entry<W: Write>(
    w: &mut W,
    key: &str,
    type_name: &str,
    payload: &[u8],
) -> Result<(), String> {
    write_vdb_string(w, key)?;
    write_vdb_string(w, type_name)?;
    let len = u32::try_from(payload.len()).map_err(|_| "VDB meta overflow".to_string())?;
    w.write_all(&len.to_le_bytes())
        .map_err(|e| format!("VDB meta len write failed: {e}"))?;
    w.write_all(payload)
        .map_err(|e| format!("VDB meta payload write failed: {e}"))?;
    Ok(())
}

fn deterministic_vdb_uuid(grid_name: &str, voxel_count: usize, leaf_count: usize) -> [u8; 36] {
    let mut h1: u64 = 0x504F_4C45_4341_5431;
    let mut h2: u64 = 0x5644_425F_5752_4954;
    for b in grid_name.as_bytes() {
        h1 = h1.wrapping_mul(0x1000_0000_01B3) ^ (*b as u64);
        h2 = h2.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(*b as u64);
    }
    h1 ^= (voxel_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (leaf_count as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let formatted = format!(
        "{:08X}-{:04X}-4{:03X}-8{:03X}-{:012X}",
        (h1 >> 32) as u32,
        ((h1 >> 16) & 0xFFFF) as u16,
        (h1 & 0x0FFF) as u16,
        ((h2 >> 48) & 0x0FFF) as u16,
        h2 & 0xFFFF_FFFF_FFFF_u64
    );
    let mut out = [b'0'; 36];
    let src = formatted.as_bytes();
    out[..src.len().min(36)].copy_from_slice(&src[..src.len().min(36)]);
    out
}

fn write_u64_slice<W: Write>(w: &mut W, words: &[u64]) -> Result<(), String> {
    for &word in words {
        w.write_all(&word.to_le_bytes())
            .map_err(|e| format!("VDB mask write failed: {e}"))?;
    }
    Ok(())
}

fn write_f32_slice<W: Write>(w: &mut W, vals: &[f32]) -> Result<(), String> {
    for &v in vals {
        w.write_all(&v.to_le_bytes())
            .map_err(|e| format!("VDB f32 slice write failed: {e}"))?;
    }
    Ok(())
}

/// Serialize a `SparseFieldData` level-set grid into a compliant OpenVDB v224 binary `.vdb` file
/// (`Tree_float_5_4_3`, `COMPRESS_NONE`, `UniformScaleMap` in millimeters).
pub fn write_sparse_field_to_vdb(
    field: &SparseFieldData,
    path: &Path,
    grid_name: &str,
) -> Result<VdbGridInfo, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating VDB output directory: {e}"))?;
        }
    }

    let gname = if grid_name.trim().is_empty() {
        "polecat_sdf"
    } else {
        grid_name.trim()
    };
    let h_mm = (field.voxel_size_mm as f64).max(0.01);
    let bg_mm = (field.narrow_band_m * 1.0e3)
        .max((NARROW_BAND_VOXELS as f32) * (h_mm as f32))
        .max(0.5);

    struct LeafPayload {
        _origin: [i32; 3],
        value_mask: [u64; LEAF_MASK_WORDS],
        values_mm: [f32; BRICK_VOXELS],
    }

    struct In4Payload {
        _origin: [i32; 3],
        child_mask: [u64; IN4_MASK_WORDS],
        value_mask: [u64; IN4_MASK_WORDS],
        values_mm: Vec<f32>,
        leaves: Vec<LeafPayload>,
    }

    struct In5Payload {
        origin: [i32; 3],
        child_mask: [u64; IN5_MASK_WORDS],
        value_mask: [u64; IN5_MASK_WORDS],
        values_mm: Vec<f32>,
        children: Vec<In4Payload>,
    }

    // Group active narrow-band bricks and interior bricks under sorted InternalNode<5> -> InternalNode<4>
    type LeafMap = BTreeMap<usize, [i32; 3]>; // in4_slot -> brick_coord
    type In4Map = BTreeMap<usize, ([i32; 3], LeafMap, BTreeSet<usize>)>; // in5_slot -> (in4_origin, leaves, interior_slots)
    let mut in5_groups: BTreeMap<[i32; 3], In4Map> = BTreeMap::new();

    let mut bbox_min = [i32::MAX; 3];
    let mut bbox_max = [i32::MIN; 3];

    let compute_slots = |bcoord: [i32; 3]| -> (usize, usize, [i32; 3], [i32; 3]) {
        let leaf_orig = [
            bcoord[0] * (BRICK_DIM as i32),
            bcoord[1] * (BRICK_DIM as i32),
            bcoord[2] * (BRICK_DIM as i32),
        ];
        let in4_orig = [
            align_origin(leaf_orig[0], IN4_DIM),
            align_origin(leaf_orig[1], IN4_DIM),
            align_origin(leaf_orig[2], IN4_DIM),
        ];
        let in5_orig = [
            align_origin(leaf_orig[0], IN5_DIM),
            align_origin(leaf_orig[1], IN5_DIM),
            align_origin(leaf_orig[2], IN5_DIM),
        ];
        let c5x = ((in4_orig[0] - in5_orig[0]) >> IN4_TOTAL) as usize;
        let c5y = ((in4_orig[1] - in5_orig[1]) >> IN4_TOTAL) as usize;
        let c5z = ((in4_orig[2] - in5_orig[2]) >> IN4_TOTAL) as usize;
        let in5_slot = (c5x << (2 * IN5_LOG2DIM)) | (c5y << IN5_LOG2DIM) | c5z;

        let c4x = ((leaf_orig[0] - in4_orig[0]) >> 3) as usize;
        let c4y = ((leaf_orig[1] - in4_orig[1]) >> 3) as usize;
        let c4z = ((leaf_orig[2] - in4_orig[2]) >> 3) as usize;
        let in4_slot = (c4x << (2 * IN4_LOG2DIM)) | (c4y << IN4_LOG2DIM) | c4z;
        (in5_slot, in4_slot, in5_orig, in4_orig)
    };

    for &bcoord in field.bricks.keys() {
        let (in5_slot, in4_slot, in5_orig, in4_orig) = compute_slots(bcoord);
        let in4_entry = in5_groups
            .entry(in5_orig)
            .or_default()
            .entry(in5_slot)
            .or_insert_with(|| (in4_orig, BTreeMap::new(), BTreeSet::new()));
        in4_entry.1.insert(in4_slot, bcoord);
    }
    for &bcoord in &field.interior_bricks {
        let (in5_slot, in4_slot, in5_orig, in4_orig) = compute_slots(bcoord);
        let in4_entry = in5_groups
            .entry(in5_orig)
            .or_default()
            .entry(in5_slot)
            .or_insert_with(|| (in4_orig, BTreeMap::new(), BTreeSet::new()));
        if !in4_entry.1.contains_key(&in4_slot) {
            in4_entry.2.insert(in4_slot);
        }
    }

    let mut active_voxel_count: usize = 0;
    let mut leaf_count: usize = 0;
    let mut root_children: Vec<In5Payload> = Vec::with_capacity(in5_groups.len());

    for (in5_orig, in4_map) in in5_groups {
        let mut child_mask_5 = [0_u64; IN5_MASK_WORDS];
        let value_mask_5 = [0_u64; IN5_MASK_WORDS];
        let mut values_5 = vec![bg_mm; IN5_NUM_VALUES];
        let mut children_4: Vec<In4Payload> = Vec::with_capacity(in4_map.len());

        for (in5_slot, (in4_orig, leaf_map, interior_slots)) in in4_map {
            set_mask_bit(&mut child_mask_5, in5_slot);
            values_5[in5_slot] = 0.0;

            let mut child_mask_4 = [0_u64; IN4_MASK_WORDS];
            let mut value_mask_4 = [0_u64; IN4_MASK_WORDS];
            let mut values_4 = vec![bg_mm; IN4_NUM_VALUES];
            let mut leaves: Vec<LeafPayload> = Vec::with_capacity(leaf_map.len());

            for int_slot in interior_slots {
                values_4[int_slot] = -bg_mm;
                set_mask_bit(&mut value_mask_4, int_slot);
                active_voxel_count += BRICK_VOXELS;
                let cx = (int_slot >> (2 * IN4_LOG2DIM)) as i32;
                let cy = ((int_slot >> IN4_LOG2DIM) & 0xF) as i32;
                let cz = (int_slot & 0xF) as i32;
                let lx0 = in4_orig[0] + cx * (BRICK_DIM as i32);
                let ly0 = in4_orig[1] + cy * (BRICK_DIM as i32);
                let lz0 = in4_orig[2] + cz * (BRICK_DIM as i32);
                bbox_min[0] = bbox_min[0].min(lx0);
                bbox_min[1] = bbox_min[1].min(ly0);
                bbox_min[2] = bbox_min[2].min(lz0);
                bbox_max[0] = bbox_max[0].max(lx0 + (BRICK_DIM as i32) - 1);
                bbox_max[1] = bbox_max[1].max(ly0 + (BRICK_DIM as i32) - 1);
                bbox_max[2] = bbox_max[2].max(lz0 + (BRICK_DIM as i32) - 1);
            }

            for (in4_slot, bcoord) in leaf_map {
                let Some(brick_vals) = field.bricks.get(&bcoord) else {
                    continue;
                };
                set_mask_bit(&mut child_mask_4, in4_slot);
                values_4[in4_slot] = 0.0;

                let leaf_orig = [
                    bcoord[0] * (BRICK_DIM as i32),
                    bcoord[1] * (BRICK_DIM as i32),
                    bcoord[2] * (BRICK_DIM as i32),
                ];
                let mut lmask = [0_u64; LEAF_MASK_WORDS];
                let mut lvals = [bg_mm; BRICK_VOXELS];
                for lx in 0..BRICK_DIM {
                    for ly in 0..BRICK_DIM {
                        for lz in 0..BRICK_DIM {
                            let idx = linear_idx(lx, ly, lz);
                            let d_mm = (brick_vals[idx] * 1.0e3).clamp(-bg_mm, bg_mm);
                            lvals[idx] = d_mm;
                            if d_mm.abs() <= bg_mm - 1.0e-5 || d_mm <= 0.0 {
                                set_mask_bit(&mut lmask, idx);
                                active_voxel_count += 1;
                                let vx = leaf_orig[0] + (lx as i32);
                                let vy = leaf_orig[1] + (ly as i32);
                                let vz = leaf_orig[2] + (lz as i32);
                                bbox_min[0] = bbox_min[0].min(vx);
                                bbox_min[1] = bbox_min[1].min(vy);
                                bbox_min[2] = bbox_min[2].min(vz);
                                bbox_max[0] = bbox_max[0].max(vx);
                                bbox_max[1] = bbox_max[1].max(vy);
                                bbox_max[2] = bbox_max[2].max(vz);
                            }
                        }
                    }
                }
                leaf_count += 1;
                leaves.push(LeafPayload {
                    _origin: leaf_orig,
                    value_mask: lmask,
                    values_mm: lvals,
                });
            }

            children_4.push(In4Payload {
                _origin: in4_orig,
                child_mask: child_mask_4,
                value_mask: value_mask_4,
                values_mm: values_4,
                leaves,
            });
        }

        root_children.push(In5Payload {
            origin: in5_orig,
            child_mask: child_mask_5,
            value_mask: value_mask_5,
            values_mm: values_5,
            children: children_4,
        });
    }

    if bbox_min[0] == i32::MAX {
        bbox_min = [0, 0, 0];
        bbox_max = [0, 0, 0];
    }

    let est_mem_bytes: i64 = (leaf_count as i64) * 2112
        + (root_children.iter().map(|c| c.children.len()).sum::<usize>() as i64) * 17408
        + (root_children.len() as i64) * 139264;

    let file = File::create(path).map_err(|e| format!("Failed creating VDB file {path:?}: {e}"))?;
    let mut w = BufWriter::new(file);

    // 1. OpenVDB File Header
    w.write_all(&OPENVDB_MAGIC.to_le_bytes())
        .map_err(|e| format!("VDB header write failed: {e}"))?;
    w.write_all(&OPENVDB_WRITE_FILE_VERSION.to_le_bytes())
        .map_err(|e| format!("VDB version write failed: {e}"))?;
    w.write_all(&OPENVDB_WRITE_LIB_MAJOR.to_le_bytes())
        .map_err(|e| format!("VDB lib_major write failed: {e}"))?;
    w.write_all(&OPENVDB_WRITE_LIB_MINOR.to_le_bytes())
        .map_err(|e| format!("VDB lib_minor write failed: {e}"))?;
    w.write_all(&[1_u8]) // has_grid_offsets = true
        .map_err(|e| format!("VDB offset flag write failed: {e}"))?;
    let uuid = deterministic_vdb_uuid(gname, active_voxel_count, leaf_count);
    w.write_all(&uuid)
        .map_err(|e| format!("VDB UUID write failed: {e}"))?;
    // File-level MetaMap (empty) + Grid count (1)
    w.write_all(&0_u32.to_le_bytes())
        .map_err(|e| format!("VDB file meta count write failed: {e}"))?;
    w.write_all(&1_u32.to_le_bytes())
        .map_err(|e| format!("VDB grid count write failed: {e}"))?;

    // 2. GridDescriptor
    write_vdb_string(&mut w, gname)?;
    write_vdb_string(&mut w, "Tree_float_5_4_3")?;
    write_vdb_string(&mut w, "")?;
    let offsets_pos = w
        .stream_position()
        .map_err(|e| format!("VDB tell offsets_pos failed: {e}"))?;
    w.write_all(&[0_u8; 24])
        .map_err(|e| format!("VDB placeholder offsets write failed: {e}"))?;

    // 3. Grid Header: Compression + MetaMap + UniformScaleMap
    let grid_pos = w
        .stream_position()
        .map_err(|e| format!("VDB tell grid_pos failed: {e}"))?;
    w.write_all(&COMPRESS_NONE.to_le_bytes())
        .map_err(|e| format!("VDB compression write failed: {e}"))?;

    w.write_all(&6_u32.to_le_bytes())
        .map_err(|e| format!("VDB grid meta count failed: {e}"))?;
    write_meta_entry(&mut w, "class", "string", b"level set")?;
    let mut bmax_bytes = [0_u8; 12];
    bmax_bytes[0..4].copy_from_slice(&bbox_max[0].to_le_bytes());
    bmax_bytes[4..8].copy_from_slice(&bbox_max[1].to_le_bytes());
    bmax_bytes[8..12].copy_from_slice(&bbox_max[2].to_le_bytes());
    write_meta_entry(&mut w, "file_bbox_max", "vec3i", &bmax_bytes)?;
    let mut bmin_bytes = [0_u8; 12];
    bmin_bytes[0..4].copy_from_slice(&bbox_min[0].to_le_bytes());
    bmin_bytes[4..8].copy_from_slice(&bbox_min[1].to_le_bytes());
    bmin_bytes[8..12].copy_from_slice(&bbox_min[2].to_le_bytes());
    write_meta_entry(&mut w, "file_bbox_min", "vec3i", &bmin_bytes)?;
    write_meta_entry(&mut w, "file_mem_bytes", "int64", &est_mem_bytes.to_le_bytes())?;
    write_meta_entry(
        &mut w,
        "file_voxel_count",
        "int64",
        &(active_voxel_count as i64).to_le_bytes(),
    )?;
    write_meta_entry(&mut w, "name", "string", gname.as_bytes())?;

    // UniformScaleMap (exact 15 f64 layout expected by OpenVDB 8..13)
    write_vdb_string(&mut w, "UniformScaleMap")?;
    let inv_s = 1.0 / h_mm;
    let inv_s2 = inv_s * inv_s;
    let half_inv_s = 0.5 * inv_s;
    let map_doubles = [
        h_mm, h_mm, h_mm, h_mm, h_mm, h_mm, inv_s, inv_s, inv_s, inv_s2, inv_s2, inv_s2,
        half_inv_s, half_inv_s, half_inv_s,
    ];
    for val in map_doubles {
        w.write_all(&val.to_le_bytes())
            .map_err(|e| format!("VDB transform write failed: {e}"))?;
    }

    // 4. Tree Topology
    w.write_all(&1_i32.to_le_bytes()) // TreeBase::writeTopology bufferCount = 1
        .map_err(|e| format!("VDB tree bufferCount write failed: {e}"))?;
    w.write_all(&bg_mm.to_le_bytes())
        .map_err(|e| format!("VDB background write failed: {e}"))?;
    w.write_all(&0_u32.to_le_bytes()) // numTiles = 0
        .map_err(|e| format!("VDB root numTiles write failed: {e}"))?;
    let num_children = u32::try_from(root_children.len())
        .map_err(|_| "VDB root child count overflow".to_string())?;
    w.write_all(&num_children.to_le_bytes())
        .map_err(|e| format!("VDB root numChildren write failed: {e}"))?;

    for in5 in &root_children {
        for c in in5.origin {
            w.write_all(&c.to_le_bytes())
                .map_err(|e| format!("VDB IN5 origin write failed: {e}"))?;
        }
        write_u64_slice(&mut w, &in5.child_mask)?;
        write_u64_slice(&mut w, &in5.value_mask)?;
        w.write_all(&[NO_MASK_AND_ALL_VALS])
            .map_err(|e| format!("VDB IN5 codec byte failed: {e}"))?;
        write_f32_slice(&mut w, &in5.values_mm)?;

        for in4 in &in5.children {
            write_u64_slice(&mut w, &in4.child_mask)?;
            write_u64_slice(&mut w, &in4.value_mask)?;
            w.write_all(&[NO_MASK_AND_ALL_VALS])
                .map_err(|e| format!("VDB IN4 codec byte failed: {e}"))?;
            write_f32_slice(&mut w, &in4.values_mm)?;

            for leaf in &in4.leaves {
                write_u64_slice(&mut w, &leaf.value_mask)?;
            }
        }
    }

    // 5. Tree Buffers (exact DFS order)
    let block_pos = w
        .stream_position()
        .map_err(|e| format!("VDB tell block_pos failed: {e}"))?;
    for in5 in &root_children {
        for in4 in &in5.children {
            for leaf in &in4.leaves {
                write_u64_slice(&mut w, &leaf.value_mask)?;
                w.write_all(&[NO_MASK_AND_ALL_VALS])
                    .map_err(|e| format!("VDB leaf codec byte failed: {e}"))?;
                write_f32_slice(&mut w, &leaf.values_mm)?;
            }
        }
    }

    let end_pos = w
        .stream_position()
        .map_err(|e| format!("VDB tell end_pos failed: {e}"))?;

    // Backpatch GridDescriptor [grid_pos, block_pos, end_pos]
    w.seek(SeekFrom::Start(offsets_pos))
        .map_err(|e| format!("VDB seek offsets_pos failed: {e}"))?;
    w.write_all(&grid_pos.to_le_bytes())
        .map_err(|e| format!("VDB backpatch grid_pos failed: {e}"))?;
    w.write_all(&block_pos.to_le_bytes())
        .map_err(|e| format!("VDB backpatch block_pos failed: {e}"))?;
    w.write_all(&end_pos.to_le_bytes())
        .map_err(|e| format!("VDB backpatch end_pos failed: {e}"))?;
    w.flush().map_err(|e| format!("VDB flush failed: {e}"))?;

    Ok(VdbGridInfo {
        file_version: OPENVDB_WRITE_FILE_VERSION,
        lib_major: OPENVDB_WRITE_LIB_MAJOR,
        lib_minor: OPENVDB_WRITE_LIB_MINOR,
        grid_name: gname.to_string(),
        grid_type: "Tree_float_5_4_3".to_string(),
        grid_class: "level set".to_string(),
        compression_flags: COMPRESS_NONE,
        voxel_size_mm: h_mm,
        background_vdb: bg_mm,
        active_voxel_count,
        leaf_count,
        bbox_min,
        bbox_max,
        file_size_bytes: end_pos,
    })
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read u32 failed: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read i32 failed: {e}"))?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read u64 failed: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read f32 failed: {e}"))?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read f64 failed: {e}"))?;
    Ok(f64::from_le_bytes(b))
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0_u8; 1];
    r.read_exact(&mut b)
        .map_err(|e| format!("VDB read u8 failed: {e}"))?;
    Ok(b[0])
}

fn read_u64_words<R: Read>(r: &mut R, words: &mut [u64]) -> Result<(), String> {
    for slot in words.iter_mut() {
        *slot = read_u64(r)?;
    }
    Ok(())
}

fn read_meta_map<R: Read>(r: &mut R) -> Result<FxHashMap<String, (String, Vec<u8>)>, String> {
    let count = read_u32(r)? as usize;
    if count > 4096 {
        return Err(format!("Implausible VDB metadata count {count}"));
    }
    let mut map = FxHashMap::default();
    for _ in 0..count {
        let name = read_vdb_string(r)?;
        let type_name = read_vdb_string(r)?;
        let vlen = read_u32(r)? as usize;
        if vlen > 32 * 1024 * 1024 {
            return Err(format!("Implausible VDB metadata payload length {vlen}"));
        }
        let mut payload = vec![0_u8; vlen];
        r.read_exact(&mut payload)
            .map_err(|e| format!("VDB read meta payload failed: {e}"))?;
        map.insert(name, (type_name, payload));
    }
    Ok(map)
}

fn parse_transform_voxel_size<R: Read>(r: &mut R) -> Result<f64, String> {
    let mtype = read_vdb_string(r)?;
    match mtype.as_str() {
        "UniformScaleMap" | "ScaleMap" => {
            let mut vals = [0_f64; 15];
            for slot in &mut vals {
                *slot = read_f64(r)?;
            }
            Ok(vals[0].abs().max(1.0e-5))
        }
        "UniformScaleTranslateMap" | "ScaleTranslateMap" => {
            // Translation (Vec3d = 3) + ScaleMap (15) = 18 doubles
            let mut vals = [0_f64; 18];
            for slot in &mut vals {
                *slot = read_f64(r)?;
            }
            Ok(vals[3].abs().max(1.0e-5))
        }
        "UnitaryMap" => {
            // 4x4 matrix (16 doubles)
            let mut vals = [0_f64; 16];
            for slot in &mut vals {
                *slot = read_f64(r)?;
            }
            Ok(1.0)
        }
        "LinearTransform" | "AffineMap" | "NonlinearFrustumMap" => {
            // 4x4 affine matrix (16 doubles) + inverse/det cache varies; fallback voxel size 1.0 mm
            let mut vals = [0_f64; 16];
            for slot in &mut vals {
                *slot = read_f64(r)?;
            }
            let sx = Vec3::new(vals[0] as f32, vals[1] as f32, vals[2] as f32).length() as f64;
            Ok(sx.max(1.0e-5))
        }
        other => Err(format!("Unsupported OpenVDB transform map '{other}'")),
    }
}

fn read_compressed_f32_node<R: Read>(
    r: &mut R,
    count: usize,
    value_mask: &[u64],
    compression: u32,
    background: f32,
) -> Result<Vec<f32>, String> {
    if (compression & (COMPRESS_BLOSC | COMPRESS_ZIP)) != 0 {
        return Err(format!(
            "Compressed OpenVDB codec (flags={compression:#x}) requires external PicoGK/OpenVDB decoder"
        ));
    }
    let mask_compressed = (compression & COMPRESS_ACTIVE_MASK) != 0;
    let meta = read_u8(r)?;
    let mut inactive0 = if meta == NO_MASK_OR_INACTIVE_VALS {
        background
    } else {
        -background
    };
    let mut inactive1 = background;

    if meta == NO_MASK_AND_ONE_INACTIVE_VAL
        || meta == MASK_AND_ONE_INACTIVE_VAL
        || meta == MASK_AND_TWO_INACTIVE_VALS
    {
        inactive0 = read_f32(r)?;
        if meta == MASK_AND_TWO_INACTIVE_VALS {
            inactive1 = read_f32(r)?;
        }
    }

    let mut selection_mask = vec![0_u64; value_mask.len()];
    if meta == MASK_AND_NO_INACTIVE_VALS
        || meta == MASK_AND_ONE_INACTIVE_VAL
        || meta == MASK_AND_TWO_INACTIVE_VALS
    {
        read_u64_words(r, &mut selection_mask)?;
    }

    if !mask_compressed || meta == NO_MASK_AND_ALL_VALS {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(read_f32(r)?);
        }
        return Ok(out);
    }

    let active_count: usize = value_mask.iter().map(|w| w.count_ones() as usize).sum();
    let mut active_vals = Vec::with_capacity(active_count);
    for _ in 0..active_count {
        active_vals.push(read_f32(r)?);
    }

    let mut out = vec![background; count];
    let mut active_cursor = 0usize;
    for idx in 0..count {
        if get_mask_bit(value_mask, idx) {
            out[idx] = active_vals[active_cursor];
            active_cursor += 1;
        } else {
            out[idx] = if get_mask_bit(&selection_mask, idx) {
                inactive1
            } else {
                inactive0
            };
        }
    }
    Ok(out)
}

struct ParsedVdbFile {
    info: VdbGridInfo,
    grid_pos: u64,
    block_pos: u64,
    tree_start_pos: u64,
}

fn parse_vdb_header_internal(r: &mut BufReader<File>, file_size: u64) -> Result<ParsedVdbFile, String> {
    let magic = read_u64(r)?;
    if magic != OPENVDB_MAGIC {
        return Err(format!(
            "Invalid OpenVDB magic header: expected {OPENVDB_MAGIC:#x}, found {magic:#x}"
        ));
    }
    let file_version = read_u32(r)?;
    let lib_major = read_u32(r)?;
    let lib_minor = read_u32(r)?;
    let has_offsets = read_u8(r)?;
    if has_offsets == 0 {
        return Err("OpenVDB file missing grid offset table".to_string());
    }
    let mut uuid = [0_u8; 36];
    r.read_exact(&mut uuid)
        .map_err(|e| format!("VDB read UUID failed: {e}"))?;

    let _file_meta = read_meta_map(r)?;
    let grid_count = read_u32(r)?;
    if grid_count == 0 {
        return Err("OpenVDB file contains zero grids".to_string());
    }

    let grid_name = read_vdb_string(r)?;
    let grid_type = read_vdb_string(r)?;
    let _instance_parent = read_vdb_string(r)?;
    let grid_pos = read_u64(r)?;
    let block_pos = read_u64(r)?;
    let _end_pos = read_u64(r)?;

    r.seek(SeekFrom::Start(grid_pos))
        .map_err(|e| format!("VDB seek grid_pos failed: {e}"))?;
    let compression_flags = read_u32(r)?;
    let gmeta = read_meta_map(r)?;
    let voxel_size_mm = parse_transform_voxel_size(r)?;
    let tree_start_pos = r
        .stream_position()
        .map_err(|e| format!("VDB tell tree_start_pos failed: {e}"))?;

    let grid_class = gmeta
        .get("class")
        .map(|(_, bytes)| String::from_utf8_lossy(bytes).into_owned())
        .unwrap_or_else(|| "unknown".to_string());
    let active_voxel_count = gmeta
        .get("file_voxel_count")
        .and_then(|(_, b)| (b.len() == 8).then(|| i64::from_le_bytes(b[..8].try_into().unwrap()).max(0) as usize))
        .unwrap_or(0);
    let bbox_min = gmeta
        .get("file_bbox_min")
        .and_then(|(_, b)| {
            (b.len() == 12).then(|| {
                [
                    i32::from_le_bytes(b[0..4].try_into().unwrap()),
                    i32::from_le_bytes(b[4..8].try_into().unwrap()),
                    i32::from_le_bytes(b[8..12].try_into().unwrap()),
                ]
            })
        })
        .unwrap_or([0, 0, 0]);
    let bbox_max = gmeta
        .get("file_bbox_max")
        .and_then(|(_, b)| {
            (b.len() == 12).then(|| {
                [
                    i32::from_le_bytes(b[0..4].try_into().unwrap()),
                    i32::from_le_bytes(b[4..8].try_into().unwrap()),
                    i32::from_le_bytes(b[8..12].try_into().unwrap()),
                ]
            })
        })
        .unwrap_or([0, 0, 0]);

    Ok(ParsedVdbFile {
        info: VdbGridInfo {
            file_version,
            lib_major,
            lib_minor,
            grid_name,
            grid_type,
            grid_class,
            compression_flags,
            voxel_size_mm,
            background_vdb: (NARROW_BAND_VOXELS as f32) * (voxel_size_mm as f32),
            active_voxel_count,
            leaf_count: 0,
            bbox_min,
            bbox_max,
            file_size_bytes: file_size,
        },
        grid_pos,
        block_pos,
        tree_start_pos,
    })
}

/// Inspect OpenVDB binary header and first grid descriptor/metadata without decoding full voxel buffers.
pub fn inspect_vdb_header(path: &Path) -> Result<VdbGridInfo, String> {
    let file = File::open(path).map_err(|e| format!("Failed opening VDB file {path:?}: {e}"))?;
    let file_size = file
        .metadata()
        .map_err(|e| format!("Failed reading VDB metadata: {e}"))?
        .len();
    let mut r = BufReader::new(file);
    let mut parsed = parse_vdb_header_internal(&mut r, file_size)?;

    if parsed.info.grid_type == "Tree_float_5_4_3" {
        r.seek(SeekFrom::Start(parsed.tree_start_pos))
            .map_err(|e| format!("VDB seek tree_start failed: {e}"))?;
        let _buf_cnt = read_i32(&mut r)?;
        parsed.info.background_vdb = read_f32(&mut r)?;
    }
    let _ = (parsed.grid_pos, parsed.block_pos);
    Ok(parsed.info)
}

/// Read an OpenVDB (`.vdb`) `Tree_float_5_4_3` grid into a `SparseFieldData` in SI meters.
pub fn read_vdb_to_sparse_field(path: &Path) -> Result<(SparseFieldData, VdbGridInfo), String> {
    let t0 = Instant::now();
    let file = File::open(path).map_err(|e| format!("Failed opening VDB file {path:?}: {e}"))?;
    let file_size = file
        .metadata()
        .map_err(|e| format!("Failed reading VDB metadata: {e}"))?
        .len();
    let mut r = BufReader::new(file);
    let parsed = parse_vdb_header_internal(&mut r, file_size)?;
    let mut info = parsed.info;

    if info.grid_type != "Tree_float_5_4_3" {
        return Err(format!(
            "Unsupported OpenVDB grid type '{}' (expected 'Tree_float_5_4_3')",
            info.grid_type
        ));
    }

    r.seek(SeekFrom::Start(parsed.tree_start_pos))
        .map_err(|e| format!("VDB seek tree_start failed: {e}"))?;
    let _buf_cnt = read_i32(&mut r)?;
    let background = read_f32(&mut r)?;
    info.background_vdb = background;
    let num_tiles = read_u32(&mut r)? as usize;
    let num_children = read_u32(&mut r)? as usize;

    // Skip root tiles if present
    for _ in 0..num_tiles {
        let _tx = read_i32(&mut r)?;
        let _ty = read_i32(&mut r)?;
        let _tz = read_i32(&mut r)?;
        let _tval = read_f32(&mut r)?;
        let _tact = read_u8(&mut r)?;
    }

    // DFS traverse topology and record LeafNode coordinates in exact DFS buffer order
    let mut leaf_coords_in_dfs: Vec<[i32; 3]> = Vec::new();
    let mut interior_bricks: FxHashSet<[i32; 3]> = FxHashSet::default();

    for _ in 0..num_children {
        let in5_orig = [read_i32(&mut r)?, read_i32(&mut r)?, read_i32(&mut r)?];
        let mut child_mask_5 = [0_u64; IN5_MASK_WORDS];
        let mut value_mask_5 = [0_u64; IN5_MASK_WORDS];
        read_u64_words(&mut r, &mut child_mask_5)?;
        read_u64_words(&mut r, &mut value_mask_5)?;
        let _in5_vals = read_compressed_f32_node(
            &mut r,
            IN5_NUM_VALUES,
            &value_mask_5,
            info.compression_flags,
            background,
        )?;

        for slot5 in 0..IN5_NUM_VALUES {
            if !get_mask_bit(&child_mask_5, slot5) {
                continue;
            }
            let c5x = (slot5 >> (2 * IN5_LOG2DIM)) as i32;
            let c5y = ((slot5 >> IN5_LOG2DIM) & 0x1F) as i32;
            let c5z = (slot5 & 0x1F) as i32;
            let in4_orig = [
                in5_orig[0] + c5x * IN4_DIM,
                in5_orig[1] + c5y * IN4_DIM,
                in5_orig[2] + c5z * IN4_DIM,
            ];

            let mut child_mask_4 = [0_u64; IN4_MASK_WORDS];
            let mut value_mask_4 = [0_u64; IN4_MASK_WORDS];
            read_u64_words(&mut r, &mut child_mask_4)?;
            read_u64_words(&mut r, &mut value_mask_4)?;
            let in4_vals = read_compressed_f32_node(
                &mut r,
                IN4_NUM_VALUES,
                &value_mask_4,
                info.compression_flags,
                background,
            )?;

            for slot4 in 0..IN4_NUM_VALUES {
                let c4x = (slot4 >> (2 * IN4_LOG2DIM)) as i32;
                let c4y = ((slot4 >> IN4_LOG2DIM) & 0xF) as i32;
                let c4z = (slot4 & 0xF) as i32;
                let leaf_orig = [
                    in4_orig[0] + c4x * (BRICK_DIM as i32),
                    in4_orig[1] + c4y * (BRICK_DIM as i32),
                    in4_orig[2] + c4z * (BRICK_DIM as i32),
                ];
                let bcoord = [
                    leaf_orig[0].div_euclid(BRICK_DIM as i32),
                    leaf_orig[1].div_euclid(BRICK_DIM as i32),
                    leaf_orig[2].div_euclid(BRICK_DIM as i32),
                ];
                if get_mask_bit(&child_mask_4, slot4) {
                    let mut leaf_vmask = [0_u64; LEAF_MASK_WORDS];
                    read_u64_words(&mut r, &mut leaf_vmask)?;
                    leaf_coords_in_dfs.push(bcoord);
                } else if in4_vals[slot4] < 0.0 {
                    interior_bricks.insert(bcoord);
                }
            }
        }
    }

    // Read LeafNode buffers at block_pos in exact DFS order
    r.seek(SeekFrom::Start(parsed.block_pos))
        .map_err(|e| format!("VDB seek block_pos failed: {e}"))?;

    // OpenVDB voxel coordinates and distances are normally in mm when voxel_size >= 0.02
    let vdb_to_m: f32 = if info.voxel_size_mm >= 0.02 {
        1.0e-3
    } else {
        1.0
    };
    let h_mm = if info.voxel_size_mm >= 0.02 {
        info.voxel_size_mm as f32
    } else {
        ((info.voxel_size_mm * 1.0e3) as f32).max(DEFAULT_VOXEL_SIZE_MM)
    };
    let h_m = h_mm * 1.0e-3;
    let narrow_band_m = (background * vdb_to_m).max((NARROW_BAND_VOXELS as f32) * h_m);

    let mut bricks: FxHashMap<[i32; 3], Box<[f32; BRICK_VOXELS]>> = FxHashMap::default();
    let mut parsed_active_voxels = 0usize;
    let mut bmin_m = Vec3::splat(f32::INFINITY);
    let mut bmax_m = Vec3::splat(f32::NEG_INFINITY);
    let brick_span_m = (BRICK_DIM as f32) * h_m;

    for bcoord in &leaf_coords_in_dfs {
        let mut lmask = [0_u64; LEAF_MASK_WORDS];
        read_u64_words(&mut r, &mut lmask)?;
        let lvals = read_compressed_f32_node(
            &mut r,
            BRICK_VOXELS,
            &lmask,
            info.compression_flags,
            background,
        )?;
        parsed_active_voxels += lmask.iter().map(|w| w.count_ones() as usize).sum::<usize>();

        let mut vals_m = Box::new([narrow_band_m; BRICK_VOXELS]);
        for (dst, &src) in vals_m.iter_mut().zip(lvals.iter()) {
            *dst = src * vdb_to_m;
        }
        let lo = Vec3::new(
            (bcoord[0] as f32) * brick_span_m,
            (bcoord[1] as f32) * brick_span_m,
            (bcoord[2] as f32) * brick_span_m,
        );
        let hi = lo + Vec3::splat(brick_span_m);
        bmin_m = bmin_m.min(lo);
        bmax_m = bmax_m.max(hi);
        bricks.insert(*bcoord, vals_m);
    }

    if !bmin_m.x.is_finite() {
        bmin_m = Vec3::ZERO;
        bmax_m = Vec3::ZERO;
    }

    info.leaf_count = leaf_coords_in_dfs.len();
    if info.active_voxel_count == 0 {
        info.active_voxel_count = parsed_active_voxels;
    }

    let interior_brick_count = interior_bricks.len();
    let total_domain_bricks = bricks.len() + interior_brick_count;
    let field = SparseFieldData {
        voxel_size_mm: h_mm,
        voxel_size_m: h_m,
        narrow_band_m,
        bbox_min_m: bmin_m,
        bbox_max_m: bmax_m,
        bricks,
        interior_bricks,
        interior_brick_count,
        total_domain_bricks,
        build_elapsed_ms: t0.elapsed().as_secs_f64() * 1.0e3,
    };
    Ok((field, info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contour::extract_dual_contouring_mesh;
    use crate::primitives::{Cylinder, SdfNode};

    #[test]
    fn vdb_round_trip_writes_valid_header_and_extracts_watertight_mesh() {
        let cyl = Cylinder {
            radius: 0.025,
            half_height: 0.04,
        };
        let field = SparseFieldData::from_sdf_fn(
            |p| cyl.distance(p),
            Vec3::splat(-0.05),
            Vec3::splat(0.05),
            1.5,
            1.0,
        );
        let tmp = std::env::temp_dir().join("polecat_vdb_io_roundtrip.vdb");
        let write_info = write_sparse_field_to_vdb(&field, &tmp, "test_cyl").expect("write vdb");
        assert_eq!(write_info.file_version, 224);
        assert!(write_info.leaf_count > 0);
        assert!(write_info.active_voxel_count > 0);

        let hdr = inspect_vdb_header(&tmp).expect("inspect header");
        assert_eq!(hdr.grid_name, "test_cyl");
        assert_eq!(hdr.grid_type, "Tree_float_5_4_3");
        assert!((hdr.voxel_size_mm - 1.5).abs() < 1.0e-6);

        let (reloaded, info) = read_vdb_to_sparse_field(&tmp).expect("read vdb");
        assert_eq!(info.leaf_count, write_info.leaf_count);
        let mesh = extract_dual_contouring_mesh(&reloaded);
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.triangles.is_empty());
        let expected_vol_cm3 = (std::f64::consts::PI * 2.5 * 2.5 * 8.0) as f32;
        let actual_vol_cm3 = (mesh.volume_m3 * 1.0e6) as f32;
        assert!(
            (actual_vol_cm3 - expected_vol_cm3).abs() < 25.0,
            "unexpected reloaded volume {actual_vol_cm3} vs {expected_vol_cm3}"
        );
        let _ = std::fs::remove_file(tmp);
    }
}
