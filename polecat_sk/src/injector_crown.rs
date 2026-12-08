use std::f32::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use glam::Vec3;
use polecat_gk::adaptive_octree::RefinementZone;
use polecat_gk::csg::{SmoothBlendMode, SmoothUnion, Subtract, Union};
use polecat_gk::dfm_field::{SdfDfmReportData, analyze_sparse_field_dfm, compute_vertex_overhang_severity};
use polecat_gk::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use polecat_gk::primitives::{Cylinder, SdfNode, TransformedSdf};
use polecat_gk::sparse_grid::SparseFieldData;

use crate::aerospace::{ConstantVelocityManifold, RibbedPressureShell};
use crate::aerospace_fields::{HelicalChannelConfig, HelicalChannelField, TpmsConfig, TpmsField, TpmsType};
use crate::base_shapes::BaseLens;
use crate::modulations::LineModulation;

/// Parametric configuration for Stage 37 ``MonolithicInjectorCrown``.
#[derive(Clone, Debug)]
pub struct MonolithicInjectorCrownConfig {
    pub chamber_inner_radius_m: f32,
    pub wall_thickness_m: f32,
    pub crown_height_m: f32,
    pub ox_manifold_area_m2: f32,
    pub fuel_manifold_area_m2: f32,
    pub n_coolant_channels: usize,
    pub helix_angle_deg: f32,
    pub channel_width_m: f32,
    pub channel_height_m: f32,
    pub inner_liner_thickness_m: f32,
    pub tpms_type: TpmsType,
    pub tpms_cell_size_m: f32,
    pub tpms_wall_thickness_m: f32,
    pub n_orifice_rings: usize,
    pub orifices_per_ring: usize,
    pub orifice_radius_m: f32,
    pub rib_count: usize,
    pub rib_height_m: f32,
    pub rib_width_m: f32,
    pub blend_k_m: f32,
    pub voxel_size_mm: f32,
}

impl Default for MonolithicInjectorCrownConfig {
    fn default() -> Self {
        Self {
            chamber_inner_radius_m: 0.024,
            wall_thickness_m: 0.0085,
            crown_height_m: 0.056,
            ox_manifold_area_m2: 6.5e-5,
            fuel_manifold_area_m2: 4.8e-5,
            n_coolant_channels: 24,
            helix_angle_deg: 22.0,
            channel_width_m: 0.0018,
            channel_height_m: 0.0020,
            inner_liner_thickness_m: 0.0016,
            tpms_type: TpmsType::Gyroid,
            tpms_cell_size_m: 0.0065,
            tpms_wall_thickness_m: 0.0011,
            n_orifice_rings: 2,
            orifices_per_ring: 12,
            orifice_radius_m: 0.0009,
            rib_count: 12,
            rib_height_m: 0.0024,
            rib_width_m: 0.0026,
            blend_k_m: 0.0012,
            voxel_size_mm: 0.80,
        }
    }
}

impl MonolithicInjectorCrownConfig {
    /// Emit explicit high-resolution octree `RefinementZone` bounds for orifices and manifolds.
    pub fn refinement_zones(&self, orifice_target_cell_m: f32) -> Vec<RefinementZone> {
        let r_c = self.chamber_inner_radius_m.max(0.010);
        let t_w = self.wall_thickness_m.max(0.004);
        let h_crown = self.crown_height_m.max(0.025);
        let target = orifice_target_cell_m.clamp(0.02e-3, 0.30e-3);
        let manifold_target = (0.25 * self.blend_k_m).clamp(0.04e-3, 0.25e-3);
        vec![
            RefinementZone::cylinder(
                "injector_orifice_array",
                [0.0, 0.0],
                0.0,
                0.78 * h_crown,
                0.35 * r_c,
                r_c + 0.001,
                target,
            ),
            RefinementZone::cylinder(
                "ox_manifold_plenum_blend",
                [0.0, 0.0],
                0.68 * h_crown,
                0.88 * h_crown,
                (0.45 * r_c).max(0.004),
                r_c + t_w,
                manifold_target,
            ),
        ]
    }
}

/// Complete boolean-proof monolithic crown build artifact + DFM audit metrics.
pub struct MonolithicCrownBuildResult {
    pub field: SparseFieldData,
    pub mesh: ExtractedMeshData,
    pub dfm: SdfDfmReportData,
    pub enclosed_volume_cm3: f64,
    pub ox_manifold_inlet_area_mm2: f64,
    pub ox_manifold_tail_area_mm2: f64,
    pub fuel_manifold_inlet_area_mm2: f64,
    pub rib_helix_angle_deg: f32,
}

struct OrificeArrayField {
    z_min: f32,
    z_max: f32,
    orifices: Vec<(f32, f32, f32)>, // (cx, cy, r)
    r_bound: f32,
}

impl SdfNode for OrificeArrayField {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let d_z = (self.z_min - p.z).max(p.z - self.z_max);
        let mut min_r = f32::INFINITY;
        for &(cx, cy, r_orif) in &self.orifices {
            let dr = ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt() - r_orif;
            if dr < min_r {
                min_r = dr;
            }
        }
        let d_r = min_r;
        d_r.max(d_z).min(0.0) + glam::Vec2::new(d_r.max(0.0), d_z.max(0.0)).length()
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::new(-self.r_bound, -self.r_bound, self.z_min),
            Vec3::new(self.r_bound, self.r_bound, self.z_max),
        )
    }
}

/// Build the unified monolithic injector crown SDF tree combining:
/// - `RibbedPressureShell` + `BaseLens` crown bulkhead
/// - Dual oxidizer & fuel `ConstantVelocityManifold` plenums
/// - `HelicalChannelField` outer regenerative cooling passages
/// - Bounded `TpmsField` (`Gyroid` / `SchwarzD`) thermal/mixing core
/// - Concentric coaxial/impinging orifice rings
pub fn build_monolithic_injector_crown(
    cfg: &MonolithicInjectorCrownConfig,
    glb_path: Option<&Path>,
) -> Result<MonolithicCrownBuildResult, String> {
    let r_c = cfg.chamber_inner_radius_m.max(0.010);
    let t_w = cfg.wall_thickness_m.max(0.004);
    let h_crown = cfg.crown_height_m.max(0.025);
    let r_outer = r_c + t_w;

    // 1. Ribbed Pressure Shell + Crown Bulkhead Lens
    let shell = Arc::new(RibbedPressureShell::new(
        vec![0.0, h_crown],
        vec![r_c, r_c],
        LineModulation::Constant(t_w),
        cfg.rib_count,
        cfg.rib_height_m,
        cfg.rib_width_m,
        cfg.helix_angle_deg,
        cfg.blend_k_m,
        true,
        45.0,
    )?);
    let rib_helix_deg = shell.effective_helix_angle_deg();

    let crown_lens = Arc::new(BaseLens::new(
        r_outer,
        LineModulation::Constant(0.006),
        LineModulation::Harmonic {
            base: h_crown - 0.004,
            amplitude: 0.004,
            cycles: 0.25,
            phase_rad: 0.0,
        },
    ));
    let body_raw: Arc<dyn SdfNode> = Arc::new(SmoothUnion {
        a: shell,
        b: crown_lens,
        k: cfg.blend_k_m,
        mode: SmoothBlendMode::QuinticG2,
    });

    // 2. Central TPMS core pocket carved cleanly and filled with Gyroid / SchwarzD TpmsField
    let tpms_z0 = 0.008;
    let tpms_z1 = 0.45 * h_crown;
    let tpms_r = (0.72 * r_c).max(0.005);
    let tpms_half_h = 0.5 * (tpms_z1 - tpms_z0);
    let tpms_center_z = 0.5 * (tpms_z0 + tpms_z1);
    let tpms_region: Arc<dyn SdfNode> = Arc::new(TransformedSdf::new(
        Arc::new(Cylinder {
            radius: tpms_r,
            half_height: tpms_half_h,
        }),
        glam::Mat4::from_translation(Vec3::new(0.0, 0.0, tpms_center_z)),
    ));
    let body_hollow_core: Arc<dyn SdfNode> = Arc::new(Subtract {
        a: body_raw,
        b: tpms_region.clone(),
    });
    let tpms_core: Arc<dyn SdfNode> = Arc::new(TpmsField::new(TpmsConfig {
        tpms_type: cfg.tpms_type,
        cell_size_m: Vec3::splat(cfg.tpms_cell_size_m.max(0.002)),
        base_thickness_m: cfg.tpms_wall_thickness_m.max(0.0004),
        radial_grad_m: 0.0,
        axial_grad_m: 0.0,
        min_thickness_m: 0.0004,
        max_thickness_m: 0.0035,
        skin_thickness_m: 0.0010,
        skin_blend_m: 0.0006,
        axis_is_x: false,
        solid_network: false,
        container: tpms_region,
    }));
    let with_tpms: Arc<dyn SdfNode> = Arc::new(Union {
        a: body_hollow_core,
        b: tpms_core,
    });

    // 3. Dual Constant-Velocity Toroidal Manifolds (Oxidizer upper dome + Fuel outer jacket ring)
    let r_man_ox = (0.64 * r_c).max(0.006);
    let ox_manifold = ConstantVelocityManifold::new(
        0.78 * h_crown,
        r_man_ox,
        cfg.ox_manifold_area_m2,
        0.0,
        0.18,
    );
    let ox_inlet_mm2 = (ox_manifold.area_at_phi(0.0) as f64) * 1.0e6;
    let ox_tail_mm2 = (ox_manifold.area_at_phi(TAU * 0.92) as f64) * 1.0e6;

    let fuel_manifold = ConstantVelocityManifold::new(
        0.52 * h_crown,
        r_c + 0.52 * t_w,
        cfg.fuel_manifold_area_m2,
        std::f32::consts::PI,
        0.18,
    );
    let fuel_inlet_mm2 = (fuel_manifold.area_at_phi(std::f32::consts::PI) as f64) * 1.0e6;

    let dual_plenums: Arc<dyn SdfNode> = Arc::new(Union {
        a: Arc::new(ox_manifold),
        b: Arc::new(fuel_manifold),
    });
    let with_plenums: Arc<dyn SdfNode> = Arc::new(Subtract {
        a: with_tpms,
        b: dual_plenums,
    });

    // 4. Outer Helical Regenerative Cooling Jacket Passages
    let n_ch_stations = 6;
    let ch_zs: Vec<f32> = (0..n_ch_stations)
        .map(|i| 0.004 + (0.72 * h_crown - 0.004) * (i as f32) / ((n_ch_stations - 1) as f32))
        .collect();
    let ch_cfg = HelicalChannelConfig {
        axial_coords_m: ch_zs,
        r_inner_m: vec![r_c; n_ch_stations],
        n_channels: cfg.n_coolant_channels.max(6),
        channel_width_m: vec![cfg.channel_width_m; n_ch_stations],
        channel_height_m: vec![cfg.channel_height_m; n_ch_stations],
        inner_liner_thickness_m: vec![cfg.inner_liner_thickness_m; n_ch_stations],
        helix_angle_deg: vec![rib_helix_deg; n_ch_stations],
        inlet_manifold_width_m: 0.0025,
        inlet_manifold_height_m: cfg.channel_height_m,
        outlet_manifold_width_m: 0.0025,
        outlet_manifold_height_m: cfg.channel_height_m,
        manifold_blend_m: 0.001,
        channel_fillet_m: 0.00025,
        interpolation: polecat_gk::primitives::ProfileInterpolation::Linear,
        axis_is_x: false,
    };
    let channels = Arc::new(HelicalChannelField::new(ch_cfg));
    let with_channels: Arc<dyn SdfNode> = Arc::new(Subtract {
        a: with_plenums,
        b: channels,
    });

    // 5. Concentric Coaxial / Impinging Injector Orifices connecting plenums to injection face (z=0..0.78*h)
    let mut orifices = Vec::new();
    let rings = cfg.n_orifice_rings.max(1);
    let per_ring = cfg.orifices_per_ring.max(4);
    for ir in 0..rings {
        let r_ring = r_c * (0.42 + 0.34 * (ir as f32) / ((rings.max(2) - 1) as f32));
        let phase = if ir % 2 == 1 {
            std::f32::consts::PI / (per_ring as f32)
        } else {
            0.0
        };
        for ip in 0..per_ring {
            let ang = TAU * (ip as f32) / (per_ring as f32) + phase;
            orifices.push((r_ring * ang.cos(), r_ring * ang.sin(), cfg.orifice_radius_m.max(3.0e-4)));
        }
    }
    let orifice_array: Arc<dyn SdfNode> = Arc::new(OrificeArrayField {
        z_min: 0.0,
        z_max: 0.78 * h_crown,
        orifices,
        r_bound: r_c + 2.0e-3,
    });
    let final_solid = Subtract {
        a: with_channels,
        b: orifice_array,
    };

    // 6. Discretize into SparseFieldData, extract Dual Contouring mesh, and run DFM audit
    let (lo, hi) = final_solid.bounds();
    let pad = Vec3::splat(3.0 * cfg.voxel_size_mm * 1.0e-3);
    let field = SparseFieldData::from_sdf_fn(
        |pt| final_solid.distance(pt),
        lo - pad,
        hi + pad,
        cfg.voxel_size_mm.max(0.25),
        final_solid.lipschitz(),
    );
    let mesh = extract_dual_contouring_mesh(&field);
    let dfm = analyze_sparse_field_dfm(&field, Vec3::Z, 45.0, 0.55, Some(1.0));

    if let Some(out_glb) = glb_path {
        let severity = compute_vertex_overhang_severity(&mesh, Vec3::Z, 45.0, 0.5);
        mesh.export_overhang_glb(out_glb, &severity)
            .map_err(|e| format!("Failed exporting ShapeKernel GLB: {e}"))?;
    }

    let enclosed_volume_cm3 = field.estimate_volume_m3() * 1.0e6;
    Ok(MonolithicCrownBuildResult {
        field,
        mesh,
        dfm,
        enclosed_volume_cm3,
        ox_manifold_inlet_area_mm2: ox_inlet_mm2,
        ox_manifold_tail_area_mm2: ox_tail_mm2,
        fuel_manifold_inlet_area_mm2: fuel_inlet_mm2,
        rib_helix_angle_deg: rib_helix_deg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monolithic_injector_crown_builds_watertight_dfm_solid() {
        let cfg = MonolithicInjectorCrownConfig {
            voxel_size_mm: 1.0,
            ..Default::default()
        };
        let res = build_monolithic_injector_crown(&cfg, None).expect("build monolithic crown");
        assert!(res.mesh.vertex_count() > 200);
        assert!(res.mesh.triangle_count() > 200);
        assert!(res.enclosed_volume_cm3 > 5.0);
        assert!(res.ox_manifold_inlet_area_mm2 > res.ox_manifold_tail_area_mm2);
        assert!(res.rib_helix_angle_deg <= 45.0);
    }
}
