use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3};
use polecat_gk::adaptive_octree::RefinementZone;
use polecat_gk::csg::{SmoothUnion, Subtract, Union};
use polecat_gk::dfm_field::{
    SdfDfmReportData, analyze_sparse_field_dfm, compute_vertex_overhang_severity,
};
use polecat_gk::dual_contour::{ExtractedMeshData, extract_dual_contouring_mesh};
use polecat_gk::primitives::{
    BoxPrimitive, Capsule, Cylinder, ProfileInterpolation, RevolvedProfile, SdfNode,
    TransformedSdf,
};
use polecat_gk::sparse_grid::SparseFieldData;

use crate::aerospace::{ConstantVelocityManifold, RibbedPressureShell};
use crate::aerospace_fields::{HelicalChannelConfig, HelicalChannelField};
use crate::modulations::LineModulation;

/// LPBF minimum printable injector orifice diameter [mm].
pub const MIN_LPBF_ORIFICE_DIAMETER_MM: f32 = 0.65;

/// Standardized SAE J1926 O-ring boss or bolted interface for propellant inlets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortStandard {
    An6,
    An8,
    An12,
    BoltedFlange,
}

impl PortStandard {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_uppercase().replace('_', "-").as_str() {
            "AN-6" | "AN6" => Ok(Self::An6),
            "AN-8" | "AN8" => Ok(Self::An8),
            "AN-12" | "AN12" => Ok(Self::An12),
            "BOLTED-FLANGE" | "BOLTEDFLANGE" | "FLANGE" => Ok(Self::BoltedFlange),
            other => Err(format!(
                "Unsupported PortStandard '{other}'. Expected AN-6, AN-8, AN-12, or BOLTED_FLANGE."
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::An6 => "AN-6",
            Self::An8 => "AN-8",
            Self::An12 => "AN-12",
            Self::BoltedFlange => "BOLTED_FLANGE",
        }
    }

    #[inline]
    pub fn bore_diameter_m(self) -> f32 {
        match self {
            Self::An6 => 0.0060,
            Self::An8 => 0.0095,
            Self::An12 => 0.0155,
            Self::BoltedFlange => 0.0120,
        }
    }

    #[inline]
    pub fn boss_outer_diameter_m(self) -> f32 {
        match self {
            Self::An6 => 0.0222,
            Self::An8 => 0.0265,
            Self::An12 => 0.0350,
            Self::BoltedFlange => 0.0440,
        }
    }

    #[inline]
    pub fn oring_gland_od_m(self) -> f32 {
        match self {
            Self::An6 => 0.0160,
            Self::An8 => 0.0200,
            Self::An12 => 0.0285,
            Self::BoltedFlange => 0.0240,
        }
    }

    #[inline]
    pub fn wrench_clearance_diameter_m(self) -> f32 {
        match self {
            Self::An6 => 0.0260,
            Self::An8 => 0.0310,
            Self::An12 => 0.0420,
            Self::BoltedFlange => 0.0520,
        }
    }
}

/// Nozzle & cooling routing topology handled by Stage 41.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NozzleRoutingKind {
    ToroidalAerospike,
    RaoBell,
    DeLavalConical,
}

impl NozzleRoutingKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "TOROIDAL_AEROSPIKE" | "AEROSPIKE" => Ok(Self::ToroidalAerospike),
            "RAO_BELL" | "BELL" => Ok(Self::RaoBell),
            "DE_LAVAL_CONICAL" | "CONICAL" | "DE_LAVAL" => Ok(Self::DeLavalConical),
            other => Err(format!(
                "Unsupported NozzleRoutingKind '{other}'. Expected TOROIDAL_AEROSPIKE, RAO_BELL, or DE_LAVAL_CONICAL."
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ToroidalAerospike => "TOROIDAL_AEROSPIKE",
            Self::RaoBell => "RAO_BELL",
            Self::DeLavalConical => "DE_LAVAL_CONICAL",
        }
    }
}

/// Monolithic head-end injector architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectorArchitecture {
    CoaxialSwirl,
    LikeDoublet,
    Pintle,
}

impl InjectorArchitecture {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "COAXIAL_SWIRL" | "COAX_SWIRL" => Ok(Self::CoaxialSwirl),
            "LIKE_DOUBLET" | "IMPINGING_DOUBLET" => Ok(Self::LikeDoublet),
            "PINTLE" => Ok(Self::Pintle),
            other => Err(format!(
                "Unsupported InjectorArchitecture '{other}'. Expected COAXIAL_SWIRL, LIKE_DOUBLET, or PINTLE."
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CoaxialSwirl => "COAXIAL_SWIRL",
            Self::LikeDoublet => "LIKE_DOUBLET",
            Self::Pintle => "PINTLE",
        }
    }
}

/// Standardized sensor tap port type (`M5` chamber tap or `1/8" NPT` manifold tap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorTapKind {
    M5,
    Npt18,
}

impl SensorTapKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::M5 => "M5",
            Self::Npt18 => "1/8 NPT",
        }
    }

    #[inline]
    pub fn bore_radius_m(self) -> f32 {
        match self {
            Self::M5 => 0.0016,
            Self::Npt18 => 0.0042,
        }
    }

    #[inline]
    pub fn boss_radius_m(self) -> f32 {
        match self {
            Self::M5 => 0.0055,
            Self::Npt18 => 0.0092,
        }
    }
}

/// Plug-and-play angled propellant inlet port boss with wrench clearance & >= 45 deg LPBF support.
#[derive(Clone, Debug)]
pub struct InletPortBoss {
    pub label: String,
    pub standard: PortStandard,
    pub z_manifold_m: f32,
    pub r_manifold_m: f32,
    pub azimuth_rad: f32,
    pub tilt_from_horizontal_deg: f32,
    pub standoff_m: f32,
}

impl InletPortBoss {
    pub fn new(
        label: impl Into<String>,
        standard: PortStandard,
        z_manifold_m: f32,
        r_manifold_m: f32,
        azimuth_rad: f32,
        tilt_from_horizontal_deg: f32,
        standoff_m: f32,
    ) -> Self {
        Self {
            label: label.into(),
            standard,
            z_manifold_m,
            r_manifold_m: r_manifold_m.max(0.008),
            azimuth_rad,
            // Clamp >= 45 deg when building vertically (+Z) so the port requires zero supports
            tilt_from_horizontal_deg: tilt_from_horizontal_deg.clamp(45.0, 82.0),
            standoff_m: standoff_m.max(0.012),
        }
    }

    #[inline]
    pub fn overhang_angle_deg(&self) -> f32 {
        self.tilt_from_horizontal_deg
    }

    #[inline]
    pub fn wrench_clearance_mm(&self) -> f32 {
        self.standard.wrench_clearance_diameter_m() * 1.0e3
    }

    fn endpoints(&self) -> (Vec3, Vec3) {
        let dir_xy = Vec2::new(self.azimuth_rad.cos(), self.azimuth_rad.sin());
        let tilt = self.tilt_from_horizontal_deg.to_radians();
        let dir_3d = Vec3::new(
            dir_xy.x * tilt.cos(),
            dir_xy.y * tilt.cos(),
            tilt.sin(),
        )
        .normalize();
        let p_in = Vec3::new(
            self.r_manifold_m * dir_xy.x,
            self.r_manifold_m * dir_xy.y,
            self.z_manifold_m,
        );
        let p_out = p_in + dir_3d * self.standoff_m;
        (p_in, p_out)
    }

    pub fn tip_position(&self) -> Vec3 {
        self.endpoints().1
    }

    /// Wet negative-space bore geometry connecting external port face into the plenum core.
    pub fn fluid_bore_sdf(&self) -> Arc<dyn SdfNode> {
        let (p_in, p_out) = self.endpoints();
        let dir = (p_out - p_in).normalize();
        let bore_r = 0.5 * self.standard.bore_diameter_m();
        let p_ext = p_out + dir * 0.004;
        Arc::new(Capsule {
            a: p_in,
            b: p_ext,
            radius: bore_r,
        })
    }

    /// External pressure-bearing boss + self-supporting LPBF underside gusset & gland/flange pad.
    pub fn external_boss_sdf(&self) -> Arc<dyn SdfNode> {
        let (p_in, p_out) = self.endpoints();
        let dir = (p_out - p_in).normalize();
        let boss_r = 0.5 * self.standard.boss_outer_diameter_m();
        let stem: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: p_in,
            b: p_out,
            radius: boss_r,
        });
        // Underside self-supporting teardrop gusset dropping straight to chamber wall at 45 deg
        let dir_xy = Vec2::new(self.azimuth_rad.cos(), self.azimuth_rad.sin());
        let p_gusset = Vec3::new(
            (self.r_manifold_m - 0.002) * dir_xy.x,
            (self.r_manifold_m - 0.002) * dir_xy.y,
            self.z_manifold_m - 0.010,
        );
        let gusset: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: p_gusset,
            b: p_out - dir * 0.004,
            radius: 0.68 * boss_r,
        });
        let fused_stem: Arc<dyn SdfNode> = Arc::new(SmoothUnion::g2(stem, gusset, 0.0020));

        if self.standard == PortStandard::BoltedFlange {
            let collar: Arc<dyn SdfNode> = Arc::new(Capsule {
                a: p_out - dir * 0.005,
                b: p_out,
                radius: 0.5 * self.standard.boss_outer_diameter_m(),
            });
            Arc::new(SmoothUnion::g2(fused_stem, collar, 0.0015))
        } else {
            fused_stem
        }
    }
}

/// Complete configuration for Stage 41 :class:`MonolithicEngineBody`.
#[derive(Clone, Debug)]
pub struct MonolithicEngineConfig {
    pub nozzle_kind: NozzleRoutingKind,
    pub injector_arch: InjectorArchitecture,
    pub ox_port_standard: PortStandard,
    pub fuel_port_standard: PortStandard,
    pub chamber_z_m: Vec<f32>,
    pub chamber_r_inner_m: Vec<f32>,
    pub plug_z_m: Vec<f32>,
    pub plug_r_outer_m: Vec<f32>,
    pub t_liner_curve_m: Vec<f32>,
    pub t_jacket_curve_m: Vec<f32>,
    pub coolant_passes: u8,
    pub n_cowl_channels: usize,
    pub n_plug_channels: usize,
    pub channel_width_m: f32,
    pub channel_height_m: f32,
    pub helix_angle_deg: f32,
    pub ox_manifold_area_m2: f32,
    pub fuel_manifold_area_m2: f32,
    pub n_injector_elements: usize,
    pub ox_orifice_diameter_m: f32,
    pub fuel_orifice_diameter_m: f32,
    pub rib_count: usize,
    pub rib_height_m: f32,
    pub n_gimbal_lugs: usize,
    pub blend_k_m: f32,
    pub voxel_size_mm: f32,
}

impl Default for MonolithicEngineConfig {
    fn default() -> Self {
        Self::akl5_toroidal_aerospike()
    }
}

impl MonolithicEngineConfig {
    /// Canonical **AKL-5 Style 5 kN CuCrZr Toroidal Aerospike** configuration.
    pub fn akl5_toroidal_aerospike() -> Self {
        let z0 = -0.095_f32;
        let z_lip = -0.010_f32;
        let z_tip = 0.075_f32;
        let ch_zs = vec![z0, -0.068, -0.040, z_lip];
        let ch_rs = vec![0.056, 0.056, 0.054, 0.048];
        let pl_zs = vec![z0, -0.050, z_lip, 0.025, 0.052, z_tip];
        let pl_rs = vec![0.044, 0.043, 0.041, 0.026, 0.017, 0.012];
        Self {
            nozzle_kind: NozzleRoutingKind::ToroidalAerospike,
            injector_arch: InjectorArchitecture::CoaxialSwirl,
            ox_port_standard: PortStandard::An8,
            fuel_port_standard: PortStandard::An6,
            chamber_z_m: ch_zs,
            chamber_r_inner_m: ch_rs,
            plug_z_m: pl_zs,
            plug_r_outer_m: pl_rs,
            t_liner_curve_m: vec![0.0022, 0.0024, 0.0026, 0.0022],
            t_jacket_curve_m: vec![0.0042, 0.0040, 0.0038, 0.0034],
            coolant_passes: 2,
            n_cowl_channels: 36,
            n_plug_channels: 16,
            channel_width_m: 0.0020,
            channel_height_m: 0.0022,
            helix_angle_deg: 20.0,
            ox_manifold_area_m2: 9.5e-5,
            fuel_manifold_area_m2: 7.2e-5,
            n_injector_elements: 24,
            ox_orifice_diameter_m: 0.0014,
            fuel_orifice_diameter_m: 0.0011,
            rib_count: 12,
            rib_height_m: 0.0030,
            n_gimbal_lugs: 2,
            blend_k_m: 0.0014,
            voxel_size_mm: 1.10,
        }
    }

    pub fn refinement_zones(&self, fine_cell_m: f32) -> Vec<RefinementZone> {
        let z_min = self.chamber_z_m[0];
        let z_max = *self.chamber_z_m.last().unwrap_or(&0.02);
        let r_max = self
            .chamber_r_inner_m
            .iter()
            .copied()
            .fold(0.02_f32, f32::max);
        let target = fine_cell_m.clamp(0.02e-3, 0.35e-3);
        vec![
            RefinementZone::cylinder(
                "monolithic_injector_crown",
                [0.0, 0.0],
                z_min - 0.022,
                z_min + 0.028,
                0.20 * r_max,
                r_max + 0.015,
                target,
            ),
            RefinementZone::cylinder(
                "throat_coolant_channels",
                [0.0, 0.0],
                0.5 * (z_min + z_max) - 0.018,
                z_max + 0.012,
                0.25 * r_max,
                r_max + 0.012,
                (target * 1.4).clamp(0.03e-3, 0.40e-3),
            ),
        ]
    }
}

/// Output metrics + dual solid/wet-fluid SDFs from :class:`MonolithicEngineBody`.
pub struct MonolithicEngineBuildResult {
    pub field: SparseFieldData,
    pub wet_fluid_field: SparseFieldData,
    pub mesh: ExtractedMeshData,
    pub wet_fluid_mesh: ExtractedMeshData,
    pub dfm: SdfDfmReportData,
    pub solid_volume_cm3: f64,
    pub wet_fluid_volume_cm3: f64,
    pub min_orifice_diameter_mm: f32,
    pub ox_manifold_inlet_area_mm2: f64,
    pub ox_manifold_tail_area_mm2: f64,
    pub fuel_manifold_inlet_area_mm2: f64,
    pub port_summaries: Vec<(String, String, f32, f32)>,
    pub sensor_taps: Vec<(String, f32, f32)>,
}

struct MonolithicInjectorWetSdf {
    arch: InjectorArchitecture,
    z_crown_min: f32,
    z_crown_max: f32,
    z_ox_ring: f32,
    z_fuel_ring: f32,
    r_chamber_in: f32,
    r_man_ox: f32,
    r_man_fuel: f32,
    orifices: Vec<(f32, f32)>, // (cx, cy)
    r_ox_orifice: f32,
    r_fuel_orifice: f32,
}

impl MonolithicInjectorWetSdf {
    #[inline]
    fn cap_dist(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
        let pa = p - a;
        let ba = b - a;
        let h = (pa.dot(ba) / ba.length_squared().max(1.0e-12)).clamp(0.0, 1.0);
        (pa - ba * h).length() - r
    }
}

impl SdfNode for MonolithicInjectorWetSdf {
    #[inline]
    fn distance(&self, p: Vec3) -> f32 {
        let mut d = f32::INFINITY;
        match self.arch {
            InjectorArchitecture::CoaxialSwirl => {
                for &(cx, cy) in &self.orifices {
                    // Ox central axial feed + swirl orifice into chamber face
                    let a_ox = Vec3::new(cx, cy, self.z_ox_ring);
                    let b_ox = Vec3::new(cx, cy, self.z_crown_max);
                    d = d.min(Self::cap_dist(p, a_ox, b_ox, self.r_ox_orifice));
                    // Radial fuel sleeve tap into coaxial shroud annulus
                    let r_xy = (cx * cx + cy * cy).sqrt().max(1.0e-4);
                    let ux = cx / r_xy;
                    let uy = cy / r_xy;
                    let a_f = Vec3::new(ux * self.r_man_fuel, uy * self.r_man_fuel, self.z_fuel_ring);
                    let b_f = Vec3::new(cx, cy, self.z_crown_max - 0.002);
                    d = d.min(Self::cap_dist(p, a_f, b_f, self.r_fuel_orifice));
                }
            }
            InjectorArchitecture::LikeDoublet => {
                for &(cx, cy) in &self.orifices {
                    let r_xy = (cx * cx + cy * cy).sqrt().max(1.0e-4);
                    let tx = -cy / r_xy;
                    let ty = cx / r_xy;
                    let off = 0.0018_f32;
                    let a1 = Vec3::new(cx + tx * off, cy + ty * off, self.z_ox_ring);
                    let a2 = Vec3::new(cx - tx * off, cy - ty * off, self.z_fuel_ring);
                    let tgt = Vec3::new(cx, cy, self.z_crown_max);
                    d = d.min(Self::cap_dist(p, a1, tgt, self.r_ox_orifice));
                    d = d.min(Self::cap_dist(p, a2, tgt, self.r_fuel_orifice));
                }
            }
            InjectorArchitecture::Pintle => {
                // Central axial fuel shaft feeding radial pintle slots + outer annular ox sleeve
                let r_p = (0.28 * self.r_chamber_in).max(0.0045);
                d = d.min(Self::cap_dist(
                    p,
                    Vec3::new(0.0, 0.0, self.z_ox_ring),
                    Vec3::new(0.0, 0.0, self.z_crown_max + 0.006),
                    r_p * 0.60,
                ));
                let step = TAU / (self.orifices.len().max(6) as f32);
                for k in 0..self.orifices.len().max(6) {
                    let ang = (k as f32) * step;
                    let p0 = Vec3::new(0.0, 0.0, self.z_crown_max - 0.002);
                    let p1 = Vec3::new(
                        (r_p + 0.006) * ang.cos(),
                        (r_p + 0.006) * ang.sin(),
                        self.z_crown_max + 0.003,
                    );
                    d = d.min(Self::cap_dist(p, p0, p1, self.r_ox_orifice));
                    let pf0 = Vec3::new(
                        self.r_man_fuel * ang.cos(),
                        self.r_man_fuel * ang.sin(),
                        self.z_fuel_ring,
                    );
                    let pf1 = Vec3::new(
                        (r_p + 0.003) * ang.cos(),
                        (r_p + 0.003) * ang.sin(),
                        self.z_crown_max,
                    );
                    d = d.min(Self::cap_dist(p, pf0, pf1, self.r_fuel_orifice));
                }
            }
        }
        d
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r = self.r_man_ox.max(self.r_man_fuel).max(self.r_chamber_in) + 0.006;
        (
            Vec3::new(-r, -r, self.z_crown_min - 0.010),
            Vec3::new(r, r, self.z_crown_max + 0.012),
        )
    }

    fn lipschitz(&self) -> f32 {
        1.25
    }
}

/// Complete Stage 41 Negative-Space Propellant/Coolant Router + Monolithic Engine Synthesizer.
#[derive(Clone, Debug)]
pub struct MonolithicEngineBody {
    pub config: MonolithicEngineConfig,
}

impl MonolithicEngineBody {
    pub fn new(config: MonolithicEngineConfig) -> Result<Self, String> {
        if config.chamber_z_m.len() < 2 || config.chamber_z_m.len() != config.chamber_r_inner_m.len()
        {
            return Err("chamber_z_m and chamber_r_inner_m must match in length (>= 2)".into());
        }
        if config.t_liner_curve_m.len() != config.chamber_z_m.len()
            || config.t_jacket_curve_m.len() != config.chamber_z_m.len()
        {
            return Err("t_liner_curve_m and t_jacket_curve_m must match chamber_z_m length".into());
        }
        if config.nozzle_kind == NozzleRoutingKind::ToroidalAerospike
            && (config.plug_z_m.len() < 2 || config.plug_z_m.len() != config.plug_r_outer_m.len())
        {
            return Err(
                "plug_z_m and plug_r_outer_m must match in length (>= 2) for ToroidalAerospike"
                    .into(),
            );
        }
        Ok(Self { config })
    }

    /// Execute the single-subtraction fluid/solid synthesis and run ``polecat_gk`` DFM audit.
    pub fn build(&self, glb_path: Option<&Path>) -> Result<MonolithicEngineBuildResult, String> {
        let cfg = &self.config;
        let z_min = cfg.chamber_z_m[0];
        let z_max = cfg.chamber_z_m[cfg.chamber_z_m.len() - 1];
        let r_ch_head = cfg.chamber_r_inner_m[0].max(0.010);
        let t_jacket_avg =
            cfg.t_jacket_curve_m.iter().sum::<f32>() / (cfg.t_jacket_curve_m.len() as f32);
        let total_wall: Vec<f32> = cfg
            .t_liner_curve_m
            .iter()
            .zip(cfg.t_jacket_curve_m.iter())
            .map(|(&tl, &tj)| tl + cfg.channel_height_m + tj)
            .collect();
        let u_knots: Vec<f32> = (0..cfg.chamber_z_m.len())
            .map(|i| (i as f32) / ((cfg.chamber_z_m.len() - 1) as f32))
            .collect();
        let wall_mod = LineModulation::spline(u_knots, total_wall.clone(), false)?;

        // 1. Counter-tapering upper oxidizer & lower fuel ConstantVelocityManifold rings
        let r_outer_head = r_ch_head + total_wall[0];
        let z_fuel_ring = z_min - 0.008;
        let z_ox_ring = z_min - 0.022;
        let r_man_fuel = r_outer_head * 0.90;
        let r_man_ox = (0.72 * r_ch_head).max(0.011);

        let ox_manifold = Arc::new(ConstantVelocityManifold::new(
            z_ox_ring,
            r_man_ox,
            cfg.ox_manifold_area_m2,
            0.0,
            0.18,
        ));
        let fuel_manifold = Arc::new(ConstantVelocityManifold::new(
            z_fuel_ring,
            r_man_fuel,
            cfg.fuel_manifold_area_m2,
            PI,
            0.18,
        ));
        let ox_inlet_area_mm2 = (ox_manifold.area_at_phi(0.0) as f64) * 1.0e6;
        let ox_tail_area_mm2 = (ox_manifold.area_at_phi(TAU * 0.92) as f64) * 1.0e6;
        let fuel_inlet_area_mm2 = (fuel_manifold.area_at_phi(PI) as f64) * 1.0e6;

        // 2. Standardized plug-and-play Ox & Fuel InletPortBosses (180 deg opposing)
        let ox_port = InletPortBoss::new(
            "OX_INLET",
            cfg.ox_port_standard,
            z_ox_ring,
            r_man_ox,
            0.0,
            52.0,
            0.024,
        );
        let fuel_port = InletPortBoss::new(
            "FUEL_INLET",
            cfg.fuel_port_standard,
            z_fuel_ring,
            r_man_fuel,
            PI,
            50.0,
            0.024,
        );

        // 3. Outer shroud / nozzle wall regenerative cooling channels
        let ch_count = cfg.n_cowl_channels.max(12);
        let n_st = cfg.chamber_z_m.len();
        let cowl_channels: Arc<dyn SdfNode> = Arc::new(HelicalChannelField::new(HelicalChannelConfig {
            axial_coords_m: cfg.chamber_z_m.clone(),
            r_inner_m: cfg.chamber_r_inner_m.clone(),
            n_channels: ch_count,
            channel_width_m: vec![cfg.channel_width_m; n_st],
            channel_height_m: vec![cfg.channel_height_m; n_st],
            inner_liner_thickness_m: cfg.t_liner_curve_m.clone(),
            helix_angle_deg: vec![cfg.helix_angle_deg; n_st],
            inlet_manifold_width_m: 0.0055,
            inlet_manifold_height_m: 0.0032,
            outlet_manifold_width_m: 0.0055,
            outlet_manifold_height_m: 0.0032,
            manifold_blend_m: 0.0008,
            channel_fillet_m: 0.00025,
            interpolation: ProfileInterpolation::Linear,
            axis_is_x: false,
        }));

        // Optional second pass (counter-flow return channels) or Aerospike plug circuit
        let mut secondary_coolant: Option<Arc<dyn SdfNode>> = None;
        if cfg.nozzle_kind == NozzleRoutingKind::ToroidalAerospike {
            let n_p = cfg.plug_z_m.len();
            let r_plug_channel_base: Vec<f32> = cfg
                .plug_r_outer_m
                .iter()
                .map(|&rp| (rp - 0.0020 - cfg.channel_height_m).max(0.0045))
                .collect();
            let plug_ch = Arc::new(HelicalChannelField::new(HelicalChannelConfig {
                axial_coords_m: cfg.plug_z_m.clone(),
                r_inner_m: r_plug_channel_base,
                n_channels: cfg.n_plug_channels.max(8),
                channel_width_m: vec![cfg.channel_width_m * 0.9; n_p],
                channel_height_m: vec![cfg.channel_height_m * 0.9; n_p],
                inner_liner_thickness_m: vec![0.0; n_p],
                helix_angle_deg: vec![-cfg.helix_angle_deg; n_p],
                inlet_manifold_width_m: 0.0050,
                inlet_manifold_height_m: 0.0028,
                outlet_manifold_width_m: 0.0050,
                outlet_manifold_height_m: 0.0028,
                manifold_blend_m: 0.0007,
                channel_fillet_m: 0.00020,
                interpolation: ProfileInterpolation::Linear,
                axis_is_x: false,
            }));
            // Truncated base tip turnaround cavity + central coaxial return core
            let z_plug_end = *cfg.plug_z_m.last().unwrap_or(&z_max);
            let coax_return = Arc::new(Capsule {
                a: Vec3::new(0.0, 0.0, z_fuel_ring),
                b: Vec3::new(0.0, 0.0, z_plug_end - 0.004),
                radius: 0.0040,
            });
            secondary_coolant = Some(Arc::new(Union {
                a: plug_ch,
                b: coax_return,
            }));
        } else if cfg.coolant_passes >= 2 {
            let return_liners: Vec<f32> = cfg
                .t_liner_curve_m
                .iter()
                .map(|&tl| tl + cfg.channel_height_m + 0.0014)
                .collect();
            let pass2 = Arc::new(HelicalChannelField::new(HelicalChannelConfig {
                axial_coords_m: cfg.chamber_z_m.clone(),
                r_inner_m: cfg.chamber_r_inner_m.clone(),
                n_channels: (ch_count / 2).max(8),
                channel_width_m: vec![cfg.channel_width_m * 0.85; n_st],
                channel_height_m: vec![cfg.channel_height_m * 0.85; n_st],
                inner_liner_thickness_m: return_liners,
                helix_angle_deg: vec![-cfg.helix_angle_deg; n_st],
                inlet_manifold_width_m: 0.0050,
                inlet_manifold_height_m: 0.0026,
                outlet_manifold_width_m: 0.0050,
                outlet_manifold_height_m: 0.0026,
                manifold_blend_m: 0.0007,
                channel_fillet_m: 0.00020,
                interpolation: ProfileInterpolation::Linear,
                axis_is_x: false,
            }));
            secondary_coolant = Some(pass2);
        }

        // 4. Discrete LPBF-safe injector elements (>= 0.65 mm diameter)
        let min_r_orif = 0.5 * (MIN_LPBF_ORIFICE_DIAMETER_MM * 1.0e-3);
        let r_ox_orif = (0.5 * cfg.ox_orifice_diameter_m).max(min_r_orif);
        let r_f_orif = (0.5 * cfg.fuel_orifice_diameter_m).max(min_r_orif);
        let min_orifice_diam_mm = 2.0 * r_ox_orif.min(r_f_orif) * 1.0e3;

        let n_el = cfg.n_injector_elements.max(8);
        let r_ring_in = (0.66 * r_ch_head).max(0.008);
        let r_ring_out = (0.82 * r_ch_head).max(r_ring_in + 0.003);
        let mut orifices = Vec::with_capacity(n_el);
        for i in 0..n_el {
            let ang = TAU * (i as f32) / (n_el as f32);
            let r_el = if i % 2 == 0 { r_ring_out } else { r_ring_in };
            orifices.push((r_el * ang.cos(), r_el * ang.sin()));
        }
        let injector_wet: Arc<dyn SdfNode> = Arc::new(MonolithicInjectorWetSdf {
            arch: cfg.injector_arch,
            z_crown_min: z_ox_ring - 0.004,
            z_crown_max: z_min + 0.004,
            z_ox_ring,
            z_fuel_ring,
            r_chamber_in: r_ch_head,
            r_man_ox,
            r_man_fuel,
            orifices,
            r_ox_orifice: r_ox_orif,
            r_fuel_orifice: r_f_orif,
        });

        // 5. Internal combustion gas cavity
        let mut gas_zs = cfg.chamber_z_m.clone();
        let gas_rs = cfg.chamber_r_inner_m.clone();
        if let Some(last_z) = gas_zs.last_mut() {
            *last_z += 0.004;
        }
        let gas_cavity: Arc<dyn SdfNode> = Arc::new(RevolvedProfile::new(
            &gas_zs,
            &gas_rs,
            None,
            ProfileInterpolation::Linear,
            false,
        ));

        // 6. Instrumentation sensor taps (M5 chamber pressure + 1/8 NPT manifold tap)
        let r_tap_ch = r_ch_head + total_wall[0];
        let z_tap_ch = z_min + 0.018;
        let ch_tap_bore: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: Vec3::new(0.0, r_ch_head - 0.001, z_tap_ch),
            b: Vec3::new(0.0, r_tap_ch + 0.009, z_tap_ch + 0.009),
            radius: SensorTapKind::M5.bore_radius_m(),
        });
        let ch_tap_boss: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: Vec3::new(0.0, r_tap_ch - 0.001, z_tap_ch),
            b: Vec3::new(0.0, r_tap_ch + 0.008, z_tap_ch + 0.008),
            radius: SensorTapKind::M5.boss_radius_m(),
        });
        let man_tap_bore: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: Vec3::new(0.0, -r_man_fuel, z_fuel_ring),
            b: Vec3::new(0.0, -(r_man_fuel + 0.012), z_fuel_ring + 0.010),
            radius: SensorTapKind::Npt18.bore_radius_m(),
        });
        let man_tap_boss: Arc<dyn SdfNode> = Arc::new(Capsule {
            a: Vec3::new(0.0, -r_man_fuel, z_fuel_ring),
            b: Vec3::new(0.0, -(r_man_fuel + 0.011), z_fuel_ring + 0.009),
            radius: SensorTapKind::Npt18.boss_radius_m(),
        });

        // Assemble COMPLETE negative-space wet fluid domain
        let manifolds_wet: Arc<dyn SdfNode> = Arc::new(SmoothUnion::g2(
            ox_manifold.clone(),
            fuel_manifold.clone(),
            0.0008,
        ));
        let ports_wet: Arc<dyn SdfNode> = Arc::new(Union {
            a: ox_port.fluid_bore_sdf(),
            b: fuel_port.fluid_bore_sdf(),
        });
        let mut coolant_wet: Arc<dyn SdfNode> = Arc::new(Union {
            a: cowl_channels,
            b: manifolds_wet,
        });
        if let Some(sec) = secondary_coolant {
            coolant_wet = Arc::new(Union { a: coolant_wet, b: sec });
        }
        let ports_and_taps_wet: Arc<dyn SdfNode> = Arc::new(Union {
            a: ports_wet,
            b: Arc::new(Union {
                a: ch_tap_bore,
                b: man_tap_bore,
            }),
        });
        let full_coolant_and_inj: Arc<dyn SdfNode> = Arc::new(Union {
            a: coolant_wet,
            b: Arc::new(Union {
                a: injector_wet,
                b: ports_and_taps_wet,
            }),
        });
        let wet_fluid_sdf: Arc<dyn SdfNode> = Arc::new(Union {
            a: gas_cavity.clone(),
            b: full_coolant_and_inj,
        });

        // 7. Physics-graded outer structural envelope + ribs + port bosses + gimbal lugs + tap bosses
        let extra_jacket_pass2 = if cfg.coolant_passes >= 2 && cfg.nozzle_kind != NozzleRoutingKind::ToroidalAerospike {
            0.0032
        } else {
            0.0
        };
        let eff_wall = LineModulation::CompositeAdd(vec![
            Arc::new(wall_mod),
            Arc::new(LineModulation::Constant(extra_jacket_pass2)),
        ]);
        let ribbed_shell: Arc<dyn SdfNode> = Arc::new(RibbedPressureShell::new(
            cfg.chamber_z_m.clone(),
            cfg.chamber_r_inner_m.clone(),
            eff_wall,
            cfg.rib_count.max(4),
            cfg.rib_height_m,
            0.0028,
            cfg.helix_angle_deg,
            cfg.blend_k_m,
            true,
            45.0,
        )?);

        let crown_dome: Arc<dyn SdfNode> = Arc::new(TransformedSdf::new(
            Arc::new(Cylinder {
                radius: r_outer_head + 0.002,
                half_height: 0.020,
            }),
            Mat4::from_translation(Vec3::new(0.0, 0.0, z_min - 0.015)),
        ));
        let mut metal_body: Arc<dyn SdfNode> =
            Arc::new(SmoothUnion::g2(ribbed_shell, crown_dome, cfg.blend_k_m));

        // Central Aerospike plug structural core fused cleanly to outer cowl via injector struts
        if cfg.nozzle_kind == NozzleRoutingKind::ToroidalAerospike {
            let plug_solid: Arc<dyn SdfNode> = Arc::new(RevolvedProfile::new(
                &cfg.plug_z_m,
                &cfg.plug_r_outer_m,
                None,
                ProfileInterpolation::Linear,
                false,
            ));
            metal_body = Arc::new(Union { a: metal_body, b: plug_solid });
        }

        // Manifold jacket padding around ox & fuel ConstantVelocityManifold rings
        let r_ox_pad = (cfg.ox_manifold_area_m2 / PI).sqrt() + t_jacket_avg;
        let ox_jacket: Arc<dyn SdfNode> = Arc::new(TransformedSdf::new(
            Arc::new(Cylinder {
                radius: r_man_ox + r_ox_pad,
                half_height: r_ox_pad,
            }),
            Mat4::from_translation(Vec3::new(0.0, 0.0, z_ox_ring)),
        ));
        metal_body = Arc::new(SmoothUnion::g2(metal_body, ox_jacket, cfg.blend_k_m));

        // Port external bosses & sensor tap bosses
        let external_ports: Arc<dyn SdfNode> = Arc::new(SmoothUnion::g2(
            ox_port.external_boss_sdf(),
            fuel_port.external_boss_sdf(),
            cfg.blend_k_m,
        ));
        let tap_bosses: Arc<dyn SdfNode> = Arc::new(SmoothUnion::g2(
            ch_tap_boss,
            man_tap_boss,
            0.0012,
        ));
        metal_body = Arc::new(SmoothUnion::g2(metal_body, external_ports, cfg.blend_k_m));
        metal_body = Arc::new(SmoothUnion::g2(metal_body, tap_bosses, 0.0012));

        // Thrust-mount gimbal lugs (45 deg self-supporting clevis lugs on head bulkhead)
        let n_lugs = cfg.n_gimbal_lugs.max(2);
        let r_lug = r_outer_head + 0.010;
        let z_lug = z_min + 0.005;
        let lug_half = Vec3::new(0.007, 0.005, 0.009);
        for k in 0..n_lugs {
            let ang = 0.5 * PI + (k as f32) * (TAU / (n_lugs as f32));
            let lug_pos = Vec3::new(r_lug * ang.cos(), r_lug * ang.sin(), z_lug);
            let lug_box: Arc<dyn SdfNode> = Arc::new(TransformedSdf::new(
                Arc::new(BoxPrimitive { half_extents: lug_half }),
                Mat4::from_translation(lug_pos) * Mat4::from_rotation_z(ang),
            ));
            let lug_gusset: Arc<dyn SdfNode> = Arc::new(Capsule {
                a: Vec3::new((r_outer_head - 0.002) * ang.cos(), (r_outer_head - 0.002) * ang.sin(), z_lug - 0.012),
                b: lug_pos,
                radius: 0.005,
            });
            let lug_comb: Arc<dyn SdfNode> = Arc::new(SmoothUnion::g2(lug_box, lug_gusset, 0.0015));
            metal_body = Arc::new(SmoothUnion::g2(metal_body, lug_comb, 0.0015));
        }

        // 8. SINGLE BOOLEAN SUBTRACTION of complete negative-space fluid network from metal body
        let monolithic_solid: Arc<dyn SdfNode> = Arc::new(Subtract {
            a: metal_body,
            b: wet_fluid_sdf.clone(),
        });

        let vx_mm = cfg.voxel_size_mm.clamp(0.35, 3.0);
        let pad = Vec3::splat(3.0 * vx_mm * 1.0e-3);
        let (bmin, bmax) = monolithic_solid.bounds();
        let field = SparseFieldData::from_sdf_fn(
            |pt| monolithic_solid.distance(pt),
            bmin - pad,
            bmax + pad,
            vx_mm,
            monolithic_solid.lipschitz(),
        );
        let mesh = extract_dual_contouring_mesh(&field);
        let solid_vol_cm3 = field.estimate_volume_m3() * 1.0e6;
        let dfm = analyze_sparse_field_dfm(&field, Vec3::Z, 45.0, 0.70, Some(1.5));

        let wet_field = SparseFieldData::from_sdf_fn(
            |pt| wet_fluid_sdf.distance(pt),
            bmin - pad,
            bmax + pad,
            (vx_mm * 1.15).clamp(0.45, 3.2),
            wet_fluid_sdf.lipschitz(),
        );
        let wet_mesh = extract_dual_contouring_mesh(&wet_field);
        let wet_vol_cm3 = wet_field.estimate_volume_m3() * 1.0e6;

        if let Some(out_glb) = glb_path {
            let sev = compute_vertex_overhang_severity(&mesh, Vec3::Z, 45.0, 1.0);
            mesh.export_overhang_glb(out_glb, &sev)
                .map_err(|e| format!("Failed exporting MonolithicEngineBody GLB: {e}"))?;
        }

        let port_summaries = vec![
            (
                ox_port.label.clone(),
                ox_port.standard.label().to_string(),
                ox_port.wrench_clearance_mm(),
                ox_port.overhang_angle_deg(),
            ),
            (
                fuel_port.label.clone(),
                fuel_port.standard.label().to_string(),
                fuel_port.wrench_clearance_mm(),
                fuel_port.overhang_angle_deg(),
            ),
        ];
        let sensor_taps = vec![
            (
                SensorTapKind::M5.label().to_string(),
                z_tap_ch * 1.0e3,
                SensorTapKind::M5.bore_radius_m() * 2.0e3,
            ),
            (
                SensorTapKind::Npt18.label().to_string(),
                z_fuel_ring * 1.0e3,
                SensorTapKind::Npt18.bore_radius_m() * 2.0e3,
            ),
        ];

        Ok(MonolithicEngineBuildResult {
            field,
            wet_fluid_field: wet_field,
            mesh,
            wet_fluid_mesh: wet_mesh,
            dfm,
            solid_volume_cm3: solid_vol_cm3,
            wet_fluid_volume_cm3: wet_vol_cm3,
            min_orifice_diameter_mm: min_orifice_diam_mm,
            ox_manifold_inlet_area_mm2: ox_inlet_area_mm2,
            ox_manifold_tail_area_mm2: ox_tail_area_mm2,
            fuel_manifold_inlet_area_mm2: fuel_inlet_area_mm2,
            port_summaries,
            sensor_taps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inlet_port_standards_and_overhang() {
        let an8 = InletPortBoss::new("OX", PortStandard::An8, -0.1, 0.04, 0.0, 30.0, 0.025);
        assert!(an8.overhang_angle_deg() >= 45.0);
        assert!(an8.wrench_clearance_mm() >= 30.0);
        let (bmin, bmax) = an8.external_boss_sdf().bounds();
        assert!(bmax.x > bmin.x);
    }

    #[test]
    fn test_akl5_toroidal_aerospike_single_boolean_build() {
        let cfg = MonolithicEngineConfig {
            voxel_size_mm: 2.2,
            ..MonolithicEngineConfig::akl5_toroidal_aerospike()
        };
        let body = MonolithicEngineBody::new(cfg).expect("valid config");
        let res = body.build(None).expect("monolithic build");
        assert!(res.mesh.triangle_count() > 100);
        assert!(res.wet_fluid_mesh.triangle_count() > 100);
        assert!(res.solid_volume_cm3 > 20.0);
        assert!(res.wet_fluid_volume_cm3 > 20.0);
        assert!(res.min_orifice_diameter_mm >= MIN_LPBF_ORIFICE_DIAMETER_MM - 1.0e-5);
        assert!(res.ox_manifold_inlet_area_mm2 > res.ox_manifold_tail_area_mm2);
    }

    #[test]
    fn test_rao_bell_double_pass_and_pintle_orifice_clamp() {
        let cfg = MonolithicEngineConfig {
            nozzle_kind: NozzleRoutingKind::RaoBell,
            injector_arch: InjectorArchitecture::Pintle,
            ox_port_standard: PortStandard::An12,
            fuel_port_standard: PortStandard::BoltedFlange,
            chamber_z_m: vec![-0.08, -0.02, 0.01, 0.06],
            chamber_r_inner_m: vec![0.032, 0.032, 0.015, 0.028],
            plug_z_m: vec![],
            plug_r_outer_m: vec![],
            t_liner_curve_m: vec![0.0020; 4],
            t_jacket_curve_m: vec![0.0035; 4],
            coolant_passes: 2,
            ox_orifice_diameter_m: 0.0003, // Below 0.65 mm; must clamp cleanly
            fuel_orifice_diameter_m: 0.0004,
            voxel_size_mm: 2.2,
            ..MonolithicEngineConfig::default()
        };
        let body = MonolithicEngineBody::new(cfg).expect("valid config");
        let res = body.build(None).expect("rao bell build");
        assert!(res.min_orifice_diameter_mm >= MIN_LPBF_ORIFICE_DIAMETER_MM - 1.0e-5);
        assert!(res.mesh.triangle_count() > 100);
    }
}
