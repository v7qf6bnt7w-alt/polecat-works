use std::f32::consts::PI;

/// Output CNC controller G-code dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GCodeDialect {
    LinuxCnc,
    Fanuc,
}

impl GCodeDialect {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "linuxcnc" | "linux_cnc" | "emc2" => Ok(Self::LinuxCnc),
            "fanuc" | "haas" => Ok(Self::Fanuc),
            _ => Err(format!(
                "Unknown G-code dialect '{s}', expected 'linuxcnc' or 'fanuc'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LinuxCnc => "linuxcnc",
            Self::Fanuc => "fanuc",
        }
    }
}

/// Plunge grooving cycle specification (`G75`) for AS568 O-ring glands or retaining grooves.
#[derive(Clone, Debug)]
pub struct GrooveSpec {
    pub name: String,
    pub z_start_mm: f32,
    pub z_end_mm: f32,
    pub r_top_mm: f32,
    pub r_bottom_mm: f32,
    pub is_internal: bool,
    pub peck_depth_mm: f32,
    pub tool_width_mm: f32,
}

/// Single-point threading cycle specification (`G76`) for ISO metric ports or closures.
#[derive(Clone, Debug)]
pub struct ThreadSpec {
    pub name: String,
    pub z_start_mm: f32,
    pub z_end_mm: f32,
    pub major_radius_mm: f32,
    pub pitch_mm: f32,
    pub is_internal: bool,
    pub passes: usize,
}

/// Configuration for generating an axisymmetric CNC turning, boring, grooving & threading program.
#[derive(Clone, Debug)]
pub struct LatheConfig {
    pub part_name: String,
    pub dialect: GCodeDialect,
    pub stock_outer_radius_mm: f32,
    pub stock_inner_radius_mm: f32,
    pub stock_z_min_mm: f32,
    pub stock_z_max_mm: f32,
    /// Monotonic OD meridian curve `[(z_mm, r_mm), ...]`.
    pub od_profile_zr_mm: Vec<(f32, f32)>,
    /// Optional ID bore meridian curve `[(z_mm, r_mm), ...]`.
    pub id_profile_zr_mm: Vec<(f32, f32)>,
    pub grooves: Vec<GrooveSpec>,
    pub threads: Vec<ThreadSpec>,
    pub r_nose_mm: f32,
    pub depth_of_cut_mm: f32,
    pub finish_allowance_mm: f32,
    pub rough_feed_mm_rev: f32,
    pub finish_feed_mm_rev: f32,
    pub groove_feed_mm_rev: f32,
    pub surface_speed_m_min: f32,
    pub max_rpm: f32,
    /// Specific cutting force coefficient `k_c` [N/mm^2] (~1800 steel, ~750 Al6061, ~2800 Inconel).
    pub specific_cutting_force_n_mm2: f32,
}

/// 3D visualization segment in coherent SI meters (`Y = 0` plane: `[r_m, 0.0, z_m]`).
///
/// `kind`: `0=rapid`, `1=rough_cut`, `2=finish_cut`, `3=groove_cycle`, `4=thread_cycle`.
#[derive(Clone, Copy, Debug)]
pub struct ToolpathSegment {
    pub kind: u8,
    pub p0_m: [f32; 3],
    pub p1_m: [f32; 3],
}

/// Compiled lathe G-code program alongside verification diagnostics & visualization geometry.
#[derive(Clone, Debug)]
pub struct LatheProgramData {
    pub part_name: String,
    pub dialect: String,
    pub gcode: String,
    pub line_count: usize,
    pub collision_count: usize,
    pub estimated_cycle_time_s: f64,
    pub peak_cutting_force_n: f64,
    pub peak_spindle_power_kw: f64,
    pub material_removal_volume_mm3: f64,
    pub compensated_od_profile_zr_mm: Vec<(f32, f32)>,
    pub compensated_id_profile_zr_mm: Vec<(f32, f32)>,
    pub segments: Vec<ToolpathSegment>,
}

/// Linearly interpolate `r(z)` along a sorted `(z, r)` meridian polyline.
pub fn sample_meridian_r(pts: &[(f32, f32)], z: f32) -> f32 {
    if pts.is_empty() {
        return 0.0;
    }
    if pts.len() == 1 || z <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts.len() - 1;
    if z >= pts[last].0 {
        return pts[last].1;
    }
    for w in pts.windows(2) {
        let (z0, r0) = w[0];
        let (z1, r1) = w[1];
        if (z >= z0 && z <= z1) || (z >= z1 && z <= z0) {
            let dz = z1 - z0;
            let t = if dz.abs() > 1.0e-9 {
                ((z - z0) / dz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return r0 + t * (r1 - r0);
        }
    }
    pts[last].1
}

/// Compute exact 2D miter-clamped Tool Nose Radius Compensation (TNRC) offset curve
/// for an ordered `(z_mm, r_mm)` profile (`outward_sign = +1.0` OD, `-1.0` ID).
pub fn offset_profile_tnrc(
    pts_zr: &[(f32, f32)],
    r_nose_mm: f32,
    outward_sign: f32,
) -> Vec<(f32, f32)> {
    let n = pts_zr.len();
    if n < 2 || r_nose_mm <= 1.0e-6 {
        return pts_zr.to_vec();
    }

    let z_dir = if pts_zr[n - 1].0 >= pts_zr[0].0 {
        1.0_f32
    } else {
        -1.0_f32
    };

    let seg_normal = |a: (f32, f32), b: (f32, f32)| -> (f32, f32) {
        let dz = b.0 - a.0;
        let dr = b.1 - a.1;
        let len = dz.hypot(dr);
        if len <= 1.0e-9 {
            return (0.0, outward_sign);
        }
        let tz = dz / len;
        let tr = dr / len;
        // For increasing Z (`z_dir = +1`), left-hand normal (-tr, tz) points toward +R for OD.
        (-tr * z_dir * outward_sign, tz * z_dir * outward_sign)
    };

    let mut normals = Vec::with_capacity(n - 1);
    for w in pts_zr.windows(2) {
        normals.push(seg_normal(w[0], w[1]));
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (nz, nr) = if i == 0 {
            normals[0]
        } else if i == n - 1 {
            normals[normals.len() - 1]
        } else {
            let n0 = normals[i - 1];
            let n1 = normals[i];
            let bz = n0.0 + n1.0;
            let br = n0.1 + n1.1;
            let blen = bz.hypot(br);
            if blen <= 1.0e-6 {
                n1
            } else {
                let uz = bz / blen;
                let ur = br / blen;
                let dot = (uz * n0.0 + ur * n0.1).max(0.5);
                let scale = (1.0 / dot).min(2.0);
                (uz * scale, ur * scale)
            }
        };

        let mut z_off = pts_zr[i].0 + r_nose_mm * nz;
        let mut r_off = (pts_zr[i].1 + r_nose_mm * nr).max(0.0);

        // Enforce non-undercut invariant relative to original radial bound at z_off.
        let r_base = sample_meridian_r(pts_zr, z_off);
        if (outward_sign > 0.0 && r_off < r_base) || (outward_sign < 0.0 && r_off > r_base) {
            r_off = r_base;
        }
        if i == 0 {
            z_off = pts_zr[0].0.min(z_off);
        }
        out.push((z_off, r_off));
    }
    out
}

/// Active axial intervals `[z_a, z_b]` along sorted `pts` where a cutting pass at `r_pass`
/// needs material removal and strictly clears adjacent walls by an axial buffer `z_buf`.
fn active_cutting_intervals(
    pts: &[(f32, f32)],
    z_lo: f32,
    z_hi: f32,
    step_z: f32,
    mut should_cut: impl FnMut(f32) -> bool,
) -> Vec<(f32, f32)> {
    let span = (z_hi - z_lo).abs();
    if span <= 1.0e-6 || pts.is_empty() {
        return Vec::new();
    }
    let steps = ((span / step_z.max(0.1)).ceil() as usize).clamp(8, 2048);
    let dz = span / (steps as f32);
    let z_buf = 0.25_f32;

    let mut intervals = Vec::new();
    let mut in_cut = false;
    let mut start_z = z_lo;
    let mut last_cut_z = z_lo;

    for i in 0..=steps {
        let z = (z_lo + (i as f32) * dz).min(z_hi);
        let r_prev = sample_meridian_r(pts, (z - z_buf).max(z_lo));
        let r_wall = sample_meridian_r(pts, z);
        let r_next = sample_meridian_r(pts, (z + z_buf).min(z_hi));
        let cut = should_cut(r_prev) && should_cut(r_wall) && should_cut(r_next);
        if cut {
            if !in_cut {
                start_z = z;
                in_cut = true;
            }
            last_cut_z = z;
        } else if in_cut {
            if last_cut_z - start_z >= 0.15 {
                intervals.push((start_z, last_cut_z));
            }
            in_cut = false;
        }
    }
    if in_cut && last_cut_z - start_z >= 0.15 {
        intervals.push((start_z, last_cut_z));
    }
    intervals
}

struct CutContext<'a> {
    feed_mm_rev: f32,
    vc_m_min: f32,
    max_rpm: f32,
    kind: u8,
    od_pts: &'a [(f32, f32)],
    id_pts: &'a [(f32, f32)],
    is_id_op: bool,
}

struct ToolpathBuilder {
    lines: Vec<String>,
    segments: Vec<ToolpathSegment>,
    cur_r_mm: f32,
    cur_z_mm: f32,
    rapid_dist_mm: f64,
    feed_time_s: f64,
    collision_count: usize,
}

impl ToolpathBuilder {
    fn new(r_init_mm: f32, z_init_mm: f32) -> Self {
        Self {
            lines: Vec::with_capacity(256),
            segments: Vec::with_capacity(512),
            cur_r_mm: r_init_mm,
            cur_z_mm: z_init_mm,
            rapid_dist_mm: 0.0,
            feed_time_s: 0.0,
            collision_count: 0,
        }
    }

    #[inline]
    fn to_m(r_mm: f32, z_mm: f32) -> [f32; 3] {
        [r_mm * 1.0e-3, 0.0, z_mm * 1.0e-3]
    }

    fn emit(&mut self, line: String) {
        self.lines.push(line);
    }

    fn rapid(&mut self, r_mm: f32, z_mm: f32) {
        let dr = f64::from(r_mm - self.cur_r_mm);
        let dz = f64::from(z_mm - self.cur_z_mm);
        let dist = dr.hypot(dz);
        if dist > 1.0e-4 {
            self.segments.push(ToolpathSegment {
                kind: 0,
                p0_m: Self::to_m(self.cur_r_mm, self.cur_z_mm),
                p1_m: Self::to_m(r_mm, z_mm),
            });
            self.rapid_dist_mm += dist;
        }
        self.emit(format!("G00 X{:.3} Z{:.3}", 2.0 * r_mm, z_mm));
        self.cur_r_mm = r_mm;
        self.cur_z_mm = z_mm;
    }

    fn feed(&mut self, r_mm: f32, z_mm: f32, ctx: &CutContext<'_>) {
        let dr = f64::from(r_mm - self.cur_r_mm);
        let dz = f64::from(z_mm - self.cur_z_mm);
        let dist = dr.hypot(dz);

        if dist > 1.0e-4 {
            // Collision audit along 5 sample stations on the feed segment
            for k in 0..=4 {
                let t = (k as f32) * 0.25;
                let rs = self.cur_r_mm + t * (r_mm - self.cur_r_mm);
                let zs = self.cur_z_mm + t * (z_mm - self.cur_z_mm);
                if !ctx.is_id_op && !ctx.od_pts.is_empty() {
                    let z0 = ctx.od_pts[0].0.min(ctx.od_pts[ctx.od_pts.len() - 1].0);
                    let z1 = ctx.od_pts[0].0.max(ctx.od_pts[ctx.od_pts.len() - 1].0);
                    if zs >= z0 + 0.05 && zs <= z1 - 0.05 {
                        let r_part = sample_meridian_r(ctx.od_pts, zs);
                        if rs < r_part - 1.0e-3 {
                            self.collision_count += 1;
                        }
                    }
                } else if ctx.is_id_op && !ctx.id_pts.is_empty() {
                    let z0 = ctx.id_pts[0].0.min(ctx.id_pts[ctx.id_pts.len() - 1].0);
                    let z1 = ctx.id_pts[0].0.max(ctx.id_pts[ctx.id_pts.len() - 1].0);
                    if zs >= z0 + 0.05 && zs <= z1 - 0.05 {
                        let r_part = sample_meridian_r(ctx.id_pts, zs);
                        if rs > r_part + 1.0e-3 {
                            self.collision_count += 1;
                        }
                    }
                }
            }

            self.segments.push(ToolpathSegment {
                kind: ctx.kind,
                p0_m: Self::to_m(self.cur_r_mm, self.cur_z_mm),
                p1_m: Self::to_m(r_mm, z_mm),
            });
            let r_mid_mm = 0.5 * (self.cur_r_mm + r_mm).max(2.0);
            let rpm = ((1000.0 * ctx.vc_m_min) / (PI * 2.0 * r_mid_mm)).clamp(80.0, ctx.max_rpm);
            let feed_mm_min = f64::from(ctx.feed_mm_rev * rpm);
            self.feed_time_s += (dist / feed_mm_min.max(1.0)) * 60.0;
        }

        self.emit(format!(
            "G01 X{:.3} Z{:.3} F{:.3}",
            2.0 * r_mm,
            z_mm,
            ctx.feed_mm_rev
        ));
        self.cur_r_mm = r_mm;
        self.cur_z_mm = z_mm;
    }
}

/// Compile collision-checked CNC turning, finish contour (TNRC), G75 grooving & G76 threading.
pub fn compile_lathe_program(cfg: &LatheConfig) -> LatheProgramData {
    let clearance = 2.0_f32;
    let r_stock_out = cfg.stock_outer_radius_mm.max(1.0);
    let r_stock_in = cfg.stock_inner_radius_mm.max(0.0);
    let doc = cfg.depth_of_cut_mm.clamp(0.1, 10.0);
    let allow = cfg.finish_allowance_mm.clamp(0.0, 2.0);
    let vc = cfg.surface_speed_m_min.max(20.0);
    let max_rpm = cfg.max_rpm.clamp(300.0, 8000.0);

    let mut od_sorted = cfg.od_profile_zr_mm.clone();
    od_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut id_sorted = cfg.id_profile_zr_mm.clone();
    id_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let comp_od = offset_profile_tnrc(&od_sorted, cfg.r_nose_mm.max(0.0), 1.0);
    let comp_id = offset_profile_tnrc(&id_sorted, cfg.r_nose_mm.max(0.0), -1.0);

    let safe_r = r_stock_out + clearance + 2.0;
    let safe_z = cfg.stock_z_max_mm + 5.0;
    let mut tb = ToolpathBuilder::new(safe_r, safe_z);

    // Program header
    tb.emit("%".to_owned());
    tb.emit(format!(
        "(POLECAT WORKS STAGE 31 CAM - {} | DIALECT: {})",
        cfg.part_name.to_uppercase(),
        cfg.dialect.as_str().to_uppercase()
    ));
    tb.emit(format!(
        "(STOCK OD {:.2} MM | ID {:.2} MM | TNRC R{:.3} MM | Z [{:.2}, {:.2}] MM)",
        2.0 * r_stock_out,
        2.0 * r_stock_in,
        cfg.r_nose_mm,
        cfg.stock_z_min_mm,
        cfg.stock_z_max_mm
    ));
    match cfg.dialect {
        GCodeDialect::LinuxCnc => {
            tb.emit("G18 G21 G40 G80 G90 G95 (XZ PLANE, METRIC, DIAMETER G7, MM/REV)".to_owned());
            tb.emit("G07 (DIAMETER LATHE MODE)".to_owned());
        }
        GCodeDialect::Fanuc => {
            tb.emit("G18 G21 G40 G80 G90 G99 (XZ PLANE, METRIC, DIAMETER, MM/REV)".to_owned());
        }
    }
    tb.emit(format!("G50 S{:.0} (MAX SPINDLE RPM CLAMP)", max_rpm));

    // 1. OD Rough Turning (T0101)
    let mut vol_removed_mm3 = 0.0_f64;
    if od_sorted.len() >= 2 {
        tb.emit("(--- OP1: OD ROUGHING ---)".to_owned());
        tb.emit("T0101 M06".to_owned());
        tb.emit(format!("G96 D{:.0} S{:.1} M03 M08", max_rpm, vc));
        tb.rapid(safe_r, safe_z);

        let r_min_od = od_sorted
            .iter()
            .map(|&(_, r)| r)
            .fold(f32::INFINITY, f32::min);
        let target_rough_min = r_min_od + allow;
        let z_lo = od_sorted[0].0;
        let z_hi = od_sorted[od_sorted.len() - 1].0;

        let rough_ctx = CutContext {
            feed_mm_rev: cfg.rough_feed_mm_rev,
            vc_m_min: vc,
            max_rpm,
            kind: 1,
            od_pts: &od_sorted,
            id_pts: &id_sorted,
            is_id_op: false,
        };
        let mut r_cur = r_stock_out - doc;
        let mut r_prev = r_stock_out;
        let mut pass_idx = 0_usize;
        while r_prev > target_rough_min + 1.0e-3 && pass_idx < 200 {
            pass_idx += 1;
            let r_pass = r_cur.max(target_rough_min);
            let intervals = active_cutting_intervals(&od_sorted, z_lo, z_hi, 0.15, |r_wall| {
                r_wall + allow < r_pass + 1.0e-4
            });
            for &(za, zb) in &intervals {
                // Lead in from higher Z toward lower Z (standard right-to-left OD turning)
                if zb >= z_hi - 0.35 {
                    tb.rapid(r_pass + 0.5, zb + 1.0);
                    tb.feed(r_pass, zb + 0.2, &rough_ctx);
                } else {
                    tb.rapid(r_prev + 0.5, zb);
                    tb.feed(r_pass, zb, &rough_ctx);
                }
                tb.feed(r_pass, za, &rough_ctx);
                tb.rapid(r_prev + 0.5, za);
                let len_z = f64::from((zb - za).abs());
                let ring_area =
                    std::f64::consts::PI * (f64::from(r_prev).powi(2) - f64::from(r_pass).powi(2));
                vol_removed_mm3 += ring_area.max(0.0) * len_z;
            }
            r_prev = r_pass;
            r_cur -= doc;
        }
        tb.rapid(safe_r, safe_z);

        // 2. OD Contour Finish with TNRC (T0202)
        tb.emit("(--- OP2: OD FINISH CONTOUR WITH TNRC ---)".to_owned());
        tb.emit("T0202 M06".to_owned());
        tb.emit(format!("G96 D{:.0} S{:.1} M03", max_rpm, vc * 1.2));
        let fin_ctx = CutContext {
            feed_mm_rev: cfg.finish_feed_mm_rev,
            vc_m_min: vc * 1.2,
            max_rpm,
            kind: 2,
            od_pts: &od_sorted,
            id_pts: &id_sorted,
            is_id_op: false,
        };
        // Cut right-to-left along reversed compensated contour
        let n_od = comp_od.len();
        let (z_first, r_first) = comp_od[n_od - 1];
        tb.rapid(r_first + clearance, z_first + 1.0);
        tb.feed(r_first, z_first, &fin_ctx);
        for &(zf, rf) in comp_od.iter().rev().skip(1) {
            tb.feed(rf, zf, &fin_ctx);
        }
        tb.rapid(safe_r, safe_z);
    }

    // 3. ID Rough Boring & Rao/Conical Nozzle Finish Contour (T0505)
    if id_sorted.len() >= 2 {
        tb.emit("(--- OP3: ID BORING & NOZZLE CONTOUR WITH TNRC ---)".to_owned());
        tb.emit("T0505 M06".to_owned());
        tb.emit(format!("G96 D{:.0} S{:.1} M03", max_rpm, vc * 0.9));

        let id_rough_ctx = CutContext {
            feed_mm_rev: cfg.rough_feed_mm_rev,
            vc_m_min: vc * 0.9,
            max_rpm,
            kind: 1,
            od_pts: &od_sorted,
            id_pts: &id_sorted,
            is_id_op: true,
        };
        let id_fin_ctx = CutContext {
            feed_mm_rev: cfg.finish_feed_mm_rev,
            vc_m_min: vc,
            max_rpm,
            kind: 2,
            od_pts: &od_sorted,
            id_pts: &id_sorted,
            is_id_op: true,
        };

        let r_max_id = id_sorted
            .iter()
            .map(|&(_, r)| r)
            .fold(0.0_f32, f32::max);
        let z_lo = id_sorted[0].0;
        let z_hi = id_sorted[id_sorted.len() - 1].0;
        let mut r_prev = r_stock_in.max(0.5);
        let mut r_cur = r_prev + doc;
        let mut pass_idx = 0_usize;

        while r_prev < r_max_id - allow - 1.0e-3 && pass_idx < 200 {
            pass_idx += 1;
            let r_pass = r_cur.min(r_max_id - allow);
            let intervals = active_cutting_intervals(&id_sorted, z_lo, z_hi, 0.15, |r_wall| {
                r_wall - allow > r_pass - 1.0e-4
            });
            for &(za, zb) in &intervals {
                let r_retract = (r_prev - 0.5).max(0.5);
                if zb >= z_hi - 0.35 {
                    tb.rapid(r_retract, zb + 1.0);
                    tb.feed(r_pass, zb + 0.2, &id_rough_ctx);
                } else {
                    tb.rapid(r_retract, zb);
                    tb.feed(r_pass, zb, &id_rough_ctx);
                }
                tb.feed(r_pass, za, &id_rough_ctx);
                tb.rapid(r_retract, za);
                tb.rapid(r_retract, safe_z);
                let len_z = f64::from((zb - za).abs());
                let ring_area =
                    std::f64::consts::PI * (f64::from(r_pass).powi(2) - f64::from(r_prev).powi(2));
                vol_removed_mm3 += ring_area.max(0.0) * len_z;
            }
            r_prev = r_pass;
            r_cur += doc;
        }

        // Exact TNRC finish pass along ID contour
        let r_clear_in = (r_stock_in - 0.5).max(0.5);
        tb.rapid(r_clear_in, safe_z);
        if let Some(&(z_first, _r_first)) = comp_id.last() {
            tb.rapid(r_clear_in, z_first + 0.5);
        }
        for &(zf, rf) in comp_id.iter().rev() {
            tb.feed(rf, zf, &id_fin_ctx);
        }
        tb.rapid(r_clear_in, safe_z);
        tb.rapid(safe_r, safe_z);
    }

    // 4. AS568 / ISO O-Ring Plunge Grooving (G75, T0303)
    if !cfg.grooves.is_empty() {
        tb.emit("(--- OP4: G75 PLUNGE GROOVING CYCLES ---)".to_owned());
        tb.emit("T0303 M06".to_owned());
        tb.emit(format!("G96 D{:.0} S{:.1} M03", max_rpm, vc * 0.75));
        for g in &cfg.grooves {
            tb.emit(format!("(GROOVE: {})", g.name));
            let r_approach = if g.is_internal {
                (g.r_top_mm - 1.5).max(0.5)
            } else {
                g.r_top_mm + 1.5
            };
            tb.rapid(r_approach, g.z_start_mm);
            let peck_um = (g.peck_depth_mm.max(0.2) * 1000.0).round() as u32;
            let step_um = (g.tool_width_mm.max(0.5) * 0.85 * 1000.0).round() as u32;
            tb.emit("G75 R0.500".to_owned());
            tb.emit(format!(
                "G75 X{:.3} Z{:.3} P{} Q{} F{:.3}",
                2.0 * g.r_bottom_mm,
                g.z_end_mm,
                peck_um,
                step_um,
                cfg.groove_feed_mm_rev
            ));
            // Emit visualization groove plunges along [z_start, z_end]
            let n_steps = (((g.z_end_mm - g.z_start_mm).abs() / g.tool_width_mm.max(0.8)).ceil()
                as usize)
                .max(1);
            for s in 0..=n_steps {
                let frac = (s as f32) / (n_steps as f32);
                let zs = g.z_start_mm + frac * (g.z_end_mm - g.z_start_mm);
                tb.segments.push(ToolpathSegment {
                    kind: 3,
                    p0_m: ToolpathBuilder::to_m(g.r_top_mm, zs),
                    p1_m: ToolpathBuilder::to_m(g.r_bottom_mm, zs),
                });
                tb.feed_time_s += 1.2;
            }
            tb.rapid(safe_r, safe_z);
        }
    }

    // 5. Single-Point ISO Metric Threading (G76, T0404)
    if !cfg.threads.is_empty() {
        tb.emit("(--- OP5: G76 SINGLE-POINT THREADING CYCLES ---)".to_owned());
        tb.emit("T0404 M06".to_owned());
        tb.emit("G97 S850 M03 (CONSTANT RPM FOR THREADING SYNCHRONIZATION)".to_owned());
        for th in &cfg.threads {
            tb.emit(format!("(THREAD: {} P{:.2})", th.name, th.pitch_mm));
            let thread_depth = if th.is_internal {
                0.5413 * th.pitch_mm
            } else {
                0.6134 * th.pitch_mm
            };
            let minor_r = th.major_radius_mm - thread_depth;
            let r_clear = if th.is_internal {
                (minor_r - 1.5).max(0.5)
            } else {
                th.major_radius_mm + 2.0
            };
            tb.rapid(r_clear, th.z_start_mm + 3.0);

            match cfg.dialect {
                GCodeDialect::LinuxCnc => {
                    let drive_i = if th.is_internal {
                        (minor_r - r_clear).max(0.5)
                    } else {
                        -(r_clear - th.major_radius_mm).max(0.5)
                    };
                    let j_init = (thread_depth / (th.passes.max(3) as f32).sqrt()).max(0.08);
                    tb.emit(format!(
                        "G76 P{:.3} Z{:.3} I{:.3} J{:.3} R2.0 K{:.3} Q29.5 H2",
                        th.pitch_mm, th.z_end_mm, drive_i, j_init, thread_depth
                    ));
                }
                GCodeDialect::Fanuc => {
                    let h_um = (thread_depth * 1000.0).round() as u32;
                    let init_um = ((thread_depth * 1000.0) / 3.0).round().max(50.0) as u32;
                    let x_target = if th.is_internal {
                        2.0 * th.major_radius_mm
                    } else {
                        2.0 * minor_r
                    };
                    tb.emit("G76 P020060 Q80 R0.050".to_owned());
                    tb.emit(format!(
                        "G76 X{:.3} Z{:.3} P{} Q{} F{:.3}",
                        x_target, th.z_end_mm, h_um, init_um, th.pitch_mm
                    ));
                }
            }

            let passes = th.passes.max(4);
            for p_i in 1..=passes {
                let frac = (p_i as f32) / (passes as f32);
                let r_cut = if th.is_internal {
                    minor_r + frac * thread_depth
                } else {
                    th.major_radius_mm - frac * thread_depth
                };
                tb.segments.push(ToolpathSegment {
                    kind: 4,
                    p0_m: ToolpathBuilder::to_m(r_cut, th.z_start_mm),
                    p1_m: ToolpathBuilder::to_m(r_cut, th.z_end_mm),
                });
                tb.feed_time_s += 0.45;
            }
            tb.rapid(safe_r, safe_z);
        }
    }

    tb.emit("M09".to_owned());
    tb.emit("M05".to_owned());
    tb.emit("M30".to_owned());
    tb.emit("%".to_owned());

    let line_count = tb.lines.len();
    let gcode = tb.lines.join("\n") + "\n";

    // Kienzle specific cutting force estimate: F_c = k_c * a_p * f^(1 - 0.25)
    let kc = f64::from(cfg.specific_cutting_force_n_mm2.max(400.0));
    let ap = f64::from(doc);
    let feed = f64::from(cfg.rough_feed_mm_rev.max(0.02));
    let peak_force_n = kc * ap * feed.powf(0.75);
    let peak_power_kw = (peak_force_n * f64::from(vc)) / 60_000.0;
    let rapid_time_s = (tb.rapid_dist_mm / 12_000.0) * 60.0;
    let tool_change_overhead_s = 6.0;
    let est_cycle_s = tb.feed_time_s + rapid_time_s + tool_change_overhead_s;

    LatheProgramData {
        part_name: cfg.part_name.clone(),
        dialect: cfg.dialect.as_str().to_owned(),
        gcode,
        line_count,
        collision_count: tb.collision_count,
        estimated_cycle_time_s: est_cycle_s,
        peak_cutting_force_n: peak_force_n,
        peak_spindle_power_kw: peak_power_kw,
        material_removal_volume_mm3: vol_removed_mm3,
        compensated_od_profile_zr_mm: comp_od,
        compensated_id_profile_zr_mm: comp_id,
        segments: tb.segments,
    }
}
