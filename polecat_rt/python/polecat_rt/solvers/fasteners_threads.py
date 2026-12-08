"""Deterministic mechanical fastener, thread, and bolted closure solver (Stage 38).

Covers all four motor closure retention architectures:
1. ``THREADED_CLOSURE`` (ISO 261 / UNJ fine pitch M2-M6, engagement length, root tensile
   area ``A_t``, internal/external thread shear areas ``A_s_int``/``A_s_ext``, stainless
   or titanium galling check, and relief undercut geometry).
2. ``RADIAL_SCREW_RING`` (radial metric cap screws ``N_screws``, diameter ``d_screw``,
   casing edge tear-out margin ``e >= 2.0 * d_screw``, bolt shear & hole bearing stress).
3. ``BOLTED_FLANGE`` (axial bolted flange preload, torque ``T = K * F_i * d``, joint
   stiffness ratio ``C = k_b / (k_b + k_m)``, O-ring/gasket seating load, separation margin).
4. ``SNAP_RING`` (retaining snap-ring groove shear & ring shear capacity).
"""

from __future__ import annotations

import math
import os
from typing import Final

from polecat_rt.config import (
    ClosureAnalysisResult,
    ClosureType,
    DesignRequirements,
    EngineState,
    MaterialId,
)
from polecat_rt.database import get_material_props

__all__ = [
    "ALLOY_STEEL_FASTENER_DEFAULT",
    "GALLED_ALLOY_PAIRS",
    "METRIC_COARSE_PITCH_M",
    "METRIC_FINE_PITCH_TABLE_M",
    "solve_closure_mechanics",
]

DEFAULT_CLOSURE_WALL_TEMP_K: Final[float] = 373.15
DEFAULT_NUTATION_FRICTION_K: Final[float] = 0.20
ALLOY_STEEL_FASTENER_DEFAULT: Final[MaterialId] = MaterialId.AISI_4130_CHROMOLY

#: Same-alloy stainless or passive titanium sliding pairs prone to cold-welding/galling.
GALLED_ALLOY_PAIRS: Final[frozenset[tuple[MaterialId, MaterialId]]] = frozenset(
    {
        (MaterialId.SS_304L, MaterialId.SS_304L),
        (MaterialId.SS_316L, MaterialId.SS_316L),
        (MaterialId.SS_304L, MaterialId.SS_316L),
        (MaterialId.SS_316L, MaterialId.SS_304L),
        (MaterialId.SS_17_4_PH, MaterialId.SS_17_4_PH),
        (MaterialId.TI6AL4V_AL_CLAD, MaterialId.TI6AL4V_AL_CLAD),
    }
)

#: Standard ISO metric fastener nominal diameters -> pitch [m] for radial/flange screws (M2..M12).
METRIC_COARSE_PITCH_M: Final[tuple[tuple[float, float], ...]] = (
    (2.0e-3, 0.40e-3),
    (2.5e-3, 0.45e-3),
    (3.0e-3, 0.50e-3),
    (4.0e-3, 0.70e-3),
    (5.0e-3, 0.80e-3),
    (6.0e-3, 1.00e-3),
    (8.0e-3, 1.25e-3),
    (10.0e-3, 1.50e-3),
    (12.0e-3, 1.75e-3),
)

#: Fine pitch options [m] for internal/external closure threads on casing bore (1.0..3.0 mm).
METRIC_FINE_PITCH_TABLE_M: Final[tuple[float, ...]] = (
    1.0e-3,
    1.25e-3,
    1.5e-3,
    2.0e-3,
    2.5e-3,
    3.0e-3,
)


def _resolve_closure_inputs(
    state_or_req: EngineState | DesignRequirements,
    *,
    db_path: str | os.PathLike[str] | None,
) -> tuple[DesignRequirements, float, float, float, float, float]:
    """Return ``(req, p_design_Pa, r_inner_m, wall_m, yield_casing_Pa, t_wall_K)``."""
    if isinstance(state_or_req, EngineState):
        req = state_or_req.requirements
        p_pc = (
            float(state_or_req.ballistics.max_chamber_pressure_Pa)
            if state_or_req.ballistics is not None
            else float(req.design_chamber_pressure_Pa)
        )
        if state_or_req.casing is not None:
            r_in = 0.5 * float(state_or_req.casing.inner_diameter_m)
            t_w = float(state_or_req.casing.wall_thickness_m)
        elif state_or_req.cad_descriptor is not None:
            r_in = float(state_or_req.cad_descriptor.chamber_inner_radius_m)
            t_w = max(
                2.5e-3,
                float(state_or_req.cad_descriptor.chamber_outer_radius_m) - r_in,
            )
        else:
            r_in = 0.42 * float(req.max_outer_diameter_m)
            t_w = max(2.5e-3, 0.08 * float(req.max_outer_diameter_m))
        t_wall = (
            float(state_or_req.structural.wall_temperature_K)
            if state_or_req.structural is not None
            else DEFAULT_CLOSURE_WALL_TEMP_K
        )
    else:
        req = state_or_req
        p_pc = float(req.design_chamber_pressure_Pa)
        r_in = 0.42 * float(req.max_outer_diameter_m)
        t_w = max(2.5e-3, 0.08 * float(req.max_outer_diameter_m))
        t_wall = DEFAULT_CLOSURE_WALL_TEMP_K

    mat_casing = get_material_props(req.casing_material_id, t_wall, db_path=db_path)
    return req, p_pc, r_in, t_w, mat_casing.yield_strength_Pa, t_wall


def _select_thread_pitch_m(d_major_m: float, override_m: float | None) -> float:
    if override_m is not None:
        return max(0.4e-3, min(6.0e-3, float(override_m)))
    if d_major_m <= 0.035:
        return 1.25e-3
    if d_major_m <= 0.065:
        return 1.50e-3
    if d_major_m <= 0.110:
        return 2.00e-3
    return 3.00e-3


def solve_closure_mechanics(
    state_or_req: EngineState | DesignRequirements,
    *,
    closure_type: ClosureType | None = None,
    bulkhead_material_id: MaterialId | None = None,
    fastener_material_id: MaterialId | None = None,
    anti_seize_applied: bool = False,
    thread_pitch_m: float | None = None,
    screw_diameter_m: float | None = None,
    screw_count: int | None = None,
    unj_profile: bool = True,
    db_path: str | os.PathLike[str] | None = None,
) -> ClosureAnalysisResult:
    """Verify forward bulkhead & aft nozzle closure mechanics in coherent SI units."""
    req, p_design, r_in, wall_m, sy_casing, t_wall = _resolve_closure_inputs(
        state_or_req, db_path=db_path
    )
    active_closure = closure_type or req.closure_type
    blk_mat_id = bulkhead_material_id or req.casing_material_id
    bolt_mat_id = fastener_material_id or ALLOY_STEEL_FASTENER_DEFAULT
    sy_bulkhead = get_material_props(blk_mat_id, t_wall, db_path=db_path).yield_strength_Pa
    sy_bolt = get_material_props(bolt_mat_id, t_wall, db_path=db_path).yield_strength_Pa

    # Governing axial pressure blow-off load on bore + O-ring gland seal diameter
    r_seal = r_in + 0.35e-3
    f_blowoff = p_design * math.pi * (r_seal**2)
    target_sf = float(req.safety_factor)
    # Von Mises shear yield tau_y = sy / sqrt(3) ~ 0.577 * sy
    tau_allow_casing = 0.577 * sy_casing
    tau_allow_bulk = 0.577 * sy_bulkhead
    tau_allow_bolt = 0.577 * sy_bolt

    if active_closure is ClosureType.THREADED_CLOSURE:
        d_major = 2.0 * (r_in + min(0.45 * wall_m, 1.5e-3))
        pitch = _select_thread_pitch_m(d_major, thread_pitch_m)
        # ISO 68-1 / UNJ tensile stress area & pitch-diameter shear formulas (Machinery's Handbook)
        d2 = d_major - 0.649519 * pitch
        d3 = d_major - (1.082532 if unj_profile else 1.226869) * pitch
        a_tensile = 0.25 * math.pi * (0.5 * (d2 + d3)) ** 2

        # Minimum required engagement length L_eng with balanced internal & external shear capacity
        # ASME / FED-STD-H28: As_ext = pi * n_tpi * L * K_n_max * (...); per-mm simplified SI form:
        c_ext = math.pi * d_major * 0.58
        c_int = math.pi * (d_major - 0.30 * pitch) * 0.68
        l_req_ext = (f_blowoff * target_sf) / max(1.0, tau_allow_bulk * c_ext)
        l_req_int = (f_blowoff * target_sf) / max(1.0, tau_allow_casing * c_int)
        l_eng = max(6.0 * pitch, 10.0e-3, l_req_ext, l_req_int)
        # Round up to 0.5 mm for manufacturability
        l_eng = math.ceil(l_eng * 2000.0) / 2000.0

        a_s_ext = c_ext * l_eng
        a_s_int = c_int * l_eng
        sf_ext = (tau_allow_bulk * a_s_ext) / max(1.0, f_blowoff)
        sf_int = (tau_allow_casing * a_s_int) / max(1.0, f_blowoff)
        sf_root = (sy_bulkhead * a_tensile) / max(1.0, f_blowoff)
        gov_sf = min(sf_ext, sf_int, sf_root)

        relief_width = 2.2 * pitch
        same_passive_pair = (req.casing_material_id, blk_mat_id) in GALLED_ALLOY_PAIRS
        galling_risk = same_passive_pair and not anti_seize_applied
        galling_factor = 1.65 if galling_risk else (1.05 if same_passive_pair else 0.72)

        passed = (gov_sf >= target_sf) and (not galling_risk)
        if galling_risk:
            rec = (
                f"GALLING_RISK: {req.casing_material_id.value} mating with {blk_mat_id.value} "
                "without anti-seize; apply MoS2/nickel anti-seize or switch bulkhead to C300/Al."
            )
        elif not passed:
            rec = f"Increase thread engagement length beyond {l_eng * 1e3:.1f} mm."
        else:
            profile_tag = "UNJ" if unj_profile else "ISO-68-1"
            rec = (
                f"{profile_tag} M{d_major * 1e3:.1f}x{pitch * 1e3:.2f}, "
                f"L_eng={l_eng * 1e3:.1f} mm, "
                f"relief={relief_width * 1e3:.2f} mm, FoS={gov_sf:.2f}."
            )

        return ClosureAnalysisResult(
            closure_type=active_closure,
            axial_blowoff_load_N=f_blowoff,
            governing_safety_factor=gov_sf,
            passed=passed,
            thread_pitch_m=pitch,
            engagement_length_m=l_eng,
            thread_tensile_area_m2=a_tensile,
            internal_shear_area_m2=a_s_int,
            external_shear_area_m2=a_s_ext,
            relief_undercut_width_m=relief_width,
            galling_factor=galling_factor,
            galling_risk=galling_risk,
            recommendation=rec,
        )

    if active_closure is ClosureType.RADIAL_SCREW_RING:
        # Pick screw diameter in M3..M8 matched to casing thickness, ensuring >= 2.0*d edge margin
        if screw_diameter_m is not None:
            d_screw = float(screw_diameter_m)
        else:
            d_screw = max(3.0e-3, min(8.0e-3, 0.85 * wall_m))
            # Snap to standard metric nominal size
            d_screw = min(
                (sz for sz, _p in METRIC_COARSE_PITCH_M if sz >= 3.0e-3),
                key=lambda sz: abs(sz - d_screw),
            )
        pitch_rad = dict(METRIC_COARSE_PITCH_M).get(round(d_screw, 4), 0.70e-3)
        a_shear_screw = 0.25 * math.pi * ((d_screw - 0.938 * pitch_rad) ** 2)
        n_req_shear = math.ceil((f_blowoff * target_sf) / max(1.0, tau_allow_bolt * a_shear_screw))
        a_bearing_one = d_screw * wall_m
        n_req_bearing = math.ceil((f_blowoff * target_sf) / max(1.0, sy_casing * a_bearing_one))
        n_screws = (
            int(screw_count) if screw_count is not None else max(6, n_req_shear, n_req_bearing)
        )
        if n_screws % 2 == 1:
            n_screws += 1

        edge_margin = max(2.0 * d_screw, 2.2 * d_screw)
        sigma_bearing = f_blowoff / (n_screws * d_screw * wall_m)
        tau_screw = f_blowoff / (n_screws * a_shear_screw)
        # Edge tear-out: 2 * wall * (e - d/2) per screw
        shear_lig = max(1.0e-4, edge_margin - 0.5 * d_screw)
        tau_tearout = f_blowoff / (n_screws * 2.0 * wall_m * shear_lig)

        sf_bearing = sy_casing / max(1.0, sigma_bearing)
        sf_screw = tau_allow_bolt / max(1.0, tau_screw)
        sf_tearout = tau_allow_casing / max(1.0, tau_tearout)
        gov_sf = min(sf_bearing, sf_screw, sf_tearout)
        circum_spacing = (2.0 * math.pi * (r_in + wall_m)) / n_screws
        clearance_ok = circum_spacing >= 2.2 * d_screw and edge_margin >= 2.0 * d_screw
        passed = (gov_sf >= target_sf) and clearance_ok
        rec = (
            f"{n_screws}x M{d_screw * 1e3:.1f} radial screws, "
            f"edge={edge_margin * 1e3:.1f} mm ({edge_margin / d_screw:.1f}d), "
            f"bearing={sigma_bearing * 1e-6:.1f} MPa, FoS={gov_sf:.2f}."
        )
        return ClosureAnalysisResult(
            closure_type=active_closure,
            axial_blowoff_load_N=f_blowoff,
            governing_safety_factor=gov_sf,
            passed=passed,
            thread_pitch_m=pitch_rad,
            screw_count=n_screws,
            screw_diameter_m=d_screw,
            edge_margin_m=edge_margin,
            bearing_stress_Pa=sigma_bearing,
            shear_stress_Pa=max(tau_screw, tau_tearout),
            recommendation=rec,
        )

    if active_closure is ClosureType.BOLTED_FLANGE:
        # Choose M5..M10 flange bolts around PCD outside casing wall
        d_bolt = 6.0e-3 if r_in < 0.045 else (8.0e-3 if r_in < 0.085 else 10.0e-3)
        if screw_diameter_m is not None:
            d_bolt = float(screw_diameter_m)
        pitch_b = min(METRIC_COARSE_PITCH_M, key=lambda pair: abs(pair[0] - d_bolt))[1]
        a_t_bolt = 0.7854 * ((d_bolt - 0.938194 * pitch_b) ** 2)
        f_bolt_proof = 0.75 * sy_bolt * a_t_bolt

        # Total clamping = O-ring seating + target separation margin with stiffness sharing
        c_stiff = 0.24  # C = k_b / (k_b + k_m), typical bolted metallic flange with O-ring groove
        gasket_seating = 0.15 * f_blowoff + 2.0 * math.pi * r_seal * 8.0e3
        req_sep = max(1.35, target_sf * 1.05)
        f_i_total_req = req_sep * (1.0 - c_stiff) * f_blowoff + gasket_seating
        f_bolt_allow = (sy_bolt * a_t_bolt) / max(1.0, target_sf * 1.02)
        n_req_strength = math.ceil((f_i_total_req + c_stiff * f_blowoff) / max(1.0, f_bolt_allow))
        n_req_proof = math.ceil(f_i_total_req / max(1.0, 0.85 * f_bolt_proof))
        n_bolts = (
            int(screw_count) if screw_count is not None else max(6, n_req_strength, n_req_proof)
        )
        if n_bolts % 2 == 1:
            n_bolts += 1

        seating_floor = min(0.35 * f_bolt_proof, 0.70 * f_bolt_allow)
        f_preload_per_bolt = max(seating_floor, f_i_total_req / n_bolts)
        torque_nm = DEFAULT_NUTATION_FRICTION_K * f_preload_per_bolt * d_bolt
        f_total_preload = n_bolts * f_preload_per_bolt
        # Separation load: F_sep = F_i_total / (1 - C)
        sep_margin = (f_total_preload / max(1.0e-3, 1.0 - c_stiff)) / max(1.0, f_blowoff)
        bolt_peak_load = f_preload_per_bolt + c_stiff * (f_blowoff / n_bolts)
        sf_bolt = (sy_bolt * a_t_bolt) / max(1.0, bolt_peak_load)
        gov_sf = min(sep_margin, sf_bolt)
        passed = gov_sf >= target_sf and sep_margin >= 1.25
        rec = (
            f"{n_bolts}x M{d_bolt * 1e3:.1f} flange bolts @ T={torque_nm:.1f} N·m, "
            f"C={c_stiff:.2f}, sep_margin={sep_margin:.2f}."
        )
        return ClosureAnalysisResult(
            closure_type=active_closure,
            axial_blowoff_load_N=f_blowoff,
            governing_safety_factor=gov_sf,
            passed=passed,
            thread_pitch_m=pitch_b,
            thread_tensile_area_m2=a_t_bolt,
            screw_count=n_bolts,
            screw_diameter_m=d_bolt,
            bolt_preload_N=f_preload_per_bolt,
            bolt_preload_torque_Nm=torque_nm,
            joint_stiffness_ratio=c_stiff,
            gasket_seating_load_N=gasket_seating,
            separation_margin=sep_margin,
            recommendation=rec,
        )

    # SNAP_RING fallback: internal retaining ring groove shear land
    groove_depth = max(1.0e-3, 0.25 * wall_m)
    req_land = (f_blowoff * target_sf) / max(1.0, tau_allow_casing * 2.0 * math.pi * r_in)
    shear_land = max(3.5e-3, req_land)
    a_land = 2.0 * math.pi * r_in * shear_land
    tau_land = f_blowoff / max(1.0e-9, a_land)
    gov_sf = tau_allow_casing / max(1.0, tau_land)
    passed = gov_sf >= target_sf and groove_depth < 0.45 * wall_m
    return ClosureAnalysisResult(
        closure_type=active_closure,
        axial_blowoff_load_N=f_blowoff,
        governing_safety_factor=gov_sf,
        passed=passed,
        edge_margin_m=shear_land,
        shear_stress_Pa=tau_land,
        recommendation=(
            f"Retaining snap-ring land {shear_land * 1e3:.2f} mm, "
            f"groove depth {groove_depth * 1e3:.2f} mm, FoS={gov_sf:.2f}."
        ),
    )
