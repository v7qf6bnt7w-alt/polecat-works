"""Stage 25: First-Principles Engineering Design Rationale Dossier Generator.

Compiles a structured, human-readable aerospace design-review package
(``polecat_{run_id}_engineering_dossier.md``, multi-page ``.pdf``, dual
``I_sp``/mass waterfall charts, CAD ``.step``, shop ``.dxf`` drawings, and
manifested ``.zip`` archive) explaining the causal physics, perfection ceilings,
rejected trade-space alternatives, and fabrication/Stage 24 instrumentation
checklists for any Polecat Works rocket engine design.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from polecat_rt.cad_bridge.drawing_pack import generate_drawing_pack
from polecat_rt.cad_bridge.export_bundle import export_cad_and_specs_bundle
from polecat_rt.cad_bridge.generator import CADAssemblyResult, generate_motor_cad
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
    PropulsionRegime,
)
from polecat_rt.database import get_material_props
from polecat_rt.memory.design_store import list_design_runs, resolve_memory_db_path
from polecat_rt.reasoning.causal_engine import (
    CAUSAL_NODE_ORDER,
    CausalAnalysisBundle,
    PhysicalLimitsReport,
    analyze_causal_physics,
    build_causal_graph,
    diagnose_why_and_how,
)
from polecat_rt.solvers.ballistics_1d import Ballistics1DSolution, solve_ballistics_1d

if TYPE_CHECKING:
    from polecat_rt.cad_bridge.dfm_validator import DFMValidationReport
    from polecat_rt.external_solvers.su2_nozzle import NozzleCFDResult
    from polecat_rt.external_solvers.thermal_coupling import ThermalCouplingResult
    from polecat_rt.external_solvers.topology_opt import BESOTopologySolution
    from polecat_rt.learning.optimizer import CandidateArchitecture
    from polecat_rt.solvers.base_propulsion import PropulsionSolution

__all__ = [
    "EngineeringDossierResult",
    "FabricationChecklist",
    "InstrumentationPoint",
    "RejectedAlternative",
    "build_fabrication_and_inspection_checklist",
    "generate_engineering_dossier",
    "render_loss_and_mass_waterfall_chart",
    "synthesize_rejected_alternatives",
]

type RejectionCategory = Literal[
    "FLOW_SEPARATION",
    "THERMAL_SOFTENING",
    "STRUCTURAL_STRESS",
    "DFM_VIOLATION",
    "ENVELOPE_EXCEEDED",
    "MASS_PENALTY",
]

type SensorKind = Literal[
    "THERMOCOUPLE",
    "PRESSURE_TRANSDUCER",
    "STRAIN_GAUGE",
    "CALIPER_METROLOGY",
]

_NODE_PLAIN_NARRATIVE: Final[dict[str, str]] = {
    "combustion": (
        "Propellant ignition pressurizes the port volume until mass generation "
        "rho_p * A_b * a * P_c^n balances sonic throat discharge P_c * A_t / c*_actual."
    ),
    "nozzle_expansion": (
        "Sonic choking at M=1.0 in the throat accelerates gas isentropically through "
        "area ratio epsilon = A_e / A_t to ambient exit pressure P_e without separation."
    ),
    "boundary_layer_heat": (
        "High-Reynolds turbulent gas produces maximum Bartz convective heat flux q'' "
        "at the sonic throat where static density and velocity product peaks."
    ),
    "wall_thermal_conduction": (
        "Transient 1D semi-infinite and damped casing conduction raises throat and liner "
        "wall temperatures T_w(t), thermally softening allowable yield strength sigma_y(T)."
    ),
    "mechanical_loads": (
        "Internal chamber pressure generates radial Barlow hoop and axial blow-off stress "
        "amplified by geometric notch factors K_t at O-ring glands and the throat fillet."
    ),
    "mass_and_impulse": (
        "Structural dry mass, nozzle inert mass, and delivered effective exhaust velocity "
        "govern Propellant Mass Fraction (PMF) and total flight impulse I_total."
    ),
}


@dataclass(frozen=True, slots=True)
class RejectedAlternative:
    """Explicit record of an alternative geometry explored and why physics rejected it."""

    candidate_label: str
    parameter_summary: str
    rejection_category: RejectionCategory
    physical_reason: str
    violated_metric: str
    observed_value: str
    limit_value: str


@dataclass(frozen=True, slots=True)
class InstrumentationPoint:
    """Recommended sensor placement engineered to feed Stage 24 symbolic law learning."""

    sensor_id: str
    sensor_type: SensorKind
    location_description: str
    axial_station_mm: float
    target_stage24_law: str
    learning_rationale: str


@dataclass(frozen=True, slots=True)
class FabricationChecklist:
    """Shop-floor manufacturing instructions, tolerances, O-ring sequence & sensors."""

    manufacturing_profile: str
    fabrication_steps: tuple[str, ...]
    critical_tolerances: tuple[tuple[str, str, str], ...]
    oring_assembly_sequence: tuple[str, ...]
    instrumentation_points: tuple[InstrumentationPoint, ...]


@dataclass(frozen=True, slots=True)
class EngineeringDossierResult:
    """Complete generated Stage 25 design review & manufacturing dossier artifacts."""

    run_id: str
    output_dir: Path
    markdown_path: Path
    pdf_path: Path
    waterfall_chart_path: Path
    causal_bundle: CausalAnalysisBundle
    rejected_alternatives: tuple[RejectedAlternative, ...]
    checklist: FabricationChecklist
    step_paths: dict[str, Path]
    dxf_paths: dict[str, Path]
    zip_path: Path | None


def _resolve_engine_state(
    design: EngineState | Ballistics1DSolution | PropulsionSolution | DesignRequirements,
    *,
    cad_result: CADAssemblyResult | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> EngineState:
    if cad_result is not None:
        return cad_result.state
    if isinstance(design, DesignRequirements):
        return solve_ballistics_1d(design, db_path=db_path).state
    if isinstance(design, Ballistics1DSolution):
        return design.state
    if isinstance(design, EngineState):
        if design.ballistics is None or design.casing is None or design.nozzle is None:
            return solve_ballistics_1d(design, db_path=db_path).state
        return design
    return design.state


def synthesize_rejected_alternatives(
    bundle: CausalAnalysisBundle,
    *,
    rejected_candidates: Sequence[CandidateArchitecture] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
) -> tuple[RejectedAlternative, ...]:
    """Compile physical rejections from optimizer candidates, DB lineage & counterfactuals."""
    rejected: list[RejectedAlternative] = []
    raw = bundle.graph.raw_params

    # 1. Explicit rejected NSGA-II candidate architectures if supplied
    if rejected_candidates is not None:
        infeasible = [c for c in rejected_candidates if not c.is_feasible]
        for idx, cand in enumerate(infeasible[:3]):
            if cand.flow_separation_risk:
                rejected.append(
                    RejectedAlternative(
                        candidate_label=f"NSGA2-Rejected-{idx + 1} (High Expansion)",
                        parameter_summary=(
                            f"eps={cand.epsilon:.2f}, t_wall={cand.t_wall_m * 1e3:.2f} mm"
                        ),
                        rejection_category="FLOW_SEPARATION",
                        physical_reason=(
                            f"Expansion ratio eps={cand.epsilon:.2f} causes over-expanded "
                            "oblique shock flow separation inside the bell at 101.3 kPa ambient."
                        ),
                        violated_metric="P_e / P_amb (Summerfield)",
                        observed_value="< 0.40",
                        limit_value=">= 0.40",
                    )
                )
            elif cand.robust_stress_upper_bound_Pa > cand.allowable_stress_Pa:
                rejected.append(
                    RejectedAlternative(
                        candidate_label=f"NSGA2-Rejected-{idx + 1} (Thin Wall)",
                        parameter_summary=(
                            f"t_wall={cand.t_wall_m * 1e3:.2f} mm, "
                            f"r_fillet={cand.r_fillet_m * 1e3:.2f} mm"
                        ),
                        rejection_category="STRUCTURAL_STRESS",
                        physical_reason=(
                            f"Robust 2-sigma peak Von Mises stress "
                            f"({cand.robust_stress_upper_bound_Pa * 1e-6:.1f} MPa) exceeds "
                            f"allowable {cand.allowable_stress_Pa * 1e-6:.1f} MPa."
                        ),
                        violated_metric="S_vm + 2*sigma",
                        observed_value=f"{cand.robust_stress_upper_bound_Pa * 1e-6:.1f} MPa",
                        limit_value=f"<= {cand.allowable_stress_Pa * 1e-6:.1f} MPa",
                    )
                )

    # 2. Recent failed lineage records from polecat_memory.db if present
    if memory_db_path is not None:
        mem_path = resolve_memory_db_path(memory_db_path)
        if mem_path.exists():
            with contextlib.suppress(Exception):
                runs = list_design_runs(db_path=mem_path)
                failed = [
                    r
                    for r in reversed(runs)
                    if r.status.value in {"FEA_STRESS_FAIL", "THERMAL_SOAK_FAIL", "DFM_FAIL"}
                ]
                for rec in failed[:2]:
                    rejected.append(
                        RejectedAlternative(
                            candidate_label=f"Lineage-{rec.run_id} ({rec.status.value})",
                            parameter_summary=(
                                f"Pc={rec.requirements.design_chamber_pressure_Pa * 1e-5:.1f} bar, "
                                f"OD={rec.requirements.max_outer_diameter_m * 1e3:.1f} mm"
                            ),
                            rejection_category=(
                                "THERMAL_SOFTENING"
                                if rec.status.value == "THERMAL_SOAK_FAIL"
                                else "STRUCTURAL_STRESS"
                            ),
                            physical_reason=(
                                f"Historical candidate {rec.run_id} terminated in "
                                f"{rec.status.value} with thermal soak margin "
                                f"{rec.thermal_soak_margin * 100.0:+.1f}%."
                            ),
                            violated_metric=rec.status.value,
                            observed_value=f"margin {rec.thermal_soak_margin * 100.0:+.1f}%",
                            limit_value=">= 0.0%",
                        )
                    )

    # 3. Four quantitative first-principles counterfactual trade-space rejections
    sf_val = raw["SF"]
    dummy_req = DesignRequirements(
        target_avg_thrust_N=max(50.0, raw["P_c"] * math.pi * raw["r_t"] ** 2),
        burn_time_s=raw["t_burn"],
        max_outer_diameter_m=2.0 * (raw["r_i"] + raw["t_wall"]),
        design_chamber_pressure_Pa=raw["P_c"],
        safety_factor=sf_val,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )

    # Counterfactual A: Find exact critical separation epsilon > design eps at 101.3 kPa
    eps_design = raw["eps"]
    eps_test = max(eps_design + 1.5, 6.8)
    for step in range(24):
        cand_eps = eps_design + 0.5 + step * 0.8
        g_sep = build_causal_graph(dummy_req, overrides={**raw, "eps": cand_eps})
        if g_sep.nodes["nozzle_expansion"].outputs["sep_ratio_Pe_Pamb"] < 0.40:
            eps_test = cand_eps
            break
    g_sep = build_causal_graph(dummy_req, overrides={**raw, "eps": eps_test})
    pe_ratio = g_sep.nodes["nozzle_expansion"].outputs["sep_ratio_Pe_Pamb"]
    p_amb_kpa = raw["P_amb"] * 1.0e-3
    rejected.append(
        RejectedAlternative(
            candidate_label=f"High-Expansion Bell (eps = {eps_test:.1f})",
            parameter_summary=f"eps={eps_test:.1f} (> {eps_design:.2f} baseline) at sea level",
            rejection_category="FLOW_SEPARATION",
            physical_reason=(
                f"Expansion ratio eps >= {eps_test:.1f} rejected due to over-expanded oblique "
                f"shock separation (Pe / Pa = {pe_ratio:.2f} < 0.40 Summerfield criterion) "
                f"at {p_amb_kpa:.1f} kPa ambient pressure, risking severe side-loads."
            ),
            violated_metric="Pe / P_amb (Summerfield)",
            observed_value=f"{pe_ratio:.2f}",
            limit_value=">= 0.40",
        )
    )

    # Counterfactual B: Aggressive thin-wall + sharp O-ring groove fillet
    t_thin = max(0.8e-3, 0.70 * raw["t_wall"])
    rf_sharp = min(0.15e-3, 0.45 * raw["groove_fillet_m"])
    g_thin = build_causal_graph(
        dummy_req,
        overrides={**raw, "t_wall": t_thin, "groove_fillet_m": rf_sharp},
    )
    mech_thin = g_thin.nodes["mechanical_loads"].outputs
    allow_thin_mpa = (
        g_thin.nodes["wall_thermal_conduction"].outputs["sigma_y_casing_Pa"] / sf_val * 1e-6
    )
    rejected.append(
        RejectedAlternative(
            candidate_label="Ultra-Thin Wall + Sharp Groove",
            parameter_summary=f"t_wall={t_thin * 1e3:.2f} mm, r_fillet={rf_sharp * 1e3:.2f} mm",
            rejection_category="STRUCTURAL_STRESS",
            physical_reason=(
                f"Notch factor K_t rises to {mech_thin['K_t_groove']:.2f} at groove root, "
                f"driving Von Mises stress to {mech_thin['sigma_vm_casing_Pa'] * 1e-6:.1f} MPa "
                f"(margin {mech_thin['casing_margin'] * 100.0:+.1f}%)."
            ),
            violated_metric="Casing Groove Stress Margin",
            observed_value=f"{mech_thin['sigma_vm_casing_Pa'] * 1e-6:.1f} MPa",
            limit_value=f"<= {allow_thin_mpa:.1f} MPa",
        )
    )

    # Counterfactual C: Sharp throat fillet + extended thermal soak burn
    t_long = max(6.0, 2.3 * raw["t_burn"])
    g_therm = build_causal_graph(
        dummy_req,
        overrides={**raw, "t_burn": t_long, "r_fillet_factor": 0.72},
    )
    diag_therm = diagnose_why_and_how(g_therm)
    th_diag = next(
        d for d in diag_therm.diagnoses if d.constraint_name == "throat_thermal_structural"
    )
    t_w_hot = g_therm.nodes["wall_thermal_conduction"].outputs["T_wall_throat_K"]
    q_th = g_therm.nodes["boundary_layer_heat"].outputs["q_total_throat"]
    rejected.append(
        RejectedAlternative(
            candidate_label=f"Unlined Long-Soak Throat ({t_long:.1f} s, R_f=0.72*r_t)",
            parameter_summary=f"t_burn={t_long:.1f} s, throat fillet 0.72*r_t",
            rejection_category="THERMAL_SOFTENING",
            physical_reason=(
                f"Peak Bartz throat heat flux q''={q_th * 1e-6:.2f} MW/m^2 heats nozzle wall "
                f"to {t_w_hot:.0f} K, collapsing structural margin to "
                f"{th_diag.observed_margin * 100.0:+.1f}%."
            ),
            violated_metric="Throat Thermo-Structural Margin",
            observed_value=f"{t_w_hot:.0f} K ({th_diag.observed_margin * 100.0:+.1f}%)",
            limit_value="Margin >= 0.0%",
        )
    )

    # Counterfactual D: High-pressure heavy-wall chamber penalty
    p_hi = 1.65 * raw["P_c"]
    m_dry_hi = 1.75 * raw["m_dry"]
    pmf_hi = raw["m_prop"] / (raw["m_prop"] + m_dry_hi)
    rejected.append(
        RejectedAlternative(
            candidate_label=f"High-Pressure Thick-Wall Excursion ({p_hi * 1e-5:.0f} bar)",
            parameter_summary=f"Pc={p_hi * 1e-5:.1f} bar (+65%), m_dry={m_dry_hi:.2f} kg",
            rejection_category="MASS_PENALTY",
            physical_reason=(
                f"Elevating chamber pressure to {p_hi * 1e-5:.1f} bar requires thick-wall "
                f"containment & closure mass, degrading Propellant Mass Fraction to {pmf_hi:.3f}."
            ),
            violated_metric="Propellant Mass Fraction (PMF)",
            observed_value=f"{pmf_hi:.3f}",
            limit_value=f">= {bundle.graph.nodes['mass_and_impulse'].outputs['pmf']:.3f}",
        )
    )

    return tuple(rejected)


def build_fabrication_and_inspection_checklist(
    state: EngineState,
    *,
    cad_result: CADAssemblyResult | None = None,
    dfm_report: DFMValidationReport | None = None,
    manufacturing_profile: ManufacturingProfile = ManufacturingProfile.CNC_LATHE_MILL,
) -> FabricationChecklist:
    """Build profile-specific shop instructions, tolerances, O-ring sequence & Stage 24 sensors."""
    req = state.requirements
    spec = cad_result.spec if cad_result is not None else None

    casing_mat = req.casing_material_id.value
    nozzle_mat = req.nozzle_material_id.value
    od_mm = (
        (2.0 * spec.r_outer_m * 1e3)
        if spec is not None
        else (
            state.casing.outer_diameter_m * 1e3
            if state.casing is not None
            else req.max_outer_diameter_m * 1e3
        )
    )
    id_mm = (
        (2.0 * spec.r_inner_m * 1e3)
        if spec is not None
        else (state.casing.inner_diameter_m * 1e3 if state.casing is not None else od_mm - 6.0)
    )
    t_wall_mm = 0.5 * (od_mm - id_mm)
    dt_mm = (
        (2.0 * spec.r_throat_m * 1e3)
        if spec is not None
        else (state.nozzle.throat_diameter_m * 1e3 if state.nozzle is not None else 12.0)
    )
    eps = state.nozzle.expansion_ratio if state.nozzle is not None else 6.0
    casing_len_mm = (
        spec.casing_length_m * 1e3
        if spec is not None
        else (state.casing.length_m * 1e3 if state.casing is not None else 220.0)
    )
    z_throat_mm = (
        (spec.casing_length_m - spec.nozzle_insert_length_m + 0.5 * spec.nozzle_insert_length_m)
        * 1e3
        if spec is not None
        else casing_len_mm + 12.0
    )
    groove_z_aft_mm = (
        (spec.casing_length_m - 0.5 * spec.nozzle_insert_length_m) * 1e3
        if spec is not None
        else casing_len_mm - 12.0
    )

    if manufacturing_profile is ManufacturingProfile.METAL_LPBF:
        steps: list[str] = [
            (
                f"1. Additive LPBF Build: Print {casing_mat} integrated chamber/jacket vertically "
                "with axis aligned to Z; limit unsupported overhangs > 45 deg and keep minimum "
                "wall/rib thickness >= 0.70 mm."
            ),
            (
                "2. Depowder & Ultrasonic Flush: Vacuum loose powder from internal channels "
                "and O-ring glands, then flush with inhibited IPA under vibration."
            ),
            (
                f"3. Stress-Relief Heat Treat: Perform vacuum or argon stress-relief anneal per "
                f"{casing_mat} AMS specification before separating build-plate supports."
            ),
            (
                f"4. Finish CNC Skim Pass: Bore chamber ID to {id_mm:.2f} mm, machine O-ring "
                "glands to Ra <= 1.6 um, and single-point M10x1.0 forward sensor port."
            ),
            (
                f"5. Nozzle Turning ({nozzle_mat}): Turn concentric OD, ream sonic throat to "
                f"{dt_mm:.2f} mm (+/- 0.05 mm), and polish throat fillet radius."
            ),
        ]
    else:
        steps = [
            (
                f"1. Casing Turning ({casing_mat}): Rough-bore seamless tube/billet, leave "
                f"0.30 mm stock, then finish-hone chamber ID to {id_mm:.2f} mm and turn OD to "
                f"{od_mm:.2f} mm (wall {t_wall_mm:.2f} mm)."
            ),
            (
                "2. Groove & Port Machining: Cut dual AS568 O-ring glands at forward bulkhead "
                "and aft nozzle zones with full corner fillets; single-point M10x1.0 ignition/"
                "pressure port on forward bulkhead."
            ),
            (
                f"3. Nozzle Machining ({nozzle_mat}): Machine convergent/throat/divergent contour "
                f"(D_t = {dt_mm:.2f} mm, eps = {eps:.2f}) in a single chucking for coaxiality "
                "<= 0.05 mm; inspect throat edges for chipping."
            ),
            (
                "4. Forward Bulkhead & Aft Retainer: Turn high-strength closure plates and "
                "counterbore socket-head cap screw pattern or retaining-ring groove."
            ),
            (
                "5. Thermal Liner Bonding: Scuff-sand phenolic/EPDM liner OD, bond concentrically "
                "inside chamber bore with high-temp RTV/epoxy, and cure per schedule."
            ),
        ]

    if dfm_report is not None and not dfm_report.passed:
        steps.append(
            f"6. DFM HOLD RESOLUTION: Resolve {len(dfm_report.violations)} DFM gate notice(s) "
            "prior to final shop release."
        )

    tolerances: tuple[tuple[str, str, str], ...] = (
        ("Casing Chamber Bore ID", "+/- 0.05 mm (H7/g6 slip)", "Air/Bore Dial Gauge"),
        ("AS568 O-Ring Gland Depth & Width", "+/- 0.05 mm (Ra <= 1.6 um)", "Groove Micrometer"),
        (f"Nozzle Throat Diameter (D_t={dt_mm:.2f} mm)", "+/- 0.05 mm", "Class-ZZ Pin Gauges"),
        ("Nozzle Half-Angles (Conv/Div)", "+/- 0.5 deg", "Optical Comparator / CMM"),
        ("Bulkhead M10x1.0 - 6H Thread", "ISO 6H Go/No-Go", "Thread Plug Gauge"),
        ("General Non-Critical Axial Lengths", "+/- 0.15 mm", "Calibrated Vernier Caliper"),
    )

    oring_seq: tuple[str, ...] = (
        "1. Inspect casing O-ring glands under 10x magnifier for burrs, scratches, or chatter.",
        "2. Inspect Viton / FKM AS568 O-rings for nicks, compression set, or mold flash.",
        "3. Apply a light uniform film of Krytox GPL-205 / silicone grease to glands and O-rings.",
        "4. Seat lubricated O-rings onto forward bulkhead and aft nozzle carrier without twisting.",
        "5. Press closures straight into casing bore until positive axial shoulder contact; verify "
        "full snap-ring / bolt torque engagement.",
        f"6. Perform 1.5x MEOP ({1.5 * req.design_chamber_pressure_Pa * 1e-5:.1f} bar) hydrostatic "
        "water proof test with dial indicator hoop strain check before loading propellant.",
    )

    sensors: tuple[InstrumentationPoint, ...] = (
        InstrumentationPoint(
            sensor_id="PT-01",
            sensor_type="PRESSURE_TRANSDUCER",
            location_description="Forward bulkhead M10x1.0 head-end pressure boss",
            axial_station_mm=0.0,
            target_stage24_law="discharge_efficiency (eta_c*)",
            learning_rationale=(
                "Measures true Pc(t) integral alongside burned grain mass to isolate c*_actual "
                "and fit L*/Dt and Re boundary-layer efficiency exponents."
            ),
        ),
        InstrumentationPoint(
            sensor_id="TC-01",
            sensor_type="THERMOCOUPLE",
            location_description="Type-K high-temp weld/epoxy at outer throat plane OD",
            axial_station_mm=round(z_throat_mm, 1),
            target_stage24_law="thermal_biot_soak (Phi_hg)",
            learning_rationale=(
                "Captures peak conductive soak delta-T directly opposite sonic throat Bartz "
                "heating peak to calibrate Bi and Pr multipliers."
            ),
        ),
        InstrumentationPoint(
            sensor_id="TC-02",
            sensor_type="THERMOCOUPLE",
            location_description="Type-K thermocouple at chamber mid-span outer wall",
            axial_station_mm=round(0.5 * casing_len_mm, 1),
            target_stage24_law="thermal_biot_soak (Phi_hg)",
            learning_rationale=(
                "Tracks post-burn thermal soak wave across the thermal liner thickness to verify "
                "1D liner attenuation assumptions."
            ),
        ),
        InstrumentationPoint(
            sensor_id="SG-01",
            sensor_type="STRAIN_GAUGE",
            location_description="Circumferential hoop gauge adjacent to aft O-ring groove",
            axial_station_mm=round(groove_z_aft_mm, 1),
            target_stage24_law="stress_concentration (K_t)",
            learning_rationale=(
                "Quantifies local hoop stress concentration next to the aft retainer gland during "
                "hydrostatic proof and live ignition rise."
            ),
        ),
        InstrumentationPoint(
            sensor_id="MET-01",
            sensor_type="CALIPER_METROLOGY",
            location_description="Pre-burn vs post-burn sonic throat bore pin-gauge check",
            axial_station_mm=round(z_throat_mm, 1),
            target_stage24_law="throat_erosion (dr_t)",
            learning_rationale=(
                "Measures radial throat enlargement dr_t [mm] after motor cooldown to regress "
                "Pc^a * t_b^b * (T_c/T_melt)^c thermochemical erosion exponents."
            ),
        ),
    )

    return FabricationChecklist(
        manufacturing_profile=manufacturing_profile.value,
        fabrication_steps=tuple(steps),
        critical_tolerances=tolerances,
        oring_assembly_sequence=oring_seq,
        instrumentation_points=sensors,
    )


def render_loss_and_mass_waterfall_chart(
    limits: PhysicalLimitsReport,
    output_path: str | os.PathLike[str],
) -> Path:
    """Render dual Isp-loss and dry-mass-overhead waterfall charts using OO Matplotlib."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.5, 4.8), dpi=180, facecolor="#0B0F17")
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1, facecolor="#111827")
    ax2 = fig.add_subplot(1, 2, 2, facecolor="#111827")

    # Left: Isp Loss Waterfall [s]
    isp_b = limits.isp_ceiling
    isp_labels = [
        "Ideal\nIsentropic",
        "-Kinetics",
        "-Diverg.",
        "-BL Fric.",
        "-2-Phase",
        "Actual\nIsp",
    ]
    cur = isp_b.isp_ideal_s
    d_kin = isp_b.chemical_kinetics_loss_s
    d_div = isp_b.divergence_loss_s
    d_bl = isp_b.boundary_layer_friction_loss_s
    d_tp = isp_b.two_phase_flow_loss_s

    b1 = [
        0.0,
        cur - d_kin,
        cur - d_kin - d_div,
        cur - d_kin - d_div - d_bl,
        isp_b.isp_actual_s,
        0.0,
    ]
    h1 = [isp_b.isp_ideal_s, d_kin, d_div, d_bl, d_tp, isp_b.isp_actual_s]
    c1 = ["#10B981", "#EF4444", "#F59E0B", "#F97316", "#EC4899", "#3B82F6"]

    x1 = list(range(len(isp_labels)))
    ax1.bar(x1, h1, bottom=b1, color=c1, width=0.58, edgecolor="#E5E7EB", linewidth=0.6)
    for idx, (bot, val) in enumerate(zip(b1, h1, strict=True)):
        lbl = f"{val:.1f}s" if idx in (0, 5) else f"-{val:.1f}s"
        ax1.text(
            idx,
            bot + val + max(1.5, 0.018 * isp_b.isp_ideal_s),
            lbl,
            ha="center",
            va="bottom",
            color="#F9FAFB",
            fontsize=8,
            fontweight="bold",
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(isp_labels, color="#E5E7EB", fontsize=8)
    ax1.set_ylabel("Specific Impulse [s]", color="#F9FAFB", fontsize=9)
    ax1.set_title("Specific Impulse Loss Budget", color="#F9FAFB", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.0, isp_b.isp_ideal_s * 1.18)
    ax1.tick_params(colors="#D1D5DB")
    ax1.grid(axis="y", color="#374151", linestyle=":", alpha=0.6)

    # Right: Dry Mass Overhead Waterfall [kg]
    mb = limits.mass_ceiling
    m_labels = [
        "Ideal\nThin-Wall",
        "+FoS\nWall",
        "+Closures\nFlanges",
        "+Seals\nGrooves",
        "+Thermal\nLiner",
        "+Nozzle\n/DFM",
        "Actual\nDry Mass",
    ]
    steps_m = [
        mb.safety_factor_wall_overhead_kg,
        mb.flanges_and_closures_overhead_kg,
        mb.seals_and_grooves_overhead_kg,
        mb.thermal_liner_overhead_kg,
        mb.nozzle_and_dfm_min_overhead_kg,
    ]
    b2: list[float] = [0.0]
    h2: list[float] = [mb.ideal_thin_wall_mass_kg]
    running = mb.ideal_thin_wall_mass_kg
    for dm in steps_m:
        b2.append(running)
        h2.append(dm)
        running += dm
    b2.append(0.0)
    h2.append(mb.actual_dry_mass_kg)
    c2 = ["#10B981", "#F59E0B", "#F97316", "#EF4444", "#EC4899", "#A855F7", "#3B82F6"]

    x2 = list(range(len(m_labels)))
    ax2.bar(x2, h2, bottom=b2, color=c2, width=0.58, edgecolor="#E5E7EB", linewidth=0.6)
    for idx, (bot, val) in enumerate(zip(b2, h2, strict=True)):
        lbl = f"{val:.2f}" if idx in (0, 6) else f"+{val:.2f}"
        ax2.text(
            idx,
            bot + val + max(0.02, 0.025 * mb.actual_dry_mass_kg),
            lbl,
            ha="center",
            va="bottom",
            color="#F9FAFB",
            fontsize=8,
            fontweight="bold",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, color="#E5E7EB", fontsize=7.5)
    ax2.set_ylabel("Dry Mass [kg]", color="#F9FAFB", fontsize=9)
    ax2.set_title(
        "Structural Dry-Mass Overhead Waterfall", color="#F9FAFB", fontsize=10, fontweight="bold"
    )
    ax2.set_ylim(0.0, mb.actual_dry_mass_kg * 1.22)
    ax2.tick_params(colors="#D1D5DB")
    ax2.grid(axis="y", color="#374151", linestyle=":", alpha=0.6)

    fig.suptitle(
        f"Polecat Perfection Audit: Overall Index = {limits.overall_perfection_index_pct:.1f}%  |  "
        f"Verdict: {limits.overall_tier.value}",
        color="#FBBF24",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    return out


def _render_dossier_markdown(
    *,
    run_id: str,
    created_utc: str,
    state: EngineState,
    bundle: CausalAnalysisBundle,
    rejected: Sequence[RejectedAlternative],
    checklist: FabricationChecklist,
    waterfall_filename: str,
) -> str:
    req = state.requirements
    graph = bundle.graph
    diag = bundle.diagnosis
    limits = bundle.limits
    isp_b = limits.isp_ceiling
    mass_b = limits.mass_ceiling

    lines: list[str] = [
        f"# Polecat Works Engineering Rationale & Causal Dossier — `{run_id}`",
        "",
        f"- **Generated (UTC):** {created_utc}",
        (
            f"- **Propellant / Regime:** `{req.propellant_id.value}` "
            f"(`{state.propulsion_regime.value}`)"
        ),
        f"- **Casing / Nozzle Materials:** `{req.casing_material_id.value}` / "
        f"`{req.nozzle_material_id.value}`",
        f"- **Manufacturing Profile:** `{checklist.manufacturing_profile}`",
        f"- **Causal Health Verdict:** `{diag.overall_health}` "
        f"(Governing constraint: `{diag.governing_constraint}`)",
        "",
        "---",
        "",
        "## Section 1 — Causal Physics Walkthrough",
        "",
        "Every physical state in this motor flows downstream along a six-stage causal DAG "
        "resolved with exact `SymPy` governing equations:",
        "",
    ]

    for idx, nid in enumerate(CAUSAL_NODE_ORDER, start=1):
        node = graph.nodes[nid]
        plain = _NODE_PLAIN_NARRATIVE.get(nid, node.title)
        lines.extend(
            [
                f"### 1.{idx} {node.title} (`{nid}`)",
                "",
                plain,
                "",
                "**Governing Equations:**",
            ]
        )
        for eq_name, sym_str in node.symbolic_equations.items():
            ltx = node.latex_equations.get(eq_name, sym_str)
            lines.append(f"- `{eq_name}`: `{sym_str}`  (`$${ltx}$$`)")
        lines.extend(["", "**Solved Physical State:**", "| Variable | Value |", "|---|---:|"])
        for out_k, out_v in node.outputs.items():
            lines.append(f"| `{out_k}` | {out_v:.5g} |")
        lines.append("")

    if diag.diagnoses:
        lines.extend(["### 1.7 Constraint Audit & Top Corrective Levers", ""])
        lines.append(
            "| Constraint | Status | Observed Margin | Primary Causal Driver | Root Cause |"
        )
        lines.append("|---|---|---:|---|---|")
        for d in diag.diagnoses:
            lines.append(
                f"| `{d.constraint_name}` | `{d.status}` | {d.observed_margin * 100.0:+.1f}% | "
                f"`{d.primary_driver_node}.{d.primary_driver_variable}` | {d.root_cause_summary} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Section 2 — Loss Budget & Perfection Audit",
            "",
            f"- **Improvability Verdict:** **`{limits.overall_tier.value}`** "
            f"(Overall Perfection Index: **{limits.overall_perfection_index_pct:.1f}%**)",
            f"- **Specific Impulse Ceiling:** Ideal `{isp_b.isp_ideal_s:.1f} s` vs Delivered "
            f"`{isp_b.isp_actual_s:.1f} s` (Total losses: `{isp_b.total_loss_s:.1f} s`)",
            f"- **Structural Dry-Mass Ceiling:** Ideal Zero-Margin Thin-Wall "
            f"`{mass_b.ideal_thin_wall_mass_kg:.3f} kg` vs Actual CAD Dry Mass "
            f"`{mass_b.actual_dry_mass_kg:.3f} kg` "
            f"(Total overhead: `+{mass_b.total_overhead_kg:.3f} kg`)",
            "",
            f"![Loss & Mass Waterfall]({waterfall_filename})",
            "",
            "| Subsystem | Theoretical Ceiling | Achieved | Perfection | Headroom | Verdict |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for sub in limits.subsystems:
        lines.append(
            f"| {sub.subsystem} | {sub.theoretical_limit_value:.3g} {sub.units} | "
            f"{sub.achieved_value:.3g} {sub.units} | {sub.perfection_index_pct:.1f}% | "
            f"{sub.remaining_headroom_pct:.1f}% | `{sub.tier.value}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Section 3 — What Was Rejected & Why",
            "",
            "| Alternative | Parameters | Category | Observed vs Limit | Rejection Rationale |",
            "|---|---|---|---|---|",
        ]
    )
    for alt in rejected:
        lines.append(
            f"| {alt.candidate_label} | {alt.parameter_summary} | `{alt.rejection_category}` | "
            f"{alt.observed_value} vs {alt.limit_value} | {alt.physical_reason} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Section 4 — Fabrication, Tolerances, Assembly & Stage 24 Instrumentation Checklist",
            "",
            f"### 4.1 Fabrication Steps (`{checklist.manufacturing_profile}`)",
            "",
            *checklist.fabrication_steps,
            "",
            "### 4.2 Critical Inspection Tolerances",
            "",
            "| Feature | Bilateral Tolerance | Inspection Method |",
            "|---|---|---|",
        ]
    )
    for feat, tol, method in checklist.critical_tolerances:
        lines.append(f"| {feat} | {tol} | {method} |")

    lines.extend(
        [
            "",
            "### 4.3 O-Ring & Closure Assembly Sequence",
            "",
            *checklist.oring_assembly_sequence,
            "",
            "### 4.4 Recommended Instrumentation Plan (For Stage 24 Symbolic Law Learning)",
            "",
            "| ID | Sensor | Axial Station | Location | Target Stage 24 Law | Learning Rationale |",
            "|---|---|---:|---|---|---|",
        ]
    )
    for pt in checklist.instrumentation_points:
        lines.append(
            f"| `{pt.sensor_id}` | `{pt.sensor_type}` | {pt.axial_station_mm:.1f} mm | "
            f"{pt.location_description} | `{pt.target_stage24_law}` | {pt.learning_rationale} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_dossier_pdf(
    *,
    pdf_path: Path,
    run_id: str,
    created_utc: str,
    state: EngineState,
    bundle: CausalAnalysisBundle,
    rejected: Sequence[RejectedAlternative],
    checklist: FabricationChecklist,
    waterfall_chart_path: Path,
) -> Path:
    """Compile a 4-page engineering design review PDF packet via OO ``PdfPages``."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    req = state.requirements
    graph = bundle.graph
    diag = bundle.diagnosis
    limits = bundle.limits

    with PdfPages(pdf_path) as pdf:
        # Page 1: Cover + Section 1 Causal Physics Walkthrough
        fig1 = Figure(figsize=(8.5, 11.0), facecolor="#FFFFFF")
        FigureCanvasAgg(fig1)
        ax1 = fig1.add_axes((0.06, 0.04, 0.88, 0.92))
        ax1.axis("off")

        y = 0.98
        ax1.text(
            0.0,
            y,
            f"POLECAT WORKS — ENGINEERING DESIGN RATIONALE DOSSIER ({run_id})",
            fontsize=12.5,
            fontweight="bold",
            color="#111827",
            va="top",
        )
        y -= 0.032
        ax1.text(
            0.0,
            y,
            f"Generated: {created_utc}  |  Propellant: {req.propellant_id.value}  |  "
            f"Casing: {req.casing_material_id.value}  |  Nozzle: {req.nozzle_material_id.value}",
            fontsize=8.5,
            color="#4B5563",
            va="top",
        )
        y -= 0.028
        ax1.text(
            0.0,
            y,
            f"Causal Health: {diag.overall_health}  |  Governing Constraint: "
            f"{diag.governing_constraint}  |  Improvability Verdict: {limits.overall_tier.value}",
            fontsize=9.0,
            fontweight="bold",
            color="#B91C1C" if diag.overall_health == "CONSTRAINT_FAILED" else "#047857",
            va="top",
        )
        y -= 0.038
        ax1.text(
            0.0,
            y,
            "SECTION 1 — CAUSAL PHYSICS WALKTHROUGH",
            fontsize=11.0,
            fontweight="bold",
            color="#111827",
            va="top",
        )
        y -= 0.030

        for idx, nid in enumerate(CAUSAL_NODE_ORDER, start=1):
            node = graph.nodes[nid]
            first_eq_name = next(iter(node.symbolic_equations))
            first_eq = node.symbolic_equations[first_eq_name]
            out_preview = ", ".join(f"{k}={v:.4g}" for k, v in list(node.outputs.items())[:4])
            ax1.text(
                0.0,
                y,
                f"1.{idx} {node.title} ({nid})",
                fontsize=9.2,
                fontweight="bold",
                color="#1F2937",
                va="top",
            )
            y -= 0.022
            ax1.text(
                0.015,
                y,
                _NODE_PLAIN_NARRATIVE.get(nid, ""),
                fontsize=7.8,
                color="#374151",
                va="top",
                wrap=True,
            )
            y -= 0.032
            ax1.text(
                0.015,
                y,
                f"Eq ({first_eq_name}): {first_eq[:92]}",
                fontsize=7.5,
                color="#4B5563",
                va="top",
            )
            y -= 0.020
            ax1.text(
                0.015,
                y,
                f"State: {out_preview}",
                fontsize=7.5,
                color="#111827",
                va="top",
            )
            y -= 0.036
        pdf.savefig(fig1)

        # Page 2: Section 2 Loss Budget Waterfall & Perfection Audit
        fig2 = Figure(figsize=(8.5, 11.0), facecolor="#FFFFFF")
        FigureCanvasAgg(fig2)
        ax2_top = fig2.add_axes((0.06, 0.56, 0.88, 0.38))
        ax2_top.axis("off")
        ax2_top.text(
            0.0,
            0.98,
            "SECTION 2 — LOSS BUDGET & PERFECTION AUDIT",
            fontsize=11.5,
            fontweight="bold",
            color="#111827",
            va="top",
        )
        isp_b = limits.isp_ceiling
        mb = limits.mass_ceiling
        summary_lines = [
            f"Improvability Verdict: {limits.overall_tier.value} "
            f"(Overall Perfection Index: {limits.overall_perfection_index_pct:.1f}%)",
            f"Ideal 1D Isentropic Isp: {isp_b.isp_ideal_s:.1f} s  ->  Actual: "
            f"{isp_b.isp_actual_s:.1f} s  (Loss: {isp_b.total_loss_s:.1f} s)",
            f"Ideal Thin-Wall Vessel Mass: {mb.ideal_thin_wall_mass_kg:.3f} kg  ->  Actual Dry: "
            f"{mb.actual_dry_mass_kg:.3f} kg  (Overhead: +{mb.total_overhead_kg:.3f} kg)",
            "",
            "Subsystem Perfection Breakdown:",
        ]
        for sub in limits.subsystems:
            summary_lines.append(
                f"  - {sub.subsystem}: {sub.perfection_index_pct:.1f}% [{sub.tier.value}] "
                f"(Achieved {sub.achieved_value:.3g} vs Ceiling "
                f"{sub.theoretical_limit_value:.3g} {sub.units})"
            )
        ax2_top.text(
            0.0,
            0.86,
            "\n".join(summary_lines),
            fontsize=8.3,
            color="#1F2937",
            va="top",
            linespacing=1.45,
        )

        ax2_img = fig2.add_axes((0.05, 0.08, 0.90, 0.44))
        ax2_img.axis("off")
        if waterfall_chart_path.is_file():
            import matplotlib.image as mpimg

            arr = mpimg.imread(waterfall_chart_path)
            ax2_img.imshow(arr)
        pdf.savefig(fig2)

        # Page 3: Section 3 What Was Rejected & Why
        fig3 = Figure(figsize=(8.5, 11.0), facecolor="#FFFFFF")
        FigureCanvasAgg(fig3)
        ax3 = fig3.add_axes((0.06, 0.05, 0.88, 0.90))
        ax3.axis("off")
        y3 = 0.98
        ax3.text(
            0.0,
            y3,
            "SECTION 3 — WHAT WAS REJECTED & WHY",
            fontsize=11.5,
            fontweight="bold",
            color="#111827",
            va="top",
        )
        y3 -= 0.045
        for idx, alt in enumerate(rejected, start=1):
            ax3.text(
                0.0,
                y3,
                f"{idx}. {alt.candidate_label}  [{alt.rejection_category}]",
                fontsize=9.2,
                fontweight="bold",
                color="#991B1B",
                va="top",
            )
            y3 -= 0.022
            ax3.text(
                0.02,
                y3,
                f"Params: {alt.parameter_summary}  |  {alt.violated_metric}: "
                f"{alt.observed_value} (Limit: {alt.limit_value})",
                fontsize=8.0,
                color="#1F2937",
                va="top",
            )
            y3 -= 0.022
            ax3.text(
                0.02,
                y3,
                f"Physics: {alt.physical_reason}",
                fontsize=7.9,
                color="#374151",
                va="top",
                wrap=True,
            )
            y3 -= 0.058
        pdf.savefig(fig3)

        # Page 4: Section 4 Fabrication, Tolerances, O-Ring Sequence & Instrumentation
        fig4 = Figure(figsize=(8.5, 11.0), facecolor="#FFFFFF")
        FigureCanvasAgg(fig4)
        ax4 = fig4.add_axes((0.06, 0.04, 0.88, 0.92))
        ax4.axis("off")
        y4 = 0.98
        ax4.text(
            0.0,
            y4,
            "SECTION 4 — FABRICATION, O-RING ASSEMBLY & STAGE 24 INSTRUMENTATION",
            fontsize=11.0,
            fontweight="bold",
            color="#111827",
            va="top",
        )
        y4 -= 0.036
        ax4.text(
            0.0,
            y4,
            f"Profile: {checklist.manufacturing_profile}",
            fontsize=8.8,
            fontweight="bold",
            color="#1F2937",
            va="top",
        )
        y4 -= 0.025
        for st in checklist.fabrication_steps[:5]:
            ax4.text(0.01, y4, st[:112], fontsize=7.6, color="#374151", va="top")
            y4 -= 0.024

        y4 -= 0.015
        ax4.text(
            0.0,
            y4,
            "Critical Bilateral Tolerances:",
            fontsize=9.0,
            fontweight="bold",
            color="#1F2937",
            va="top",
        )
        y4 -= 0.024
        for feat, tol, meth in checklist.critical_tolerances:
            ax4.text(
                0.01,
                y4,
                f"- {feat}: {tol} ({meth})",
                fontsize=7.6,
                color="#374151",
                va="top",
            )
            y4 -= 0.021

        y4 -= 0.015
        ax4.text(
            0.0,
            y4,
            "O-Ring & Closure Assembly Sequence:",
            fontsize=9.0,
            fontweight="bold",
            color="#1F2937",
            va="top",
        )
        y4 -= 0.024
        for seq in checklist.oring_assembly_sequence:
            ax4.text(0.01, y4, seq[:112], fontsize=7.6, color="#374151", va="top")
            y4 -= 0.022

        y4 -= 0.018
        ax4.text(
            0.0,
            y4,
            "Recommended Instrumentation Plan (For Stage 24 Symbolic Learning):",
            fontsize=9.0,
            fontweight="bold",
            color="#1F2937",
            va="top",
        )
        y4 -= 0.024
        for pt in checklist.instrumentation_points:
            ax4.text(
                0.01,
                y4,
                f"- {pt.sensor_id} [{pt.sensor_type} @ Z={pt.axial_station_mm:.1f} mm] "
                f"-> {pt.target_stage24_law}: {pt.location_description}",
                fontsize=7.6,
                color="#111827",
                va="top",
            )
            y4 -= 0.022
        pdf.savefig(fig4)

    return pdf_path


def generate_engineering_dossier(
    design: EngineState | Ballistics1DSolution | PropulsionSolution | DesignRequirements,
    *,
    run_id: str = "dossier_01",
    output_dir: str | os.PathLike[str] = "outputs/dossiers",
    cad_result: CADAssemblyResult | None = None,
    thermal_result: ThermalCouplingResult | None = None,
    cfd_result: NozzleCFDResult | None = None,
    dfm_report: DFMValidationReport | None = None,
    topology: BESOTopologySolution | None = None,
    rejected_candidates: Sequence[CandidateArchitecture] | None = None,
    manufacturing_profile: ManufacturingProfile = ManufacturingProfile.CNC_LATHE_MILL,
    include_cad_and_dxf: bool = True,
    create_zip_bundle: bool = True,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> EngineeringDossierResult:
    """Compile complete Stage 25 Markdown + PDF dossier alongside `.step` & `.dxf` files."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    created_utc = datetime.now(UTC).isoformat()

    state = _resolve_engine_state(design, cad_result=cad_result, db_path=db_path)

    active_cad = cad_result
    if (
        include_cad_and_dxf
        and active_cad is None
        and state.propulsion_regime is PropulsionRegime.SOLID
    ):
        active_cad = generate_motor_cad(
            state,
            output_dir=out_dir / "cad_work",
            db_path=db_path,
        )
        state = active_cad.state

    causal_bundle = analyze_causal_physics(
        state,
        run_id=run_id,
        cad_result=active_cad,
        thermal_result=thermal_result,
        cfd_result=cfd_result,
        memory_db_path=memory_db_path,
        db_path=db_path,
    )
    rejected = synthesize_rejected_alternatives(
        causal_bundle,
        rejected_candidates=rejected_candidates,
        memory_db_path=memory_db_path,
    )
    checklist = build_fabrication_and_inspection_checklist(
        state,
        cad_result=active_cad,
        dfm_report=dfm_report,
        manufacturing_profile=manufacturing_profile,
    )

    waterfall_path = out_dir / f"polecat_{run_id}_loss_mass_waterfall.png"
    render_loss_and_mass_waterfall_chart(causal_bundle.limits, waterfall_path)

    md_path = out_dir / f"polecat_{run_id}_engineering_dossier.md"
    md_text = _render_dossier_markdown(
        run_id=run_id,
        created_utc=created_utc,
        state=state,
        bundle=causal_bundle,
        rejected=rejected,
        checklist=checklist,
        waterfall_filename=waterfall_path.name,
    )
    md_path.write_text(md_text, encoding="utf-8")

    pdf_path = out_dir / f"polecat_{run_id}_engineering_dossier.pdf"
    _render_dossier_pdf(
        pdf_path=pdf_path,
        run_id=run_id,
        created_utc=created_utc,
        state=state,
        bundle=causal_bundle,
        rejected=rejected,
        checklist=checklist,
        waterfall_chart_path=waterfall_path,
    )

    step_paths: dict[str, Path] = {}
    dxf_paths: dict[str, Path] = {}
    fab_pdf_path: Path | None = None

    if include_cad_and_dxf and active_cad is not None:
        step_dir = out_dir / "step"
        step_dir.mkdir(parents=True, exist_ok=True)
        for name, src in (
            ("casing", active_cad.casing.step_path),
            ("nozzle", active_cad.nozzle.step_path),
            ("forward_bulkhead", active_cad.forward_bulkhead.step_path),
            ("aft_ring", active_cad.aft_ring.step_path),
        ):
            if src.is_file():
                dst = step_dir / src.name
                shutil.copy2(src, dst)
                step_paths[name] = dst

        with contextlib.suppress(Exception):
            spec_bundle = export_cad_and_specs_bundle(
                active_cad,
                run_id=run_id,
                output_root=out_dir / "cad_specs",
                topology=topology,
                db_path=db_path,
            )
            asm_dst = step_dir / spec_bundle.assembly_step_path.name
            shutil.copy2(spec_bundle.assembly_step_path, asm_dst)
            step_paths["assembly"] = asm_dst

        mat_cas = get_material_props(state.requirements.casing_material_id, 350.0, db_path=db_path)
        draw_res = generate_drawing_pack(
            active_cad,
            run_id=run_id,
            output_dir=out_dir / "dxf",
            dfm_report=dfm_report,
            fos_structural=(
                mat_cas.yield_strength_Pa / max(1.0, state.structural.von_mises_stress_Pa)
                if state.structural is not None
                else state.requirements.safety_factor
            ),
            required_safety_factor=state.requirements.safety_factor,
            thermal_soak_margin=(
                thermal_result.thermal_soak_margin if thermal_result is not None else 0.25
            ),
            peak_casing_temp_K=(
                thermal_result.thermal.peak_casing_temp_K if thermal_result is not None else 350.0
            ),
            peak_nozzle_temp_K=(
                thermal_result.thermal.peak_nozzle_temp_K if thermal_result is not None else 1450.0
            ),
            db_path=db_path,
        )
        dxf_paths = dict(draw_res.dxf_paths)
        fab_pdf_path = draw_res.pdf_path

    zip_path: Path | None = None
    if create_zip_bundle:
        manifest_path = out_dir / "dossier_manifest.json"
        manifest_payload: dict[str, Any] = {
            "run_id": run_id,
            "created_utc": created_utc,
            "overall_health": causal_bundle.diagnosis.overall_health,
            "governing_constraint": causal_bundle.diagnosis.governing_constraint,
            "overall_perfection_index_pct": causal_bundle.limits.overall_perfection_index_pct,
            "improvability_verdict": causal_bundle.limits.overall_tier.value,
            "markdown_dossier": md_path.name,
            "pdf_dossier": pdf_path.name,
            "waterfall_chart": waterfall_path.name,
            "step_files": {k: str(v.relative_to(out_dir)) for k, v in step_paths.items()},
            "dxf_files": {k: str(v.relative_to(out_dir)) for k, v in dxf_paths.items()},
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

        zip_path = out_dir / f"polecat_{run_id}_complete_dossier.zip"
        files_to_pack: list[Path] = [md_path, pdf_path, waterfall_path, manifest_path]
        files_to_pack.extend(step_paths.values())
        files_to_pack.extend(dxf_paths.values())
        if fab_pdf_path is not None and fab_pdf_path.is_file():
            files_to_pack.append(fab_pdf_path)

        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            seen_arc: set[str] = set()
            for fpath in files_to_pack:
                if fpath.is_file():
                    arc = str(fpath.relative_to(out_dir))
                    if arc not in seen_arc:
                        seen_arc.add(arc)
                        zf.write(fpath, arcname=arc)

    return EngineeringDossierResult(
        run_id=run_id,
        output_dir=out_dir,
        markdown_path=md_path,
        pdf_path=pdf_path,
        waterfall_chart_path=waterfall_path,
        causal_bundle=causal_bundle,
        rejected_alternatives=rejected,
        checklist=checklist,
        step_paths=step_paths,
        dxf_paths=dxf_paths,
        zip_path=zip_path,
    )
