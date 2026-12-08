"""Multi-objective Pareto architecture optimizer with surrogate screening & FEA truth gate.

Discovers higher-performing solid rocket motor architectures over successive
design cycles by coupling:

1. **Multi-Objective Formulation (NSGA-II via `pymoo` with optional `BoTorch` backend):**
   Optimizes six physical decision variables:
   * ``t_wall_m`` - cylindrical casing wall thickness [m]
   * ``d_core_m`` - initial BATES grain core diameter [m]
   * ``n_seg`` - BATES grain segment count [-]
   * ``epsilon`` - nozzle area expansion ratio ``A_e / A_t`` [-]
   * ``theta_conv_rad`` - nozzle convergent half-angle [rad]
   * ``r_fillet_m`` - retention shoulder / groove fillet radius [m]
   to simultaneously maximize:
   1. **Propellant mass fraction:** ``m_prop / (m_prop + m_dry)``
   2. **Specific impulse efficiency:** ``I_tot / (m_prop * g0)`` [s]
   subject to three learned + physical constraints:
   1. ``S_vm_predicted + 2 * sigma_uncertainty <= sigma_y(T) / FoS``
   2. ``max_Pc <= design_chamber_pressure_Pa``
   3. ``outer_diameter <= max_outer_diameter_m``
2. **Warm-Started Search Strategy:**
   Queries :func:`~polecat_rt.memory.design_store.query_nearest_designs` to seed
   the initial NSGA-II population around historically successful geometries and
   apply the learned 3D FEA stress concentration multiplier ``K_stress_actual``
   on Iteration 0.
3. **Surrogate-to-Truth Verification Gate:**
   Screens 2,000+ candidate architectures per cycle through
   :class:`~polecat_rt.learning.surrogate_model.PolecatPhysicsSurrogate`, selects
   the top 3 Pareto-optimal candidates plus 1 high-uncertainty active-learning
   exploration candidate, executes full ``build123d`` CAD + ``Gmsh``/``CalculiX``
   3D FEA verification on those finalists, and writes the ground-truth results
   back into :mod:`polecat_rt.memory.design_store`.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from polecat_rt.config import (
    BallisticsResult,
    CasingGeometry,
    DesignRequirements,
    EngineState,
    GrainGeometry,
    MassBudget,
    NozzleGeometry,
    PropellantId,
    PropellantState,
    StructuralResult,
)
from polecat_rt.database import (
    get_material_props,
    get_propellant_props,
)
from polecat_rt.external_solvers.rocketpy_twin import (
    FlightMissionResult,
    VehicleAirframeConfig,
    simulate_flight_mission,
)
from polecat_rt.external_solvers.structural_check import verify_structure_fea
from polecat_rt.external_solvers.su2_nozzle import NozzleCFDResult, run_nozzle_cfd
from polecat_rt.learning.surrogate_model import (
    INPUT_FEATURE_DIM,
    PolecatPhysicsSurrogate,
    generate_synthetic_fea_runs,
    train_surrogate_model,
)
from polecat_rt.memory.design_store import (
    DesignRunRecord,
    WarmStartPriors,
    compute_warm_start_priors,
    list_design_runs,
    query_nearest_designs,
    record_design_run,
    resolve_memory_db_path,
    update_run_cfd_metrics,
)
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_DIVERGENCE_HALF_ANGLE_RAD,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    STANDARD_GRAVITY_M_S2,
    size_nozzle,
)

if TYPE_CHECKING:
    from polecat_rt.reasoning.empirical_law_learner import EmpiricalLawBundle

__all__ = [
    "DEFAULT_CANDIDATES_PER_CYCLE",
    "DEFAULT_OPTIMIZER_OUTPUT_DIR",
    "CandidateArchitecture",
    "MissionTarget",
    "OptimizationCycleResult",
    "VerifiedFinalist",
    "adjust_solid_grain_for_acoustics",
    "optimize_engine_architecture",
]

DEFAULT_OPTIMIZER_OUTPUT_DIR: Final[Path] = Path("outputs/optimization")
DEFAULT_CANDIDATES_PER_CYCLE: Final[int] = 2200
_CONSERVATIVE_COLD_START_K_STRESS: Final[float] = 1.48
_COLD_START_EPISTEMIC_SIGMA_FRACTION: Final[float] = 0.16

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- #
# Data Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MissionTarget:
    """Mission-coupled optimization targets and nozzle/rail safety constraints."""

    target_apogee_m: float
    airframe: VehicleAirframeConfig = field(default_factory=VehicleAirframeConfig)
    min_rail_exit_velocity_m_s: float = 20.0
    require_zero_flow_separation: bool = True
    apogee_tolerance_fraction: float = 0.15
    run_su2_cfd_on_winner: bool = False


@dataclass(frozen=True, slots=True)
class CandidateArchitecture:
    """Six decision variables and surrogate-evaluated metrics for a candidate motor."""

    t_wall_m: float
    d_core_m: float
    n_seg: int
    epsilon: float
    theta_conv_rad: float
    r_fillet_m: float
    propellant_mass_fraction: float
    specific_impulse_s: float
    propellant_mass_kg: float
    dry_mass_kg: float
    total_mass_kg: float
    total_impulse_Ns: float
    max_Pc_Pa: float
    outer_diameter_m: float
    S_vm_predicted_Pa: float
    sigma_uncertainty_Pa: float
    allowable_stress_Pa: float
    is_feasible: bool
    role: str = "pareto"
    predicted_apogee_m: float | None = None
    predicted_rail_exit_velocity_m_s: float | None = None
    flow_separation_risk: bool = False

    @property
    def robust_stress_upper_bound_Pa(self) -> float:
        """``S_vm_predicted + 2 * sigma_uncertainty`` [Pa]."""
        return self.S_vm_predicted_Pa + 2.0 * self.sigma_uncertainty_Pa


@dataclass(frozen=True, slots=True)
class VerifiedFinalist:
    """Candidate architecture after full ``build123d`` CAD + ``CalculiX`` 3D FEA truth check."""

    candidate: CandidateArchitecture
    state: EngineState
    record: DesignRunRecord
    S_vm_actual_Pa: float
    max_radial_deflection_m: float
    dry_mass_actual_kg: float
    propellant_mass_actual_kg: float
    propellant_mass_fraction_actual: float
    specific_impulse_actual_s: float
    K_stress_actual: float
    fea_passed: bool
    mission_result: FlightMissionResult | None = None
    cfd_result: NozzleCFDResult | None = None


@dataclass(frozen=True, slots=True)
class OptimizationCycleResult:
    """Complete audit of a multi-objective Polecat architecture optimization cycle."""

    best_verified: VerifiedFinalist
    pareto_finalists: tuple[VerifiedFinalist, ...]
    exploration_finalist: VerifiedFinalist
    pareto_front_candidates: tuple[CandidateArchitecture, ...]
    total_candidates_evaluated: int
    warm_started: bool
    warm_start_priors: WarmStartPriors | None
    learned_K_stress: float
    surrogate: PolecatPhysicsSurrogate | None
    wall_clock_s: float
    mission_target: MissionTarget | None = None
    best_mission_result: FlightMissionResult | None = None
    best_cfd_result: NozzleCFDResult | None = None
    solver_mode: Literal["SURROGATE_HYBRID", "PURE_ANALYTICAL_SYMBOLIC"] = "SURROGATE_HYBRID"

    @property
    def state(self) -> EngineState:
        return self.best_verified.state

    @property
    def propellant_mass_fraction(self) -> float:
        return self.best_verified.propellant_mass_fraction_actual

    @property
    def dry_mass_kg(self) -> float:
        return self.best_verified.dry_mass_actual_kg

    @property
    def total_mass_kg(self) -> float:
        return self.best_verified.propellant_mass_actual_kg + self.best_verified.dry_mass_actual_kg


# --------------------------------------------------------------------------- #
# Vectorized Physics + Surrogate Batch Evaluator (for pymoo NSGA-II)
# --------------------------------------------------------------------------- #
def _isentropic_exit_pressure_ratio_from_eps(
    eps_arr: FloatArray,
    gamma: float,
) -> FloatArray:
    """Vectorized supersonic exit pressure ratio ``P_e / P_c`` from expansion ratio ``eps``."""
    # High-accuracy Newton-Raphson inversion of isentropic area-Mach relation for M_e > 1
    g = gamma
    gm1 = g - 1.0
    gp1 = g + 1.0
    exponent = gp1 / (2.0 * gm1)
    mach = np.maximum(1.5, 1.0 + 0.85 * np.power(np.maximum(1.01, eps_arr - 1.0), 0.45))

    for _ in range(8):
        term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * mach * mach)
        eps_m = (1.0 / mach) * np.power(term, exponent)
        deps_dm = eps_m * ((mach * mach - 1.0) / (mach * (1.0 + 0.5 * gm1 * mach * mach)))
        mach = np.maximum(1.02, mach - (eps_m - eps_arr) / np.maximum(1.0e-9, deps_dm))

    pe_over_pc: FloatArray = np.power(1.0 + 0.5 * gm1 * mach * mach, -g / gm1)
    return pe_over_pc


class _MotorArchitectureProblem(Problem):  # type: ignore[misc]
    """Vectorized pymoo multi-objective problem evaluating batches via PolecatPhysicsSurrogate."""

    def __init__(
        self,
        *,
        requirements: DesignRequirements,
        surrogate: PolecatPhysicsSurrogate | None,
        learned_K_stress: float,
        epistemic_calibration_scale: float,
        xl: FloatArray,
        xu: FloatArray,
        throat_area_m2: float,
        r_inner_fixed_m: float,
        sigma_y_Pa: float,
        e_mod_Pa: float,
        rho_casing_kg_m3: float,
        k_nozzle_W_mK: float,
        rho_prop_kg_m3: float,
        a_burn: float,
        n_burn: float,
        gamma: float,
        c_star_actual_m_s: float,
        eta_nozzle: float,
        mission_target: MissionTarget | None = None,
        empirical_laws: EmpiricalLawBundle | None = None,
    ) -> None:
        super().__init__(
            n_var=6,
            n_obj=2,
            n_ieq_constr=5 if mission_target is not None else 3,
            xl=xl,
            xu=xu,
            elementwise=False,
        )
        self.mission_target = mission_target
        self.requirements = requirements
        self.surrogate = surrogate
        self.empirical_laws = empirical_laws
        self.learned_K_stress = learned_K_stress
        self.epistemic_calibration_scale = epistemic_calibration_scale
        self.throat_area_m2 = throat_area_m2
        self.r_inner_fixed_m = r_inner_fixed_m
        self.sigma_y_Pa = sigma_y_Pa
        self.e_mod_Pa = e_mod_Pa
        self.rho_casing_kg_m3 = rho_casing_kg_m3
        self.k_nozzle_W_mK = k_nozzle_W_mK
        self.rho_prop_kg_m3 = rho_prop_kg_m3
        self.a_burn = a_burn
        self.n_burn = n_burn
        self.gamma = gamma
        self.c_star_actual_m_s = c_star_actual_m_s
        self.eta_nozzle = eta_nozzle
        self.allowable_stress_Pa = sigma_y_Pa / requirements.safety_factor
        self.evaluated_candidates: list[CandidateArchitecture] = []

    def evaluate_decision_matrix(
        self, x_mat: FloatArray
    ) -> tuple[FloatArray, FloatArray, list[CandidateArchitecture]]:
        """Evaluate a ``(B, 6)`` decision matrix and return ``(F_min, G_ieq, cands)``."""
        b_size = x_mat.shape[0]
        t_wall = x_mat[:, 0]
        d_core = x_mat[:, 1]
        n_seg_int = np.rint(x_mat[:, 2]).astype(np.int64)
        n_seg = n_seg_int.astype(np.float64)
        eps = x_mat[:, 3]
        theta_conv = x_mat[:, 4]
        r_fillet = x_mat[:, 5]

        req = self.requirements
        r_inner = np.full(b_size, self.r_inner_fixed_m, dtype=np.float64)
        r_outer = r_inner + t_wall
        outer_diameter = 2.0 * r_outer

        # 1. Nozzle performance as a function of expansion ratio epsilon & convergent angle
        g = self.gamma
        pe_over_pc = _isentropic_exit_pressure_ratio_from_eps(eps, g)
        c_f_mom = np.sqrt(
            (2.0 * g * g / (g - 1.0))
            * math.pow(2.0 / (g + 1.0), (g + 1.0) / (g - 1.0))
            * (1.0 - np.power(pe_over_pc, (g - 1.0) / g))
        )
        # Nominal average pressure scales slightly with core diameter / burning area
        pc_design = req.design_chamber_pressure_Pa
        c_f_press = (pe_over_pc - (AMBIENT_PRESSURE_PA / pc_design)) * eps
        # Mild convergent flow entrance efficiency factor (optimal near 38 deg)
        conv_eff = 1.0 - 0.015 * np.square((theta_conv - math.radians(38.0)) / math.radians(20.0))
        c_f = self.eta_nozzle * conv_eff * (c_f_mom + c_f_press)
        isp_s = (self.c_star_actual_m_s * c_f) / STANDARD_GRAVITY_M_S2

        # 2. Propellant mass & grain annulus (in MissionTarget mode, n_seg scales grain loading)
        target_impulse_Ns = req.target_total_impulse_Ns
        if self.mission_target is not None:
            impulse_scale = np.power(np.maximum(1.0, n_seg) / 3.0, 0.45)
            cand_impulse_Ns = target_impulse_Ns * impulse_scale
        else:
            cand_impulse_Ns = np.full(b_size, target_impulse_Ns, dtype=np.float64)

        m_prop_kg = cand_impulse_Ns / (isp_s * STANDARD_GRAVITY_M_S2)
        v_prop_m3 = m_prop_kg / self.rho_prop_kg_m3

        # 3. BATES grain geometry and analytical peak burning area vertex
        r_o = r_inner - DEFAULT_THERMAL_LINER_THICKNESS_M
        r_i0 = 0.5 * d_core
        web_m = np.maximum(1.0e-3, r_o - r_i0)
        annulus_area = math.pi * np.maximum(1.0e-6, r_o * r_o - r_i0 * r_i0)
        total_grain_len = v_prop_m3 / annulus_area
        seg_len0 = total_grain_len / n_seg

        # Peak of quadratic BATES burning area A_b(w) on w in [0, web_m]
        w_star = np.clip((seg_len0 - 4.0 * r_i0) / 6.0, 0.0, web_m)
        r_star = r_i0 + w_star
        l_star = np.maximum(0.0, seg_len0 - 2.0 * w_star)
        ab_max = n_seg * (
            2.0 * math.pi * r_star * l_star
            + 2.0 * math.pi * np.maximum(0.0, r_o * r_o - r_star * r_star)
        )
        # Penalty if segment burns out axially before radially (seg_len0 < 2 * web_m)
        axial_shortfall = np.maximum(0.0, 2.05 * web_m - seg_len0)
        ab_eff = ab_max * (1.0 + 3.0 * (axial_shortfall / np.maximum(1.0e-3, web_m)))

        kn_max = ab_eff / self.throat_area_m2
        pc_max_Pa = np.power(
            (self.rho_prop_kg_m3 * ab_eff * self.a_burn * self.c_star_actual_m_s)
            / self.throat_area_m2,
            1.0 / (1.0 - self.n_burn),
        )

        # 4. Build 18-D normalized feature matrix and query PolecatPhysicsSurrogate in one batch
        casing_len = total_grain_len + 1.75 * r_inner
        l_over_d = casing_len / outer_diameter
        t_over_r = t_wall / r_inner
        p_over_sy = pc_max_Pa / self.sigma_y_Pa

        feat_mat = np.zeros((b_size, INPUT_FEATURE_DIM), dtype=np.float64)
        feat_mat[:, 0] = (math.log10(max(1.0, req.target_avg_thrust_N)) - 2.0) / 2.0
        feat_mat[:, 1] = req.burn_time_s / 10.0
        feat_mat[:, 2] = outer_diameter / 0.10
        feat_mat[:, 3] = pc_max_Pa / 1.0e7
        feat_mat[:, 4] = req.safety_factor / 2.0
        feat_mat[:, 5] = l_over_d
        feat_mat[:, 6] = kn_max / 250.0
        feat_mat[:, 7] = eps / 15.0
        feat_mat[:, 8] = t_over_r / 0.10
        feat_mat[:, 9] = p_over_sy * 20.0
        feat_mat[:, 10] = 0.55
        feat_mat[:, 11] = (self.sigma_y_Pa / self.rho_casing_kg_m3) / 1.0e5
        feat_mat[:, 12] = self.e_mod_Pa / 2.0e11
        feat_mat[:, 13] = self.c_star_actual_m_s / 1000.0
        feat_mat[:, 14] = self.n_burn
        feat_mat[:, 15] = 1.0 if req.propellant_id is PropellantId.KNDX else 0.0
        feat_mat[:, 16] = 0.25
        feat_mat[:, 17] = self.k_nozzle_W_mK / 150.0

        barlow_hoop_Pa = (pc_max_Pa * r_inner) / t_wall
        fillet_factor = 0.94 + 0.10 * np.sqrt(1.0e-3 / np.maximum(2.0e-4, r_fillet))

        if self.surrogate is None:
            # 100% Pure Analytical + Symbolic Mode: completely bypasses neural surrogate
            if (
                self.empirical_laws is not None
                and self.empirical_laws.stress_concentration is not None
            ):
                kt_vec = np.array(
                    [
                        self.empirical_laws.predict_stress_concentration_kt(
                            1.5e-3, float(rf_i), float(tw_i)
                        )
                        for tw_i, rf_i in zip(t_wall, r_fillet, strict=True)
                    ],
                    dtype=np.float64,
                )
            else:
                kt_vec = np.full(b_size, self.learned_K_stress, dtype=np.float64)
            s_vm_pred_Pa = kt_vec * fillet_factor * barlow_hoop_Pa
            sigma_Pa = 0.03 * s_vm_pred_Pa
        else:
            surr_mean, surr_std = self.surrogate.predict_batch(feat_mat)
            physics_guided_vm = self.learned_K_stress * fillet_factor * barlow_hoop_Pa
            s_vm_pred_Pa = 0.85 * physics_guided_vm + 0.15 * np.maximum(
                barlow_hoop_Pa, surr_mean[:, 0]
            )
            # Calibrated epistemic uncertainty sigma_Pa
            raw_rel_std = np.clip(surr_std[:, 0] / np.maximum(1.0, surr_mean[:, 0]), 0.015, 0.35)
            sigma_Pa = s_vm_pred_Pa * (
                self.epistemic_calibration_scale * (0.55 + 0.45 * raw_rel_std)
            )

        # Parametric dry mass (casing + closures + convergent/divergent nozzle)
        cyl_vol = math.pi * (r_outer * r_outer - r_inner * r_inner) * casing_len
        casing_mass = cyl_vol * self.rho_casing_kg_m3
        closures_mass = math.pi * r_outer * r_outer * (0.022 + 1.5 * t_wall) * self.rho_casing_kg_m3
        r_t = math.sqrt(self.throat_area_m2 / math.pi)
        r_e = r_t * np.sqrt(eps)
        conv_len = np.maximum(5.0e-3, (r_inner - r_t) / np.tan(theta_conv))
        div_len = np.maximum(8.0e-3, (r_e - r_t) / math.tan(DEFAULT_DIVERGENCE_HALF_ANGLE_RAD))
        nozzle_mass = (
            1770.0
            * math.pi
            * ((r_inner * r_inner - r_t * r_t) * 0.55 * conv_len + (r_e + r_t) * 0.0045 * div_len)
        )
        m_dry_kg = casing_mass + closures_mass + nozzle_mass
        m_total_kg = m_prop_kg + m_dry_kg
        pmf = m_prop_kg / m_total_kg

        # Objectives & mission KPIs
        pe_over_pa = (pe_over_pc * np.maximum(AMBIENT_PRESSURE_PA, 0.92 * pc_max_Pa)) / (
            AMBIENT_PRESSURE_PA
        )
        sep_risk_arr = pe_over_pa < 0.40

        g_stress = ((s_vm_pred_Pa + 2.0 * sigma_Pa) - self.allowable_stress_Pa) / (
            self.allowable_stress_Pa
        )
        g_pc = (pc_max_Pa - pc_design) / pc_design
        g_od = (outer_diameter - req.max_outer_diameter_m) / req.max_outer_diameter_m

        if self.mission_target is not None:
            mt = self.mission_target
            af = mt.airframe
            af_mass = max(0.5, float(af.airframe_mass_kg))
            eff_cal = np.maximum(float(af.caliber_m), outer_diameter + 1.0e-3)
            m_liftoff = m_total_kg + af_mass
            m_burnout = m_dry_kg + af_mass
            f_avg_est = cand_impulse_Ns / req.burn_time_s
            a_rail = np.maximum(0.5, (f_avg_est / m_liftoff) - STANDARD_GRAVITY_M_S2)
            v_rail_est = np.sqrt(2.0 * a_rail * max(0.5, float(af.rail_length_m)))

            v_eff = isp_s * STANDARD_GRAVITY_M_S2
            dv_ideal = v_eff * np.log(m_liftoff / np.maximum(0.2, m_burnout))
            v_bo = np.maximum(
                10.0, dv_ideal - STANDARD_GRAVITY_M_S2 * req.burn_time_s - 0.14 * dv_ideal
            )
            h_bo = 0.5 * v_bo * req.burn_time_s
            cd_area_over_m = (
                float(af.base_power_off_cd) * 0.25 * math.pi * eff_cal * eff_cal
            ) / np.maximum(0.5, m_burnout)
            k_drag = 0.5 * 1.15 * cd_area_over_m
            apogee_est = h_bo + np.log(
                1.0 + (k_drag * v_bo * v_bo) / STANDARD_GRAVITY_M_S2
            ) / np.maximum(1.0e-6, 2.0 * k_drag)

            apogee_err = np.abs(apogee_est - mt.target_apogee_m) / max(10.0, mt.target_apogee_m)
            f_min = np.column_stack((-pmf, apogee_err))
            g_rail = (mt.min_rail_exit_velocity_m_s - v_rail_est) / max(
                1.0, mt.min_rail_exit_velocity_m_s
            )
            g_sep = (
                (0.40 - pe_over_pa) / 0.40
                if mt.require_zero_flow_separation
                else np.full(b_size, -1.0, dtype=np.float64)
            )
            g_ieq = np.column_stack((g_stress, g_pc, g_od, g_rail, g_sep))
        else:
            v_rail_est = None
            apogee_est = None
            f_min = np.column_stack((-pmf, -isp_s))
            g_ieq = np.column_stack((g_stress, g_pc, g_od))

        batch_cands: list[CandidateArchitecture] = []
        for i in range(b_size):
            feas = bool(np.all(g_ieq[i] <= 1.0e-9))
            cand = CandidateArchitecture(
                t_wall_m=float(t_wall[i]),
                d_core_m=float(d_core[i]),
                n_seg=int(n_seg_int[i]),
                epsilon=float(eps[i]),
                theta_conv_rad=float(theta_conv[i]),
                r_fillet_m=float(r_fillet[i]),
                propellant_mass_fraction=float(pmf[i]),
                specific_impulse_s=float(isp_s[i]),
                propellant_mass_kg=float(m_prop_kg[i]),
                dry_mass_kg=float(m_dry_kg[i]),
                total_mass_kg=float(m_total_kg[i]),
                total_impulse_Ns=float(cand_impulse_Ns[i]),
                max_Pc_Pa=float(pc_max_Pa[i]),
                outer_diameter_m=float(outer_diameter[i]),
                S_vm_predicted_Pa=float(s_vm_pred_Pa[i]),
                sigma_uncertainty_Pa=float(sigma_Pa[i]),
                allowable_stress_Pa=self.allowable_stress_Pa,
                is_feasible=feas,
                predicted_apogee_m=float(apogee_est[i]) if apogee_est is not None else None,
                predicted_rail_exit_velocity_m_s=(
                    float(v_rail_est[i]) if v_rail_est is not None else None
                ),
                flow_separation_risk=bool(sep_risk_arr[i]),
            )
            batch_cands.append(cand)
        self.evaluated_candidates.extend(batch_cands)
        return f_min, g_ieq, batch_cands

    def _evaluate(
        self,
        x: FloatArray,
        out: dict[str, object],
        *_args: object,
        **_kwargs: object,
    ) -> None:
        f_min, g_ieq, _ = self.evaluate_decision_matrix(np.asarray(x, dtype=np.float64))
        out["F"] = f_min
        out["G"] = g_ieq


# --------------------------------------------------------------------------- #
# Convert CandidateArchitecture -> Solved EngineState & Run Truth Verification
# --------------------------------------------------------------------------- #
def _candidate_to_engine_state(
    candidate: CandidateArchitecture,
    requirements: DesignRequirements,
    *,
    throat_area_m2: float,
    r_inner_m: float,
    wall_temperature_K: float,
    propellant_db_path: str | os.PathLike[str] | None,
) -> EngineState:
    prop_db = get_propellant_props(requirements.propellant_id, db_path=propellant_db_path)
    mat_db = get_material_props(
        requirements.casing_material_id, wall_temperature_K, db_path=propellant_db_path
    )

    r_o = r_inner_m - DEFAULT_THERMAL_LINER_THICKNESS_M
    r_i0 = 0.5 * candidate.d_core_m
    v_prop = candidate.propellant_mass_kg / prop_db.density_kg_m3
    total_grain_len = v_prop / (math.pi * (r_o * r_o - r_i0 * r_i0))
    seg_len = total_grain_len / candidate.n_seg

    grain = GrainGeometry(
        outer_diameter_m=2.0 * r_o,
        core_diameter_m=candidate.d_core_m,
        segment_length_m=seg_len,
        segment_count=candidate.n_seg,
        outer_surface_inhibited=True,
    )

    d_throat = 2.0 * math.sqrt(throat_area_m2 / math.pi)
    d_exit = d_throat * math.sqrt(candidate.epsilon)
    theta_conv_deg = math.degrees(candidate.theta_conv_rad)
    throat_fillet_factor = float(np.clip(0.9 + 0.4 * (candidate.r_fillet_m / 1.0e-3), 0.8, 2.2))
    nozzle = NozzleGeometry(
        throat_diameter_m=d_throat,
        exit_diameter_m=d_exit,
        convergence_half_angle_rad=candidate.theta_conv_rad,
        divergence_half_angle_rad=DEFAULT_DIVERGENCE_HALF_ANGLE_RAD,
        throat_fillet_factor=throat_fillet_factor,
    )

    casing = CasingGeometry(
        inner_diameter_m=2.0 * r_inner_m,
        wall_thickness_m=candidate.t_wall_m,
        length_m=total_grain_len * 1.12,
    )

    avg_pc = min(candidate.max_Pc_Pa, 0.94 * candidate.max_Pc_Pa)
    ballistics = BallisticsResult(
        max_chamber_pressure_Pa=candidate.max_Pc_Pa,
        avg_chamber_pressure_Pa=avg_pc,
        avg_thrust_N=candidate.total_impulse_Ns / requirements.burn_time_s,
        total_impulse_Ns=candidate.total_impulse_Ns,
        burn_time_s=requirements.burn_time_s,
        specific_impulse_s=candidate.specific_impulse_s,
        peak_mass_flow_kg_s=(candidate.max_Pc_Pa * throat_area_m2) / prop_db.c_star_delivered_m_s,
        initial_kn=(2.0 * math.pi * r_i0 * total_grain_len) / throat_area_m2,
    )

    hoop_barlow = (candidate.max_Pc_Pa * r_inner_m) / candidate.t_wall_m
    margin = (
        mat_db.yield_strength_Pa / (requirements.safety_factor * candidate.S_vm_predicted_Pa)
    ) - 1.0
    structural = StructuralResult(
        governing_pressure_Pa=candidate.max_Pc_Pa,
        wall_temperature_K=wall_temperature_K,
        hoop_stress_Pa=hoop_barlow,
        axial_stress_Pa=0.5 * hoop_barlow,
        von_mises_stress_Pa=candidate.S_vm_predicted_Pa,
        allowable_stress_Pa=mat_db.yield_strength_Pa,
        burst_pressure_Pa=(mat_db.ultimate_strength_Pa * candidate.t_wall_m) / r_inner_m,
        margin_of_safety=margin,
    )

    prop_state = PropellantState(
        propellant_id=prop_db.propellant_id,
        density_kg_m3=prop_db.density_kg_m3,
        burn_rate_coeff_a=prop_db.burn_rate_coeff_a,
        pressure_exponent_n=prop_db.pressure_exponent_n,
        c_star_m_s=prop_db.c_star_delivered_m_s,
        gamma=prop_db.gamma,
        flame_temp_K=prop_db.flame_temp_K,
        molar_mass_kg_mol=prop_db.molar_mass_kg_mol,
        eta_c_star=prop_db.eta_c_star,
        eta_nozzle=prop_db.eta_nozzle,
    )

    return EngineState(
        requirements=requirements,
        propellant=prop_state,
        grain=grain,
        nozzle=nozzle,
        casing=casing,
        ballistics=ballistics,
        structural=structural,
        mass=MassBudget(
            propellant_mass_kg=candidate.propellant_mass_kg,
            casing_mass_kg=0.58 * candidate.dry_mass_kg,
            nozzle_mass_kg=0.18 * candidate.dry_mass_kg,
            closures_mass_kg=0.24 * candidate.dry_mass_kg,
        ),
        theta_conv=theta_conv_deg,
        r_fillet=throat_fillet_factor,
        converged=candidate.is_feasible,
    )


def _select_pareto_and_exploration_finalists(
    all_candidates: list[CandidateArchitecture],
    *,
    num_pareto: int = 3,
    mission_target: MissionTarget | None = None,
) -> tuple[list[CandidateArchitecture], CandidateArchitecture]:
    """Select the top 3 Pareto-optimal candidates + 1 high-uncertainty exploration candidate."""
    feasible = [c for c in all_candidates if c.is_feasible]
    if not feasible:
        # Fallback to least-violating candidates if none strictly feasible
        feasible = sorted(
            all_candidates,
            key=lambda c: max(
                0.0,
                (c.robust_stress_upper_bound_Pa - c.allowable_stress_Pa) / c.allowable_stress_Pa,
            ),
        )[: max(10, num_pareto + 2)]

    # Non-dominated Pareto front on objectives
    pareto_front: list[CandidateArchitecture] = []
    for c in feasible:
        dominated = False
        for other in feasible:
            if other is c:
                continue
            if (
                mission_target is not None
                and c.predicted_apogee_m is not None
                and other.predicted_apogee_m is not None
            ):
                c_err = abs(c.predicted_apogee_m - mission_target.target_apogee_m)
                o_err = abs(other.predicted_apogee_m - mission_target.target_apogee_m)
                if (
                    other.propellant_mass_fraction >= c.propellant_mass_fraction
                    and o_err <= c_err
                    and (
                        other.propellant_mass_fraction > c.propellant_mass_fraction or o_err < c_err
                    )
                ):
                    dominated = True
                    break
            elif (
                other.propellant_mass_fraction >= c.propellant_mass_fraction
                and other.specific_impulse_s >= c.specific_impulse_s
                and (
                    other.propellant_mass_fraction > c.propellant_mass_fraction
                    or other.specific_impulse_s > c.specific_impulse_s
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto_front.append(c)

    # Sort Pareto front descending by PMF (or apogee accuracy when targeting a mission)
    def _rank_key(c: CandidateArchitecture) -> tuple[float, float]:
        if mission_target is not None and c.predicted_apogee_m is not None:
            return (
                -abs(c.predicted_apogee_m - mission_target.target_apogee_m),
                c.propellant_mass_fraction,
            )
        return (c.propellant_mass_fraction, c.specific_impulse_s)

    ranked_pool = sorted(
        pareto_front if len(pareto_front) >= num_pareto else feasible,
        key=_rank_key,
        reverse=True,
    )
    selected_pareto: list[CandidateArchitecture] = []
    for cand in ranked_pool:
        if len(selected_pareto) >= num_pareto:
            break
        if all(abs(cand.t_wall_m - s.t_wall_m) > 2.0e-5 for s in selected_pareto):
            selected_pareto.append(replace(cand, role="pareto"))
    while len(selected_pareto) < num_pareto and ranked_pool:
        cand = ranked_pool[min(len(selected_pareto), len(ranked_pool) - 1)]
        selected_pareto.append(replace(cand, role="pareto"))

    # Active-learning exploration candidate: highest epistemic uncertainty sigma
    # among thinner-wall / high-mass-fraction candidates that satisfy nominal stress
    explorer_pool = [
        c
        for c in all_candidates
        if c.S_vm_predicted_Pa <= 0.98 * c.allowable_stress_Pa
        and c.max_Pc_Pa <= c.max_Pc_Pa * 1.0  # finite
    ]
    if not explorer_pool:
        explorer_pool = all_candidates
    explorer_raw = max(
        explorer_pool,
        key=lambda c: (c.sigma_uncertainty_Pa, c.propellant_mass_fraction),
    )
    explorer = replace(explorer_raw, role="exploration")
    return selected_pareto, explorer


def adjust_solid_grain_for_acoustics(
    *,
    d_core_m: float,
    d_outer_m: float,
    throat_area_m2: float,
    segment_length_m: float,
    segment_count: int,
    a_gas_m_s: float,
    target_band_low_Hz: float,
    target_band_peak_Hz: float,
    target_band_high_Hz: float,
) -> dict[str, float | int]:
    """Shift solid BATES grain port-to-throat ``A_p/A_t`` and segment spacing away from screech.

    Searches feasible port core diameters (maintaining ``A_p/A_t`` within safe non-erosive
    bounds and sufficient web thickness), integer segment counts, and inhibitor-gap spacing to
    maximize frequency separation of ``1L`` and ``1T`` away from the propellant pressure-coupled
    response band ``[target_band_low_Hz, target_band_high_Hz]``.
    """
    a_t = max(1.0e-7, float(throat_area_m2))
    orig_ap = 0.25 * math.pi * float(d_core_m) * float(d_core_m)
    orig_ap_at = orig_ap / a_t

    total_grain_len = max(0.05, float(segment_length_m) * max(1, int(segment_count)))
    d_min = max(0.008, math.sqrt((4.0 * 1.8 * a_t) / math.pi), 0.72 * float(d_core_m))
    d_max = min(0.78 * float(d_outer_m), max(d_min + 0.004, 1.38 * float(d_core_m)))

    def _mode_margin(freq_hz: float, *, longitudinal: bool) -> float:
        factor = 1.06 if longitudinal else 1.00
        if target_band_low_Hz <= freq_hz <= target_band_high_Hz:
            half_bw = max(1.0, 0.5 * (target_band_high_Hz - target_band_low_Hz))
            offset = abs(freq_hz - target_band_peak_Hz) / half_bw
            return min(5.0, (0.72 + 0.42 * offset) * factor)
        dist = min(abs(freq_hz - target_band_low_Hz), abs(freq_hz - target_band_high_Hz))
        return min(5.0, (1.18 + 1.85 * (dist / max(1.0, target_band_peak_Hz))) * factor)

    best_score = -1.0
    best_cfg: dict[str, float | int] = {
        "original_ap_at": orig_ap_at,
        "adjusted_ap_at": orig_ap_at,
        "adjusted_d_core_m": float(d_core_m),
        "adjusted_segment_count": int(segment_count),
        "adjusted_segment_spacing_m": 0.004,
        "shifted_1l_Hz": a_gas_m_s / (2.0 * total_grain_len),
        "shifted_1t_Hz": (a_gas_m_s / (2.0 * math.pi)) * (1.84118378 / max(1e-4, 0.5 * d_core_m)),
        "post_margin": 0.0,
    }

    n_min = max(1, int(segment_count) - 1)
    n_max = min(7, int(segment_count) + 3)
    d_grid = np.linspace(d_min, d_max, 25, dtype=np.float64)
    spacing_grid = (0.002, 0.004, 0.007, 0.010, 0.014)

    for d_cand_val in d_grid:
        d_cand = float(d_cand_val)
        ap_cand = 0.25 * math.pi * d_cand * d_cand
        ap_at_cand = ap_cand / a_t
        if ap_at_cand < 1.6 or ap_at_cand > 12.0:
            continue
        f_1t = (a_gas_m_s / (2.0 * math.pi)) * (1.84118378 / (0.5 * d_cand))
        m_1t = _mode_margin(f_1t, longitudinal=False)

        for n_cand in range(n_min, n_max + 1):
            for sp_cand in spacing_grid:
                # Preserve burn volume approximately while shifting effective acoustic length
                l_eff = total_grain_len * (
                    float(d_outer_m**2 - d_core_m**2) / max(1.0e-6, d_outer_m**2 - d_cand**2)
                )
                l_eff += max(0, n_cand - 1) * sp_cand
                l_eff = max(0.05, l_eff)
                f_1l = a_gas_m_s / (2.0 * l_eff)
                m_1l = _mode_margin(f_1l, longitudinal=True)
                min_m = min(m_1l, m_1t)
                # Prefer high acoustic margin with gentle perturbation from original A_p/A_t
                penalty = 0.03 * abs(ap_at_cand - orig_ap_at) / max(1.0, orig_ap_at)
                score = min_m - penalty
                if score > best_score:
                    best_score = score
                    best_cfg = {
                        "original_ap_at": orig_ap_at,
                        "adjusted_ap_at": ap_at_cand,
                        "adjusted_d_core_m": d_cand,
                        "adjusted_segment_count": int(n_cand),
                        "adjusted_segment_spacing_m": float(sp_cand),
                        "shifted_1l_Hz": f_1l,
                        "shifted_1t_Hz": f_1t,
                        "post_margin": min_m,
                    }

    return best_cfg


# --------------------------------------------------------------------------- #
# Top-Level Multi-Objective Architecture Optimizer
# --------------------------------------------------------------------------- #
def optimize_engine_architecture(
    requirements: DesignRequirements,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_OPTIMIZER_OUTPUT_DIR,
    pop_size: int = 110,
    n_generations: int = 20,
    surrogate: PolecatPhysicsSurrogate | None = None,
    mission_target: MissionTarget | None = None,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    seed: int = 42,
    enforce_acoustic_stability: bool = False,
    pure_analytical_symbolic_mode: bool = False,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> OptimizationCycleResult:
    """Execute a warm-started NSGA-II surrogate search + 3D CAD/FEA truth verification cycle."""
    t_start = time.perf_counter()
    if pop_size * n_generations < 2000:
        raise ValueError(
            "pop_size * n_generations must be >= 2000 candidates per cycle, "
            f"got {pop_size * n_generations}"
        )

    mem_path = resolve_memory_db_path(db_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Query design_store for historical converged neighbors in requirement space
    nearest_matches = query_nearest_designs(
        requirements,
        k=5,
        metric="euclidean",
        same_casing_material_only=True,
        wall_temperature_K=wall_temperature_K,
        db_path=mem_path,
        propellant_db_path=propellant_db_path,
    )
    close_matches = [m for m in nearest_matches if m.distance < 0.25]
    warm_started = len(close_matches) > 0

    if warm_started:
        priors = compute_warm_start_priors(close_matches)
        # Apply learned 3D FEA stress concentration multiplier K_stress_actual
        learned_k_stress = float(np.clip(priors.weighted_K_stress_actual, 0.85, 1.45))
        # Epistemic uncertainty shrinks as nearby verified truth runs accumulate
        epistemic_scale = max(
            0.025,
            _COLD_START_EPISTEMIC_SIGMA_FRACTION / (1.0 + 1.15 * len(close_matches)),
        )
    else:
        priors = None
        learned_k_stress = _CONSERVATIVE_COLD_START_K_STRESS
        epistemic_scale = _COLD_START_EPISTEMIC_SIGMA_FRACTION

    # 2. Load active symbolic empirical laws & optionally PolecatPhysicsSurrogate
    from polecat_rt.reasoning.empirical_law_learner import load_active_empirical_laws

    empirical_laws = load_active_empirical_laws(mem_path)
    if pure_analytical_symbolic_mode:
        active_surrogate: PolecatPhysicsSurrogate | None = None
    elif surrogate is not None:
        active_surrogate = surrogate
    else:
        existing_runs = list_design_runs(db_path=mem_path)
        if len(existing_runs) < 8:
            generate_synthetic_fea_runs(
                10,
                seed=seed + 500,
                db_path=mem_path,
                propellant_db_path=propellant_db_path,
            )
            existing_runs = list_design_runs(db_path=mem_path)
        active_surrogate, _ = train_surrogate_model(
            existing_runs,
            epochs=80,
            seed=seed,
            wall_temperature_K=wall_temperature_K,
            propellant_db_path=propellant_db_path,
        )

    # 3. Baseline 1D reference sizing to establish feasible decision variable bounds
    prop_db = get_propellant_props(requirements.propellant_id, db_path=propellant_db_path)
    cas_mat = get_material_props(
        requirements.casing_material_id, wall_temperature_K, db_path=propellant_db_path
    )
    noz_mat = get_material_props(
        requirements.nozzle_material_id, wall_temperature_K, db_path=propellant_db_path
    )

    nozzle_nom = size_nozzle(
        design_chamber_pressure_Pa=requirements.design_chamber_pressure_Pa,
        target_avg_thrust_N=requirements.target_avg_thrust_N,
        gamma=prop_db.gamma,
        c_star_ideal_m_s=prop_db.c_star_ideal_m_s,
        eta_c_star=prop_db.eta_c_star,
        eta_nozzle=prop_db.eta_nozzle,
        ambient_pressure_Pa=AMBIENT_PRESSURE_PA,
    )

    # Fixed internal bore radius leaving room for wall thickness adjustments inside max OD
    sigma_y = cas_mat.yield_strength_Pa
    t_barlow_ref = (
        requirements.design_chamber_pressure_Pa
        * (0.44 * requirements.max_outer_diameter_m)
        * requirements.safety_factor
    ) / sigma_y
    t_max_allow = max(3.2e-3, 2.6 * t_barlow_ref)
    r_inner_fixed = 0.5 * requirements.max_outer_diameter_m - t_max_allow

    r_o_grain = r_inner_fixed - DEFAULT_THERMAL_LINER_THICKNESS_M
    r_dot_nom = prop_db.burn_rate_coeff_a * math.pow(
        requirements.design_chamber_pressure_Pa, prop_db.pressure_exponent_n
    )
    w_nom = r_dot_nom * requirements.burn_time_s
    d_core_nom = 2.0 * max(3.0e-3, r_o_grain - w_nom)

    # Decision bounds: [t_wall_m, d_core_m, n_seg, epsilon, theta_conv_rad, r_fillet_m]
    xl = np.array(
        [
            max(0.85e-3, 0.85 * t_barlow_ref),
            max(4.0e-3, 0.90 * d_core_nom),
            2.0,
            max(2.5, 0.75 * nozzle_nom.expansion_ratio),
            math.radians(28.0),
            0.4e-3,
        ],
        dtype=np.float64,
    )
    xu = np.array(
        [
            t_max_allow,
            min(2.0 * r_o_grain - 6.0e-3, 1.01 * d_core_nom),
            5.0,
            1.35 * nozzle_nom.expansion_ratio,
            math.radians(50.0),
            2.4e-3,
        ],
        dtype=np.float64,
    )

    problem = _MotorArchitectureProblem(
        requirements=requirements,
        surrogate=active_surrogate,
        learned_K_stress=learned_k_stress,
        epistemic_calibration_scale=epistemic_scale,
        xl=xl,
        xu=xu,
        throat_area_m2=nozzle_nom.A_t,
        r_inner_fixed_m=r_inner_fixed,
        sigma_y_Pa=sigma_y,
        e_mod_Pa=cas_mat.youngs_modulus_Pa,
        rho_casing_kg_m3=cas_mat.density_kg_m3,
        k_nozzle_W_mK=noz_mat.thermal_conductivity_W_mK,
        rho_prop_kg_m3=prop_db.density_kg_m3,
        a_burn=prop_db.burn_rate_coeff_a,
        n_burn=prop_db.pressure_exponent_n,
        gamma=prop_db.gamma,
        c_star_actual_m_s=nozzle_nom.c_star_actual_m_s,
        eta_nozzle=prop_db.eta_nozzle,
        mission_target=mission_target,
        empirical_laws=empirical_laws,
    )

    # 4. Build initial population (warm-started around nearest historical winners if available)
    rng = np.random.default_rng(seed)
    init_pop = rng.uniform(xl, xu, size=(pop_size, 6))
    if warm_started and priors is not None:
        t_seed = float(
            np.clip(
                r_inner_fixed * priors.weighted_t_wall_over_r_inner,
                xl[0],
                xu[0],
            )
        )
        # Also include points exploring the thinner learned-K_stress wall frontier
        t_learned_opt = float(
            np.clip(
                1.08 * learned_k_stress * t_barlow_ref,
                xl[0],
                xu[0],
            )
        )
        n_seeded = min(pop_size // 2, 40)
        for i in range(n_seeded):
            base_t = t_learned_opt if (i % 2 == 0) else t_seed
            init_pop[i, 0] = float(np.clip(base_t * rng.uniform(0.92, 1.06), xl[0], xu[0]))
            init_pop[i, 1] = float(np.clip(d_core_nom * rng.uniform(0.95, 1.00), xl[1], xu[1]))
            init_pop[i, 2] = float(rng.integers(2, 5))
            init_pop[i, 3] = float(
                np.clip(
                    nozzle_nom.expansion_ratio * rng.uniform(0.96, 1.08),
                    xl[3],
                    xu[3],
                )
            )
            init_pop[i, 4] = float(
                np.clip(math.radians(38.0) * rng.uniform(0.90, 1.10), xl[4], xu[4])
            )
            init_pop[i, 5] = float(np.clip(rng.uniform(1.6e-3, 2.35e-3), xl[5], xu[5]))

    algorithm = NSGA2(pop_size=pop_size, sampling=init_pop)
    minimize(
        problem,
        algorithm,
        termination=get_termination("n_gen", n_generations),
        seed=seed,
        verbose=False,
    )

    total_evaluated = len(problem.evaluated_candidates)
    pareto_cands, explorer_cand = _select_pareto_and_exploration_finalists(
        problem.evaluated_candidates,
        num_pareto=3,
        mission_target=mission_target,
    )

    # 5. Surrogate-to-Truth Verification Gate: run build123d CAD + Gmsh/CalculiX 3D FEA
    # on the 3 Pareto finalists + 1 high-uncertainty exploration candidate
    parent_id = close_matches[0].record.run_id if close_matches else None
    verified_pareto: list[VerifiedFinalist] = []
    verified_explorer: VerifiedFinalist | None = None

    finalist_queue = [*pareto_cands, explorer_cand]
    for idx, cand in enumerate(finalist_queue):
        cand_state = _candidate_to_engine_state(
            cand,
            requirements,
            throat_area_m2=nozzle_nom.A_t,
            r_inner_m=r_inner_fixed,
            wall_temperature_K=wall_temperature_K,
            propellant_db_path=propellant_db_path,
        )
        gate_dir = out_dir / f"truth_gate_{idx:02d}_{cand.role}"
        cad_res, _mesh_res, fea_res = verify_structure_fea(
            cand_state,
            output_dir=gate_dir,
            wall_temperature_K=wall_temperature_K,
            mesh_size_from_curvature=16,
            mesh_size_min_mm=2.2,
            mesh_size_max_mm=12.0,
            use_empirical_laws=True,
            memory_db_path=mem_path,
            db_path=propellant_db_path,
        )

        truth_state = cad_res.state
        assert truth_state.casing is not None
        assert truth_state.structural is not None
        assert truth_state.mass is not None

        barlow_actual = (
            cand.max_Pc_Pa * (0.5 * truth_state.casing.inner_diameter_m)
        ) / truth_state.casing.wall_thickness_m
        k_stress_truth = fea_res.S_vm_max_Pa / max(1.0, barlow_actual)

        # Update structural & mass sub-states with actual CAD + CalculiX FEA truth values
        truth_struct = StructuralResult(
            governing_pressure_Pa=cand.max_Pc_Pa,
            wall_temperature_K=wall_temperature_K,
            hoop_stress_Pa=barlow_actual,
            axial_stress_Pa=0.5 * barlow_actual,
            von_mises_stress_Pa=fea_res.S_vm_max_Pa,
            allowable_stress_Pa=fea_res.yield_strength_Pa,
            burst_pressure_Pa=truth_state.structural.burst_pressure_Pa,
            margin_of_safety=fea_res.margin_of_safety,
        )
        truth_mass = MassBudget(
            propellant_mass_kg=cand.propellant_mass_kg,
            casing_mass_kg=cad_res.casing.mass_kg,
            nozzle_mass_kg=cad_res.nozzle.mass_kg,
            closures_mass_kg=cad_res.forward_bulkhead.mass_kg + cad_res.aft_ring.mass_kg,
        )
        truth_state = truth_state.with_log(
            "truth_verification_gate",
            (
                f"role={cand.role}: t_wall={cand.t_wall_m * 1e3:.2f} mm, "
                f"S_vm_actual={fea_res.S_vm_max_Pa * 1e-6:.2f} MPa, "
                f"K_stress={k_stress_truth:.3f}, dry_mass={cad_res.total_dry_mass_kg:.3f} kg, "
                f"PMF={truth_mass.propellant_mass_fraction:.4f}"
            ),
            structural=truth_struct,
            mass=truth_mass,
            converged=fea_res.converged,
        )

        rec = record_design_run(
            truth_state,
            fea_result=fea_res,
            status=fea_res.status,
            parent_run_id=parent_id,
            fea_iterations=1,
            wall_clock_s=time.perf_counter() - t_start,
            db_path=mem_path,
            propellant_db_path=propellant_db_path,
        )

        mission_res: FlightMissionResult | None = None
        if mission_target is not None:
            mission_res = simulate_flight_mission(
                truth_state,
                cad_result=cad_res,
                airframe=mission_target.airframe,
                output_dir=gate_dir / "mission",
                db_path=propellant_db_path,
            )

        vf = VerifiedFinalist(
            candidate=cand,
            state=truth_state,
            record=rec,
            S_vm_actual_Pa=fea_res.S_vm_max_Pa,
            max_radial_deflection_m=fea_res.max_radial_deflection_m,
            dry_mass_actual_kg=cad_res.total_dry_mass_kg,
            propellant_mass_actual_kg=cand.propellant_mass_kg,
            propellant_mass_fraction_actual=truth_mass.propellant_mass_fraction,
            specific_impulse_actual_s=cand.specific_impulse_s,
            K_stress_actual=k_stress_truth,
            fea_passed=fea_res.converged,
            mission_result=mission_res,
        )
        if cand.role == "exploration":
            verified_explorer = vf
        else:
            verified_pareto.append(vf)

    assert verified_explorer is not None
    passing_pareto = [v for v in verified_pareto if v.fea_passed]
    if mission_target is not None:
        mission_pool = [
            v
            for v in passing_pareto
            if v.mission_result is not None
            and v.mission_result.rail_exit_velocity_m_s >= mission_target.min_rail_exit_velocity_m_s
            and (
                not mission_target.require_zero_flow_separation
                or not v.candidate.flow_separation_risk
            )
        ]
        if mission_pool:
            best_winner = min(
                mission_pool,
                key=lambda v: abs(
                    (v.mission_result.apogee_m if v.mission_result else 0.0)
                    - mission_target.target_apogee_m
                ),
            )
        elif passing_pareto:
            best_winner = min(
                passing_pareto,
                key=lambda v: abs(
                    (v.mission_result.apogee_m if v.mission_result else 0.0)
                    - mission_target.target_apogee_m
                ),
            )
        elif verified_explorer.fea_passed:
            best_winner = verified_explorer
        else:
            best_winner = min(verified_pareto, key=lambda v: v.S_vm_actual_Pa)
    elif passing_pareto:
        best_winner = max(
            passing_pareto,
            key=lambda v: (
                v.propellant_mass_fraction_actual,
                v.specific_impulse_actual_s,
            ),
        )
    elif verified_explorer.fea_passed:
        best_winner = verified_explorer
    else:
        best_winner = min(verified_pareto, key=lambda v: v.S_vm_actual_Pa)

    if enforce_acoustic_stability:
        from polecat_rt.solvers.combustion_stability import analyze_combustion_stability

        _ = analyze_combustion_stability(
            best_winner.state,
            run_id=best_winner.record.run_id,
            auto_damp=True,
            memory_db_path=mem_path,
            db_path=propellant_db_path,
        )

    best_cfd: NozzleCFDResult | None = None
    if mission_target is not None and mission_target.run_su2_cfd_on_winner:
        best_cfd = run_nozzle_cfd(
            best_winner.state,
            output_dir=out_dir / "winner_cfd",
            db_path=propellant_db_path,
        )
        updated_rec = update_run_cfd_metrics(
            best_winner.record.run_id,
            best_cfd,
            db_path=mem_path,
        )
        best_winner = replace(best_winner, record=updated_rec, cfd_result=best_cfd)

    # Fine-tune surrogate on the newly verified truth runs (unless in Pure Analytical Mode)
    updated_surrogate: PolecatPhysicsSurrogate | None = None
    if not pure_analytical_symbolic_mode and active_surrogate is not None:
        updated_runs = list_design_runs(db_path=mem_path)
        updated_surrogate, _ = train_surrogate_model(
            updated_runs,
            base_model=active_surrogate,
            epochs=60,
            seed=seed + 17,
            wall_temperature_K=wall_temperature_K,
            propellant_db_path=propellant_db_path,
        )

    return OptimizationCycleResult(
        best_verified=best_winner,
        pareto_finalists=tuple(verified_pareto),
        exploration_finalist=verified_explorer,
        pareto_front_candidates=tuple(pareto_cands),
        total_candidates_evaluated=total_evaluated,
        warm_started=warm_started,
        warm_start_priors=priors,
        learned_K_stress=learned_k_stress,
        surrogate=updated_surrogate,
        wall_clock_s=time.perf_counter() - t_start,
        mission_target=mission_target,
        best_mission_result=best_winner.mission_result,
        best_cfd_result=best_cfd,
        solver_mode=(
            "PURE_ANALYTICAL_SYMBOLIC" if pure_analytical_symbolic_mode else "SURROGATE_HYBRID"
        ),
    )
