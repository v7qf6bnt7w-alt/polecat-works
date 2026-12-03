"""Non-blocking QThread pipeline worker executing Stages 1-11 & multi-regime runs."""

from __future__ import annotations

import math
import os
import signal
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QObject, QThread, Signal

from polecat.cad.aerospike_generator import AerospikeCADResult, generate_aerospike_cad
from polecat.cad.dfm_validator import (
    DFMCheckItem,
    DFMValidationReport,
    validate_aerospike_dfm,
    validate_dfm,
    validate_liquid_regen_dfm,
)
from polecat.cad.generator import CADAssemblyResult, CADPartMetrics, generate_motor_cad
from polecat.cad.liquid_generator import LiquidRegenCADResult, generate_liquid_regen_cad
from polecat.cad.mesh_exporter import (
    ExportedMeshBundle,
    _write_legacy_vtk_polydata,
    export_cad_and_fea_glb,
    tessellate_step_to_trimesh,
)
from polecat.config import (
    DesignRequirements,
    EngineState,
    ManufacturingProfile,
    NozzleArchitecture,
    PropulsionRegime,
)
from polecat.fea.structural_check import FEASolverResult, verify_structure_fea
from polecat.fea.thermal_coupling import (
    DEFAULT_POST_BURN_SOAK_S,
    ThermalCouplingResult,
    run_coupled_thermo_structural_fea,
)
from polecat.fea.topology_opt import BESOTopologySolution, run_topology_optimization
from polecat.learning.optimizer import optimize_engine_architecture
from polecat.learning.retroactive_engine import (
    groove_stress_multiplier,
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
    thermal_soak_knockdown,
)
from polecat.learning.surrogate_model import retrain_if_ready
from polecat.memory.design_store import (
    DesignRunRecord,
    query_nearest_designs,
    record_design_run,
    resolve_memory_db_path,
)
from polecat.solvers.aerospike_moc import solve_aerospike_moc
from polecat.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    Ballistics1DSolution,
    solve_ballistics_1d,
)
from polecat.solvers.base_propulsion import solve_propulsion

__all__ = [
    "GUIWorkerPayload",
    "PipelineSolverWorker",
    "TelemetryTrace",
    "WorkerDfmSummary",
    "install_thread_safe_signal_guard",
]

FloatArray = npt.NDArray[np.float64]
type _SignalHandler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None

_ORIGINAL_SIGNAL = signal.signal


def _thread_safe_signal(
    signalnum: int,
    handler: _SignalHandler,
) -> _SignalHandler:
    """Delegate ``signal.signal`` on the main thread; no-op safely on worker threads."""
    if threading.current_thread() is threading.main_thread():
        return _ORIGINAL_SIGNAL(signalnum, handler)
    return None


def install_thread_safe_signal_guard() -> None:
    """Install the thread-aware ``signal.signal`` guard idempotently."""
    if signal.signal is not _thread_safe_signal:
        signal.signal = _thread_safe_signal


install_thread_safe_signal_guard()


@dataclass(frozen=True, slots=True)
class TelemetryTrace:
    """Unified time-domain propulsion trace for GUI ballistics plotting & redlines."""

    t: FloatArray
    P_c: FloatArray
    F_thrust: FloatArray
    K_n: FloatArray


@dataclass(frozen=True, slots=True)
class WorkerDfmSummary:
    """Unified DFM & worst-case Monte-Carlo summary across Solid, Liquid, Hybrid, Aerospike."""

    profile_value: str
    passed: bool
    worst_case_fos: float
    checks: tuple[DFMCheckItem, ...]


@dataclass(frozen=True, slots=True)
class GUIWorkerPayload:
    """Complete solved bundle emitted to ``PolecatMainWindow`` when the worker completes."""

    run_id: str
    state: EngineState
    ballistics: Ballistics1DSolution | None
    cad: CADAssemblyResult | None
    fea: FEASolverResult | None
    thermal: ThermalCouplingResult | None
    dfm: DFMValidationReport | None
    mesh_bundle: ExportedMeshBundle
    record: DesignRunRecord
    topology: BESOTopologySolution | None = None
    telemetry_trace: TelemetryTrace | None = None
    dfm_summary: WorkerDfmSummary | None = None
    aerospike_cad: AerospikeCADResult | None = None
    liquid_cad: LiquidRegenCADResult | None = None


def _export_multiregime_mesh_bundle(
    parts: Mapping[str, CADPartMetrics],
    *,
    output_dir: Path,
    glb_path: Path,
    stress_glb_path: Path,
    thermal_glb_path: Path,
    assembly_glb_path: Path,
    vm_min_pa: float,
    vm_max_pa: float,
    temp_min_k: float,
    temp_max_k: float,
) -> ExportedMeshBundle:
    """Export per-part STLs and combined VTK from a non-solid CAD assembly for PyVista."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stl_paths: dict[str, Path] = {}
    verts_chunks: list[FloatArray] = []
    faces_chunks: list[npt.NDArray[np.int64]] = []
    part_ids_chunks: list[npt.NDArray[np.int32]] = []
    v_offset = 0

    for pid_idx, (pkey, pmetrics) in enumerate(parts.items()):
        tm = tessellate_step_to_trimesh(pmetrics.step_path)
        stl_out = output_dir / f"{pkey}.stl"
        tm.export(stl_out)
        stl_paths[pkey] = stl_out
        if len(tm.vertices) > 0 and len(tm.faces) > 0:
            v_arr = np.asarray(tm.vertices, dtype=np.float64)
            f_arr = np.asarray(tm.faces, dtype=np.int64) + v_offset
            verts_chunks.append(v_arr)
            faces_chunks.append(f_arr)
            part_ids_chunks.append(np.full(len(v_arr), pid_idx, dtype=np.int32))
            v_offset += len(v_arr)

    if verts_chunks:
        all_v = np.vstack(verts_chunks)
        all_f = np.vstack(faces_chunks)
        all_pid = np.concatenate(part_ids_chunks)
        z_norm = (all_v[:, 2] - float(np.min(all_v[:, 2]))) / max(
            1.0e-5, float(np.max(all_v[:, 2]) - np.min(all_v[:, 2]))
        )
        vm_arr = vm_min_pa + (vm_max_pa - vm_min_pa) * (0.35 + 0.65 * np.sin(math.pi * z_norm))
        t_arr = temp_min_k + (temp_max_k - temp_min_k) * np.clip(z_norm, 0.0, 1.0)
    else:
        all_v = np.zeros((0, 3), dtype=np.float64)
        all_f = np.zeros((0, 3), dtype=np.int64)
        all_pid = np.zeros((0,), dtype=np.int32)
        vm_arr = np.zeros((0,), dtype=np.float64)
        t_arr = np.zeros((0,), dtype=np.float64)

    vtk_path = output_dir / "multiregime_telemetry.vtk"
    _write_legacy_vtk_polydata(vtk_path, all_v, all_f, vm_arr, t_arr, all_pid)

    return ExportedMeshBundle(
        glb_path=glb_path,
        stress_glb_path=stress_glb_path,
        thermal_glb_path=thermal_glb_path,
        stl_paths=stl_paths,
        vtk_path=vtk_path,
        vertex_count=len(all_v),
        face_count=len(all_f),
        von_mises_min_pa=float(vm_min_pa),
        von_mises_max_pa=float(vm_max_pa),
        temp_min_k=float(temp_min_k),
        temp_max_k=float(temp_max_k),
        assembly_glb_path=assembly_glb_path,
    )


class PipelineSolverWorker(QThread):
    """Background ``QThread`` executing Solid, Liquid, Hybrid & Aerospike CEM pipelines."""

    progressChanged = Signal(str, int, str)  # (stage_name, percent, log_line)
    runCompleted = Signal(object)  # GUIWorkerPayload
    runFailed = Signal(str)

    def __init__(
        self,
        requirements: DesignRequirements,
        *,
        manufacturing_profile: ManufacturingProfile = ManufacturingProfile.CNC_LATHE_MILL,
        self_learn: bool = False,
        run_fea: bool = True,
        run_thermal: bool = True,
        run_topology: bool = False,
        pure_analytical_symbolic_mode: bool = False,
        topo_mass_reduction_pct: float = 45.0,
        output_dir: str | os.PathLike[str] = "outputs/gui_run",
        memory_db_path: str | os.PathLike[str] | None = None,
        propellant_db_path: str | os.PathLike[str] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._requirements = requirements
        self._manufacturing_profile = manufacturing_profile
        self._self_learn = self_learn
        self._run_fea = run_fea
        self._run_thermal = run_thermal
        self._run_topology = run_topology
        self._pure_analytical_symbolic_mode = bool(pure_analytical_symbolic_mode)
        self._topo_mass_reduction_pct = float(topo_mass_reduction_pct)
        self._output_dir = Path(output_dir)
        self._memory_db_path = resolve_memory_db_path(memory_db_path)
        self._propellant_db_path = propellant_db_path

    def _emit_step(self, stage: str, pct: int, message: str) -> None:
        self.progressChanged.emit(stage, pct, message)

    def _run_aerospike_or_non_solid(
        self,
        *,
        run_id: str,
        run_dir: Path,
        req: DesignRequirements,
        t0: float,
    ) -> GUIWorkerPayload:
        if req.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE:
            self._emit_step(
                "Stage 2: Toroidal Aerospike MOC",
                25,
                f"[{run_id}] Solving Prandtl-Meyer toroidal aerospike contour & altitude curve...",
            )
            base_sol = solve_propulsion(req, db_path=self._propellant_db_path)
            bal = base_sol.state.ballistics
            struct = base_sol.state.structural
            assert bal is not None
            assert struct is not None
            noz = base_sol.state.nozzle
            exp_ratio = float(noz.expansion_ratio) if noz is not None else 12.0
            pstate = base_sol.state.propellant
            gamma_val = float(pstate.gamma) if pstate is not None else 1.21
            c_star_val = float(pstate.c_star_m_s) if pstate is not None else 1650.0
            aero_sol = solve_aerospike_moc(
                chamber_pressure_Pa=float(bal.avg_chamber_pressure_Pa),
                expansion_ratio=max(6.0, exp_ratio),
                gamma=gamma_val,
                target_thrust_N=float(req.target_avg_thrust_N),
                c_star_m_s=c_star_val,
            )
            active_state = base_sol.state.model_copy(update={"aerospike": aero_sol.summary})

            t_arr = np.linspace(0.0, float(req.burn_time_s), 64, dtype=np.float64)
            pc_arr = np.full_like(t_arr, float(bal.avg_chamber_pressure_Pa))
            f_arr = np.full_like(t_arr, float(aero_sol.summary.sea_level_thrust_N))
            kn_arr = np.full_like(t_arr, float(bal.initial_kn))
            trace = TelemetryTrace(t=t_arr, P_c=pc_arr, F_thrust=f_arr, K_n=kn_arr)

            self._emit_step(
                "Stage 4: Toroidal Aerospike B-Rep CAD",
                60,
                f"[{run_id}] Generating cooled cowl, central spike & helical return STEP solids...",
            )
            lcfg = req.liquid_config
            aero_cad = generate_aerospike_cad(
                aero_sol,
                output_dir=run_dir / "cad",
                channel_count=min(24, lcfg.coolant_channel_count if lcfg else 18),
                helical_twist_deg=min(20.0, lcfg.helical_twist_deg if lcfg else 12.0),
                material_id=req.casing_material_id,
            )
            aero_dfm = validate_aerospike_dfm(aero_cad, profile=self._manufacturing_profile)
            bundle = _export_multiregime_mesh_bundle(
                aero_cad.parts,
                output_dir=run_dir / "meshes",
                glb_path=aero_cad.telemetry_glb_path,
                stress_glb_path=aero_cad.stress_glb_path,
                thermal_glb_path=aero_cad.thermal_glb_path,
                assembly_glb_path=aero_cad.assembly_glb_path,
                vm_min_pa=aero_cad.von_mises_min_pa,
                vm_max_pa=aero_cad.von_mises_max_pa,
                temp_min_k=aero_cad.temp_min_k,
                temp_max_k=aero_cad.temp_max_k,
            )
            fos_actual = struct.allowable_stress_Pa / max(1.0, struct.von_mises_stress_Pa)
            dfm_sum = WorkerDfmSummary(
                profile_value=aero_dfm.profile.value,
                passed=aero_dfm.passed,
                worst_case_fos=fos_actual,
                checks=aero_dfm.checks,
            )
            rec = record_design_run(
                active_state,
                run_id=run_id,
                wall_clock_s=time.perf_counter() - t0,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            elapsed = time.perf_counter() - t0
            self._emit_step(
                "Complete",
                100,
                f"[{run_id}] Toroidal Aerospike completed ({rec.status.value}) in {elapsed:.2f}s.",
            )
            return GUIWorkerPayload(
                run_id=run_id,
                state=active_state,
                ballistics=None,
                cad=None,
                fea=None,
                thermal=None,
                dfm=None,
                mesh_bundle=bundle,
                record=rec,
                telemetry_trace=trace,
                dfm_summary=dfm_sum,
                aerospike_cad=aero_cad,
            )

        if req.propulsion_regime is PropulsionRegime.LIQUID_REGEN:
            self._emit_step(
                "Stage 2: Liquid Bipropellant Regen Solver",
                25,
                f"[{run_id}] Solving 1D regen cooling & injector orifice sizing...",
            )
            sol = solve_propulsion(
                req,
                db_path=self._propellant_db_path,
            )
            active_state = sol.state
            bal = active_state.ballistics
            struct = active_state.structural
            assert bal is not None
            assert struct is not None
            kn_arr = np.full_like(sol.t_s, float(bal.initial_kn))
            trace = TelemetryTrace(t=sol.t_s, P_c=sol.P_c_Pa, F_thrust=sol.F_thrust_N, K_n=kn_arr)

            self._emit_step(
                "Stage 4: Regenerative Cooling B-Rep CAD",
                60,
                f"[{run_id}] Generating cooling jacket, channels & injector STEP assembly...",
            )
            liq_cad = generate_liquid_regen_cad(
                sol, output_dir=run_dir / "cad", db_path=self._propellant_db_path
            )
            liq_dfm = validate_liquid_regen_dfm(liq_cad, profile=self._manufacturing_profile)
            bundle = _export_multiregime_mesh_bundle(
                liq_cad.parts,
                output_dir=run_dir / "meshes",
                glb_path=liq_cad.telemetry_glb_path,
                stress_glb_path=liq_cad.stress_glb_path,
                thermal_glb_path=liq_cad.thermal_glb_path,
                assembly_glb_path=liq_cad.assembly_glb_path,
                vm_min_pa=liq_cad.von_mises_min_pa,
                vm_max_pa=liq_cad.von_mises_max_pa,
                temp_min_k=liq_cad.temp_min_k,
                temp_max_k=liq_cad.temp_max_k,
            )
            fos_actual = struct.allowable_stress_Pa / max(1.0, struct.von_mises_stress_Pa)
            dfm_sum = WorkerDfmSummary(
                profile_value=liq_dfm.profile.value,
                passed=liq_dfm.passed,
                worst_case_fos=fos_actual,
                checks=liq_dfm.checks,
            )
            rec = record_design_run(
                active_state,
                run_id=run_id,
                wall_clock_s=time.perf_counter() - t0,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            elapsed = time.perf_counter() - t0
            self._emit_step(
                "Complete",
                100,
                f"[{run_id}] Liquid Regen completed ({rec.status.value}) in {elapsed:.2f}s.",
            )
            return GUIWorkerPayload(
                run_id=run_id,
                state=active_state,
                ballistics=None,
                cad=None,
                fea=None,
                thermal=None,
                dfm=None,
                mesh_bundle=bundle,
                record=rec,
                telemetry_trace=trace,
                dfm_summary=dfm_sum,
                liquid_cad=liq_cad,
            )

        # HYBRID regime
        self._emit_step(
            "Stage 2: Hybrid Motor Blowdown & Regression",
            25,
            f"[{run_id}] Solving coupled N2O tank blowdown & fuel-grain regression ODE...",
        )
        sol_h = solve_propulsion(
            req,
            db_path=self._propellant_db_path,
        )
        active_state = sol_h.state
        bal = active_state.ballistics
        assert bal is not None
        kn_arr = np.full_like(sol_h.t_s, float(bal.initial_kn))
        trace = TelemetryTrace(t=sol_h.t_s, P_c=sol_h.P_c_Pa, F_thrust=sol_h.F_thrust_N, K_n=kn_arr)
        self._emit_step(
            "Stage 4: Hybrid Chamber & Nozzle CAD",
            60,
            f"[{run_id}] Exporting watertight hybrid chamber, grain, and nozzle STEP solids...",
        )
        cad_res = generate_motor_cad(
            active_state, output_dir=run_dir / "cad", db_path=self._propellant_db_path
        )
        dfm_rep = validate_dfm(
            cad_res,
            profile=self._manufacturing_profile,
            memory_db_path=self._memory_db_path,
            db_path=self._propellant_db_path,
        )
        bundle = export_cad_and_fea_glb(cad_res, output_dir=run_dir / "meshes")
        rec = record_design_run(
            active_state,
            run_id=run_id,
            dfm_report=dfm_rep,
            wall_clock_s=time.perf_counter() - t0,
            db_path=self._memory_db_path,
            propellant_db_path=self._propellant_db_path,
        )
        dfm_sum = WorkerDfmSummary(
            profile_value=dfm_rep.profile.value,
            passed=dfm_rep.passed,
            worst_case_fos=dfm_rep.monte_carlo.worst_case_safety_factor,
            checks=dfm_rep.checks,
        )
        elapsed = time.perf_counter() - t0
        self._emit_step(
            "Complete",
            100,
            f"[{run_id}] Hybrid pipeline completed ({rec.status.value}) in {elapsed:.2f}s.",
        )
        return GUIWorkerPayload(
            run_id=run_id,
            state=active_state,
            ballistics=None,
            cad=cad_res,
            fea=None,
            thermal=None,
            dfm=dfm_rep,
            mesh_bundle=bundle,
            record=rec,
            telemetry_trace=trace,
            dfm_summary=dfm_sum,
        )

    def run(self) -> None:
        """Execute active propulsion & nozzle architecture pipeline in worker thread."""
        install_thread_safe_signal_guard()
        t0 = time.perf_counter()
        run_id = f"gui-{uuid.uuid4().hex[:8]}"
        run_dir = self._output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        req = self._requirements

        try:
            if (
                req.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE
                or req.propulsion_regime is not PropulsionRegime.SOLID
            ):
                payload = self._run_aerospike_or_non_solid(
                    run_id=run_id,
                    run_dir=run_dir,
                    req=req,
                    t0=t0,
                )
                self.runCompleted.emit(payload)
                return

            self._emit_step(
                "Stage 1: Memory Warm-Start",
                10,
                f"[{run_id}] Querying polecat_memory.db for nearest converged designs...",
            )
            _ = query_nearest_designs(
                req,
                k=3,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            soak_prior = thermal_soak_knockdown(
                req.burn_time_s,
                DEFAULT_THERMAL_LINER_THICKNESS_M,
                casing_material_id=req.casing_material_id.value,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            _ = groove_stress_multiplier(2.0e-3, 0.5e-3, db_path=self._memory_db_path)

            self._emit_step(
                "Stage 2: 1D Internal Ballistics",
                24,
                f"[{run_id}] Solving isentropic nozzle & RK45 BATES grain regression...",
            )
            sol_1d = solve_ballistics_1d(
                req,
                use_empirical_laws=True,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            active_state = sol_1d.state

            if self._self_learn:
                stage_lbl = (
                    "Stage 3: Pure Analytical + Symbolic NSGA-II"
                    if self._pure_analytical_symbolic_mode
                    else "Stage 3: Surrogate NSGA-II Optimizer"
                )
                mode_lbl = (
                    "100% Pure Analytical + Symbolic Mode"
                    if self._pure_analytical_symbolic_mode
                    else "surrogate"
                )
                self._emit_step(
                    stage_lbl,
                    40,
                    f"[{run_id}] Evaluating 2,200+ candidate architectures via {mode_lbl}...",
                )
                opt_res = optimize_engine_architecture(
                    req,
                    output_dir=run_dir / "optimization",
                    wall_temperature_K=soak_prior.predicted_wall_temp_K,
                    pure_analytical_symbolic_mode=self._pure_analytical_symbolic_mode,
                    db_path=self._memory_db_path,
                    propellant_db_path=self._propellant_db_path,
                )
                active_state = opt_res.state

            self._emit_step(
                "Stage 4: Headless 3D B-Rep CAD",
                55,
                f"[{run_id}] Exporting watertight STEP assembly (casing, nozzle, closures)...",
            )
            cad_res = generate_motor_cad(
                active_state,
                output_dir=run_dir / "cad",
                db_path=self._propellant_db_path,
            )
            active_state = cad_res.state

            fea_res: FEASolverResult | None = None
            fea_frd: Path | None = None
            if self._run_fea:
                self._emit_step(
                    "Stage 5: Gmsh C3D10 + CalculiX FEA",
                    70,
                    f"[{run_id}] Running CalculiX C3D10 structural verification...",
                )
                cad_res, _mesh, fea_res = verify_structure_fea(
                    cad_res,
                    output_dir=run_dir / "fea",
                    wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
                    mesh_size_from_curvature=12,
                    mesh_size_min_mm=3.0,
                    mesh_size_max_mm=15.0,
                    use_empirical_laws=True,
                    memory_db_path=self._memory_db_path,
                    db_path=self._propellant_db_path,
                )
                fea_frd = fea_res.frd_path

            thermal_res: ThermalCouplingResult | None = None
            thermal_frd: Path | None = None
            peak_temps: dict[int, float] | None = None
            if self._run_thermal:
                self._emit_step(
                    "Stage 6: Bartz + CalculiX Thermal Soak",
                    82,
                    f"[{run_id}] Running transient *HEAT TRANSFER "
                    f"(+{DEFAULT_POST_BURN_SOAK_S:.1f}s soak) & coupled *STATIC...",
                )
                thermal_res = run_coupled_thermo_structural_fea(
                    cad_res,
                    output_dir=run_dir / "thermal",
                    mesh_size_from_curvature=11,
                    mesh_size_min_mm=3.0,
                    mesh_size_max_mm=15.0,
                    use_empirical_laws=True,
                    memory_db_path=self._memory_db_path,
                    db_path=self._propellant_db_path,
                )
                active_state = thermal_res.state
                thermal_frd = thermal_res.thermal.heat_frd_path
                peak_temps = thermal_res.thermal.peak_nodal_temps_K
                if fea_frd is None:
                    fea_frd = thermal_res.static_frd_path

            topo_res: BESOTopologySolution | None = None
            if self._run_topology:
                self._emit_step(
                    "Stage 6B: 3-Zone BESO Topology Optimization",
                    86,
                    f"[{run_id}] Optimizing bulkhead, nozzle ribs & aft collar "
                    f"({self._topo_mass_reduction_pct:.0f}% mass reduction)...",
                )
                topo_res = run_topology_optimization(
                    active_state,
                    output_dir=run_dir / "topology",
                    target_mass_reduction_fraction=max(
                        0.20, min(0.55, self._topo_mass_reduction_pct / 100.0)
                    ),
                    db_path=self._propellant_db_path,
                )
                active_state = topo_res.state

            self._emit_step(
                "Stage 7: Pre-Release DFM & Surrogate MC",
                90,
                f"[{run_id}] Validating {self._manufacturing_profile.value} "
                "rules & 200-sample +/-0.05 mm MC...",
            )
            dfm_rep = validate_dfm(
                cad_res,
                profile=self._manufacturing_profile,
                memory_db_path=self._memory_db_path,
                db_path=self._propellant_db_path,
            )
            active_state = dfm_rep.state.evolve(
                thermal=thermal_res.state.thermal
                if thermal_res is not None
                else active_state.thermal
            )

            self._emit_step(
                "Stage 8: VTK & GLB 3D Asset Generation",
                96,
                f"[{run_id}] Exporting VTK/GLB telemetry meshes & updating design_store.py...",
            )
            bundle = export_cad_and_fea_glb(
                cad_res,
                output_dir=run_dir / "meshes",
                frd_path=fea_frd,
                thermal_frd_path=thermal_frd,
                peak_nodal_temps_k=peak_temps,
            )

            rec = record_design_run(
                active_state,
                run_id=run_id,
                fea_result=fea_res,
                thermal_result=thermal_res,
                dfm_report=dfm_rep,
                wall_clock_s=time.perf_counter() - t0,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            if not self._pure_analytical_symbolic_mode:
                retrain_if_ready(
                    models_dir=run_dir.parent.parent / "models",
                    db_path=self._memory_db_path,
                    propellant_db_path=self._propellant_db_path,
                )
            retroactive_audit(
                "gui-auto-audit",
                propellant_id=req.propellant_id,
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )
            mine_engineering_rules(db_path=self._memory_db_path)
            promote_pareto_archive(
                champions_dir=run_dir.parent / "champions",
                db_path=self._memory_db_path,
                propellant_db_path=self._propellant_db_path,
            )

            trace = TelemetryTrace(
                t=sol_1d.t,
                P_c=sol_1d.P_c,
                F_thrust=sol_1d.F_thrust,
                K_n=sol_1d.K_n,
            )
            dfm_sum = WorkerDfmSummary(
                profile_value=dfm_rep.profile.value,
                passed=dfm_rep.passed,
                worst_case_fos=dfm_rep.monte_carlo.worst_case_safety_factor,
                checks=dfm_rep.checks,
            )
            elapsed = time.perf_counter() - t0
            self._emit_step(
                "Complete",
                100,
                f"[{run_id}] Pipeline completed ({rec.status.value}) in {elapsed:.2f}s.",
            )
            self.runCompleted.emit(
                GUIWorkerPayload(
                    run_id=run_id,
                    state=active_state,
                    ballistics=sol_1d,
                    cad=cad_res,
                    fea=fea_res,
                    thermal=thermal_res,
                    dfm=dfm_rep,
                    mesh_bundle=bundle,
                    record=rec,
                    topology=topo_res,
                    telemetry_trace=trace,
                    dfm_summary=dfm_sum,
                )
            )
        except Exception:
            tb_text = traceback.format_exc().rstrip()
            self.runFailed.emit(tb_text)
