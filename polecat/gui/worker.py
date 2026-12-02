"""Non-blocking QThread pipeline worker executing Stages 1-11 off the Qt GUI event loop."""

from __future__ import annotations

import os
import signal
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from PySide6.QtCore import QObject, QThread, Signal

from polecat.cad.dfm_validator import DFMValidationReport, validate_dfm
from polecat.cad.generator import CADAssemblyResult, generate_motor_cad
from polecat.cad.mesh_exporter import ExportedMeshBundle, export_cad_and_fea_glb
from polecat.config import (
    DesignRequirements,
    EngineState,
    ManufacturingProfile,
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
from polecat.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    Ballistics1DSolution,
    solve_ballistics_1d,
)

__all__ = [
    "GUIWorkerPayload",
    "PipelineSolverWorker",
    "install_thread_safe_signal_guard",
]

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
class GUIWorkerPayload:
    """Complete solved bundle emitted to ``PolecatMainWindow`` when the worker completes."""

    run_id: str
    state: EngineState
    ballistics: Ballistics1DSolution
    cad: CADAssemblyResult
    fea: FEASolverResult | None
    thermal: ThermalCouplingResult | None
    dfm: DFMValidationReport
    mesh_bundle: ExportedMeshBundle
    record: DesignRunRecord
    topology: BESOTopologySolution | None = None


class PipelineSolverWorker(QThread):
    """Background ``QThread`` executing the Stages 1-11 Polecat Works pipeline."""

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

    def run(self) -> None:
        """Execute Stages 1-11 in the worker thread and emit progress signals."""
        install_thread_safe_signal_guard()
        t0 = time.perf_counter()
        run_id = f"gui-{uuid.uuid4().hex[:8]}"
        run_dir = self._output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        req = self._requirements

        try:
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
                )
            )
        except Exception:
            tb_text = traceback.format_exc().rstrip()
            self.runFailed.emit(tb_text)
