"""Stage 36 & v1.0.2 verification: Rust ICP 3D metrology, pre-fire GO/NO-GO & GUI upgrades."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PySide6.QtCore import Qt

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

import polecat
import polecat_core
from polecat.config import (
    DesignRequirements,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat.daq.as_built_verifier import (
    CmmStationMeasurement,
    ORingGlandSpec,
    build_nominal_motor_sdf,
    generate_synthetic_scan_from_field,
    verify_as_built_hardware,
)
from polecat.database import build_database
from polecat.geom_sdf import align_scan_to_sdf, perturb_sdf_as_built
from polecat.memory.design_store import init_memory_db
from polecat.reasoning.empirical_law_learner import list_experimental_observations
from polecat.solvers.ballistics_1d import solve_ballistics_1d

_QAPP_HOLDER: list[object] = []


def _get_qapp() -> QApplication:
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        if not _QAPP_HOLDER:
            _QAPP_HOLDER.append(existing)
        return existing
    app = QApplication([])
    _QAPP_HOLDER.append(app)
    return app


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "materials_propellants.db"
    build_database(db_file)
    return db_file


def _sample_solid_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=650.0,
        burn_time_s=1.8,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def _write_ascii_stl(path: Path, points: np.ndarray) -> None:
    """Write small ASCII STL triangles from a point cloud so `.stl` loader exercises STL path."""
    pts = np.asarray(points, dtype=np.float64)
    n_tris = min(400, len(pts) // 3)
    lines = ["solid metrology_scan"]
    for i in range(n_tris):
        p0, p1, p2 = pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        lines.append(f"      vertex {p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}")
        lines.append(f"      vertex {p1[0]:.6f} {p1[1]:.6f} {p1[2]:.6f}")
        lines.append(f"      vertex {p2[0]:.6f} {p2[1]:.6f} {p2[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid metrology_scan")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_stage36_rust_icp_xyz_stl_wall_thinning_and_oring_audit(
    tmp_path: Path,
    seeded_db: Path,
) -> None:
    sol = solve_ballistics_1d(_sample_solid_req(), db_path=seeded_db)
    nom_field = build_nominal_motor_sdf(sol.state, voxel_size_mm=1.2)

    # 1) Misaligned nominal .xyz scan -> Horn ICP aligns closely & exports .glb heatmap
    xyz_pts = generate_synthetic_scan_from_field(
        nom_field,
        translation_mm=(2.5, -1.8, 3.2),
        rotation_deg=(1.5, -2.0, 2.5),
    )
    xyz_path = tmp_path / "hardware_scan.xyz"
    xyz_path.write_text(
        "\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in xyz_pts),
        encoding="utf-8",
    )
    glands = [[0.015, 1.6, 3.2, 0.05]]
    rep_xyz = align_scan_to_sdf(nom_field, scan_file_path=xyz_path, oring_glands=glands)
    assert rep_xyz.icp_converged
    assert rep_xyz.rms_deviation_mm < 0.35
    assert rep_xyz.oring_glands_compliant
    glb_path = tmp_path / "metrology_heatmap.glb"
    rep_xyz.export_glb(glb_path)
    assert glb_path.is_file()
    assert glb_path.stat().st_size > 200

    # 2) STL scan with severe local wall thinning & O-ring gland violation
    defect_pts = generate_synthetic_scan_from_field(
        nom_field,
        translation_mm=(1.0, 0.5, -1.2),
        rotation_deg=(0.4, 0.5, -0.6),
        radial_wall_bias_mm=-1.8,
        oring_z_m=0.015,
        oring_bias_mm=0.22,
    )
    stl_path = tmp_path / "defect_scan.stl"
    _write_ascii_stl(stl_path, np.asarray(defect_pts, dtype=np.float64))
    rep_stl = align_scan_to_sdf(nom_field, scan_file_path=stl_path, oring_glands=glands)
    assert rep_stl.point_count > 100
    assert rep_stl.oring_max_deviation_mm > 0.05
    assert not rep_stl.oring_glands_compliant

    perturbed = perturb_sdf_as_built(
        nom_field,
        rep_stl.aligned_points_m,
        rep_stl.point_deviations_mm,
        influence_radius_mm=10.0,
        reinit_iters=2,
    )
    assert perturbed.voxel_count() > 0


def test_stage36_as_built_verifier_go_vs_nogo_and_empirical_feedback(
    tmp_path: Path,
    seeded_db: Path,
) -> None:
    mem_db = tmp_path / "polecat_memory.db"
    init_memory_db(mem_db)
    sol = solve_ballistics_1d(_sample_solid_req(), db_path=seeded_db)
    state = sol.state
    assert state.casing is not None
    assert state.nozzle is not None

    r_c = 0.5 * state.casing.inner_diameter_m
    t_nom = state.casing.wall_thickness_m
    l_cham = state.casing.length_m
    r_t_nom = 0.5 * state.nozzle.throat_diameter_m
    glands = (ORingGlandSpec(name="fwd_seal", z_center_m=0.012, tolerance_mm=0.05),)

    # Nominal hardware inspection -> GO_FOR_HOT_FIRE + Stage 24 empirical observation logged
    nom_cmm = (
        CmmStationMeasurement(
            z_m=0.012,
            r_inner_actual_m=r_c,
            t_wall_actual_m=t_nom,
            r_throat_actual_m=r_t_nom,
            oring_gland_depth_actual_m=1.605e-3,
        ),
        CmmStationMeasurement(
            z_m=0.5 * l_cham,
            r_inner_actual_m=r_c,
            t_wall_actual_m=t_nom,
            r_throat_actual_m=r_t_nom,
        ),
    )
    cert_go = verify_as_built_hardware(
        state,
        run_id="run_go",
        cmm_stations=nom_cmm,
        oring_glands=glands,
        voxel_size_mm=1.3,
        fem_cell_size_mm=4.5,
        output_dir=tmp_path / "cert_go",
        memory_db_path=mem_db,
        propellant_db_path=seeded_db,
    )
    assert cert_go.verdict == "GO_FOR_HOT_FIRE"
    assert cert_go.oring_glands_compliant
    assert cert_go.as_built_fos_structural >= state.requirements.safety_factor
    assert cert_go.empirical_entry_id is not None
    obs = list_experimental_observations(mem_db)
    assert any(o.entry_id == cert_go.empirical_entry_id for o in obs)

    # Rejectable hardware: 45% wall thinning + shrunk throat (+Pc spike) + O-ring groove out of spec
    bad_cmm = (
        CmmStationMeasurement(
            z_m=0.012,
            r_inner_actual_m=r_c,
            t_wall_actual_m=0.45 * t_nom,
            r_throat_actual_m=0.82 * r_t_nom,
            oring_gland_depth_actual_m=1.95e-3,
        ),
        CmmStationMeasurement(
            z_m=0.5 * l_cham,
            r_inner_actual_m=r_c,
            t_wall_actual_m=0.45 * t_nom,
            r_throat_actual_m=0.82 * r_t_nom,
        ),
    )
    cert_no = verify_as_built_hardware(
        state,
        run_id="run_nogo",
        cmm_stations=bad_cmm,
        oring_glands=glands,
        voxel_size_mm=1.3,
        fem_cell_size_mm=4.5,
        output_dir=tmp_path / "cert_nogo",
        memory_db_path=mem_db,
        propellant_db_path=seeded_db,
    )
    assert cert_no.verdict == "NO_GO_REJECT"
    assert cert_no.predicted_pc_actual_Pa > cert_no.nominal_pc_max_Pa
    assert cert_no.as_built_fos_structural < cert_go.as_built_fos_structural
    assert len(cert_no.rejection_reasons) >= 2


def test_v102_gui_selectors_ubuntu_window_flags_tabs_camera_and_metrology(
    tmp_path: Path,
    seeded_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QScrollArea

    from polecat.gui.main_window import PolecatMainWindow
    from polecat.gui.viewport_3d import VIEWPORT_MODES
    from polecat.gui.worker import GUIWorkerPayload, PipelineSolverWorker

    assert polecat.__version__ == "1.0.2"
    assert polecat_core.version() == "1.0.2"

    app = _get_qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=tmp_path / "gui_mem.db",
        propellant_db_path=seeded_db,
    )

    # Part C: Ubuntu 26.04 maximize/restore flags, unlocked sizing, scrollable left dock & tab bars
    flags = win.windowFlags()
    assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
    assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
    assert win.maximumWidth() >= 16_777_215
    assert win.maximumHeight() >= 16_777_215
    left_scrolls = win.findChildren(QScrollArea)
    assert len(left_scrolls) >= 1

    assert win.viewport_3d.mode_tab_bar.usesScrollButtons()
    assert win.viewport_3d.mode_tab_bar.elideMode() == Qt.TextElideMode.ElideNone
    assert win.telemetry_tabs.tabBar().usesScrollButtons()
    assert win.telemetry_tabs.tabBar().elideMode() == Qt.TextElideMode.ElideNone

    # F11 toggle_fullscreen roundtrip
    win.toggle_fullscreen()
    assert win.isFullScreen()
    win.toggle_fullscreen()
    assert not win.isFullScreen()

    # Part B: Propulsion Regime & Nozzle Architecture selectors dynamically filter & wire into req
    win.set_propulsion_regime(PropulsionRegime.HYBRID)
    hybrid_items = [win.propellant_combo.itemText(i) for i in range(win.propellant_combo.count())]
    assert PropellantPairId.N2O_HTPB.value in hybrid_items
    assert PropellantId.KNSO.value not in hybrid_items
    assert not win.ox_tank_pressure_bar_spin.isHidden()

    win.set_propulsion_regime(PropulsionRegime.LIQUID_REGEN)
    liq_items = [win.propellant_combo.itemText(i) for i in range(win.propellant_combo.count())]
    assert PropellantPairId.LOX_ETHANOL_E100.value in liq_items
    assert PropellantPairId.N2O_HTPB.value not in liq_items
    assert not win.of_ratio_spin.isHidden()
    assert not win.l_star_spin.isHidden()
    assert not win.coolant_channels_spin.isHidden()
    assert "Liquid Bipropellant" in win.windowTitle()

    win.set_nozzle_architecture(NozzleArchitecture.TOROIDAL_AEROSPIKE)
    assert "Toroidal Aerospike" in win.windowTitle()
    liq_aero_req = win.current_design_requirements()
    assert liq_aero_req.propulsion_regime is PropulsionRegime.LIQUID_REGEN
    assert liq_aero_req.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE
    assert liq_aero_req.liquid_config is not None

    # Execute PipelineSolverWorker synchronously for LIQUID_REGEN + TOROIDAL_AEROSPIKE
    captured: list[GUIWorkerPayload] = []
    worker = PipelineSolverWorker(
        liq_aero_req,
        output_dir=tmp_path / "aero_worker",
        memory_db_path=tmp_path / "gui_mem.db",
        propellant_db_path=seeded_db,
    )
    worker.runCompleted.connect(lambda obj: captured.append(obj))
    worker.run()
    app.processEvents()
    assert len(captured) == 1
    assert captured[0].aerospike_cad is not None

    # Feed payload into GUI and verify Part D (camera preservation, X-Ray depth peeling, Slice Axis)
    win._on_worker_completed(captured[0])
    vp = win.viewport_3d
    assert "as_built_metrology" in VIEWPORT_MODES

    custom_cam = ((0.42, -0.33, 0.25), (0.0, 0.0, 0.08), (0.0, 1.0, 0.0))
    vp._plotter.camera_position = custom_cam
    vp.set_view_mode("stress")
    pos_after_stress = tuple(tuple(round(v, 5) for v in row) for row in vp._plotter.camera_position)
    assert pos_after_stress == tuple(tuple(round(v, 5) for v in row) for row in custom_cam)

    # Switch back to assembly mode and verify X-Ray opacity updates in place without clipping
    vp.set_view_mode("assembly")
    vp.casing_opacity_slider.setValue(40)
    app.processEvents()
    assert vp.section_slider.value() == 0
    assert vp._actor_handles
    outer_actor = vp._actor_handles.get("part_outer_cowl") or next(
        iter(vp._actor_handles.values())
    )
    assert outer_actor.GetProperty().GetOpacity() == pytest.approx(0.40, abs=0.05)

    # Slice Axis selector (XZ | XY) perpendicular to thrust axis Z
    assert vp.slice_axis_combo.itemText(0) == "XZ"
    assert vp.slice_axis_combo.itemText(1) == "XY"
    vp.slice_axis_combo.setCurrentText("XY")
    vp.section_slider.setValue(45)
    app.processEvents()
    outer_meta = vp._rendered_actors.get("part_outer_cowl") or next(
        iter(vp._rendered_actors.values())
    )
    assert outer_meta["slice_axis"] == "XY"

    # Reset View restores default isometric view cleanly
    vp.reset_camera_view()
    reset_cam = tuple(tuple(round(v, 5) for v in row) for row in vp._plotter.camera_position)
    assert reset_cam != pos_after_stress

    # Stage 36 GUI Metrology button/run integration
    win.set_propulsion_regime(PropulsionRegime.SOLID)
    win.set_nozzle_architecture(NozzleArchitecture.CONICAL)
    win._last_payload = None
    cert_gui = win.run_as_built_metrology(voxel_size_mm=1.4)
    assert cert_gui.verdict in ("GO_FOR_HOT_FIRE", "NO_GO_REJECT")
    assert vp._active_mode == "as_built_metrology"
    assert win.telemetry_tabs.metrology_panel.cert_table.rowCount() >= 8

    win.close()
    app.processEvents()
