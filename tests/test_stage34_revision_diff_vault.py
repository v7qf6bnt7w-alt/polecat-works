"""Stage 34 Verification Suite: 3D Rust SDF Diff Engine, Causal Revision Vault & Split-Diff GUI."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PySide6.QtWidgets import QApplication

from polecat.config import DesignRequirements, MaterialId, PropellantId
from polecat.geom_sdf import SdfNode, SparseField, diff_sparse_fields
from polecat.gui.main_window import PolecatMainWindow
from polecat.gui.revision_diff_panel import PolecatRevisionDiffVaultPanel
from polecat.gui.viewport_3d import VIEWPORT_MODES
from polecat.memory.design_store import record_design_run
from polecat.memory.revision_vault import (
    ImmutableReleaseError,
    ReleaseState,
    compare_design_revisions,
    compute_file_sha256,
    create_design_release,
    promote_design_release,
    update_draft_release,
    verify_release_lockfile,
)
from polecat.reasoning.causal_engine import analyze_causal_physics
from polecat.reasoning.empirical_law_learner import (
    ExperimentalEntry,
    discover_physical_laws,
    record_experimental_entry,
)
from polecat.solvers.ballistics_1d import solve_ballistics_1d
from polecat.solvers.combustion_stability import analyze_combustion_stability


def _qapp() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _make_req(
    *,
    thrust_n: float = 750.0,
    pc_pa: float = 5.0e6,
    casing_mat: MaterialId = MaterialId.AL_6061_T6,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=thrust_n,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=pc_pa,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=casing_mat,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def test_rust_sdf_spatial_diff_metrics_and_diverging_glb(tmp_path: Path) -> None:
    """Verify Rust parallel SDF diff metrics, BVH outside-band accuracy, & diverging GLB."""
    assert SdfNode is not None
    assert SparseField is not None

    # Rev A: 28 mm outer radius, 22 mm inner bore, 80 mm length
    outer = SdfNode.cylinder(0.028, 0.080)
    bore = SdfNode.cylinder(0.022, 0.110)
    base = outer.subtract(bore)

    # Rev B: +2.2 mm thickened reinforcing collar on top half, and -1.8 mm external milled pocket
    collar = SdfNode.cylinder(0.0302, 0.036).translate(0.0, 0.0, 0.020)
    # Box pocket cuts into outer wall on +X bottom half from r=0.0262 inward radially
    pocket = SdfNode.box_primitive(0.010, 0.014, 0.022).translate(0.0312, 0.0, -0.020)
    rev_b_node = outer.union(collar).subtract(bore).subtract(pocket)

    bounds_lo = (-0.036, -0.036, -0.048)
    bounds_hi = (0.036, 0.036, 0.048)
    field_a = SparseField.from_sdf(
        base, voxel_size_mm=0.50, bounds_min=bounds_lo, bounds_max=bounds_hi
    )
    field_b = SparseField.from_sdf(
        rev_b_node, voxel_size_mm=0.50, bounds_min=bounds_lo, bounds_max=bounds_hi
    )

    diff = diff_sparse_fields(field_a, field_b, tolerance_mm=0.08)

    assert abs(diff.max_added_material_mm - 2.2) < 0.35
    assert abs(diff.max_removed_material_mm - 1.8) < 0.35
    assert diff.rms_surface_deviation_mm > 0.25
    assert diff.added_area_pct > 10.0
    assert diff.removed_area_pct > 0.8
    assert diff.unchanged_area_pct > 25.0

    expected_vol_delta_cm3 = (field_b.estimate_volume_m3() - field_a.estimate_volume_m3()) * 1e6
    assert diff.volume_delta_cm3 == pytest.approx(expected_vol_delta_cm3, rel=1e-4)
    assert diff.volume_delta_cm3 > 1.0  # Collar adds more volume than pocket removes

    glb_path = tmp_path / "rev_a_vs_b_diff.glb"
    written = diff.export_glb(glb_path)
    assert written > 1000
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF"

    json_len = struct.unpack_from("<I", raw, 12)[0]
    gltf_json = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    attrs = gltf_json["meshes"][0]["primitives"][0]["attributes"]
    assert "COLOR_0" in attrs
    assert "_DELTA_PHI_MM" in attrs

    tm = trimesh.load(str(glb_path), force="mesh")
    colors = np.asarray(tm.visual.vertex_colors, dtype=np.uint8)
    assert colors.shape[0] == diff.vertex_count
    # Amber/red vertices (R > B + 40) for added collar, blue vertices (B > R + 40) for pocket
    has_amber_red = bool(np.any(colors[:, 0].astype(int) - colors[:, 2].astype(int) > 40))
    has_blue = bool(np.any(colors[:, 2].astype(int) - colors[:, 0].astype(int) > 40))
    assert has_amber_red
    assert has_blue


def test_causal_and_loss_budget_delta_analyzer(tmp_path: Path) -> None:
    """Compare two persisted design runs across laws, margins, budgets, & 3D SDF."""
    db_path = tmp_path / "polecat_memory.db"

    req_a = _make_req(thrust_n=700.0, pc_pa=4.5e6, casing_mat=MaterialId.AL_6061_T6)
    sol_a = solve_ballistics_1d(req_a)
    rec_a = record_design_run(
        sol_a.state,
        run_id="rev-alpha-0001",
        calibration_version="empirical-v1.0",
        db_path=db_path,
    )
    analyze_causal_physics(sol_a.state, run_id=rec_a.run_id, memory_db_path=db_path)
    analyze_combustion_stability(sol_a.state, run_id=rec_a.run_id, memory_db_path=db_path)

    # Record calibration observations & discover symbolic law before Rev B
    for idx in range(5):
        record_experimental_entry(
            ExperimentalEntry(
                design_run_id=rec_a.run_id,
                measured_grain_mass_kg=0.45 + 0.02 * idx,
                measured_grain_density_kg_m3=1815.0 + 5.0 * idx,
                post_burn_throat_erosion_mm=0.05 * (idx + 1),
                peak_chamber_pressure_Pa=(4.5 + 0.25 * idx) * 1.0e6,
                burn_duration_s=2.0,
                total_impulse_Ns=1400.0 + 40.0 * idx,
                external_thermocouple_peak_K=410.0 + 8.0 * idx,
                inspection_notes=f"Static fire lot #{idx + 1}",
            ),
            db_path=db_path,
        )
    discover_physical_laws(db_path=db_path)

    req_b = _make_req(thrust_n=880.0, pc_pa=5.6e6, casing_mat=MaterialId.SS_304L)
    sol_b = solve_ballistics_1d(req_b)
    rec_b = record_design_run(
        sol_b.state,
        run_id="rev-bravo-0002",
        parent_run_id=rec_a.run_id,
        calibration_version="empirical-v2.0",
        db_path=db_path,
    )
    analyze_causal_physics(sol_b.state, run_id=rec_b.run_id, memory_db_path=db_path)
    analyze_combustion_stability(sol_b.state, run_id=rec_b.run_id, memory_db_path=db_path)

    diff_glb = tmp_path / "causal_rev_diff.glb"
    report = compare_design_revisions(
        rec_a.run_id,
        rec_b.run_id,
        db_path=db_path,
        compute_spatial_diff=True,
        voxel_size_mm=1.0,
        export_diff_glb_path=diff_glb,
    )

    assert report.delta_dry_mass_g > 0.0  # SS_304L higher density & higher Pc
    assert np.isfinite(report.delta_Isp_s)
    assert np.isfinite(report.delta_apogee_m)
    assert np.isfinite(report.delta_fos_structural)
    assert np.isfinite(report.delta_fos_thermal)
    assert np.isfinite(report.delta_chugging_phase_margin_deg)
    assert np.isfinite(report.delta_perfection_index_pct)
    assert len(report.input_deltas) >= 5
    assert len(report.margin_deltas) == 4
    assert len(report.budget_deltas) == 4
    assert any("calibration version shifted" in chg.lower() for chg in report.empirical_law_changes)
    assert report.spatial_diff is not None
    assert report.spatial_diff.vertex_count > 100
    assert diff_glb.is_file()


def test_immutable_release_vault_lifecycle_and_sha256_lockfile(tmp_path: Path) -> None:
    """Enforce DRAFT -> PEER_REVIEWED -> FLIGHT_QUALIFIED lockfile & tamper checks."""
    db_path = tmp_path / "polecat_memory.db"
    sol = solve_ballistics_1d(_make_req())
    rec = record_design_run(sol.state, run_id="rel-candidate-01", db_path=db_path)

    step_file = tmp_path / "artifacts" / "motor_assembly.step"
    ngc_file = tmp_path / "artifacts" / "casing_lathe.ngc"
    step_file.parent.mkdir(parents=True, exist_ok=True)
    step_file.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nEND-ISO-10303-21;\n", encoding="utf-8")
    ngc_file.write_text("G90 G18 G21\nG76 P010060 Q100 R0.05\nM30\n", encoding="utf-8")

    draft = create_design_release(
        rec.run_id,
        "v1.0-rc1",
        reviewer_name="A. Chen",
        review_notes="Initial draft tag",
        artifact_paths=[step_file, ngc_file],
        lockfile_dir=tmp_path / "vault" / "v1.0-rc1",
        db_path=db_path,
    )
    assert draft.release_state is ReleaseState.DRAFT
    assert draft.is_locked is False
    assert draft.lockfile_path.is_file()
    assert len(draft.artifacts) == 2

    draft_upd = update_draft_release(
        "v1.0-rc1",
        review_notes="Updated CNC M45 thread tolerance",
        db_path=db_path,
    )
    assert draft_upd.review_notes == "Updated CNC M45 thread tolerance"

    peer = promote_design_release(
        "v1.0-rc1",
        ReleaseState.PEER_REVIEWED,
        reviewer_name="M. Silva",
        review_notes="Thermal soak & DFM verified",
        db_path=db_path,
    )
    assert peer.release_state is ReleaseState.PEER_REVIEWED
    assert peer.is_locked is True

    # Locked release forbids draft modification, overwriting same tag, or artifact swap
    with pytest.raises(ImmutableReleaseError):
        update_draft_release("v1.0-rc1", review_notes="Illegal edit", db_path=db_path)
    with pytest.raises(ImmutableReleaseError):
        create_design_release(
            rec.run_id,
            "v1.0-rc1",
            reviewer_name="Attacker",
            db_path=db_path,
        )

    fq = promote_design_release(
        "v1.0-rc1",
        ReleaseState.FLIGHT_QUALIFIED,
        reviewer_name="Chief Engineer",
        review_notes="Static fire correlated; cleared for launch",
        db_path=db_path,
    )
    assert fq.release_state is ReleaseState.FLIGHT_QUALIFIED
    assert fq.is_locked is True

    # Cannot downgrade or re-promote a FLIGHT_QUALIFIED release
    with pytest.raises(ImmutableReleaseError):
        promote_design_release(
            "v1.0-rc1",
            ReleaseState.PEER_REVIEWED,
            reviewer_name="Chief Engineer",
            db_path=db_path,
        )

    chk_ok = verify_release_lockfile("v1.0-rc1", db_path=db_path)
    assert chk_ok.lockfile_exists is True
    assert chk_ok.manifest_digest_valid is True
    assert chk_ok.all_checksums_valid is True
    assert set(chk_ok.verified_files) == {"casing_lathe.ngc", "motor_assembly.step"}

    expected_ngc_sha = compute_file_sha256(ngc_file)
    assert any(a.sha256 == expected_ngc_sha for a in fq.artifacts)

    # Tamper with CNC G-code file on disk and verify integrity check catches it
    ngc_file.write_text("G90 G18 G21\nG01 X999.0 F5000 ; TAMPERED\nM30\n", encoding="utf-8")
    chk_bad = verify_release_lockfile("v1.0-rc1", db_path=db_path)
    assert chk_bad.all_checksums_valid is False
    assert chk_bad.mismatched_files == ("casing_lathe.ngc",)


def test_gui_revision_diff_and_team_vault_panel(tmp_path: Path) -> None:
    """Verify Stage 34 Revision Diff & Team Vault GUI tab + 3D diff viewport heatmap."""
    _ = _qapp()
    db_path = tmp_path / "polecat_mem.db"
    sol_a = solve_ballistics_1d(_make_req(thrust_n=700.0, pc_pa=4.5e6))
    rec_a = record_design_run(sol_a.state, run_id="gui-rev-a-001", db_path=db_path)
    sol_b = solve_ballistics_1d(_make_req(thrust_n=850.0, pc_pa=5.6e6))
    rec_b = record_design_run(sol_b.state, run_id="gui-rev-b-002", db_path=db_path)

    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=db_path,
    )
    try:
        assert "revision_diff" in VIEWPORT_MODES
        tab_titles = [win.telemetry_tabs.tabText(i) for i in range(win.telemetry_tabs.count())]
        assert "Revision Diff & Team Vault" in tab_titles
        panel = win.telemetry_tabs.revision_diff_panel
        assert isinstance(panel, PolecatRevisionDiffVaultPanel)

        report = win.compare_revisions(rec_a.run_id, rec_b.run_id, voxel_size_mm=1.1)
        assert report.diff_glb_path is not None
        assert report.diff_glb_path.is_file()
        assert win.viewport_3d.active_mode == "revision_diff"
        assert "revision_diff_mesh" in win.viewport_3d.named_actor_names
        assert panel._delta_table.rowCount() >= 10
        assert "Dry Mass Delta:" in panel._mass_badge.text()

        # Exercise Team Release Vault GUI controls
        idx_b = panel.rev_b_combo.findData(rec_b.run_id)
        assert idx_b >= 0
        panel.rev_b_combo.setCurrentIndex(idx_b)
        panel.tag_input.setText("v2.0-gui")
        panel.notes_input.setText("GUI workstation peer review signoff")
        panel._on_tag_draft_clicked()
        panel._on_promote_clicked(ReleaseState.PEER_REVIEWED)
        assert panel._release_table.rowCount() >= 1
        assert "PEER_REVIEWED" in panel._vault_status_label.text()
    finally:
        win.close()
