"""End-to-end validation suite for Stage 25 Engineering Design Rationale Dossier."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

from polecat import (
    DesignRequirements,
    EngineeringDossierResult,
    ManufacturingProfile,
    MaterialId,
    PropellantId,
    analyze_causal_physics,
    build_fabrication_and_inspection_checklist,
    generate_engineering_dossier,
    synthesize_rejected_alternatives,
)
from polecat.cad.generator import generate_motor_cad
from polecat.gui.main_window import PolecatMainWindow
from polecat.learning.optimizer import CandidateArchitecture
from polecat.solvers.ballistics_1d import solve_ballistics_1d

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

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


def _sample_req() -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=700.0,
        burn_time_s=2.2,
        max_outer_diameter_m=0.072,
        design_chamber_pressure_Pa=4.5e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def test_complete_engineering_dossier_markdown_pdf_waterfall_step_dxf_zip(
    tmp_path: Path,
) -> None:
    """Verify full Stage 25 dossier (.md, .pdf, waterfall PNG, .step, .dxf, .zip)."""
    req = _sample_req()
    sol = solve_ballistics_1d(req, use_empirical_laws=False)
    out_dir = tmp_path / "dossier_pkg"

    res = generate_engineering_dossier(
        sol,
        run_id="stage25_demo",
        output_dir=out_dir,
        include_cad_and_dxf=True,
        create_zip_bundle=True,
    )
    assert isinstance(res, EngineeringDossierResult)
    assert res.markdown_path.is_file()
    assert res.markdown_path.name == "polecat_stage25_demo_engineering_dossier.md"
    assert res.pdf_path.is_file()
    assert res.pdf_path.name == "polecat_stage25_demo_engineering_dossier.pdf"
    assert res.waterfall_chart_path.is_file()

    # Verify PDF & PNG signatures
    pdf_bytes = res.pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 10_000
    png_bytes = res.waterfall_chart_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG")

    # Verify all 4 mandatory engineering sections in Markdown dossier
    md_text = res.markdown_path.read_text(encoding="utf-8")
    assert "Section 1 — Causal Physics Walkthrough" in md_text
    assert "Section 2 — Loss Budget & Perfection Audit" in md_text
    assert "Section 3 — What Was Rejected & Why" in md_text
    assert "Section 4 — Fabrication, Tolerances, Assembly & Stage 24 Instrumentation" in md_text
    assert "Improvability Verdict" in md_text
    assert "101.3 kPa" in md_text
    assert "Stage 24" in md_text
    assert "PT-01" in md_text
    assert "TC-01" in md_text
    assert "SG-01" in md_text

    # Verify .step & .dxf exports and unified .zip package
    assert len(res.step_paths) >= 4
    assert all(p.is_file() for p in res.step_paths.values())
    assert len(res.dxf_paths) >= 4
    assert all(p.is_file() for p in res.dxf_paths.values())
    assert res.zip_path is not None
    assert res.zip_path.is_file()

    with zipfile.ZipFile(res.zip_path, mode="r") as zf:
        names = set(zf.namelist())
        assert "polecat_stage25_demo_engineering_dossier.md" in names
        assert "polecat_stage25_demo_engineering_dossier.pdf" in names
        assert "polecat_stage25_demo_loss_mass_waterfall.png" in names
        assert "dossier_manifest.json" in names
        assert any(n.endswith(".step") for n in names)
        assert any(n.endswith(".dxf") for n in names)


def test_lpbf_checklist_and_rejected_candidate_synthesis(tmp_path: Path) -> None:
    """Verify additive manufacturing checklist specialization and rejected NSGA-II candidates."""
    sol = solve_ballistics_1d(_sample_req(), use_empirical_laws=False)
    cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad")
    bundle = analyze_causal_physics(sol.state, run_id="lpbf_chk", cad_result=cad)

    bad_sep_cand = CandidateArchitecture(
        t_wall_m=3.2e-3,
        d_core_m=18.0e-3,
        n_seg=3,
        epsilon=18.5,
        theta_conv_rad=math.radians(40.0),
        r_fillet_m=1.2e-3,
        propellant_mass_fraction=0.52,
        specific_impulse_s=132.0,
        propellant_mass_kg=0.6,
        dry_mass_kg=0.55,
        total_mass_kg=1.15,
        total_impulse_Ns=780.0,
        max_Pc_Pa=4.5e6,
        outer_diameter_m=0.070,
        S_vm_predicted_Pa=110.0e6,
        sigma_uncertainty_Pa=5.0e6,
        allowable_stress_Pa=180.0e6,
        is_feasible=False,
        flow_separation_risk=True,
    )
    rejected = synthesize_rejected_alternatives(bundle, rejected_candidates=[bad_sep_cand])
    assert any("NSGA2-Rejected-1" in r.candidate_label for r in rejected)
    assert any(r.rejection_category == "FLOW_SEPARATION" for r in rejected)

    chk = build_fabrication_and_inspection_checklist(
        cad.state,
        cad_result=cad,
        manufacturing_profile=ManufacturingProfile.METAL_LPBF,
    )
    assert chk.manufacturing_profile == ManufacturingProfile.METAL_LPBF.value
    assert any("LPBF" in step for step in chk.fabrication_steps)
    assert len(chk.oring_assembly_sequence) == 6
    assert len(chk.instrumentation_points) == 5


def test_gui_causal_inspector_tab_tree_gauges_and_zip_export(tmp_path: Path) -> None:
    """Headless PySide6 test for Engineering Rationale & Causal Inspector tab + ZIP export."""
    app = _get_qapp()
    req = _sample_req()
    sol = solve_ballistics_1d(req, use_empirical_laws=False)
    cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad_gui")
    bundle = analyze_causal_physics(sol.state, run_id="gui_stage25", cad_result=cad)

    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_out",
        memory_db_path=tmp_path / "polecat_memory.db",
    )
    tabs = win.telemetry_tabs
    tab_names = [tabs.tabText(i) for i in range(tabs.count())]
    assert "Engineering Rationale & Causal Inspector" in tab_names
    assert tabs.tabText(3) == "Cold-Flow & Redline Export"

    exported_signals: list[EngineeringDossierResult] = []
    panel = tabs.causal_inspector_panel
    panel.dossierExported.connect(exported_signals.append)

    tabs.update_causal_inspector(
        bundle,
        state=cad.state,
        cad_result=cad,
        run_id="gui_stage25",
    )
    app.processEvents()

    assert panel.causal_tree.topLevelItemCount() == 7
    assert panel.overall_perfection_bar.value() > 0
    assert len(panel.subsystem_gauges) >= 2
    assert bundle.limits.overall_tier.value in panel.verdict_label.text()

    # Selecting second node updates detail browser
    second = panel.causal_tree.topLevelItem(1)
    assert second is not None
    panel.causal_tree.setCurrentItem(second)
    app.processEvents()
    assert "nozzle_expansion" in panel.detail_browser.toHtml()

    # One-click ZIP export
    dossier_res = panel.export_complete_dossier(output_dir=tmp_path / "gui_dossier_zip")
    assert dossier_res is not None
    assert dossier_res.zip_path is not None
    assert dossier_res.zip_path.is_file()
    assert len(exported_signals) == 1

    win.close()
    app.processEvents()
