"""End-to-end tests for Stage 22 Autonomous Trade-Study Campaign Engine & Monitor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from polecat.learning.campaign_runner import (
    list_campaign_candidates,
    list_campaign_checkpoints,
    load_campaign_manifest,
    run_trade_study_campaign,
)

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


def test_yaml_and_json_campaign_manifest_loading(tmp_path: Path) -> None:
    yaml_path = tmp_path / "campaign.yaml"
    yaml_path.write_text(
        """
name: YAML Multi-Regime Trade Study
target_avg_thrust_N: 1200.0
burn_time_s: 3.0
max_outer_diameter_m: 0.095
propellants:
  - KNSO
  - KNDX
  - LOX/Ethanol_E100
  - N2O/HTPB
casing_materials:
  - Al_6061_T6
  - SS_304L
  - Inconel_625
chamber_pressures_bar: [20, 40, 60, 80]
nozzle_topologies: [CONICAL, RAO_BELL, TOROIDAL_AEROSPIKE]
""",
        encoding="utf-8",
    )
    m_yaml = load_campaign_manifest(yaml_path)
    assert m_yaml.name == "YAML Multi-Regime Trade Study"
    assert m_yaml.propellants == ("KNSO", "KNDX", "LOX/Ethanol_E100", "N2O/HTPB")
    assert m_yaml.casing_materials == ("Al_6061_T6", "SS_304L", "Inconel_625")
    assert m_yaml.chamber_pressures_bar == (20.0, 40.0, 60.0, 80.0)
    assert m_yaml.nozzle_topologies == ("CONICAL", "RAO_BELL", "TOROIDAL_AEROSPIKE")

    json_path = tmp_path / "campaign.json"
    json_path.write_text(
        json.dumps(
            {
                "name": "JSON Trade Study",
                "propellants": ["KNSO", "LOX/Ethanol_E100"],
                "casing_materials": ["Al_6061_T6", "Inconel_625"],
                "chamber_pressures_bar": [30.0, 60.0],
                "nozzle_topologies": ["RAO_BELL", "TOROIDAL_AEROSPIKE"],
            }
        ),
        encoding="utf-8",
    )
    m_json = load_campaign_manifest(json_path)
    assert m_json.name == "JSON Trade Study"
    assert len(m_json.propellants) == 2


def test_active_learning_campaign_pause_resume_retrain_and_report(
    tmp_path: Path, db_path: Path
) -> None:
    manifest_yaml = tmp_path / "compact_trade.yaml"
    manifest_yaml.write_text(
        """
name: Polecat Overnight Compact Trade Study
campaign_id: camp_stage22_test
target_avg_thrust_N: 950.0
burn_time_s: 2.4
max_outer_diameter_m: 0.088
propellants: [KNSO, LOX/Ethanol_E100, N2O/HTPB]
casing_materials: [Al_6061_T6, Inconel_625]
chamber_pressures_bar: [30, 60]
nozzle_topologies: [CONICAL, TOROIDAL_AEROSPIKE]
max_active_learning_rounds: 1
top_k_truth_verify_per_round: 1
retrain_surrogate_every: 1
run_full_fea_cfd_dfm: true
""",
        encoding="utf-8",
    )
    mem_db = tmp_path / "polecat_memory.db"
    out_dir = tmp_path / "campaigns"

    # 1. Pause cleanly mid-campaign at 5/24 combinations
    paused_res = run_trade_study_campaign(
        manifest_yaml,
        output_dir=out_dir,
        max_evaluations_before_pause=5,
        memory_db_path=mem_db,
        db_path=db_path,
    )
    assert paused_res.status == "PAUSED"
    assert paused_res.report is None
    assert len(paused_res.candidates) == 5

    ckpts = list_campaign_checkpoints(db_path=mem_db)
    assert len(ckpts) == 1
    assert ckpts[0].status == "PAUSED"
    assert ckpts[0].cursor_index == 5
    assert ckpts[0].total_combinations == 24

    # 2. Resume from SQLite checkpoint to completion with active-learning FEA+CFD+DFM & retrain
    final_res = run_trade_study_campaign(
        manifest_yaml,
        resume_campaign_id=paused_res.campaign_id,
        output_dir=out_dir,
        memory_db_path=mem_db,
        db_path=db_path,
    )
    assert final_res.status == "COMPLETED"
    assert len(final_res.candidates) == 24
    assert len(final_res.pareto_candidates) >= 2
    assert final_res.verified_count >= 1
    assert final_res.surrogate_retrain_count >= 1

    # Verify all regimes and nozzle topologies represented
    regimes_seen = {c.regime for c in final_res.candidates}
    assert "SOLID" in regimes_seen
    assert "LIQUID_REGEN" in regimes_seen
    assert "HYBRID" in regimes_seen
    topologies_seen = {c.nozzle_topology for c in final_res.candidates}
    assert "CONICAL" in topologies_seen
    assert "TOROIDAL_AEROSPIKE" in topologies_seen

    # 3. Pugh Decision Matrix + PDF & self-contained HTML report checks
    pugh = final_res.pugh_matrix
    assert len(pugh.rows) == 24
    totals = [r.weighted_total for r in pugh.rows]
    assert totals == sorted(totals, reverse=True)
    assert pugh.recommended_candidate_id == pugh.rows[0].candidate_id
    assert pugh.rows[0].recommendation == "RECOMMENDED BASELINE"

    rep = final_res.report
    assert rep is not None
    assert rep.pdf_path.is_file()
    assert rep.pdf_path.read_bytes().startswith(b"%PDF-")
    assert rep.html_path.is_file()
    html_txt = rep.html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_txt
    assert pugh.recommended_candidate_id in html_txt

    # 4. Workstation Campaign Monitor GUI + interactive filtering & checkpoint reload
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from polecat.gui.telemetry_tabs import PolecatTelemetryTabs

    app = _get_qapp()
    tabs = PolecatTelemetryTabs(memory_db_path=mem_db)
    panel = tabs.campaign_panel
    loaded = panel.load_campaign_from_db(final_res.campaign_id, memory_db_path=mem_db)
    assert len(loaded) == 24
    assert panel.campaign_status == "COMPLETED"

    # Interactive filter by material
    panel.material_filter_combo.setCurrentText("Inconel_625")
    assert len(panel.filtered_candidates) == 12
    assert all(c.casing_material == "Inconel_625" for c in panel.filtered_candidates)

    # Filter by propellant + Pareto front only
    panel.propellant_filter_combo.setCurrentText("KNSO")
    assert all(c.propellant_label == "KNSO" for c in panel.filtered_candidates)

    panel.material_filter_combo.setCurrentText("All")
    panel.propellant_filter_combo.setCurrentText("All")
    panel.pareto_only_checkbox.setChecked(True)
    assert len(panel.filtered_candidates) == len(final_res.pareto_candidates)
    assert all(c.is_pareto for c in panel.filtered_candidates)

    # DB readback consistency check
    db_cands = list_campaign_candidates(final_res.campaign_id, db_path=mem_db)
    assert len(db_cands) == 24

    tabs.close()
    app.processEvents()
