"""End-to-end validation suite for Polecat Works desktop/bundle upgrades."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

import polecat
from polecat.cad.export_bundle import ASSEMBLY_STEP_SPEC, export_cad_and_specs_bundle
from polecat.cad.generator import generate_motor_cad, validate_step_file
from polecat.cad.mesh_exporter import export_cad_and_fea_glb
from polecat.config import DesignRequirements, MaterialId, PropellantId
from polecat.fea.topology_opt import run_topology_optimization
from polecat.gui.theme import ASSEMBLY_PART_COLORS, POLECAT_OBSIDIAN_QSS
from polecat.gui.viewport_3d import ASSEMBLY_PART_ORDER

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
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
        target_avg_thrust_N=800.0,
        burn_time_s=2.0,
        max_outer_diameter_m=0.075,
        design_chamber_pressure_Pa=5.0e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
    )


def test_v011_version_and_pure_black_obsidian_theme(
    tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from polecat.gui.main_window import PolecatMainWindow

    assert polecat.__version__ == "1.0.2"
    for token in (
        "#000000",
        "#090909",
        "#141414",
        "#242424",
        "#0D0D0D",
        "#1A1A1A",
        "#383838",
        "#F5F5F5",
        "#9CA3AF",
        "#FFFFFF",
        "#E11D48",
        "#F59E0B",
    ):
        assert token in POLECAT_OBSIDIAN_QSS

    app = _get_qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "theme_out",
        memory_db_path=tmp_path / "theme_mem.db",
        propellant_db_path=db_path,
    )
    assert f"v{polecat.__version__}" in win.windowTitle()
    bg_hex = win.viewport_3d._plotter.background_color.hex_rgb
    assert bg_hex.lower() == "#000000"
    win.close()
    app.processEvents()


def test_v011_multipart_3d_assembly_xray_slice_explode_and_visibility(
    tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import Qt

    from polecat.gui.viewport_3d import Polecat3DViewport

    cad = generate_motor_cad(_sample_req(), output_dir=tmp_path / "cad", db_path=db_path)
    bundle = export_cad_and_fea_glb(cad, output_dir=tmp_path / "meshes")

    for part_key in ASSEMBLY_PART_ORDER:
        assert part_key in bundle.stl_paths
        assert bundle.stl_paths[part_key].is_file()

    app = _get_qapp()
    vp = Polecat3DViewport()
    vp.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    vp.load_mesh_bundle(bundle)

    expected_actors = tuple(f"part_{k}" for k in ASSEMBLY_PART_ORDER)
    assert vp.named_actor_names == expected_actors

    state = vp.actor_state
    assert state["part_casing"]["opacity"] == pytest.approx(0.35)
    for key in ASSEMBLY_PART_ORDER:
        assert state[f"part_{key}"]["color"] == ASSEMBLY_PART_COLORS[key]
        assert state[f"part_{key}"]["n_points"] > 20

    # Casing X-Ray Opacity slider
    vp.casing_opacity_slider.setValue(100)
    assert vp.actor_state["part_casing"]["opacity"] == pytest.approx(1.0)

    # Axial Cross-Section Slicer at centerline (50%)
    vp.section_slider.setValue(50)
    sliced_state = vp.actor_state
    for actor_name in expected_actors:
        assert sliced_state[actor_name]["clipped"] is True
        assert sliced_state[actor_name]["n_points"] > 10
    vp.section_slider.setValue(0)

    # Exploded View Slider (100%)
    vp.explode_slider.setValue(100)
    exp_state = vp.actor_state
    assert exp_state["part_forward_bulkhead"]["translation_z_m"] < -0.01
    assert exp_state["part_casing"]["translation_z_m"] == pytest.approx(0.0)
    assert exp_state["part_nozzle"]["translation_z_m"] > 0.01
    assert (
        exp_state["part_aft_ring"]["translation_z_m"] > exp_state["part_nozzle"]["translation_z_m"]
    )
    vp.explode_slider.setValue(0)

    # Part visibility checkboxes
    vp.part_checkboxes["liner"].setChecked(False)
    assert "part_liner" not in vp.named_actor_names
    vp.part_checkboxes["liner"].setChecked(True)
    assert "part_liner" in vp.named_actor_names
    vp.close()
    app.processEvents()


def test_v011_three_zone_beso_topology_and_gui_dfm_audit(
    tmp_path: Path, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topo = run_topology_optimization(
        _sample_req(),
        output_dir=tmp_path / "topo_3zone",
        target_mass_reduction_fraction=0.35,
        max_iterations=10,
        db_path=db_path,
    )
    assert len(topo.zone_summaries) == 3
    zone_names = [z.zone_name for z in topo.zone_summaries]
    assert any("Bulkhead" in z for z in zone_names)
    assert any("Nozzle" in z for z in zone_names)
    assert any("Aft Retaining Collar" in z for z in zone_names)
    for z in topo.zone_summaries:
        assert z.keep_out_elements > 0
        assert z.design_elements > 0
    assert np.all(topo.element_densities[~topo.is_design_element] == 1.0)
    assert validate_step_file(topo.step_path).is_valid_solid

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from polecat.gui.main_window import PolecatMainWindow

    app = _get_qapp()
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_topo_out",
        memory_db_path=tmp_path / "gui_topo_mem.db",
        propellant_db_path=db_path,
    )
    win.topology_opt_checkbox.setChecked(True)
    win.topo_mass_reduction_slider.setValue(35)

    failures: list[str] = []
    worker = win.trigger_pipeline_run(run_fea=False, run_thermal=False)
    worker.runFailed.connect(failures.append)
    assert worker.wait(120_000)
    app.processEvents()

    assert failures == []
    audit_tbl = win.telemetry_tabs._audit_table
    row_texts: list[str] = []
    for r in range(audit_tbl.rowCount()):
        cells: list[str] = []
        for c in range(4):
            item = audit_tbl.item(r, c)
            cells.append(item.text() if item is not None else "")
        row_texts.append(" | ".join(cells))
    joined = "\n".join(row_texts)
    assert "Generative Topology Mass (Overall)" in joined
    assert "% saved" in joined
    assert "Aft Retaining Collar" in joined

    # Also test interactive CAD & Specs bundle export action method
    exported = win.export_active_cad_bundle(tmp_path / "gui_export")
    assert exported is not None
    assert exported.zip_path.is_file()
    assert exported.assembly_step_path.is_file()
    win.close()
    app.processEvents()


def test_v011_universal_ap214_export_bundle(tmp_path: Path, db_path: Path) -> None:
    cad = generate_motor_cad(_sample_req(), output_dir=tmp_path / "cad", db_path=db_path)
    bundle = export_cad_and_specs_bundle(
        cad,
        run_id="v011test",
        output_root=tmp_path / "bundles",
        db_path=db_path,
    )

    assert bundle.bundle_dir.is_dir()
    assert bundle.zip_path.is_file()
    assert bundle.assembly_step_path.is_file()

    step_text = bundle.assembly_step_path.read_text(encoding="utf-8")
    assert "AUTOMOTIVE_DESIGN" in step_text
    assert "COLOUR_RGB" in step_text
    for _key, step_label, _hex in ASSEMBLY_STEP_SPEC:
        assert step_label in step_text

    for expected_key in ("casing", "nozzle", "forward_bulkhead_topo", "aft_ring"):
        assert bundle.part_step_paths[expected_key].is_file()
        assert validate_step_file(bundle.part_step_paths[expected_key]).is_valid_solid

    specs = json.loads(bundle.specs_json_path.read_text(encoding="utf-8"))
    assert specs["polecat_version"] == polecat.__version__
    assert specs["performance"]["Pc_max_Pa"] > 1.0e6
    assert specs["performance"]["F_avg_N"] > 100.0
    assert specs["performance"]["I_sp_s"] > 50.0
    assert specs["performance"]["total_impulse_Ns"] > 200.0
    assert specs["materials"]["temperature_derated_FoS"] > 1.0
    assert specs["seals_and_tolerances"]["seal_gland_tolerance_mm"] == pytest.approx(0.05)

    datasheet = bundle.datasheet_md_path.read_text(encoding="utf-8")
    assert "Propellant Chemistry & Ballistic Performance" in datasheet
    assert "Nozzle Dimensions & O-Ring Tolerances" in datasheet

    with zipfile.ZipFile(bundle.zip_path, mode="r") as zf:
        names = zf.namelist()
        assert any(n.endswith("polecat_v011test_assembly.step") for n in names)
        assert any(n.endswith("polecat_v011test_specs.json") for n in names)
        assert any(n.endswith("polecat_v011test_datasheet.md") for n in names)


def test_v011_black_icon_and_desktop_launcher_autostart(tmp_path: Path) -> None:
    icon_path = REPO_ROOT / "assets" / "polecat_icon.png"
    assert icon_path.is_file()
    with Image.open(icon_path) as im:
        assert im.size == (512, 512)
        px = im.getpixel((0, 0))
        assert isinstance(px, tuple)
        assert px[:3] == (0, 0, 0)

    apps_dir = tmp_path / "applications"
    auto_dir = tmp_path / "autostart"
    env = os.environ.copy()
    env["DESKTOP_ENTRY_DIR"] = str(apps_dir)
    env["AUTOSTART_DIR"] = str(auto_dir)

    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "install_desktop.sh"), "--autostart"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    desktop_file = apps_dir / "polecat-works.desktop"
    assert desktop_file.is_file()
    txt = desktop_file.read_text(encoding="utf-8")
    assert "Name=Polecat Works\n" in txt
    assert "StartupWMClass=polecat-works" in txt
    assert "Terminal=false" in txt
    assert "QT_QPA_PLATFORM=wayland;xcb" in txt
    assert "assets/polecat_icon.png" in txt

    autostart_link = auto_dir / "polecat-works.desktop"
    assert autostart_link.is_symlink()
    assert autostart_link.resolve() == desktop_file.resolve()
