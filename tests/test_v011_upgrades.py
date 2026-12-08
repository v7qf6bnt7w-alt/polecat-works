"""End-to-end validation suite for Polecat Works desktop/bundle upgrades."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from polecat_rt.cad_bridge.export_bundle import ASSEMBLY_STEP_SPEC, export_cad_and_specs_bundle
from polecat_rt.cad_bridge.generator import generate_motor_cad, validate_step_file
from polecat_rt.cad_bridge.mesh_exporter import export_cad_and_fea_glb
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.external_solvers.topology_opt import run_topology_optimization

import polecat_rt

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def test_v011_version_and_pure_black_obsidian_theme() -> None:
    assert polecat_rt.__version__ == "1.1.0"
    styles_css = (REPO_ROOT / "polecatworks_app" / "src" / "styles.css").read_text(encoding="utf-8")
    app_tsx = (REPO_ROOT / "polecatworks_app" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "#000000" in styles_css or "#000000" in app_tsx
    assert (
        "obsidian" in styles_css.lower() or "carbon" in styles_css.lower() or "#090909" in app_tsx
    )


def test_v011_multipart_3d_assembly_and_stl_bundle(tmp_path: Path, db_path: Path) -> None:
    cad = generate_motor_cad(_sample_req(), output_dir=tmp_path / "cad", db_path=db_path)
    bundle = export_cad_and_fea_glb(cad, output_dir=tmp_path / "meshes")

    for part_key in ("casing", "nozzle", "forward_bulkhead", "aft_ring"):
        assert part_key in bundle.stl_paths
        assert bundle.stl_paths[part_key].is_file()
    assert bundle.glb_path.is_file()


def test_v011_three_zone_beso_topology(tmp_path: Path, db_path: Path) -> None:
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
    assert specs["polecat_version"] == polecat_rt.__version__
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
    icon_path = REPO_ROOT / "polecatworks_app" / "src-tauri" / "icons" / "icon.png"
    assert icon_path.is_file()
    with Image.open(icon_path) as im:
        assert im.mode == "RGBA"
    assert (REPO_ROOT / "logo_desktop.png").is_file()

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
    assert "logo_desktop.png" in txt or "icon.png" in txt

    autostart_link = auto_dir / "polecat-works.desktop"
    assert autostart_link.is_symlink()
    assert autostart_link.resolve() == desktop_file.resolve()
