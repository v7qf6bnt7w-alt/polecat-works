"""Stage 44 verification suite: 2D Aerospace Blueprints & Complete Qualification Pack."""

from __future__ import annotations

import json
import zipfile

import ezdxf
from fastapi.testclient import TestClient

from polecat_rt.api.server import app
from polecat_rt.cad_bridge.blueprint_generator import (
    BlueprintMetadata,
    QualificationPackRequest,
    build_complete_manufacturing_qualification_pack,
    generate_engineering_blueprints,
)


def test_generate_engineering_blueprints_light_and_dark_from_sparse_field(tmp_path) -> None:
    import polecat_sk

    outer = polecat_sk.SdfNode.cylinder(0.028, 0.080)
    inner = polecat_sk.SdfNode.cylinder(0.018, 0.090)
    annulus = polecat_sk.SdfNode.cylinder(0.032, 0.014).translate(0.0, 0.0, -0.025)
    body_sdf = outer.smooth_union(annulus, 0.002, mode="g2").subtract(inner)
    field = polecat_sk.SparseField.from_sdf(body_sdf, voxel_size_mm=1.8, padding_voxels=3.0)

    meta = BlueprintMetadata(
        part_number="PCW-TEST-4401",
        revision="REV-B",
        title="CUCRZR REGEN THRUSTER",
        material="CuCrZr / Inconel 625",
        mass_kg=2.60,
        ox_port_standard="AN-8",
        fuel_port_standard="AN-6",
        throat_label="ANNULAR THROAT GAP",
        throat_dim_mm=4.40,
        throat_tol_mm=0.03,
        min_liner_thickness_mm=1.75,
    )

    for theme in ("light", "dark"):
        bundle = generate_engineering_blueprints(
            output_dir=tmp_path / theme,
            theme=theme,
            sparse_field=field,
            metadata=meta,
        )
        assert bundle.sheet_count == 2
        assert bundle.pdf_path.is_file()
        pdf_bytes = bundle.pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 5000

        assert len(bundle.svg_paths) == 2
        svg1_txt = bundle.svg_paths[0].read_text(encoding="utf-8")
        svg2_txt = bundle.svg_paths[1].read_text(encoding="utf-8")
        assert "<svg" in svg1_txt and "PCW-TEST-4401" in svg1_txt
        assert "0.03" in svg1_txt and "CG" in svg1_txt and "LPBF" in svg1_txt
        assert "SAE J1926" in svg2_txt and "AS568" in svg2_txt

        assert bundle.dxf_path.is_file()
        doc = ezdxf.readfile(bundle.dxf_path)
        layer_names = {layer.dxf.name for layer in doc.layers}
        assert {
            "OUTLINE",
            "CENTERLINE",
            "DIMENSIONS",
            "GDT_CALLOUTS",
            "HATCH",
            "CG_SYMBOL",
            "TITLE_BLOCK",
        }.issubset(layer_names)


def test_complete_qualification_pack_structure_and_contents(tmp_path) -> None:
    req = QualificationPackRequest(
        voxel_size_mm=2.2,
        part_number="PCW-AKL5-4401",
        revision="REV-A",
        primary_blueprint_theme="dark",
    )
    res = build_complete_manufacturing_qualification_pack(req, output_root=tmp_path)

    assert res.zip_path.is_file()
    assert res.step_path.is_file()
    assert "ISO-10303-21" in res.step_path.read_text(encoding="utf-8", errors="ignore")
    assert res.stl_path.is_file() and res.glb_path.is_file()
    assert res.cli_path.is_file() and "$$HEADERSTART" in res.cli_path.read_text(encoding="utf-8")
    assert res.ngc_path.is_file() and len(res.ngc_path.read_text(encoding="utf-8")) > 50
    assert res.redline_h_path.is_file() and "POLECAT_REDLINES_" in res.redline_h_path.read_text(
        encoding="utf-8"
    )
    assert res.fmea_md_path.is_file() and res.fmea_json_path.is_file()
    assert len(res.sha256_manifest) >= 18

    with zipfile.ZipFile(res.zip_path, "r") as zf:
        names = set(zf.namelist())
        expected_prefixes = (
            "01_CAD_BRep_STEP/",
            "02_Manufacturing_CAM_LPBF/",
            "03_Blueprints_2D/",
            "04_Physics_FEA_FMEA_Dossier/",
        )
        for prefix in expected_prefixes:
            assert any(n.startswith(prefix) for n in names), f"Missing folder {prefix}"

        assert "01_CAD_BRep_STEP/engine_analytical.step" in names
        assert "01_CAD_BRep_STEP/engine_monolithic.stl" in names
        assert "01_CAD_BRep_STEP/engine_assembly.glb" in names
        assert "02_Manufacturing_CAM_LPBF/lpbf_slices.cli" in names
        assert "02_Manufacturing_CAM_LPBF/post_machining_ports_flanges.ngc" in names
        assert "02_Manufacturing_CAM_LPBF/dfm_overhang_powder_report.json" in names
        assert "03_Blueprints_2D/blueprints_workshop_light.pdf" in names
        assert "03_Blueprints_2D/blueprints_publication_dark.pdf" in names
        assert "03_Blueprints_2D/engine_blueprint.dxf" in names
        assert "04_Physics_FEA_FMEA_Dossier/cht_thermal_chf_stress_plots.png" in names
        assert "04_Physics_FEA_FMEA_Dossier/cycle_balance.json" in names
        assert "04_Physics_FEA_FMEA_Dossier/polecat_redlines.h" in names
        assert "04_Physics_FEA_FMEA_Dossier/fmea_certification_report.md" in names
        assert "04_Physics_FEA_FMEA_Dossier/RELEASE_MANIFEST.json" in names

        manifest = json.loads(zf.read("04_Physics_FEA_FMEA_Dossier/RELEASE_MANIFEST.json"))
        assert manifest["part_number"] == "PCW-AKL5-4401"
        assert len(manifest["sha256"]) >= 18


def test_fastapi_qualification_pack_endpoint_and_preserved_picogk_route() -> None:
    client = TestClient(app)

    resp = client.post(
        "/api/qualification-pack/export",
        json={
            "voxel_size_mm": 2.4,
            "part_number": "PCW-API-4401",
            "primary_blueprint_theme": "light",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["zip_url"].endswith(".zip")
    assert len(data["archive_entries"]) >= 18

    zip_resp = client.get(data["zip_url"])
    assert zip_resp.status_code == 200 and zip_resp.content[:2] == b"PK"

    pdf_resp = client.get(data["blueprint_pdf_light_url"])
    assert pdf_resp.status_code == 200 and pdf_resp.content.startswith(b"%PDF-")

    dxf_resp = client.get(data["blueprint_dxf_url"])
    assert dxf_resp.status_code == 200 and len(dxf_resp.content) > 100

    svg_resp = client.get(data["blueprint_svg_urls"][0])
    assert svg_resp.status_code == 200 and b"<svg" in svg_resp.content

    # Confirm preserved POST /api/picogk/voxel-kernel remains intact
    pico_resp = client.post(
        "/api/picogk/voxel-kernel",
        json={
            "preset": "regen_jacket_lattice",
            "kernel_mode": "POLECAT_NATIVE",
            "voxel_size_mm": 2.4,
            "run_fem": False,
        },
    )
    assert pico_resp.status_code == 200, pico_resp.text
    assert pico_resp.json()["glb_url"].endswith(".glb")
