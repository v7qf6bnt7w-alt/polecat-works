"""Validation suite for layered 2D DXF drawings and multi-page fabrication PDF packs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from ezdxf.filemanagement import readfile as dxf_readfile
from polecat_rt.cad_bridge.dfm_validator import validate_dfm
from polecat_rt.cad_bridge.drawing_pack import DRAWING_LAYERS, generate_drawing_pack
from polecat_rt.cad_bridge.generator import generate_motor_cad
from polecat_rt.config import DesignRequirements, ManufacturingProfile, MaterialId, PropellantId


def _sample_requirements() -> DesignRequirements:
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


def _collect_dxf_text(dxf_path: Path) -> str:
    doc = dxf_readfile(dxf_path)
    chunks: list[str] = []
    for ent in doc.modelspace():
        etype = ent.dxftype()
        if etype == "MTEXT":
            chunks.append(ent.text)  # type: ignore[attr-defined]
        elif etype in ("TEXT", "DIMENSION"):
            chunks.append(ent.dxf.text)
    return "\n".join(chunks)


class TestDrawingPackGeneration:
    def test_generates_layered_dxf_drawings_and_six_page_fabrication_pdf(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _sample_requirements()
        cad = generate_motor_cad(req, output_dir=tmp_path / "cad", db_path=db_path)
        dfm = validate_dfm(
            cad,
            profile=ManufacturingProfile.CNC_LATHE_MILL,
            memory_db_path=tmp_path / "mem.db",
            db_path=db_path,
        )

        run_id = "run-draw-001"
        pack = generate_drawing_pack(
            cad,
            run_id=run_id,
            output_dir=tmp_path / "drawings",
            dfm_report=dfm,
            fos_structural=1.92,
            thermal_soak_margin=0.22,
            peak_casing_temp_K=335.0,
            peak_nozzle_temp_K=1180.0,
            calibration_version="nominal-v1",
            db_path=db_path,
        )

        expected_keys = {"casing", "nozzle", "forward_bulkhead", "aft_ring", "motor_assembly"}
        assert set(pack.dxf_paths.keys()) == expected_keys

        for key, path in pack.dxf_paths.items():
            assert path.is_file(), f"Missing DXF for {key}"
            doc = dxf_readfile(path)
            layer_names = {layer.dxf.name for layer in doc.layers}
            assert set(DRAWING_LAYERS) <= layer_names

            msp = doc.modelspace()
            etypes = {ent.dxftype() for ent in msp}
            assert "LWPOLYLINE" in etypes
            assert "HATCH" in etypes
            assert "CIRCLE" in etypes
            assert "DIMENSION" in etypes
            assert "LEADER" in etypes
            assert "MTEXT" in etypes

            text_blob = _collect_dxf_text(path)
            assert "VIEW_SECTION" in text_blob
            assert "VIEW_FRONT" in text_blob
            assert "+/- 0.05" in text_blob
            assert "+/- 0.15" in text_blob
            assert "Ra 1.6 um" in text_blob

        # Verify part-specific callouts & dimension types
        nozzle_doc = dxf_readfile(pack.dxf_paths["nozzle"])
        nozzle_text = _collect_dxf_text(pack.dxf_paths["nozzle"])
        assert "r_t R" in nozzle_text
        assert "r_e R" in nozzle_text
        assert "Isomolded Graphite" in nozzle_text
        nozzle_dim_types = {
            e.dxf.dimtype for e in nozzle_doc.modelspace() if e.dxftype() == "DIMENSION"
        }
        # ezdxf dimtype bitfield mod 32: 0=linear, 2/5=angular, 4=radius
        assert 4 in {dt % 32 for dt in nozzle_dim_types}
        assert 5 in {dt % 32 for dt in nozzle_dim_types} or 2 in {
            dt % 32 for dt in nozzle_dim_types
        }

        bulkhead_text = _collect_dxf_text(pack.dxf_paths["forward_bulkhead"])
        assert "M10x1.0 - 6H" in bulkhead_text
        assert "6061-T6" in bulkhead_text

        # Verify BOM consistency & stock billet sizing
        assert len(pack.bom) == 4
        assert sum(item.finished_mass_kg for item in pack.bom) == pytest.approx(
            cad.total_dry_mass_kg, rel=1e-5
        )
        for item in pack.bom:
            assert item.stock_mass_kg > item.finished_mass_kg
            assert "Ø" in item.stock_billet_spec

        # Verify 6-page vector PDF (Cover Sheet + Assembly + 4 Part Drawings)
        assert pack.pdf_path.name == f"fabrication_pack_{run_id}.pdf"
        assert pack.pdf_path.is_file()
        pdf_bytes = pack.pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 50_000
        page_refs = re.findall(rb"/Type\s*/Page\b", pdf_bytes)
        assert len(page_refs) == 6
        assert pack.fos_structural == pytest.approx(1.92)
        assert pack.fos_thermal > 1.0
        assert pack.dfm_passed is True
