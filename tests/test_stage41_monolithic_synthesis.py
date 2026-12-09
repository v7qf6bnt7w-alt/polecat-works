"""Validation suite for Stage 41: Negative-Space Fluid Routing & Monolithic Synthesizer."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import polecat_sk
import pytest
import trimesh
from fastapi.testclient import TestClient

from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.kernel_router import (
    GeometryKernelMode,
    PicoGKPreset,
    is_picogk_available,
)
from polecat_rt.config import NozzleArchitecture, PropellantPairId, PropulsionRegime
from polecat_rt.solvers.monolithic_synthesizer import (
    AKL5_PRESET_SPEC,
    MonolithicSynthesisRequest,
    akl5_toroidal_aerospike_request,
    synthesize_monolithic_engine,
)


def _check_glb(glb_path: Path) -> dict[str, set[str]]:
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF"
    scene = trimesh.load(glb_path, file_type="glb")
    assert isinstance(scene, trimesh.Scene)
    json_len = struct.unpack("<I", raw[12:16])[0]
    gltf_json = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    mesh_attrs: dict[str, set[str]] = {}
    for m in gltf_json.get("meshes", []):
        mesh_attrs[str(m.get("name", ""))] = set(m["primitives"][0]["attributes"].keys())
    return mesh_attrs


class TestStage41RustFluidRouting:
    @pytest.mark.parametrize("std", ["AN-6", "AN-8", "AN-12", "BOLTED_FLANGE"])
    def test_inlet_port_boss_lpbf_overhang_and_wrench_clearance(self, std: str) -> None:
        boss = polecat_sk.InletPortBoss(
            standard=std,
            tilt_from_horizontal_deg=35.0,  # Clamped >= 45 deg for LPBF
        )
        assert boss.overhang_angle_deg >= 45.0
        assert boss.wrench_clearance_mm > boss.bore_diameter_mm
        assert boss.fluid_bore_sdf().distance(0.040, 0.0, -0.10) < 0.0

    @pytest.mark.parametrize("injector_arch", ["COAXIAL_SWIRL", "LIKE_DOUBLET", "PINTLE"])
    @pytest.mark.parametrize("nozzle_kind", ["TOROIDAL_AEROSPIKE", "RAO_BELL", "DE_LAVAL_CONICAL"])
    def test_monolithic_engine_body_all_topologies_and_injectors(
        self, injector_arch: str, nozzle_kind: str
    ) -> None:
        if nozzle_kind == "TOROIDAL_AEROSPIKE":
            body = polecat_sk.MonolithicEngineBody(
                nozzle_kind=nozzle_kind,
                injector_arch=injector_arch,
                ox_orifice_diameter_m=0.0004,  # Clamped >= 0.65 mm
                fuel_orifice_diameter_m=0.0005,
                voxel_size_mm=2.2,
            )
        else:
            body = polecat_sk.MonolithicEngineBody(
                nozzle_kind=nozzle_kind,
                injector_arch=injector_arch,
                ox_port_standard="AN-12",
                fuel_port_standard="BOLTED_FLANGE",
                chamber_z_m=[-0.08, -0.02, 0.01, 0.06],
                chamber_r_inner_m=[0.032, 0.032, 0.015, 0.028],
                coolant_passes=2,
                ox_orifice_diameter_m=0.0004,
                fuel_orifice_diameter_m=0.0004,
                voxel_size_mm=2.2,
            )
        rep = body.build()
        assert rep.mesh.triangle_count > 100
        assert rep.wet_fluid_mesh.triangle_count > 100
        assert rep.solid_volume_cm3 > 20.0
        assert rep.wet_fluid_volume_cm3 > 10.0
        assert rep.min_orifice_diameter_mm >= 0.65 - 1e-5
        assert rep.ox_manifold_inlet_area_mm2 > rep.ox_manifold_tail_area_mm2
        assert len(rep.port_summaries) == 2
        assert len(rep.sensor_taps) == 2


class TestMonolithicSynthesizerEndToEnd:
    @pytest.mark.parametrize(
        "kernel_mode",
        [GeometryKernelMode.POLECAT_NATIVE, GeometryKernelMode.HYBRID_FUSION],
    )
    def test_akl5_toroidal_aerospike_synthesis(
        self, tmp_path: Path, db_path: Path, kernel_mode: GeometryKernelMode
    ) -> None:
        req = akl5_toroidal_aerospike_request(kernel_mode=kernel_mode, voxel_size_mm=2.1)
        res = synthesize_monolithic_engine(req, output_root=tmp_path / "outputs", db_path=db_path)

        assert abs(res.avg_thrust_N - 5000.0) / 5000.0 < 0.25
        assert res.injector_stiffness_ratio >= 0.15
        assert res.orifice_d_ox_mm >= 0.65
        assert res.orifice_d_fuel_mm >= 0.65
        assert res.aerospike_sl_gain_pct is not None and res.aerospike_sl_gain_pct > 0.0
        assert res.kernel_result.preset is PicoGKPreset.MONOLITHIC_ENGINE
        assert res.kernel_result.glb_path.is_file()
        assert res.kernel_result.fem is not None
        assert res.kernel_result.fem.s_vm_max_pa > 0.0

        mesh_attrs = _check_glb(res.kernel_result.glb_path)
        assert "monolithic_body" in mesh_attrs
        assert {"_von_mises_pa", "_temp_k", "COLOR_0"} <= mesh_attrs["monolithic_body"]

        if kernel_mode is GeometryKernelMode.HYBRID_FUSION and is_picogk_available():
            assert res.kernel_result.vdb_path is not None and res.kernel_result.vdb_path.is_file()

    def test_hybrid_and_rao_bell_monolithic_synthesis(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        hybrid_req = MonolithicSynthesisRequest(
            preset_name="LOX/Paraffin Monolithic Hybrid",
            propulsion_regime=PropulsionRegime.HYBRID,
            nozzle_architecture=NozzleArchitecture.RAO_BELL,
            propellant_pair_id=PropellantPairId.HYBRID_LOX_PARAFFIN,
            of_ratio=2.4,
            target_avg_thrust_N=2500.0,
            design_chamber_pressure_Pa=3.5e6,
            max_outer_diameter_m=0.14,
            injector_architecture="PINTLE",
            voxel_size_mm=2.2,
        )
        res = synthesize_monolithic_engine(
            hybrid_req, output_root=tmp_path / "outputs", db_path=db_path
        )
        assert res.injector_stiffness_ratio >= 0.15
        assert res.kernel_result.glb_path.is_file()
        assert res.kernel_result.fem is not None and res.kernel_result.fem.s_vm_max_pa > 0.0


class TestMonolithicFastAPIRoutes:
    def test_presets_and_synthesize_endpoints(self, tmp_path: Path, db_path: Path) -> None:
        api = create_app(
            outputs_root=tmp_path / "outputs",
            memory_db_path=tmp_path / "mem.db",
            propellant_db_path=db_path,
            max_workers=1,
        )
        with TestClient(api) as client:
            pr_res = client.get("/api/monolithic/presets")
            assert pr_res.status_code == 200
            presets_json = pr_res.json()
            assert presets_json["presets"][0]["preset_id"] == AKL5_PRESET_SPEC["preset_id"]

            syn_res = client.post(
                "/api/monolithic/synthesize",
                json={
                    **AKL5_PRESET_SPEC,
                    "geometry_kernel": "HYBRID_FUSION",
                    "voxel_size_mm": 2.2,
                },
            )
            assert syn_res.status_code == 200
            data = syn_res.json()
            assert data["injector"]["stiffness_ratio"] >= 0.15
            assert data["kernel"]["triangle_count"] > 100
            glb_res = client.get(data["kernel"]["glb_url"])
            assert glb_res.status_code == 200
            assert glb_res.content[:4] == b"glTF"
