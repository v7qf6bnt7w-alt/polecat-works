"""Validation suite for the homogenized PicoGK OpenVDB / polecat_gk / polecat_sk kernel router."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

from polecat_rt.api.server import build_picogk_voxel_assembly as server_build_picogk
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.kernel_router import (
    GeometryKernelMode,
    KernelAssemblyRequest,
    PicoGKPreset,
    build_picogk_voxel_assembly,
    is_picogk_available,
    route_geometry_kernel,
)


def _inspect_glb(glb_path: Path) -> tuple[set[str], dict[str, set[str]]]:
    data = glb_path.read_bytes()
    assert data[:4] == b"glTF"
    json_len = struct.unpack("<I", data[12:16])[0]
    gltf_json = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    nodes = {str(n.get("name", "")) for n in gltf_json.get("nodes", [])}
    mesh_attrs: dict[str, set[str]] = {}
    for m in gltf_json.get("meshes", []):
        m_name = str(m.get("name", ""))
        attrs = set(m["primitives"][0]["attributes"].keys())
        mesh_attrs[m_name] = attrs
    return nodes, mesh_attrs


class TestKernelRouter:
    @pytest.mark.parametrize(
        "mode",
        [
            GeometryKernelMode.POLECAT_NATIVE,
            GeometryKernelMode.PICOGK_OPENVDB,
            GeometryKernelMode.HYBRID_FUSION,
        ],
    )
    @pytest.mark.parametrize(
        "preset",
        [
            PicoGKPreset.REGEN_JACKET_LATTICE,
            PicoGKPreset.HOLLOW_NOZZLE,
            PicoGKPreset.AEROSPIKE_PLUG,
        ],
    )
    def test_route_geometry_kernel_across_modes_and_presets(
        self,
        tmp_path: Path,
        db_path: Path,
        mode: GeometryKernelMode,
        preset: PicoGKPreset,
    ) -> None:
        req = KernelAssemblyRequest(
            kernel_mode=mode,
            preset=preset,
            outer_diameter_m=0.075,
            length_m=0.16,
            wall_thickness_m=0.0045,
            voxel_size_mm=1.6,
            run_fem=True,
            export_vdb=True,
        )
        res = route_geometry_kernel(req, output_root=tmp_path / "outputs", db_path=db_path)

        assert res.glb_path.is_file()
        assert res.vertex_count > 100
        assert res.triangle_count > 100
        assert res.enclosed_volume_cm3 > 1.0
        assert res.dfm.min_wall_thickness_mm > 0.0
        if preset is not PicoGKPreset.REGEN_JACKET_LATTICE:
            assert res.dfm.min_wall_thickness_mm >= 0.70
        assert res.fem is not None
        assert res.fem.converged
        assert res.fem.s_vm_max_pa > 0.0
        assert res.fem.fos_actual > 0.0

        loaded = trimesh.load(res.glb_path, file_type="glb")
        assert isinstance(loaded, trimesh.Scene)
        nodes, mesh_attrs = _inspect_glb(res.glb_path)
        assert set(res.part_names) <= nodes
        for pname in res.part_names:
            assert {"_von_mises_pa", "_temp_k", "COLOR_0"} <= mesh_attrs[pname]

        if is_picogk_available() and mode in (
            GeometryKernelMode.PICOGK_OPENVDB,
            GeometryKernelMode.HYBRID_FUSION,
        ):
            assert res.picogk_native_loaded
            assert res.vdb_path is not None and res.vdb_path.is_file()

    def test_server_reexports_single_builder(self) -> None:
        assert server_build_picogk is build_picogk_voxel_assembly


class TestPicoGKFastAPIEndpoint:
    def test_catalog_and_voxel_kernel_endpoint_and_artifact_routes(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        out_root = tmp_path / "outputs"
        mem_db = tmp_path / "mem.db"
        api = create_app(
            outputs_root=out_root,
            memory_db_path=mem_db,
            propellant_db_path=db_path,
            max_workers=1,
        )

        with TestClient(api) as client:
            cat_res = client.get("/api/catalog")
            assert cat_res.status_code == 200
            cat_json = cat_res.json()
            assert set(cat_json["geometry_kernels"]) == {
                "POLECAT_NATIVE",
                "PICOGK_OPENVDB",
                "HYBRID_FUSION",
            }

            post_res = client.post(
                "/api/picogk/voxel-kernel",
                json={
                    "kernel_mode": "HYBRID_FUSION",
                    "preset": "regen_jacket_lattice",
                    "outer_diameter_m": 0.085,
                    "length_m": 0.18,
                    "wall_thickness_m": 0.0045,
                    "voxel_size_mm": 1.6,
                    "material_id": "CuCrZr_Inconel625_Bimetallic",
                    "chamber_pressure_Pa": 5.5e6,
                    "run_fem": True,
                    "export_vdb": True,
                },
            )
            assert post_res.status_code == 200
            payload = post_res.json()
            assert payload["pico_id"] == payload["artifact_id"]
            assert payload["triangle_count"] > 100
            assert payload["dfm"]["min_wall_thickness_mm"] > 0.5
            assert payload["fem"]["converged"] is True

            glb_res = client.get(payload["glb_url"])
            assert glb_res.status_code == 200
            assert glb_res.content[:4] == b"glTF"

            if payload["vdb_url"]:
                vdb_res = client.get(payload["vdb_url"])
                assert vdb_res.status_code == 200
                assert len(vdb_res.content) > 64
