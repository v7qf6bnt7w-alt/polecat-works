"""Stage 37 validation: 4-pillar architecture, polecat_sk ShapeKernel & Tauri v2 desktop."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from polecat_rt.api.server import create_app
from polecat_rt.cad_bridge.shape_kernel import (
    SHAPE_KERNEL_AVAILABLE,
    BaseCylinder,
    BaseLens,
    BasePipe,
    BaseRing,
    ConstantVelocityManifold,
    LineModulation,
    RibbedPressureShell,
    SurfaceModulation,
    build_monolithic_injector_crown,
)
from polecat_rt.external_solvers.native_solver import FEA_KERNEL_AVAILABLE, solve_native_voxel_fem
from polecat_rt.geom_sdf import SparseField

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_four_pillar_workspace_isolation_and_logo() -> None:
    """Verify Cargo workspace isolation, 4-pillar layout, legacy removal & desktop logo."""
    root_cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert root_cargo["workspace"]["members"] == [
        "polecat_gk",
        "polecat_sk",
        "polecat_rt/rust_compute",
    ]
    assert "polecatworks_app/src-tauri" in root_cargo["workspace"]["exclude"]

    # Pillar 1: pure Rust geometry kernel with ZERO Python/PyO3 dependencies
    gk_cargo = tomllib.loads((REPO_ROOT / "polecat_gk" / "Cargo.toml").read_text(encoding="utf-8"))
    assert gk_cargo["lib"]["crate-type"] == ["rlib"]
    gk_deps = set(gk_cargo.get("dependencies", {}).keys())
    assert "pyo3" not in gk_deps
    assert not any("python" in dep.lower() for dep in gk_deps)

    # Pillar 2: ShapeKernel depends on polecat_gk via workspace path
    sk_cargo = tomllib.loads((REPO_ROOT / "polecat_sk" / "Cargo.toml").read_text(encoding="utf-8"))
    assert sk_cargo["dependencies"]["polecat_gk"] == {"path": "../polecat_gk"}
    assert "cdylib" in sk_cargo["lib"]["crate-type"]

    # Pillar 3: Runtime compute depends on polecat_gk via workspace path
    rt_cargo = tomllib.loads(
        (REPO_ROOT / "polecat_rt" / "rust_compute" / "Cargo.toml").read_text(encoding="utf-8")
    )
    assert rt_cargo["dependencies"]["polecat_gk"] == {"path": "../../polecat_gk"}
    assert "cdylib" in rt_cargo["lib"]["crate-type"]

    # Legacy PySide6/PyVistaQt and polecat_core directories removed cleanly
    assert not (REPO_ROOT / "polecat").exists()
    assert not (REPO_ROOT / "polecat_core").exists()

    py_meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps_joined = "\n".join(py_meta["project"]["dependencies"]).lower()
    for banned in ("pyside6", "pyvistaqt", "pyqtgraph"):
        assert banned not in deps_joined

    # Logo & installer wiring for polecatworks_app
    root_logo = REPO_ROOT / "logo_desktop.png"
    assert root_logo.is_file()
    app_logo = REPO_ROOT / "polecatworks_app" / "public" / "logo_desktop.png"
    assert app_logo.is_file()
    for icon_name in ("32x32.png", "128x128.png", "128x128@2x.png", "icon.png"):
        icon_p = REPO_ROOT / "polecatworks_app" / "src-tauri" / "icons" / icon_name
        assert icon_p.is_file()
        with Image.open(icon_p) as im:
            assert im.mode == "RGBA"

    install_sh = (REPO_ROOT / "scripts" / "install_desktop.sh").read_text(encoding="utf-8")
    assert "polecat_sk/Cargo.toml" in install_sh
    assert "polecat_rt/rust_compute/Cargo.toml" in install_sh
    assert "polecatworks_app" in install_sh
    assert "logo_desktop.png" in install_sh


def test_shapekernel_modulations_and_base_shapes() -> None:
    """Verify 1D/2D ShapeKernel modulations, BaseShapes, Offset & cross-crate PGSF FEM."""
    assert SHAPE_KERNEL_AVAILABLE is True
    assert FEA_KERNEL_AVAILABLE is True
    assert LineModulation is not None
    assert SurfaceModulation is not None
    assert BaseCylinder is not None
    assert BasePipe is not None
    assert BaseRing is not None
    assert BaseLens is not None
    assert SparseField is not None

    lm_cls = cast(Any, LineModulation)
    sm_cls = cast(Any, SurfaceModulation)
    cyl_cls = cast(Any, BaseCylinder)
    pipe_cls = cast(Any, BasePipe)
    ring_cls = cast(Any, BaseRing)
    lens_cls = cast(Any, BaseLens)
    sf_cls = cast(Any, SparseField)

    c = lm_cls.constant(0.004)
    lin = lm_cls.linear(0.002, 0.006)
    spl = lm_cls.spline([0.0, 0.5, 1.0], [0.003, 0.005, 0.004], cubic=True)
    harm = lm_cls.harmonic(0.004, 0.001, cycles=2.0, phase_rad=0.0)
    # Physics-field lookup: higher q_wall at middle throat produces thicker wall
    phys = lm_cls.from_physics_field(
        [0.0, 0.5, 1.0],
        [2.0e6, 12.0e6, 3.0e6],
        scale=5.0e-10,
        bias=0.0015,
        min_val=0.001,
        max_val=0.012,
    )
    assert phys.eval(0.5) > phys.eval(0.0)
    assert phys.eval(0.5) > phys.eval(1.0)
    assert c.add(lin).eval(0.5) == pytest.approx(0.008, rel=1e-5)
    assert c.mul(lm_cls.constant(2.0)).eval(0.2) == pytest.approx(0.008, rel=1e-5)
    lo, hi = harm.min_max()
    assert hi > lo

    s_const = sm_cls.constant(0.018)
    s_line = sm_cls.from_line_z(spl)
    s_rip = sm_cls.harmonic_ripple(0.024, 0.0015, n_circ=6.0, n_axial=1.0, helix_twist_rad=0.5)
    s_grid = sm_cls.from_grid(3, 2, [0.020, 0.022, 0.021, 0.023, 0.020, 0.022])
    s_ribs = sm_cls.helical_ribs(0.024, 6, 0.002, rib_width_rad=0.14, twist_rad=0.4)
    assert s_grid.eval(0.0, 0.5) > 0.019
    assert s_ribs.add(sm_cls.constant(0.001)).eval(0.0, 0.5) > s_line.eval(0.0, 0.5)

    cyl = cyl_cls(-0.015, 0.015, s_const)
    pipe = pipe_cls(-0.020, 0.020, sm_cls.constant(0.012), s_rip)
    ring = ring_cls(0.018, lm_cls.constant(0.026), lm_cls.constant(0.004), lm_cls.constant(0.004))
    lens = lens_cls(0.016, lm_cls.constant(-0.022), lm_cls.linear(-0.017, -0.019))
    assert cyl.distance(0.0, 0.0, 0.0) < 0.0
    assert ring.distance(0.026, 0.0, 0.018) < 0.0
    assert lens.distance(0.0, 0.0, -0.020) < 0.0

    combined = pipe.as_sdf().smooth_union(ring.as_sdf(), 0.002).offset(0.001)
    field = sf_cls.from_sdf(
        combined,
        voxel_size_mm=2.5,
        bounds_min=(-0.036, -0.036, -0.028),
        bounds_max=(0.036, 0.036, 0.028),
    )
    raw = field.to_bytes()
    assert raw[:4] == b"PGSF"
    reloaded = sf_cls.from_bytes(raw)
    assert reloaded.active_brick_count == field.active_brick_count
    assert reloaded.memory_bytes == field.memory_bytes

    # Cross-crate SparseField (polecat_sk) -> native cut-voxel FEM (polecat_rt_core)
    fem = solve_native_voxel_fem(
        reloaded,
        base_cell_size_mm=3.5,
        octree_levels=1,
        fix_mode="clamped_z_min",
    )
    assert fem.thermal_converged is True
    assert fem.structural_converged is True
    assert fem.cut_cell_count > 50


def test_constant_velocity_manifold_ribbed_shell_and_monolithic_crown(tmp_path: Path) -> None:
    """Verify A(phi) manifold tapering, LPBF overhang clamping & MonolithicInjectorCrown."""
    man_cls = cast(Any, ConstantVelocityManifold)
    rib_cls = cast(Any, RibbedPressureShell)
    lm_cls = cast(Any, LineModulation)

    area_inlet = 6.5e-5
    manifold = man_cls(
        z_center_m=0.04,
        r_major_m=0.036,
        area_inlet_m2=area_inlet,
        inlet_phi_rad=0.0,
        min_area_fraction=0.15,
    )
    a0 = manifold.area_at_phi(0.01)
    a_mid = manifold.area_at_phi(math.pi)
    a_tail = manifold.area_at_phi(1.90 * math.pi)
    assert a0 == pytest.approx(area_inlet * (1.0 - 0.01 / (2.0 * math.pi)), rel=1e-4)
    assert a_mid == pytest.approx(area_inlet * 0.5, rel=1e-4)
    assert a0 > a_mid > a_tail >= area_inlet * 0.15 - 1e-10
    assert manifold.radius_at_phi(0.01) > manifold.radius_at_phi(1.90 * math.pi)

    shell = rib_cls(
        z_coords_m=[0.0, 0.025, 0.055],
        r_inner_m=[0.024, 0.024, 0.026],
        wall_thickness=lm_cls.linear(0.005, 0.004),
        n_ribs=12,
        rib_height_m=0.0024,
        rib_width_m=0.0028,
        helix_angle_deg=70.0,
        enforce_lpbf_overhang=True,
        min_overhang_deg=45.0,
    )
    assert shell.effective_helix_angle_deg <= 45.0 + 1e-4

    glb_out = tmp_path / "monolithic_crown.glb"
    res = build_monolithic_injector_crown(
        voxel_size_mm=1.15,
        glb_path=glb_out,
    )
    assert res.glb_path == glb_out
    assert glb_out.is_file()
    assert glb_out.read_bytes()[:4] == b"glTF"
    assert res.enclosed_volume_cm3 > 0.0
    assert res.vertex_count > 500
    assert res.triangle_count > 500
    assert res.ox_manifold_inlet_area_mm2 > res.ox_manifold_tail_area_mm2 > 0.0
    assert res.fuel_manifold_inlet_area_mm2 > 0.0
    assert res.rib_helix_angle_deg <= 45.01
    assert res.trapped_pocket_count == 0


def test_shapekernel_api_endpoint_and_tauri_ui_controls(tmp_path: Path) -> None:
    """Verify POST /api/shapekernel/monolithic-crown and Tauri Obsidian/Viewport3D UI wiring."""
    app = create_app(
        outputs_root=tmp_path / "api_out",
        memory_db_path=tmp_path / "api_mem.db",
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/shapekernel/monolithic-crown",
            json={
                "chamber_inner_radius_m": 0.024,
                "wall_thickness_m": 0.0085,
                "crown_height_m": 0.056,
                "n_coolant_channels": 24,
                "helix_angle_deg": 22.0,
                "tpms_type": "gyroid",
                "rib_count": 12,
                "rib_height_m": 0.0024,
                "voxel_size_mm": 1.25,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["crown_id"]
        assert payload["vertex_count"] > 100
        assert payload["triangle_count"] > 100
        assert payload["enclosed_volume_cm3"] > 0.0
        assert payload["ox_manifold_inlet_area_mm2"] > payload["ox_manifold_tail_area_mm2"]
        glb_resp = client.get(payload["glb_url"])
        assert glb_resp.status_code == 200
        assert glb_resp.content[:4] == b"glTF"

    app_tsx = (REPO_ROOT / "polecatworks_app" / "src" / "App.tsx").read_text(encoding="utf-8")
    styles_css = (REPO_ROOT / "polecatworks_app" / "src" / "styles.css").read_text(encoding="utf-8")
    vp_tsx = (REPO_ROOT / "polecatworks_app" / "src" / "components" / "Viewport3D.tsx").read_text(
        encoding="utf-8"
    )
    assert "#000000" in app_tsx
    assert "#000000" in styles_css
    assert "/api/shapekernel/monolithic-crown" in app_tsx
    assert "Reset View" in vp_tsx
    assert "localClippingEnabled" in vp_tsx
    assert "XZ" in vp_tsx
    assert "XY" in vp_tsx
