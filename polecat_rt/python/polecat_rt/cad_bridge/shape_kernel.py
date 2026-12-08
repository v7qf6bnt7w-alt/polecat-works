"""Stage 37: Polecat Shape Kernel (LEAP 71-inspired functional modulations & BaseShapes).

Typed Python facade over the compiled Rust/PyO3 ``polecat_sk`` crate backed by pure-Rust
``polecat_gk``. Exposes 1D/2D modulations (``LineModulation``, ``SurfaceModulation``),
parametric ``BaseCylinder`` / ``BasePipe`` / ``BaseRing`` / ``BaseLens``, aerospace generators
(``ConstantVelocityManifold``, ``RibbedPressureShell``), and ``MonolithicInjectorCrown``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from polecat_rt.geom_sdf import (
    ExtractedMeshProtocol,
    SdfDfmReportProtocol,
    SdfNodeProtocol,
    SparseFieldProtocol,
)

__all__ = [
    "SHAPE_KERNEL_AVAILABLE",
    "BaseCylinder",
    "BaseLens",
    "BasePipe",
    "BaseRing",
    "ConstantVelocityManifold",
    "HelicalThreadField",
    "LineModulation",
    "MonolithicCrownResult",
    "MonolithicInjectorCrown",
    "RadialScrewRingField",
    "RibbedPressureShell",
    "SurfaceModulation",
    "build_monolithic_injector_crown",
]


class LineModulationProtocol(Protocol):
    def eval(self, u: float) -> float: ...
    def min_max(self) -> tuple[float, float]: ...
    def add(self, other: LineModulationProtocol) -> LineModulationProtocol: ...
    def mul(self, other: LineModulationProtocol) -> LineModulationProtocol: ...


class SurfaceModulationProtocol(Protocol):
    def eval(self, phi_rad: float, z_norm: float) -> float: ...
    def min_max(self) -> tuple[float, float]: ...
    def add(self, other: SurfaceModulationProtocol) -> SurfaceModulationProtocol: ...


class BaseShapeProtocol(Protocol):
    def as_sdf(self) -> SdfNodeProtocol: ...
    def distance(self, x: float, y: float, z: float) -> float: ...
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...


class ConstantVelocityManifoldProtocol(BaseShapeProtocol, Protocol):
    def area_at_phi(self, phi_rad: float) -> float: ...
    def radius_at_phi(self, phi_rad: float) -> float: ...


class RibbedPressureShellProtocol(BaseShapeProtocol, Protocol):
    @property
    def effective_helix_angle_deg(self) -> float: ...
    @property
    def effective_twist_rad(self) -> float: ...


class MonolithicCrownReportProtocol(Protocol):
    @property
    def field(self) -> SparseFieldProtocol: ...
    @property
    def mesh(self) -> ExtractedMeshProtocol: ...
    @property
    def dfm(self) -> SdfDfmReportProtocol: ...
    @property
    def enclosed_volume_cm3(self) -> float: ...
    @property
    def ox_manifold_inlet_area_mm2(self) -> float: ...
    @property
    def ox_manifold_tail_area_mm2(self) -> float: ...
    @property
    def fuel_manifold_inlet_area_mm2(self) -> float: ...
    @property
    def rib_helix_angle_deg(self) -> float: ...
    def export_glb(self, path: str | os.PathLike[str]) -> int: ...


try:
    import polecat_sk as _polecat_sk

    LineModulation: object | None = getattr(_polecat_sk, "LineModulation", None)
    SurfaceModulation: object | None = getattr(_polecat_sk, "SurfaceModulation", None)
    BaseCylinder: object | None = getattr(_polecat_sk, "BaseCylinder", None)
    BasePipe: object | None = getattr(_polecat_sk, "BasePipe", None)
    BaseRing: object | None = getattr(_polecat_sk, "BaseRing", None)
    BaseLens: object | None = getattr(_polecat_sk, "BaseLens", None)
    ConstantVelocityManifold: object | None = getattr(_polecat_sk, "ConstantVelocityManifold", None)
    RibbedPressureShell: object | None = getattr(_polecat_sk, "RibbedPressureShell", None)
    MonolithicInjectorCrown: object | None = getattr(_polecat_sk, "MonolithicInjectorCrown", None)
    HelicalThreadField: object | None = getattr(_polecat_sk, "HelicalThreadField", None)
    RadialScrewRingField: object | None = getattr(_polecat_sk, "RadialScrewRingField", None)
    SHAPE_KERNEL_AVAILABLE: bool = MonolithicInjectorCrown is not None
except ImportError:
    LineModulation = None
    SurfaceModulation = None
    BaseCylinder = None
    BasePipe = None
    BaseRing = None
    BaseLens = None
    ConstantVelocityManifold = None
    RibbedPressureShell = None
    MonolithicInjectorCrown = None
    HelicalThreadField = None
    RadialScrewRingField = None
    SHAPE_KERNEL_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class MonolithicCrownResult:
    """High-level summary & artifacts emitted by :func:`build_monolithic_injector_crown`."""

    glb_path: Path | None
    enclosed_volume_cm3: float
    vertex_count: int
    triangle_count: int
    overhang_area_pct: float
    min_wall_thickness_mm: float
    trapped_pocket_count: int
    dfm_passed: bool
    ox_manifold_inlet_area_mm2: float
    ox_manifold_tail_area_mm2: float
    fuel_manifold_inlet_area_mm2: float
    rib_helix_angle_deg: float
    raw_report: MonolithicCrownReportProtocol


class _CrownGenCtor(Protocol):
    def __call__(
        self,
        *,
        chamber_inner_radius_m: float = 0.024,
        wall_thickness_m: float = 0.0085,
        crown_height_m: float = 0.056,
        ox_manifold_area_m2: float = 6.5e-5,
        fuel_manifold_area_m2: float = 4.8e-5,
        n_coolant_channels: int = 24,
        helix_angle_deg: float = 22.0,
        tpms_type: str = "gyroid",
        rib_count: int = 12,
        rib_height_m: float = 0.0024,
        voxel_size_mm: float = 0.80,
    ) -> _CrownGenInstance: ...


class _CrownGenInstance(Protocol):
    def build(self, *, glb_path: Path | None = None) -> MonolithicCrownReportProtocol: ...


def build_monolithic_injector_crown(
    *,
    chamber_inner_radius_m: float = 0.024,
    wall_thickness_m: float = 0.0085,
    crown_height_m: float = 0.056,
    ox_manifold_area_m2: float = 6.5e-5,
    fuel_manifold_area_m2: float = 4.8e-5,
    n_coolant_channels: int = 24,
    helix_angle_deg: float = 22.0,
    tpms_type: str = "gyroid",
    rib_count: int = 12,
    rib_height_m: float = 0.0024,
    voxel_size_mm: float = 0.80,
    glb_path: str | os.PathLike[str] | None = None,
) -> MonolithicCrownResult:
    """Build a boolean-proof ``MonolithicInjectorCrown`` solid and optional `.glb` heatmap."""
    if not SHAPE_KERNEL_AVAILABLE or MonolithicInjectorCrown is None:
        raise RuntimeError(
            "polecat_sk ShapeKernel is not compiled; rebuild with maturin develop --release."
        )
    out_p = Path(glb_path) if glb_path is not None else None
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
    ctor = cast(_CrownGenCtor, MonolithicInjectorCrown)
    gen = ctor(
        chamber_inner_radius_m=float(chamber_inner_radius_m),
        wall_thickness_m=float(wall_thickness_m),
        crown_height_m=float(crown_height_m),
        ox_manifold_area_m2=float(ox_manifold_area_m2),
        fuel_manifold_area_m2=float(fuel_manifold_area_m2),
        n_coolant_channels=int(n_coolant_channels),
        helix_angle_deg=float(helix_angle_deg),
        tpms_type=str(tpms_type),
        rib_count=int(rib_count),
        rib_height_m=float(rib_height_m),
        voxel_size_mm=float(voxel_size_mm),
    )
    rep = gen.build(glb_path=out_p)
    dfm = rep.dfm
    mesh = rep.mesh
    return MonolithicCrownResult(
        glb_path=out_p,
        enclosed_volume_cm3=float(rep.enclosed_volume_cm3),
        vertex_count=int(mesh.vertex_count),
        triangle_count=int(mesh.triangle_count),
        overhang_area_pct=float(dfm.overhang_area_pct),
        min_wall_thickness_mm=float(dfm.min_wall_thickness_mm),
        trapped_pocket_count=int(dfm.trapped_pocket_count),
        dfm_passed=bool(dfm.passed),
        ox_manifold_inlet_area_mm2=float(rep.ox_manifold_inlet_area_mm2),
        ox_manifold_tail_area_mm2=float(rep.ox_manifold_tail_area_mm2),
        fuel_manifold_inlet_area_mm2=float(rep.fuel_manifold_inlet_area_mm2),
        rib_helix_angle_deg=float(rep.rib_helix_angle_deg),
        raw_report=rep,
    )
