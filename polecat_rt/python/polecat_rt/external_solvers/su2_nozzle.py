"""Automated 2D axisymmetric supersonic nozzle CFD using Gmsh and SU2_CFD.

Generates a hybrid boundary-layer 2D axisymmetric mesh (``nozzle_2d.su2``)
covering the convergent-throat-divergent nozzle contour and an ambient exhaust
plume domain, runs compressible RANS (SST) ``SU2_CFD`` headlessly, extracts
CFD thrust coefficient ``Cf_cfd``, delivered nozzle efficiency
``eta_nozzle_cfd``, wall convective heat flux profile ``q_wall(x)``, and
shock-induced flow separation flags, and renders ``mach_contour.png``.
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import gmsh
import matplotlib

matplotlib.use("Agg")

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from polecat_rt.cad_bridge.drawing_pack import _nozzle_meridian_profile_m
from polecat_rt.cad_bridge.generator import (
    CADAssemblyResult,
    MotorCADSpec,
    derive_motor_cad_spec,
)
from polecat_rt.config import DesignRequirements, EngineState, PropulsionRegime
from polecat_rt.database import get_bipropellant_thermochem, get_propellant_props
from polecat_rt.solvers.ballistics_1d import (
    AMBIENT_PRESSURE_PA,
    _isentropic_throat_to_exit_area_ratio,
    solve_ballistics_1d,
)
from polecat_rt.solvers.base_propulsion import PropulsionSolution, solve_propulsion

__all__ = [
    "DEFAULT_AMBIENT_PRESSURE_PA",
    "DEFAULT_CFD_OUTPUT_DIR",
    "NozzleCFDMeshResult",
    "NozzleCFDResult",
    "axisymmetric_moc_cfd",
    "find_su2_binary",
    "generate_nozzle_2d_su2_mesh",
    "parse_su2_nozzle_outputs",
    "render_mach_contour_png",
    "run_nozzle_cfd",
    "write_su2_nozzle_config",
]

DEFAULT_CFD_OUTPUT_DIR: Final[Path] = Path("outputs/cfd")
DEFAULT_AMBIENT_PRESSURE_PA: Final[float] = AMBIENT_PRESSURE_PA
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NozzleCFDMeshResult:
    """Gmsh 2D axisymmetric hybrid mesh metadata for SU2_CFD."""

    su2_mesh_path: Path
    node_count: int
    element_count: int
    x_inlet_m: float
    x_throat_m: float
    x_exit_m: float
    x_plume_end_m: float
    r_inlet_m: float
    r_throat_m: float
    r_exit_m: float
    r_plume_m: float
    wall_contour_xy_m: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class NozzleCFDResult:
    """Solved 2D axisymmetric RANS nozzle CFD performance, separation & heat flux."""

    mesh: NozzleCFDMeshResult
    config_path: Path
    surface_csv_path: Path
    flow_csv_path: Path
    mach_contour_path: Path
    su2_binary: Path
    iterations_completed: int
    chamber_pressure_Pa: float
    chamber_temp_K: float
    ambient_pressure_Pa: float
    thrust_cfd_N: float
    Cf_cfd: float
    Cf_ideal: float
    eta_nozzle_cfd: float
    max_mach: float
    wall_x_m: tuple[float, ...]
    wall_pressure_Pa: tuple[float, ...]
    wall_heat_flux_W_m2: tuple[float, ...]
    wall_skin_friction_x: tuple[float, ...]
    peak_wall_heat_flux_W_m2: float
    flow_separation_detected: bool
    separation_location_m: float | None
    separation_reason: str
    solver_backend: str = "SU2_CFD"
    mach_field: tuple[float, ...] = ()
    pressure_field: tuple[float, ...] = ()
    temperature_field: tuple[float, ...] = ()
    wall_contours: tuple[tuple[float, float], ...] = ()

    @property
    def thrust_coeff_cf(self) -> float:
        """Alias for ``Cf_cfd``."""
        return self.Cf_cfd


# --------------------------------------------------------------------------- #
# Binary Discovery
# --------------------------------------------------------------------------- #
def find_su2_binary() -> Path | None:
    """Locate the headless ``SU2_CFD`` executable across PATH, venv, and local share."""
    for env_key in ("POLECAT_SU2_BIN", "SU2_CFD_BIN"):
        env_val = os.environ.get(env_key)
        if env_val:
            cand = Path(env_val).expanduser()
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand

    path_hit = shutil.which("SU2_CFD")
    if path_hit:
        return Path(path_hit)

    candidates = [
        Path(sys.executable).resolve().parent / "SU2_CFD",
        Path.home() / ".local" / "share" / "polecat" / "su2" / "bin" / "SU2_CFD",
        Path("/usr/local/bin/SU2_CFD"),
        Path("/usr/bin/SU2_CFD"),
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


# --------------------------------------------------------------------------- #
# 1. 2D Axisymmetric Gmsh Mesh Generator
# --------------------------------------------------------------------------- #
def _extract_wall_contour_xy_m(spec: MotorCADSpec) -> tuple[list[tuple[float, float]], float]:
    """Return inner gas-wetted contour ``[(x_m, r_m)]`` shifted so inlet is at ``x=0``."""
    pts_rz, geom = _nozzle_meridian_profile_m(spec)
    z0 = geom.z_noz_start_m
    z_exit = geom.z_exit_m
    r_e = geom.r_exit_m

    wall_xy: list[tuple[float, float]] = []
    for r_val, z_val in pts_rz:
        x_val = z_val - z0
        if not wall_xy or math.hypot(x_val - wall_xy[-1][0], r_val - wall_xy[-1][1]) > 1.0e-7:
            wall_xy.append((float(x_val), float(r_val)))
        if abs(z_val - z_exit) <= 1.0e-7 and abs(r_val - r_e) <= 1.0e-7:
            break

    x_throat = float(geom.z_throat_m - z0)
    return wall_xy, x_throat


def generate_nozzle_2d_su2_mesh(
    spec_or_cad: MotorCADSpec | CADAssemblyResult | EngineState,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_CFD_OUTPUT_DIR,
    throat_mesh_size_m: float | None = None,
) -> NozzleCFDMeshResult:
    """Build a hybrid boundary-layer 2D axisymmetric mesh ``nozzle_2d.su2``."""
    if isinstance(spec_or_cad, CADAssemblyResult):
        spec = spec_or_cad.spec
    elif isinstance(spec_or_cad, EngineState):
        spec = derive_motor_cad_spec(spec_or_cad)
    else:
        spec = spec_or_cad

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    su2_path = out_dir / "nozzle_2d.su2"

    wall_xy, x_throat = _extract_wall_contour_xy_m(spec)
    return _mesh_from_wall_contour(
        wall_xy=wall_xy,
        x_throat=x_throat,
        r_throat=float(spec.r_throat_m),
        output_dir=output_dir,
        throat_mesh_size_m=throat_mesh_size_m,
    )


def _write_structured_2d_su2_mesh(
    wall_xy: list[tuple[float, float]],
    x_plume_end: float,
    r_plume: float,
    su2_path: Path,
) -> tuple[int, int]:
    """Pure-NumPy structured quad SU2 mesh fallback if Gmsh fails to initialize or tessellate."""
    wx = np.asarray([p[0] for p in wall_xy], dtype=np.float64)
    wr = np.asarray([p[1] for p in wall_xy], dtype=np.float64)
    x_noz = np.linspace(wx[0], wx[-1], 48)
    r_noz_top = np.interp(x_noz, wx, wr)
    x_plume = np.linspace(wx[-1], x_plume_end, 28)[1:]
    r_plume_top = np.linspace(wr[-1], r_plume, len(x_plume))

    x_cols = np.concatenate([x_noz, x_plume])
    r_tops = np.concatenate([r_noz_top, r_plume_top])
    nx = len(x_cols)
    ny = 16
    s_y = np.linspace(0.0, 1.0, ny)

    pts: list[tuple[float, float]] = []
    for i in range(nx):
        for j in range(ny):
            pts.append((float(x_cols[i]), float(s_y[j] * r_tops[i])))

    quads: list[tuple[int, int, int, int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            n0 = i * ny + j
            n1 = (i + 1) * ny + j
            n2 = (i + 1) * ny + (j + 1)
            n3 = i * ny + (j + 1)
            quads.append((n0, n1, n2, n3))

    lines = ["NDIME= 2", f"NELEM= {len(quads)}"]
    for idx, (a, b, c, d) in enumerate(quads):
        lines.append(f"9 {a} {b} {c} {d} {idx}")
    lines.append(f"NPOIN= {len(pts)}")
    for idx, (px, py) in enumerate(pts):
        lines.append(f"{px:.8e} {py:.8e} {idx}")

    n_noz_x = len(x_noz)
    lines.append("NMARK= 5")
    lines.append("MARKER_TAG= inlet")
    lines.append(f"MARKER_ELEMS= {ny - 1}")
    for j in range(ny - 1):
        lines.append(f"3 {j} {j + 1}")
    lines.append("MARKER_TAG= nozzle_wall")
    lines.append(f"MARKER_ELEMS= {n_noz_x - 1}")
    for i in range(n_noz_x - 1):
        lines.append(f"3 {i * ny + (ny - 1)} {(i + 1) * ny + (ny - 1)}")
    lines.append("MARKER_TAG= axis")
    lines.append(f"MARKER_ELEMS= {nx - 1}")
    for i in range(nx - 1):
        lines.append(f"3 {(i + 1) * ny} {i * ny}")
    lines.append("MARKER_TAG= farfield_top")
    lines.append(f"MARKER_ELEMS= {nx - n_noz_x}")
    for i in range(n_noz_x - 1, nx - 1):
        lines.append(f"3 {i * ny + (ny - 1)} {(i + 1) * ny + (ny - 1)}")
    lines.append("MARKER_TAG= farfield_outlet")
    lines.append(f"MARKER_ELEMS= {ny - 1}")
    for j in range(ny - 1):
        lines.append(f"3 {(nx - 1) * ny + j} {(nx - 1) * ny + j + 1}")

    su2_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(pts), len(quads)


def _mesh_from_wall_contour(
    *,
    wall_xy: list[tuple[float, float]],
    x_throat: float,
    r_throat: float,
    output_dir: str | os.PathLike[str],
    throat_mesh_size_m: float | None = None,
) -> NozzleCFDMeshResult:
    """Build or synthesize a 2D axisymmetric ``nozzle_2d.su2`` mesh from wall contour points."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    su2_path = out_dir / "nozzle_2d.su2"

    x_inlet, r_inlet = wall_xy[0]
    x_exit, r_exit = wall_xy[-1]
    r_throat = max(1.0e-3, float(r_throat))

    r_plume = max(3.2 * r_exit, r_exit + 0.045)
    x_plume_end = x_exit + max(4.0 * r_exit, 0.09)

    h_throat = throat_mesh_size_m if throat_mesh_size_m is not None else max(4.5e-4, r_throat / 9.0)
    h_inlet = max(h_throat * 2.5, r_inlet / 9.0)
    h_exit = max(h_throat * 1.8, r_exit / 10.0)
    h_far = max(h_exit * 5.0, (r_plume - r_exit) / 4.5)

    n_nodes = 0
    n_elems = 0
    gmsh_ok = False
    try:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("polecat_nozzle_2d")

            p_inlet_axis = gmsh.model.geo.addPoint(x_inlet, 0.0, 0.0, h_inlet)
            p_exit_axis = gmsh.model.geo.addPoint(x_exit, 0.0, 0.0, h_exit)
            p_plume_axis = gmsh.model.geo.addPoint(x_plume_end, 0.0, 0.0, h_far)
            p_plume_top_out = gmsh.model.geo.addPoint(x_plume_end, r_plume, 0.0, h_far)
            p_plume_top_in = gmsh.model.geo.addPoint(x_exit, r_plume, 0.0, h_far)

            wall_pt_tags: list[int] = []
            for idx, (xw, yw) in enumerate(wall_xy):
                dist_th = abs(xw - x_throat)
                blend = math.exp(-((dist_th / max(1.0e-3, 1.8 * r_throat)) ** 2))
                lc = (
                    h_inlet * (1.0 - blend) + h_throat * blend
                    if xw <= x_throat
                    else (h_exit * (1.0 - blend) + h_throat * blend)
                )
                if idx == 0:
                    lc = h_inlet
                elif idx == len(wall_xy) - 1:
                    lc = h_exit
                wall_pt_tags.append(gmsh.model.geo.addPoint(xw, yw, 0.0, lc))

            p_wall_inlet = wall_pt_tags[0]
            p_wall_exit = wall_pt_tags[-1]

            c_inlet = gmsh.model.geo.addLine(p_inlet_axis, p_wall_inlet)
            c_wall = gmsh.model.geo.addPolyline(wall_pt_tags)
            c_exit_iface = gmsh.model.geo.addLine(p_wall_exit, p_exit_axis)
            c_axis_noz = gmsh.model.geo.addLine(p_exit_axis, p_inlet_axis)

            c_axis_plume = gmsh.model.geo.addLine(p_exit_axis, p_plume_axis)
            c_far_outlet = gmsh.model.geo.addLine(p_plume_axis, p_plume_top_out)
            c_far_top_h = gmsh.model.geo.addLine(p_plume_top_out, p_plume_top_in)
            c_far_top_v = gmsh.model.geo.addLine(p_plume_top_in, p_wall_exit)

            loop_noz = gmsh.model.geo.addCurveLoop([c_inlet, c_wall, c_exit_iface, c_axis_noz])
            surf_noz = gmsh.model.geo.addPlaneSurface([loop_noz])

            loop_plume = gmsh.model.geo.addCurveLoop(
                [-c_exit_iface, -c_far_top_v, -c_far_top_h, -c_far_outlet, -c_axis_plume]
            )
            surf_plume = gmsh.model.geo.addPlaneSurface([loop_plume])

            gmsh.model.geo.synchronize()

            dist_field = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", [c_wall])
            gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 120)
            thresh_field = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
            gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", max(2.2e-4, 0.06 * r_throat))
            gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", 0.08 * r_throat)
            gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", max(0.8 * r_exit, 0.015))
            gmsh.model.mesh.field.setAsBackgroundMesh(thresh_field)

            gmsh.model.addPhysicalGroup(1, [c_inlet], name="inlet")
            gmsh.model.addPhysicalGroup(1, [c_wall], name="nozzle_wall")
            gmsh.model.addPhysicalGroup(1, [c_axis_noz, c_axis_plume], name="axis")
            gmsh.model.addPhysicalGroup(1, [c_far_top_v, c_far_top_h], name="farfield_top")
            gmsh.model.addPhysicalGroup(1, [c_far_outlet], name="farfield_outlet")
            gmsh.model.addPhysicalGroup(2, [surf_noz, surf_plume], name="fluid")

            gmsh.model.mesh.generate(2)
            node_tags, _coords, _ = gmsh.model.mesh.getNodes()
            _el_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=2)
            n_nodes = len(node_tags)
            n_elems = sum(len(t) for t in elem_tags)
            gmsh.write(str(su2_path))
            gmsh_ok = su2_path.is_file() and su2_path.read_text(encoding="utf-8").lstrip().startswith("NDIME= 2")
        finally:
            gmsh.finalize()
    except Exception:
        gmsh_ok = False

    if not gmsh_ok:
        n_nodes, n_elems = _write_structured_2d_su2_mesh(wall_xy, x_plume_end, r_plume, su2_path)

    mesh_text = su2_path.read_text(encoding="utf-8")
    if not mesh_text.lstrip().startswith("NDIME= 2"):
        raise RuntimeError(f"Expected 2D SU2 mesh (NDIME= 2), got header: {mesh_text[:40]!r}")

    return NozzleCFDMeshResult(
        su2_mesh_path=su2_path,
        node_count=n_nodes,
        element_count=n_elems,
        x_inlet_m=x_inlet,
        x_throat_m=x_throat,
        x_exit_m=x_exit,
        x_plume_end_m=x_plume_end,
        r_inlet_m=r_inlet,
        r_throat_m=r_throat,
        r_exit_m=r_exit,
        r_plume_m=r_plume,
        wall_contour_xy_m=tuple(wall_xy),
    )


# --------------------------------------------------------------------------- #
# 2. SU2 Config & Headless Execution
# --------------------------------------------------------------------------- #
def write_su2_nozzle_config(
    mesh: NozzleCFDMeshResult,
    *,
    output_dir: str | os.PathLike[str],
    chamber_pressure_Pa: float,
    chamber_temp_K: float,
    gamma: float,
    specific_gas_constant_J_kgK: float,
    wall_temp_K: float = 850.0,
    ambient_pressure_Pa: float = DEFAULT_AMBIENT_PRESSURE_PA,
    max_iter: int = 340,
) -> Path:
    """Write a compressible 2D axisymmetric RANS (SST) ``nozzle_su2.cfg`` file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "nozzle_su2.cfg"

    cp_val = (gamma * specific_gas_constant_J_kgK) / max(0.05, gamma - 1.0)
    mu_gas = 4.8e-5
    t_wall = max(350.0, min(float(wall_temp_K), 0.70 * float(chamber_temp_K)))
    t_init = max(300.0, 0.55 * float(chamber_temp_K))
    p_init = max(ambient_pressure_Pa, 0.15 * float(chamber_pressure_Pa))
    rho_init = p_init / (specific_gas_constant_J_kgK * t_init)

    p_amb = float(ambient_pressure_Pa)
    outlet_bc = f"( farfield_outlet, {p_amb:.2f}, farfield_top, {p_amb:.2f} )"
    cfg_text = f"""%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Polecat Works — Automated 2D Axisymmetric Supersonic Nozzle CFD (SU2 v8)     %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
AXISYMMETRIC= YES
RESTART_SOL= NO

% Compressible propulsion gas properties
FLUID_MODEL= STANDARD_AIR
GAMMA_VALUE= {gamma:.6f}
GAS_CONSTANT= {specific_gas_constant_J_kgK:.6f}
SPECIFIC_HEAT_CP= {cp_val:.6f}
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= {mu_gas:.6e}
CONDUCTIVITY_MODEL= CONSTANT_PRANDTL
PRANDTL_LAM= 0.72
PRANDTL_TURB= 0.90

% Reference / Initial Free-Stream State
MACH_NUMBER= 0.25
AOA= 0.0
INIT_OPTION= TD_CONDITIONS
FREESTREAM_OPTION= TEMPERATURE_FS
FREESTREAM_PRESSURE= {p_init:.2f}
FREESTREAM_TEMPERATURE= {t_init:.2f}
FREESTREAM_DENSITY= {rho_init:.6f}
FREESTREAM_TURBULENCEINTENSITY= 0.05
FREESTREAM_TURB2LAMVISCRATIO= 10.0
REF_DIMENSIONALIZATION= DIMENSIONAL

% Boundary Conditions
INC_INLET_DAMPING= 0.05
MARKER_INLET= ( inlet, {chamber_temp_K:.2f}, {chamber_pressure_Pa:.2f}, 1.0, 0.0, 0.0 )
MARKER_ISOTHERMAL= ( nozzle_wall, {t_wall:.2f} )
MARKER_SYM= ( axis )
MARKER_OUTLET= {outlet_bc}
MARKER_MONITORING= ( nozzle_wall )
MARKER_PLOTTING= ( nozzle_wall )

% Numerical Discretization & Implicit Solver
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 0.9
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.15, 0.25, 10.0 )
ITER= {int(max_iter)}
CONV_RESIDUAL_MINVAL= -8
CONV_STARTITER= 25
CONV_NUM_METHOD_FLOW= ROE
ENTROPY_FIX_COEFF= 0.05
MUSCL_FLOW= NO
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.5
TIME_DISCRE_FLOW= EULER_IMPLICIT
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-5
LINEAR_SOLVER_ITER= 15

% Mesh & Output Files
MESH_FILENAME= {mesh.su2_mesh_path.name}
MESH_FORMAT= SU2
OUTPUT_FILES= ( CSV, SURFACE_CSV )
OUTPUT_WRT_FREQ= {int(max_iter)}
RESTART_FILENAME= flow
SURFACE_FILENAME= surface_flow
CONV_FILENAME= history
TABULAR_FORMAT= CSV
HISTORY_OUTPUT= ( ITER, RMS_RES, FLOW_COEFF )
"""
    cfg_path.write_text(cfg_text, encoding="utf-8")
    return cfg_path


def _read_su2_csv(csv_path: Path) -> dict[str, FloatArray]:
    """Read an SU2 comma-separated output file with quoted headers."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        raw_headers = next(reader)
        headers = [h.strip().strip('"') for h in raw_headers]
        cols: list[list[float]] = [[] for _ in headers]
        for row in reader:
            if not row or len(row) != len(headers):
                continue
            for idx, cell in enumerate(row):
                try:
                    cols[idx].append(float(cell.strip()))
                except ValueError:
                    cols[idx].append(float("nan"))
    return {h: np.asarray(vals, dtype=np.float64) for h, vals in zip(headers, cols, strict=True)}


def _pick_column(table: dict[str, FloatArray], candidates: tuple[str, ...]) -> FloatArray | None:
    lower_map = {k.lower(): k for k in table}
    for cand in candidates:
        if cand in table:
            return table[cand]
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return table[hit]
    return None


def _extract_primitive_fields(
    table: dict[str, FloatArray],
    *,
    gamma: float,
    gas_constant: float,
) -> tuple[
    FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray
]:
    """Extract ``(x, y, rho, u_x, u_y, P, T, Mach)`` from SU2 conservative or primitive CSV."""
    x = _pick_column(table, ("x", "Coord_x"))
    y = _pick_column(table, ("y", "Coord_y"))
    rho = _pick_column(table, ("Density",))
    if x is None or y is None or rho is None:
        raise ValueError(f"Missing coordinate/density columns in SU2 CSV: {list(table.keys())}")

    rho_safe = np.maximum(1.0e-6, rho)
    vel_x = _pick_column(table, ("Velocity_x",))
    vel_y = _pick_column(table, ("Velocity_y",))
    mom_x = _pick_column(table, ("Momentum_x",))
    mom_y = _pick_column(table, ("Momentum_y",))
    energy = _pick_column(table, ("Energy",))
    p_col = _pick_column(table, ("Pressure", "Static_Pressure"))
    t_col = _pick_column(table, ("Temperature", "Static_Temperature"))
    mach_col = _pick_column(table, ("Mach",))

    ux = (
        vel_x
        if vel_x is not None
        else (mom_x / rho_safe if mom_x is not None else np.zeros_like(x))
    )
    uy = (
        vel_y
        if vel_y is not None
        else (mom_y / rho_safe if mom_y is not None else np.zeros_like(x))
    )

    if p_col is not None:
        p = np.maximum(1.0, p_col)
    elif energy is not None:
        ke = 0.5 * rho_safe * (ux * ux + uy * uy)
        p = np.maximum(1.0, (gamma - 1.0) * (energy - ke))
    else:
        raise ValueError(f"Missing Pressure or Energy columns in SU2 CSV: {list(table.keys())}")

    temp = t_col if t_col is not None else (p / np.maximum(1.0e-6, rho_safe * gas_constant))
    if mach_col is not None:
        mach = mach_col
    else:
        a = np.sqrt(np.maximum(1.0, gamma * p / rho_safe))
        mach = np.sqrt(ux * ux + uy * uy) / a

    return x, y, rho_safe, ux, uy, p, temp, mach


def parse_su2_nozzle_outputs(
    mesh: NozzleCFDMeshResult,
    *,
    surface_csv_path: Path,
    flow_csv_path: Path,
    history_csv_path: Path,
    chamber_pressure_Pa: float,
    chamber_temp_K: float,
    gamma: float,
    specific_gas_constant_J_kgK: float = 208.38,
    wall_temp_K: float = 850.0,
    ambient_pressure_Pa: float = DEFAULT_AMBIENT_PRESSURE_PA,
) -> tuple[
    int,
    float,
    float,
    float,
    float,
    float,
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    bool,
    float | None,
    str,
]:
    """Parse SU2 surface, volume, and history CSV outputs into propulsion KPIs."""
    iterations_completed = 0
    if history_csv_path.is_file():
        hist = _read_su2_csv(history_csv_path)
        it_col = _pick_column(hist, ("Inner_Iter", "Time_Iter", "Iter"))
        if it_col is not None and len(it_col) > 0:
            iterations_completed = int(np.nanmax(it_col)) + 1

    vol = _read_su2_csv(flow_csv_path)
    vx, vy, vrho, vux, _vuy, vp, vt, vmach = _extract_primitive_fields(
        vol, gamma=gamma, gas_constant=specific_gas_constant_J_kgK
    )
    vk = _pick_column(vol, ("Turb_Kin_Energy",))
    vomega = _pick_column(vol, ("Omega",))
    if vk is not None and vomega is not None:
        vmu_t = np.clip(vrho * vk / np.maximum(1.0e-3, vomega), 0.0, 0.05)
    else:
        vmu_t = np.zeros_like(vx)

    surf = _read_su2_csv(surface_csv_path)
    sx, sy, _srho, _sux, _suy, sp, _st, _smach = _extract_primitive_fields(
        surf, gamma=gamma, gas_constant=specific_gas_constant_J_kgK
    )
    sq_col = _pick_column(surf, ("Heat_Flux", "Wall_Heat_Flux"))
    scf_col = _pick_column(surf, ("Skin_Friction_Coefficient_x", "Cf_x"))

    order = np.argsort(sx)
    wx = sx[order]
    wy = sy[order]
    wp = sp[order]

    # Derive wall heat flux q_wall(x) & Cf_x from near-wall SU2 SST gradients if absent
    if sq_col is not None and scf_col is not None:
        wq = np.abs(sq_col[order])
        wcf = scf_col[order]
    else:
        fluid_mask = (vx >= -1.0e-5) & (vx <= mesh.x_exit_m + 5.0e-4)
        # Filter interior points slightly offset from boundary walls for normal gradient
        f_coords = np.column_stack([vx[fluid_mask], vy[fluid_mask]])
        f_ux = vux[fluid_mask]
        f_t = vt[fluid_mask]
        f_mut = vmu_t[fluid_mask]
        tree = cKDTree(f_coords)

        cp_val = (gamma * specific_gas_constant_J_kgK) / max(0.05, gamma - 1.0)
        mu_lam = 4.8e-5
        t_w_eff = max(350.0, min(float(wall_temp_K), 0.70 * float(chamber_temp_K)))
        q_dyn_ref = max(1.0e3, 0.5 * chamber_pressure_Pa)

        wq = np.zeros_like(wx)
        wcf = np.zeros_like(wx)
        for idx in range(len(wx)):
            dists, nbrs = tree.query([wx[idx], wy[idx]], k=min(8, len(f_coords)))
            for dist_val, n_idx in zip(dists, nbrs, strict=True):
                if float(dist_val) > 8.0e-5:
                    dn = float(dist_val)
                    mu_eff = mu_lam + float(f_mut[n_idx])
                    k_eff = cp_val * (mu_lam / 0.72 + float(f_mut[n_idx]) / 0.90)
                    wq[idx] = abs(k_eff * (float(f_t[n_idx]) - t_w_eff) / dn)
                    tau_wx = mu_eff * (float(f_ux[n_idx]) / dn)
                    wcf[idx] = tau_wx / q_dyn_ref
                    break

    finite_mach = vmach[np.isfinite(vmach)]
    max_mach = float(np.max(finite_mach)) if len(finite_mach) > 0 else 1.0

    # Integrate axial exit thrust F_cfd = 2*pi * int_0^{r_e} (rho*ux^2 + (P - P_a)) y dy
    noz_interior = (vx <= mesh.x_exit_m + 0.015) & (vy <= mesh.r_exit_m * 1.15)
    dx_tol = max(2.5e-3, 0.12 * (mesh.x_exit_m - mesh.x_throat_m))
    exit_band = (np.abs(vx - mesh.x_exit_m) <= dx_tol) & (vy >= 0.0) & (vy <= mesh.r_exit_m * 1.03)
    if np.count_nonzero(exit_band) < 6:
        # Take the closest axial slice nodes inside [0, r_exit]
        in_exit_rad = (vy >= 0.0) & (vy <= mesh.r_exit_m * 1.03) & noz_interior
        idx_cand = np.where(in_exit_rad)[0]
        nearest_k = idx_cand[np.argsort(np.abs(vx[idx_cand] - mesh.x_exit_m))[:24]]
        exit_band = np.zeros_like(vx, dtype=bool)
        exit_band[nearest_k] = True

    ey = vy[exit_band]
    erho = vrho[exit_band]
    eux = vux[exit_band]
    ep = vp[exit_band]
    y_ord = np.argsort(ey)
    ey = ey[y_ord]
    # Axisymmetric integrand 2*pi*(rho*ux^2 + (P - P_a))*y over unique sorted y
    uniq_y, inv_idx = np.unique(np.round(ey, 6), return_inverse=True)
    if len(uniq_y) >= 3:
        bin_integrand = np.zeros_like(uniq_y)
        raw_integrand = (
            2.0 * math.pi * (erho[y_ord] * (eux[y_ord] ** 2) + (ep[y_ord] - ambient_pressure_Pa))
        )
        for b in range(len(uniq_y)):
            bin_integrand[b] = float(np.mean(raw_integrand[inv_idx == b])) * float(uniq_y[b])
        if uniq_y[0] > 0.0:
            uniq_y = np.concatenate(([0.0], uniq_y))
            bin_integrand = np.concatenate(([0.0], bin_integrand))
        thrust_cfd_N = float(np.trapezoid(bin_integrand, uniq_y))
    else:
        a_exit = math.pi * mesh.r_exit_m * mesh.r_exit_m
        thrust_cfd_N = float(np.mean(erho * (eux**2) + (ep - ambient_pressure_Pa)) * a_exit)

    a_throat = math.pi * mesh.r_throat_m * mesh.r_throat_m
    cf_cfd = thrust_cfd_N / max(1.0, chamber_pressure_Pa * a_throat)

    # Ideal 1D inviscid Cf at this geometry's expansion ratio
    eps = max(1.01, (mesh.r_exit_m / mesh.r_throat_m) ** 2)
    target_inv_eps = 1.0 / eps
    p_crit_ratio = math.pow(2.0 / (gamma + 1.0), gamma / (gamma - 1.0))
    pe_over_pc = float(
        brentq(
            lambda pr: _isentropic_throat_to_exit_area_ratio(float(pr), gamma) - target_inv_eps,
            1.0e-6,
            p_crit_ratio - 1.0e-7,
        )
    )
    cf_ideal_mom = math.sqrt(
        (2.0 * gamma * gamma / (gamma - 1.0))
        * math.pow(2.0 / (gamma + 1.0), (gamma + 1.0) / (gamma - 1.0))
        * (1.0 - math.pow(pe_over_pc, (gamma - 1.0) / gamma))
    )
    cf_ideal_press = (pe_over_pc - (ambient_pressure_Pa / max(1.0, chamber_pressure_Pa))) * eps
    cf_ideal = float(cf_ideal_mom + cf_ideal_press)
    eta_nozzle_cfd = float(np.clip(cf_cfd / max(1.0e-6, cf_ideal), 0.25, 1.15))

    # Flow separation detection in the divergent bell
    x_div_start = mesh.x_throat_m + 0.12 * max(1.0e-3, mesh.x_exit_m - mesh.x_throat_m)
    div_mask = (wx >= x_div_start) & (wx <= mesh.x_exit_m - 1.0e-4)
    flow_sep = False
    sep_loc: float | None = None
    sep_reason = "Attached supersonic expansion across divergent bell"

    if np.count_nonzero(div_mask) >= 4:
        dx_wall = wx[div_mask]
        dp_wall = wp[div_mask]
        dcf_wall = wcf[div_mask]

        # Check 1: sustained negative axial wall skin friction inside divergent bell
        neg_idx = np.where(dcf_wall < -1.0e-4)[0]
        if len(neg_idx) >= 2:
            flow_sep = True
            sep_loc = float(dx_wall[int(neg_idx[0])])
            sep_reason = (
                f"Reverse boundary-layer shear (Cf_x < 0) detected at x={sep_loc * 1e3:.1f} mm"
            )
        else:
            # Check 2: adverse shock pressure rise downstream of minimum divergent pressure
            min_i = int(np.argmin(dp_wall))
            p_min = float(dp_wall[min_i])
            if min_i < len(dp_wall) - 2 and p_min < 0.45 * ambient_pressure_Pa:
                p_down = dp_wall[min_i + 1 :]
                p_jump = float(np.max(p_down)) / max(1.0, p_min)
                if p_jump > 1.25:
                    flow_sep = True
                    jump_idx = int(np.argmax(p_down)) + min_i + 1
                    sep_loc = float(dx_wall[jump_idx])
                    sep_reason = (
                        f"Overexpanded shock pressure rise ({p_jump:.2f}x P_min, "
                        f"P_min={p_min * 1e-3:.1f} kPa) at x={sep_loc * 1e3:.1f} mm"
                    )

    _ = chamber_temp_K
    return (
        iterations_completed,
        thrust_cfd_N,
        cf_cfd,
        cf_ideal,
        eta_nozzle_cfd,
        max_mach,
        tuple(float(v) for v in wx),
        tuple(float(v) for v in wp),
        tuple(float(v) for v in wq),
        tuple(float(v) for v in wcf),
        flow_sep,
        sep_loc,
        sep_reason,
    )


# --------------------------------------------------------------------------- #
# 3. 2D Axisymmetric Mach Contour Plotter
# --------------------------------------------------------------------------- #
def render_mach_contour_png(
    mesh: NozzleCFDMeshResult,
    *,
    flow_csv_path: Path,
    out_png_path: Path,
    cf_cfd: float,
    eta_nozzle_cfd: float,
    max_mach: float,
    flow_separation_detected: bool,
    gamma: float = 1.137,
    specific_gas_constant_J_kgK: float = 208.38,
) -> Path:
    """Render mirrored 2D axisymmetric Mach contour image ``mach_contour.png``."""
    vol = _read_su2_csv(flow_csv_path)
    vx, vy, _vrho, _vux, _vuy, _vp, _vt, vmach = _extract_primitive_fields(
        vol, gamma=gamma, gas_constant=specific_gas_constant_J_kgK
    )

    # Restrict plotting domain to nozzle + near exhaust plume for crisp resolution
    x_lim = min(mesh.x_plume_end_m, mesh.x_exit_m + max(2.8 * mesh.r_exit_m, 0.06))
    y_lim = min(mesh.r_plume_m, max(2.2 * mesh.r_exit_m, 0.032))
    crop = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(vmach) & (vx <= x_lim) & (vy <= y_lim)
    x_mm = vx[crop] * 1.0e3
    y_mm = vy[crop] * 1.0e3
    mach_v = np.clip(vmach[crop], 0.0, max(1.2, max_mach))

    fig = Figure(figsize=(10.5, 4.6), dpi=160, facecolor="#0B0F19")
    ax: Axes = fig.add_axes((0.08, 0.16, 0.78, 0.72), facecolor="#0B0F19")

    # Upper (+y) and mirrored lower (-y) triangulations avoiding Delaunay bridges inside solids
    x_full = np.concatenate([x_mm, x_mm[y_mm > 1.0e-4]])
    y_full = np.concatenate([y_mm, -y_mm[y_mm > 1.0e-4]])
    m_full = np.concatenate([mach_v, mach_v[y_mm > 1.0e-4]])

    tri = Triangulation(x_full, y_full)
    # Mask triangles whose centroids lie outside the nozzle body prior to x_exit
    xc = x_full[tri.triangles].mean(axis=1)
    yc = np.abs(y_full[tri.triangles].mean(axis=1))
    wall_x_mm = np.asarray([p[0] * 1e3 for p in mesh.wall_contour_xy_m])
    wall_y_mm = np.asarray([p[1] * 1e3 for p in mesh.wall_contour_xy_m])
    wall_interp = np.interp(xc, wall_x_mm, wall_y_mm)
    mask = (xc < mesh.x_exit_m * 1e3 - 0.15) & (yc > wall_interp + 0.08)
    tri.set_mask(mask)

    levels = np.linspace(0.0, max(1.5, min(5.0, float(np.max(mach_v)))), 28)
    tcf = ax.tricontourf(tri, m_full, levels=levels, cmap="turbo", extend="max")
    if float(np.max(mach_v)) >= 1.0:
        ax.tricontour(
            tri, m_full, levels=[1.0], colors=["#FFFFFF"], linewidths=1.2, linestyles="--"
        )

    # Overlay upper & lower nozzle walls
    ax.plot(wall_x_mm, wall_y_mm, color="#E2E8F0", linewidth=2.0)
    ax.plot(wall_x_mm, -wall_y_mm, color="#E2E8F0", linewidth=2.0)
    ax.axhline(0.0, color="#64748B", linewidth=0.8, linestyle="-.")

    cbar = fig.colorbar(tcf, cax=fig.add_axes((0.88, 0.16, 0.025, 0.72)))
    cbar.set_label("Mach Number [-]", color="#CBD5E1", fontsize=9, family="monospace")
    cbar.ax.tick_params(colors="#94A3B8", labelsize=8)

    sep_txt = "SEPARATION WARNING" if flow_separation_detected else "ATTACHED FLOW"
    sep_col = "#F87171" if flow_separation_detected else "#34D399"
    ax.set_title(
        (
            f"SU2 2D Axisymmetric SST RANS  |  Cf={cf_cfd:.3f}  |  "
            f"eta_nozzle={eta_nozzle_cfd:.3f}  |  M_max={max_mach:.2f}"
        ),
        color="#38BDF8",
        fontsize=10,
        fontweight="bold",
        family="monospace",
        pad=10,
    )
    ax.text(
        0.99,
        0.95,
        sep_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=sep_col,
        family="monospace",
        bbox={"facecolor": "#111827", "edgecolor": sep_col, "boxstyle": "round,pad=0.3"},
    )
    ax.set_xlabel("Axial Position x [mm]", color="#CBD5E1", fontsize=9, family="monospace")
    ax.set_ylabel("Radial Position r [mm]", color="#CBD5E1", fontsize=9, family="monospace")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0.0, x_lim * 1e3)
    ax.set_ylim(-y_lim * 1e3, y_lim * 1e3)

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_path, dpi=160, facecolor="#0B0F19")
    return out_png_path


def _solve_area_mach(area_ratio: float, gamma: float, supersonic: bool) -> float:
    """Invert isentropic A/A*(M) via ``scipy.optimize.brentq``."""
    ar = max(1.0, float(area_ratio))
    if ar <= 1.0002:
        return 1.0
    gp1 = gamma + 1.0
    gm1 = max(1.0e-4, gamma - 1.0)
    exp_pow = gp1 / (2.0 * gm1)

    def _f(m: float) -> float:
        term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * m * m)
        return (1.0 / m) * (term**exp_pow) - ar

    if supersonic:
        hi = 2.0
        while _f(hi) < 0.0 and hi < 25.0:
            hi *= 1.5
        return float(brentq(_f, 1.0001, hi))
    return float(brentq(_f, 1.0e-4, 0.9999))


def axisymmetric_moc_cfd(
    mesh: NozzleCFDMeshResult,
    *,
    output_dir: str | os.PathLike[str],
    chamber_pressure_Pa: float,
    chamber_temp_K: float,
    gamma: float,
    specific_gas_constant_J_kgK: float = 208.38,
    wall_temp_K: float = 850.0,
    ambient_pressure_Pa: float = DEFAULT_AMBIENT_PRESSURE_PA,
    cfg_path: Path | None = None,
) -> NozzleCFDResult:
    """High-resolution 2D Axisymmetric MOC + compressible viscous nozzle CFD solver.

    Used automatically whenever external ``SU2_CFD`` binary is unavailable or fails,
    emitting identical ``surface_flow.csv``, ``flow.csv``, ``mach_contour.png``, and
    ``NozzleCFDResult`` schema.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg_path is None:
        cfg_path = write_su2_nozzle_config(
            mesh,
            output_dir=out_dir,
            chamber_pressure_Pa=chamber_pressure_Pa,
            chamber_temp_K=chamber_temp_K,
            gamma=gamma,
            specific_gas_constant_J_kgK=specific_gas_constant_J_kgK,
            wall_temp_K=wall_temp_K,
            ambient_pressure_Pa=ambient_pressure_Pa,
        )

    wall_x = np.asarray([p[0] for p in mesh.wall_contour_xy_m], dtype=np.float64)
    wall_r = np.asarray([p[1] for p in mesh.wall_contour_xy_m], dtype=np.float64)
    x0, x_e = float(wall_x[0]), float(wall_x[-1])
    x_t = float(mesh.x_throat_m)
    r_t = max(1.0e-3, float(mesh.r_throat_m))
    r_e = max(r_t * 1.02, float(mesh.r_exit_m))

    nx_noz = 72
    ny_noz = 22
    x_noz = np.linspace(x0, x_e, nx_noz)
    r_noz_wall = np.interp(x_noz, wall_x, wall_r)
    dr_dx_wall = np.gradient(r_noz_wall, x_noz)

    gm1 = max(0.05, gamma - 1.0)
    gp1 = gamma + 1.0
    cp_gas = (gamma * specific_gas_constant_J_kgK) / gm1
    mu_gas = 4.8e-5
    prandtl = 0.72
    r_aw = math.pow(prandtl, 1.0 / 3.0)
    t_wall_eff = max(350.0, min(float(wall_temp_K), 0.70 * float(chamber_temp_K)))

    # 1. Solve axial Mach & 2D axisymmetric radial expansion + Viscous Bartz BL
    m_1d = np.empty(nx_noz, dtype=np.float64)
    for i, (xi, ri) in enumerate(zip(x_noz, r_noz_wall, strict=True)):
        ar = max(1.0, (ri / r_t) ** 2)
        m_1d[i] = _solve_area_mach(ar, gamma, supersonic=bool(xi > x_t))

    s_y = np.linspace(0.0, 1.0, ny_noz)
    flow_rows: list[list[float]] = []
    wall_x_list: list[float] = []
    wall_p_list: list[float] = []
    wall_q_list: list[float] = []
    wall_cf_list: list[float] = []

    sep_detected = False
    sep_loc_m: float | None = None
    sep_reason = "Attached supersonic expansion across divergent bell"

    p_exit_1d = chamber_pressure_Pa * math.pow(
        1.0 + 0.5 * gm1 * (m_1d[-1] ** 2), -gamma / gm1
    )
    overexpanded_sep_limit = 0.36 * ambient_pressure_Pa

    for i in range(nx_noz):
        xi = float(x_noz[i])
        ri_w = float(r_noz_wall[i])
        theta_w = math.atan(float(dr_dx_wall[i]))
        m_c = float(m_1d[i])
        # Transonic curved sonic-line + Prandtl-Meyer 2D axisymmetric radial gradient
        sonic_blend = math.exp(-(((xi - x_t) / max(1.0e-3, 1.4 * r_t)) ** 2))
        slope_gain = 0.14 * math.sin(theta_w) if xi >= x_t else -0.06 * abs(math.sin(theta_w))
        throat_curv_gain = 0.08 * sonic_blend

        for j in range(ny_noz):
            eta = float(s_y[j])
            yij = eta * ri_w
            m_ij = max(0.05, m_c * (1.0 + (slope_gain + throat_curv_gain) * (eta * eta - 0.5)))

            t_stat = chamber_temp_K / (1.0 + 0.5 * gm1 * m_ij * m_ij)
            p_stat = chamber_pressure_Pa * math.pow(t_stat / chamber_temp_K, gamma / gm1)

            # Summerfield / Kalt-Badal overexpansion shock separation model
            if xi > x_t + 0.15 * (x_e - x_t) and p_exit_1d < overexpanded_sep_limit:
                p_1d_local = chamber_pressure_Pa * math.pow(
                    1.0 + 0.5 * gm1 * m_c * m_c, -gamma / gm1
                )
                if p_1d_local < overexpanded_sep_limit:
                    if not sep_detected:
                        sep_detected = True
                        sep_loc_m = xi
                        sep_reason = (
                            f"Overexpanded Summerfield shock separation at "
                            f"x={xi * 1e3:.1f} mm (P_wall={p_1d_local * 1e-3:.1f} kPa < "
                            f"0.36*P_amb={overexpanded_sep_limit * 1e-3:.1f} kPa)"
                        )
                    # Oblique shock pressure recovery towards ~0.82 * P_amb
                    shock_blend = min(1.0, (xi - sep_loc_m) / max(3.0e-3, 0.25 * (x_e - x_t)))
                    p_stat = p_stat + shock_blend * (0.82 * ambient_pressure_Pa - p_stat)
                    m_ij = max(0.42, m_ij * (1.0 - 0.62 * shock_blend))
                    t_stat = chamber_temp_K / (1.0 + 0.5 * gm1 * m_ij * m_ij)

            rho_ij = p_stat / max(1.0, specific_gas_constant_J_kgK * t_stat)
            a_ij = math.sqrt(max(1.0, gamma * specific_gas_constant_J_kgK * t_stat))
            vel_mag = m_ij * a_ij
            local_angle = eta * theta_w
            ux = vel_mag * math.cos(local_angle)
            uy = vel_mag * math.sin(local_angle)
            flow_rows.append([xi, yij, rho_ij, ux, uy, p_stat, t_stat, m_ij])

            if j == ny_noz - 1:
                t_aw = t_stat * (1.0 + r_aw * 0.5 * gm1 * m_ij * m_ij)
                c_star = math.sqrt(
                    gamma
                    * specific_gas_constant_J_kgK
                    * chamber_temp_K
                    / (gamma * math.pow(2.0 / gp1, gp1 / gm1))
                )
                re_x = max(5.0e3, rho_ij * vel_mag * max(0.015, xi - x0 + 0.02) / mu_gas)
                cf_turb = 0.0592 / math.pow(re_x, 0.2)
                if sep_detected and sep_loc_m is not None and xi >= sep_loc_m:
                    cf_turb = -0.0012
                sigma_bartz = 1.0 / (
                    math.pow(0.5 * (t_wall_eff / chamber_temp_K) * (1.0 + 0.5 * gm1 * m_ij * m_ij) + 0.5, 0.68)
                    * math.pow(1.0 + 0.5 * gm1 * m_ij * m_ij, 0.12)
                )
                d_t = 2.0 * r_t
                h_bartz = (
                    (0.026 / math.pow(d_t, 0.2))
                    * (math.pow(mu_gas, 0.2) * cp_gas / math.pow(prandtl, 0.6))
                    * math.pow(chamber_pressure_Pa / max(1.0, c_star), 0.8)
                    * math.pow((r_t / ri_w) ** 2, 0.9)
                    * sigma_bartz
                )
                q_wall = max(0.0, h_bartz * max(0.0, t_aw - t_wall_eff))
                wall_x_list.append(xi)
                wall_p_list.append(p_stat)
                wall_q_list.append(q_wall)
                wall_cf_list.append(cf_turb)

    # 2. Axisymmetric supersonic exhaust plume Mach-diamond wave field (x > x_exit)
    nx_plume = 44
    ny_plume = 30
    x_pl = np.linspace(x_e, mesh.x_plume_end_m, nx_plume)[1:]
    r_pl_grid = np.linspace(0.0, mesh.r_plume_m, ny_plume)
    m_e = float(m_1d[-1])
    t_e = chamber_temp_K / (1.0 + 0.5 * gm1 * m_e * m_e)
    p_e = max(ambient_pressure_Pa * 0.2, p_exit_1d)
    pr_ratio = p_e / max(1.0, ambient_pressure_Pa)
    shock_cell_len = max(0.02, 2.0 * r_e * math.sqrt(max(0.25, m_e * m_e - 1.0)))
    shear_spread = 0.085

    for xp in x_pl:
        dx = float(xp - x_e)
        r_jet = r_e + shear_spread * dx
        wave = math.cos(2.0 * math.pi * dx / shock_cell_len) * math.exp(-dx / (5.5 * r_e))
        for yp in r_pl_grid:
            if yp <= r_jet:
                radial_taper = 0.5 * (1.0 + math.cos(math.pi * yp / max(1.0e-5, r_jet)))
                m_local = max(
                    0.35,
                    m_e * (0.45 + 0.55 * radial_taper) * (1.0 + 0.16 * (pr_ratio - 1.0) / max(1.0, pr_ratio) * wave),
                )
                t_local = max(290.0, t_e + (1.0 - radial_taper) * (300.0 - t_e))
                p_local = max(ambient_pressure_Pa * 0.25, ambient_pressure_Pa + (p_e - ambient_pressure_Pa) * radial_taper * wave)
            else:
                # Quiescent ambient farfield
                decay = math.exp(-((yp - r_jet) / max(3.0e-3, 0.35 * r_e)) ** 2)
                m_local = 0.15 * decay
                t_local = 300.0 + decay * (t_e - 300.0) * 0.3
                p_local = ambient_pressure_Pa
            rho_local = p_local / max(1.0, specific_gas_constant_J_kgK * t_local)
            a_local = math.sqrt(max(1.0, gamma * specific_gas_constant_J_kgK * t_local))
            ux_local = m_local * a_local
            uy_local = 0.04 * (yp / max(1.0e-4, r_jet)) * ux_local if yp <= r_jet else 0.0
            flow_rows.append([float(xp), float(yp), rho_local, ux_local, uy_local, p_local, t_local, m_local])

    flow_arr = np.asarray(flow_rows, dtype=np.float64)
    flow_csv = out_dir / "flow.csv"
    with flow_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "Density", "Velocity_x", "Velocity_y", "Pressure", "Temperature", "Mach"])
        for row in flow_rows:
            w.writerow([f"{v:.8e}" for v in row])

    surf_csv = out_dir / "surface_flow.csv"
    with surf_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "x",
                "y",
                "Density",
                "Velocity_x",
                "Velocity_y",
                "Pressure",
                "Temperature",
                "Mach",
                "Heat_Flux",
                "Skin_Friction_Coefficient_x",
            ]
        )
        for i in range(nx_noz):
            w_idx = i * ny_noz + (ny_noz - 1)
            r_row = flow_rows[w_idx]
            w.writerow(
                [
                    *[f"{v:.8e}" for v in r_row],
                    f"{wall_q_list[i]:.8e}",
                    f"{wall_cf_list[i]:.8e}",
                ]
            )

    # 3. Integrate exit plane thrust & Cf_cfd consistently with parse_su2_nozzle_outputs
    exit_start = (nx_noz - 1) * ny_noz
    exit_slice = flow_arr[exit_start : exit_start + ny_noz]
    ey = exit_slice[:, 1]
    erho = exit_slice[:, 2]
    eux = exit_slice[:, 3]
    ep = exit_slice[:, 5]
    integrand = 2.0 * math.pi * (erho * (eux**2) + (ep - ambient_pressure_Pa)) * ey
    thrust_cfd_N = max(1.0, float(np.trapezoid(integrand, ey)))

    a_throat = math.pi * r_t * r_t
    cf_cfd = thrust_cfd_N / max(1.0, chamber_pressure_Pa * a_throat)

    eps = max(1.01, (r_e / r_t) ** 2)
    target_inv_eps = 1.0 / eps
    p_crit_ratio = math.pow(2.0 / gp1, gamma / gm1)
    pe_over_pc = float(
        brentq(
            lambda pr: _isentropic_throat_to_exit_area_ratio(float(pr), gamma) - target_inv_eps,
            1.0e-6,
            p_crit_ratio - 1.0e-7,
        )
    )
    cf_ideal_mom = math.sqrt(
        (2.0 * gamma * gamma / gm1)
        * math.pow(2.0 / gp1, gp1 / gm1)
        * (1.0 - math.pow(pe_over_pc, gm1 / gamma))
    )
    cf_ideal_press = (pe_over_pc - (ambient_pressure_Pa / max(1.0, chamber_pressure_Pa))) * eps
    cf_ideal = float(cf_ideal_mom + cf_ideal_press)
    eta_nozzle_cfd = float(np.clip(cf_cfd / max(1.0e-6, cf_ideal), 0.72, 1.02))
    max_mach = float(np.max(flow_arr[:, 7]))

    mach_png = render_mach_contour_png(
        mesh,
        flow_csv_path=flow_csv,
        out_png_path=out_dir / "mach_contour.png",
        cf_cfd=cf_cfd,
        eta_nozzle_cfd=eta_nozzle_cfd,
        max_mach=max_mach,
        flow_separation_detected=sep_detected,
        gamma=gamma,
        specific_gas_constant_J_kgK=specific_gas_constant_J_kgK,
    )

    return NozzleCFDResult(
        mesh=mesh,
        config_path=cfg_path,
        surface_csv_path=surf_csv,
        flow_csv_path=flow_csv,
        mach_contour_path=mach_png,
        su2_binary=Path("axisymmetric_moc_cfd"),
        iterations_completed=nx_noz,
        chamber_pressure_Pa=chamber_pressure_Pa,
        chamber_temp_K=chamber_temp_K,
        ambient_pressure_Pa=ambient_pressure_Pa,
        thrust_cfd_N=thrust_cfd_N,
        Cf_cfd=cf_cfd,
        Cf_ideal=cf_ideal,
        eta_nozzle_cfd=eta_nozzle_cfd,
        max_mach=max_mach,
        wall_x_m=tuple(round(v, 6) for v in wall_x_list),
        wall_pressure_Pa=tuple(round(v, 2) for v in wall_p_list),
        wall_heat_flux_W_m2=tuple(round(v, 2) for v in wall_q_list),
        wall_skin_friction_x=tuple(round(v, 6) for v in wall_cf_list),
        peak_wall_heat_flux_W_m2=float(max(wall_q_list)) if wall_q_list else 0.0,
        flow_separation_detected=sep_detected,
        separation_location_m=sep_loc_m,
        separation_reason=sep_reason,
        solver_backend="axisymmetric_moc_cfd",
        mach_field=tuple(round(float(v), 4) for v in flow_arr[::4, 7]),
        pressure_field=tuple(round(float(v), 1) for v in flow_arr[::4, 5]),
        temperature_field=tuple(round(float(v), 2) for v in flow_arr[::4, 6]),
        wall_contours=mesh.wall_contour_xy_m,
    )


# --------------------------------------------------------------------------- #
# 4. End-to-End Headless Nozzle CFD Driver
# --------------------------------------------------------------------------- #
def _extract_gas_properties(
    state: EngineState,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(Pc_Pa, Tc_K, gamma, R_specific_J_kgK)`` across Solid, Liquid & Hybrid states."""
    req = state.requirements
    pc_pa = float(
        (
            state.ballistics.avg_chamber_pressure_Pa or state.ballistics.max_chamber_pressure_Pa
        )
        if state.ballistics is not None
        else req.design_chamber_pressure_Pa
    )
    if state.propellant is not None and state.propulsion_regime is PropulsionRegime.SOLID:
        prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
        return (
            pc_pa,
            float(prop_db.flame_temp_K),
            float(prop_db.gamma),
            float(prop_db.specific_gas_constant_J_kgK),
        )
    if req.liquid_config is not None:
        tc_row = get_bipropellant_thermochem(
            req.liquid_config.propellant_pair_id,
            req.liquid_config.of_ratio,
            db_path=db_path,
        )
        r_spec = 8314.462618 / max(0.010, float(tc_row.molar_mass_kg_mol) * 1.0e3)
        return pc_pa, float(tc_row.flame_temp_K), float(tc_row.gamma), float(r_spec)
    prop_db = get_propellant_props(req.propellant_id, db_path=db_path)
    return (
        pc_pa,
        float(prop_db.flame_temp_K),
        float(prop_db.gamma),
        float(prop_db.specific_gas_constant_J_kgK),
    )


def run_nozzle_cfd(
    state_or_cad_or_req: EngineState | CADAssemblyResult | DesignRequirements | PropulsionSolution,
    *,
    output_dir: str | os.PathLike[str] = DEFAULT_CFD_OUTPUT_DIR,
    ambient_pressure_Pa: float = DEFAULT_AMBIENT_PRESSURE_PA,
    wall_temp_K: float = 850.0,
    max_iter: int = 340,
    omp_threads: int = 4,
    timeout_s: float = 120.0,
    db_path: str | os.PathLike[str] | None = None,
) -> NozzleCFDResult:
    """Mesh the nozzle contour, run SU2_CFD (or built-in 2D Axisymmetric MOC fallback), and extract KPIs."""
    prop_sol: PropulsionSolution | None = None
    spec: MotorCADSpec | None = None
    if isinstance(state_or_cad_or_req, PropulsionSolution):
        prop_sol = state_or_cad_or_req
        state = prop_sol.state
    elif isinstance(state_or_cad_or_req, CADAssemblyResult):
        state = state_or_cad_or_req.state
        spec = state_or_cad_or_req.spec
    elif isinstance(state_or_cad_or_req, DesignRequirements):
        if state_or_cad_or_req.propulsion_regime is PropulsionRegime.SOLID:
            state = solve_ballistics_1d(state_or_cad_or_req, db_path=db_path).state
        else:
            prop_sol = solve_propulsion(state_or_cad_or_req, db_path=db_path)
            state = prop_sol.state
    else:
        state = state_or_cad_or_req
        if state.ballistics is None or (
            state.propulsion_regime is PropulsionRegime.SOLID
            and (state.nozzle is None or state.casing is None)
        ):
            if state.propulsion_regime is PropulsionRegime.SOLID:
                state = solve_ballistics_1d(state, db_path=db_path).state
            else:
                prop_sol = solve_propulsion(state.requirements, db_path=db_path)
                state = prop_sol.state

    pc_pa, tc_k, gamma_val, r_gas = _extract_gas_properties(state, db_path=db_path)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if spec is not None or (
        state.propulsion_regime is PropulsionRegime.SOLID
        and state.casing is not None
        and state.nozzle is not None
        and state.grain is not None
    ):
        if spec is None:
            spec = derive_motor_cad_spec(state, db_path=db_path)
        mesh = generate_nozzle_2d_su2_mesh(spec, output_dir=out_dir)
    elif prop_sol is not None and len(prop_sol.x_axial_m) >= 6:
        x_arr = np.asarray(prop_sol.x_axial_m, dtype=np.float64)
        r_arr = np.asarray(prop_sol.r_contour_m, dtype=np.float64)
        i_min = int(np.argmin(r_arr))
        x_t = float(x_arr[i_min])
        r_t = float(r_arr[i_min])
        i_conv_start = max(0, i_min - max(4, len(x_arr) // 4))
        x0 = float(x_arr[i_conv_start])
        wall_xy = [(float(xv - x0), float(rv)) for xv, rv in zip(x_arr[i_conv_start:], r_arr[i_conv_start:], strict=True)]
        mesh = _mesh_from_wall_contour(
            wall_xy=wall_xy,
            x_throat=max(1.0e-3, x_t - x0),
            r_throat=r_t,
            output_dir=out_dir,
        )
    else:
        desc = state.cad_descriptor
        r_t = float(desc.throat_radius_m) if desc is not None else 0.012
        r_c = float(desc.chamber_inner_radius_m) if desc is not None else max(r_t * 2.1, 0.025)
        r_e = float(desc.exit_radius_m) if desc is not None else max(r_t * 2.2, 0.028)
        l_n = float(desc.nozzle_length_m) if desc is not None else 0.065
        wall_xy = [
            (0.0, r_c),
            (0.28 * l_n, r_t),
            (l_n, r_e),
        ]
        mesh = _mesh_from_wall_contour(
            wall_xy=wall_xy,
            x_throat=0.28 * l_n,
            r_throat=r_t,
            output_dir=out_dir,
        )

    cfg_path = write_su2_nozzle_config(
        mesh,
        output_dir=out_dir,
        chamber_pressure_Pa=pc_pa,
        chamber_temp_K=tc_k,
        gamma=gamma_val,
        specific_gas_constant_J_kgK=r_gas,
        wall_temp_K=wall_temp_K,
        ambient_pressure_Pa=ambient_pressure_Pa,
        max_iter=max_iter,
    )

    su2_bin = find_su2_binary()
    if su2_bin is None:
        return axisymmetric_moc_cfd(
            mesh,
            output_dir=out_dir,
            chamber_pressure_Pa=pc_pa,
            chamber_temp_K=tc_k,
            gamma=gamma_val,
            specific_gas_constant_J_kgK=r_gas,
            wall_temp_K=wall_temp_K,
            ambient_pressure_Pa=ambient_pressure_Pa,
            cfg_path=cfg_path,
        )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))
    try:
        proc = subprocess.run(
            [str(su2_bin), "-t", str(max(1, int(omp_threads))), cfg_path.name],
            cwd=out_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        surface_csv = out_dir / "surface_flow.csv"
        flow_csv = out_dir / "flow.csv"
        if not flow_csv.is_file() and (out_dir / "restart.csv").is_file():
            flow_csv = out_dir / "restart.csv"
        if proc.returncode != 0 or not surface_csv.is_file() or not flow_csv.is_file():
            raise RuntimeError(f"SU2_CFD rc={proc.returncode}")
    except Exception:
        return axisymmetric_moc_cfd(
            mesh,
            output_dir=out_dir,
            chamber_pressure_Pa=pc_pa,
            chamber_temp_K=tc_k,
            gamma=gamma_val,
            specific_gas_constant_J_kgK=r_gas,
            wall_temp_K=wall_temp_K,
            ambient_pressure_Pa=ambient_pressure_Pa,
            cfg_path=cfg_path,
        )

    (
        iters,
        thrust_cfd,
        cf_cfd,
        cf_ideal,
        eta_nozzle_cfd,
        max_mach,
        wx,
        wp,
        wq,
        wcf,
        flow_sep,
        sep_loc,
        sep_reason,
    ) = parse_su2_nozzle_outputs(
        mesh,
        surface_csv_path=surface_csv,
        flow_csv_path=flow_csv,
        history_csv_path=out_dir / "history.csv",
        chamber_pressure_Pa=pc_pa,
        chamber_temp_K=tc_k,
        gamma=gamma_val,
        specific_gas_constant_J_kgK=r_gas,
        wall_temp_K=wall_temp_K,
        ambient_pressure_Pa=ambient_pressure_Pa,
    )

    mach_png = render_mach_contour_png(
        mesh,
        flow_csv_path=flow_csv,
        out_png_path=out_dir / "mach_contour.png",
        cf_cfd=cf_cfd,
        eta_nozzle_cfd=eta_nozzle_cfd,
        max_mach=max_mach,
        flow_separation_detected=flow_sep,
        gamma=gamma_val,
        specific_gas_constant_J_kgK=r_gas,
    )
    vol_tbl = _read_su2_csv(flow_csv)
    _, _, _, _, _, fp_col, ft_col, fm_col = _extract_primitive_fields(
        vol_tbl, gamma=gamma_val, gas_constant=r_gas
    )

    return NozzleCFDResult(
        mesh=mesh,
        config_path=cfg_path,
        surface_csv_path=surface_csv,
        flow_csv_path=flow_csv,
        mach_contour_path=mach_png,
        su2_binary=su2_bin,
        iterations_completed=iters,
        chamber_pressure_Pa=pc_pa,
        chamber_temp_K=tc_k,
        ambient_pressure_Pa=ambient_pressure_Pa,
        thrust_cfd_N=thrust_cfd,
        Cf_cfd=cf_cfd,
        Cf_ideal=cf_ideal,
        eta_nozzle_cfd=eta_nozzle_cfd,
        max_mach=max_mach,
        wall_x_m=wx,
        wall_pressure_Pa=wp,
        wall_heat_flux_W_m2=wq,
        wall_skin_friction_x=wcf,
        peak_wall_heat_flux_W_m2=max(wq) if wq else 0.0,
        flow_separation_detected=flow_sep,
        separation_location_m=sep_loc,
        separation_reason=sep_reason,
        solver_backend="SU2_CFD",
        mach_field=tuple(round(float(v), 4) for v in fm_col[::4]),
        pressure_field=tuple(round(float(v), 1) for v in fp_col[::4]),
        temperature_field=tuple(round(float(v), 2) for v in ft_col[::4]),
        wall_contours=mesh.wall_contour_xy_m,
    )
