"""Universal external CAD (AP214 STEP) + machine/human engineering spec bundle exporter."""

from __future__ import annotations

import json
import math
import os
import shutil
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import build123d as bd

from polecat_rt._version import __version__
from polecat_rt.cad_bridge.generator import CADAssemblyResult
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.external_solvers.topology_opt import BESOTopologySolution
from polecat_rt.solvers.ballistics_1d import DEFAULT_CASING_WALL_TEMP_K

__all__ = [
    "ASSEMBLY_STEP_SPEC",
    "ExportedCADSpecBundle",
    "build_internal_liner_and_grain_solids",
    "export_cad_and_specs_bundle",
]

_M_TO_MM: Final[float] = 1.0e3

_PART_HEX_COLORS: Final[dict[str, str]] = {
    "casing": "#8E959E",
    "liner": "#D97706",
    "grain": "#DC2626",
    "nozzle": "#374151",
    "forward_bulkhead": "#CBD5E1",
    "aft_ring": "#CBD5E1",
}

#: Mapping from internal CAD key -> (AP214 STEP part label, hex RGB color).
ASSEMBLY_STEP_SPEC: Final[tuple[tuple[str, str, str], ...]] = (
    ("casing", "Casing", _PART_HEX_COLORS["casing"]),
    ("liner", "Thermal_Liner", _PART_HEX_COLORS["liner"]),
    ("grain", "Propellant_Grain", _PART_HEX_COLORS["grain"]),
    ("nozzle", "De_Laval_Nozzle", _PART_HEX_COLORS["nozzle"]),
    ("forward_bulkhead", "Forward_Bulkhead", _PART_HEX_COLORS["forward_bulkhead"]),
    ("aft_ring", "Aft_Retaining_Ring", _PART_HEX_COLORS["aft_ring"]),
)


@dataclass(frozen=True, slots=True)
class ExportedCADSpecBundle:
    """Paths to an exported timestamped CAD + specification bundle folder and `.zip`."""

    run_id: str
    bundle_dir: Path
    zip_path: Path
    assembly_step_path: Path
    part_step_paths: dict[str, Path]
    specs_json_path: Path
    datasheet_md_path: Path


def _hollow_cylinder_solid_mm(
    r_inner_mm: float,
    r_outer_mm: float,
    z_start_mm: float,
    length_mm: float,
) -> bd.Solid:
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY.offset(z_start_mm)):
            bd.Circle(r_outer_mm)
            bd.Circle(r_inner_mm, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=length_mm)
    assert bp.part is not None
    return bp.part.solid()


def build_internal_liner_and_grain_solids(
    cad: CADAssemblyResult,
) -> tuple[bd.Solid, bd.Compound]:
    """Construct watertight ``Thermal_Liner`` and segmented ``Propellant_Grain`` B-Rep solids."""
    spec = cad.spec
    state = cad.state

    z_start_m = spec.fwd_insert_length_m + spec.axial_clearance_m
    z_end_m = spec.fwd_insert_length_m + spec.chamber_length_m - spec.axial_clearance_m
    liner_len_m = max(10.0e-3, z_end_m - z_start_m)

    liner_r_out_m = spec.r_inner_m - spec.radial_clearance_m
    grain_r_out_nominal = (
        0.5 * state.grain.outer_diameter_m if state.grain is not None else liner_r_out_m - 1.8e-3
    )
    liner_r_in_m = max(
        2.5e-3,
        min(
            liner_r_out_m - 0.8e-3,
            max(grain_r_out_nominal + 0.15e-3, liner_r_out_m - 2.2e-3),
        ),
    )

    liner_solid = _hollow_cylinder_solid_mm(
        r_inner_mm=liner_r_in_m * _M_TO_MM,
        r_outer_mm=liner_r_out_m * _M_TO_MM,
        z_start_mm=z_start_m * _M_TO_MM,
        length_mm=liner_len_m * _M_TO_MM,
    )
    liner_solid.label = "Thermal_Liner"
    liner_solid.color = bd.Color(_PART_HEX_COLORS["liner"])

    n_segments = max(1, state.grain.segment_count) if state.grain is not None else 4
    grain_r_out_m = min(grain_r_out_nominal, liner_r_in_m - 0.1e-3)
    grain_r_core_nominal = (
        0.5 * state.grain.core_diameter_m if state.grain is not None else 0.32 * grain_r_out_m
    )
    grain_r_core_m = max(1.5e-3, min(grain_r_core_nominal, grain_r_out_m - 1.5e-3))

    gap_m = 1.2e-3
    usable_grain_len_m = min(spec.grain_length_m, liner_len_m - 2.0e-3)
    seg_len_m = max(4.0e-3, (usable_grain_len_m - max(0, n_segments - 1) * gap_m) / n_segments)
    total_stack_m = n_segments * seg_len_m + max(0, n_segments - 1) * gap_m
    z_grain_start_m = z_start_m + 0.5 * (liner_len_m - total_stack_m)

    grain_solids: list[bd.Solid] = []
    for idx in range(n_segments):
        z0 = z_grain_start_m + idx * (seg_len_m + gap_m)
        seg = _hollow_cylinder_solid_mm(
            r_inner_mm=grain_r_core_m * _M_TO_MM,
            r_outer_mm=grain_r_out_m * _M_TO_MM,
            z_start_mm=z0 * _M_TO_MM,
            length_mm=seg_len_m * _M_TO_MM,
        )
        seg.label = f"Propellant_Grain_Seg_{idx + 1}"
        seg.color = bd.Color(_PART_HEX_COLORS["grain"])
        grain_solids.append(seg)

    grain_compound = bd.Compound(label="Propellant_Grain", children=grain_solids)
    grain_compound.color = bd.Color(_PART_HEX_COLORS["grain"])
    return liner_solid, grain_compound


def _build_specs_payload(
    cad: CADAssemblyResult,
    *,
    run_id: str,
    exported_utc: str,
    topology: BESOTopologySolution | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    state = cad.state
    req = state.requirements
    spec = cad.spec

    prop_props = get_propellant_props(req.propellant_id, db_path=db_path)
    wall_temp_K = (
        spec.wall_temperature_K if spec.wall_temperature_K > 0.0 else (DEFAULT_CASING_WALL_TEMP_K)
    )
    casing_mat = get_material_props(req.casing_material_id, wall_temp_K, db_path=db_path)
    nozzle_mat = get_material_props(req.nozzle_material_id, wall_temp_K, db_path=db_path)

    bal = state.ballistics
    noz = state.nozzle
    struct = state.structural
    therm = state.thermal

    pc_max_pa = bal.max_chamber_pressure_Pa if bal is not None else req.design_chamber_pressure_Pa
    pc_avg_pa = bal.avg_chamber_pressure_Pa if bal is not None else pc_max_pa
    f_avg_n = bal.avg_thrust_N if bal is not None else req.target_avg_thrust_N
    isp_s = bal.specific_impulse_s if bal is not None else 120.0
    total_impulse_ns = bal.total_impulse_Ns if bal is not None else f_avg_n * req.burn_time_s
    burn_time_s = bal.burn_time_s if bal is not None else req.burn_time_s

    von_mises_pa = struct.von_mises_stress_Pa if struct is not None else 0.0
    fos_derated = (
        casing_mat.yield_strength_Pa / von_mises_pa
        if von_mises_pa > 0.0
        else (
            req.safety_factor * (1.0 + struct.margin_of_safety)
            if struct is not None
            else req.safety_factor
        )
    )

    prop_mass_kg = state.mass.propellant_mass_kg if state.mass is not None else 0.0
    wet_mass_kg = cad.total_dry_mass_kg + prop_mass_kg
    pmf = prop_mass_kg / wet_mass_kg if wet_mass_kg > 0.0 else 0.0

    topo_section: dict[str, Any] | None = None
    if topology is not None:
        init_m = topology.initial_component_mass_kg
        opt_m = topology.optimized_component_mass_kg
        saved_pct = ((init_m - opt_m) / init_m * 100.0) if init_m > 0.0 else 0.0
        topo_section = {
            "achieved_volume_fraction": topology.achieved_volume_fraction,
            "initial_component_mass_kg": init_m,
            "optimized_component_mass_kg": opt_m,
            "mass_saved_pct": saved_pct,
            "zones": [
                {
                    "zone_name": z.zone_name,
                    "initial_mass_kg": z.initial_mass_kg,
                    "optimized_mass_kg": z.optimized_mass_kg,
                    "mass_saved_pct": z.mass_saved_pct,
                }
                for z in topology.zone_summaries
            ],
        }

    return {
        "polecat_version": __version__,
        "run_id": run_id,
        "exported_utc": exported_utc,
        "propellant_chemistry": {
            "propellant_id": req.propellant_id.value,
            "adiabatic_flame_temp_K": prop_props.flame_temp_K,
            "gamma": prop_props.gamma,
            "molar_mass_kg_mol": prop_props.molar_mass_kg_mol,
            "c_star_delivered_m_s": prop_props.c_star_ideal_m_s * prop_props.eta_c_star,
            "density_kg_m3": prop_props.density_kg_m3,
        },
        "performance": {
            "Pc_max_Pa": pc_max_pa,
            "Pc_max_bar": pc_max_pa * 1.0e-5,
            "Pc_avg_bar": pc_avg_pa * 1.0e-5,
            "F_avg_N": f_avg_n,
            "I_sp_s": isp_s,
            "total_impulse_Ns": total_impulse_ns,
            "burn_time_s": burn_time_s,
        },
        "nozzle_dimensions": {
            "contour": spec.nozzle_contour,
            "throat_radius_m": spec.r_throat_m,
            "throat_diameter_mm": 2.0 * spec.r_throat_m * _M_TO_MM,
            "exit_radius_m": spec.r_exit_m,
            "exit_diameter_mm": 2.0 * spec.r_exit_m * _M_TO_MM,
            "expansion_ratio": (
                noz.expansion_ratio if noz is not None else (spec.r_exit_m / spec.r_throat_m) ** 2
            ),
            "convergent_half_angle_deg": math.degrees(spec.nozzle_convergent_half_angle_rad),
            "divergent_half_angle_deg": math.degrees(spec.nozzle_divergent_half_angle_rad),
        },
        "materials": {
            "casing_grade": req.casing_material_id.value,
            "nozzle_grade": req.nozzle_material_id.value,
            "wall_temperature_K": wall_temp_K,
            "casing_yield_strength_derated_Pa": casing_mat.yield_strength_Pa,
            "nozzle_yield_strength_derated_Pa": nozzle_mat.yield_strength_Pa,
            "peak_von_mises_Pa": von_mises_pa,
            "temperature_derated_FoS": fos_derated,
            "peak_nozzle_temp_K": therm.peak_nozzle_temp_K if therm is not None else None,
        },
        "seals_and_tolerances": {
            "oring_gland_width_mm": spec.oring_gland_width_m * _M_TO_MM,
            "oring_gland_depth_mm": spec.oring_gland_depth_m * _M_TO_MM,
            "seal_gland_tolerance_mm": 0.05,
            "general_machining_tolerance_mm": 0.15,
            "radial_slip_fit_clearance_mm": spec.radial_clearance_m * _M_TO_MM,
            "casing_length_mm": spec.casing_length_m * _M_TO_MM,
            "casing_outer_diameter_mm": 2.0 * spec.r_outer_m * _M_TO_MM,
        },
        "mass_properties": {
            "dry_mass_kg": cad.total_dry_mass_kg,
            "propellant_mass_kg": prop_mass_kg,
            "wet_mass_kg": wet_mass_kg,
            "propellant_mass_fraction": pmf,
            "dry_cog_m": list(cad.dry_cog_m),
            "parts_kg": {k: p.mass_kg for k, p in cad.parts.items()},
            "topology_optimization": topo_section,
        },
    }


def _render_datasheet_markdown(specs: dict[str, Any]) -> str:
    chem = specs["propellant_chemistry"]
    perf = specs["performance"]
    noz = specs["nozzle_dimensions"]
    mat = specs["materials"]
    seal = specs["seals_and_tolerances"]
    mass = specs["mass_properties"]

    title_ver = specs["polecat_version"]
    lines = [
        f"# Polecat Works `v{title_ver}` Engineering Datasheet -- `{specs['run_id']}`",
        "",
        f"Exported (UTC): `{specs['exported_utc']}`",
        "",
        "## 1. Propellant Chemistry & Ballistic Performance",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Propellant | `{chem['propellant_id']}` |",
        f"| Flame Temperature | {chem['adiabatic_flame_temp_K']:.1f} K |",
        f"| Ratio of Specific Heats (gamma) | {chem['gamma']:.4f} |",
        f"| Delivered c* | {chem['c_star_delivered_m_s']:.1f} m/s |",
        (
            f"| Peak Chamber Pressure (`Pc_max`) | {perf['Pc_max_bar']:.2f} bar "
            f"({perf['Pc_max_Pa']:.3e} Pa) |"
        ),
        f"| Average Thrust (`F_avg`) | {perf['F_avg_N']:.1f} N |",
        f"| Average Chamber Pressure (`Pc_avg`) | {perf['Pc_avg_bar']:.2f} bar |",
        f"| Specific Impulse (`I_sp`) | {perf['I_sp_s']:.2f} s |",
        f"| Total Impulse | {perf['total_impulse_Ns']:.1f} N*s |",
        f"| Burn Time | {perf['burn_time_s']:.2f} s |",
        "",
        "## 2. Nozzle Dimensions & O-Ring Tolerances",
        "",
        "| Dimension / Tolerance | Value |",
        "|---|---|",
        f"| Nozzle Contour | `{noz['contour']}` |",
        f"| Throat Diameter (`2*r_t`) | {noz['throat_diameter_mm']:.3f} mm |",
        f"| Exit Diameter (`2*r_e`) | {noz['exit_diameter_mm']:.3f} mm |",
        f"| Expansion Ratio (`epsilon`) | {noz['expansion_ratio']:.2f} |",
        (
            f"| Convergent / Divergent Angles | {noz['convergent_half_angle_deg']:.1f} deg "
            f"/ {noz['divergent_half_angle_deg']:.1f} deg |"
        ),
        (
            f"| Casing OD x Length | {seal['casing_outer_diameter_mm']:.2f} mm x "
            f"{seal['casing_length_mm']:.2f} mm |"
        ),
        (
            f"| O-Ring Gland (W x D) | {seal['oring_gland_width_mm']:.2f} mm x "
            f"{seal['oring_gland_depth_mm']:.2f} mm "
            f"(+/- {seal['seal_gland_tolerance_mm']:.2f} mm) |"
        ),
        f"| General Machining Tolerance | +/- {seal['general_machining_tolerance_mm']:.2f} mm |",
        "",
        "## 3. Materials & Structural Safety",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Casing Material | `{mat['casing_grade']}` |",
        f"| Nozzle Material | `{mat['nozzle_grade']}` |",
        f"| Wall Evaluation Temp | {mat['wall_temperature_K']:.1f} K |",
        f"| Derated Casing Yield | {mat['casing_yield_strength_derated_Pa'] * 1e-6:.2f} MPa |",
        f"| Temperature-Derated FoS | {mat['temperature_derated_FoS']:.2f} |",
        "",
        "## 4. Mass Properties",
        "",
        "| Item | Mass [kg] |",
        "|---|---|",
        f"| Total Dry Mass | {mass['dry_mass_kg']:.4f} |",
        f"| Propellant Mass | {mass['propellant_mass_kg']:.4f} |",
        f"| Total Wet Mass | {mass['wet_mass_kg']:.4f} |",
        f"| Propellant Mass Fraction (PMF) | {mass['propellant_mass_fraction']:.4f} |",
    ]
    for pname, pmass in mass["parts_kg"].items():
        lines.append(f"| Part: `{pname}` | {pmass:.4f} |")

    topo = mass.get("topology_optimization")
    if isinstance(topo, dict):
        opt_mass_g = topo["optimized_component_mass_kg"] * 1e3
        lines.extend(
            [
                "",
                "## 5. Generative BESO Topology Optimization",
                "",
                f"| Initial Design-Region Mass | {topo['initial_component_mass_kg'] * 1e3:.2f} g |",
                f"| Optimized Mass | {opt_mass_g:.2f} g ({topo['mass_saved_pct']:.1f}% saved) |",
            ]
        )
        for z in topo.get("zones", []):
            lines.append(
                f"| Zone: `{z['zone_name']}` | "
                f"{z['initial_mass_kg'] * 1e3:.2f} g -> {z['optimized_mass_kg'] * 1e3:.2f} g "
                f"({z['mass_saved_pct']:.1f}% saved) |"
            )

    return "\n".join(lines) + "\n"


def export_cad_and_specs_bundle(
    cad: CADAssemblyResult,
    *,
    run_id: str,
    output_root: str | os.PathLike[str],
    topology: BESOTopologySolution | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> ExportedCADSpecBundle:
    """Export a labeled AP214 multi-body STEP assembly, part STEPs, JSON/MD specs, & `.zip`."""
    now_utc = datetime.now(UTC)
    stamp = now_utc.strftime("%Y%m%d_%H%M%S")
    root = Path(output_root).resolve()
    bundle_dir = root / f"polecat_{run_id}_{stamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build / import labeled colored B-Rep bodies for multi-body AP214 STEP assembly
    liner_solid, grain_compound = build_internal_liner_and_grain_solids(cad)
    bulkhead_src = (
        topology.step_path
        if topology is not None and topology.step_path.is_file()
        else cad.forward_bulkhead.step_path
    )

    body_sources: dict[str, bd.Shape[Any]] = {
        "casing": bd.import_step(cad.casing.step_path),
        "liner": liner_solid,
        "grain": grain_compound,
        "nozzle": bd.import_step(cad.nozzle.step_path),
        "forward_bulkhead": bd.import_step(bulkhead_src),
        "aft_ring": bd.import_step(cad.aft_ring.step_path),
    }
    asm_children: list[bd.Shape[Any]] = []
    for key, step_label, hex_color in ASSEMBLY_STEP_SPEC:
        shape = body_sources[key]
        shape.label = step_label
        shape.color = bd.Color(hex_color)
        asm_children.append(shape)

    assembly_compound = bd.Compound(
        label=f"Polecat_{run_id}_Assembly",
        children=asm_children,
    )
    assembly_step_path = bundle_dir / f"polecat_{run_id}_assembly.step"
    ok = bd.export_step(assembly_compound, assembly_step_path, unit=bd.Unit.MM)
    if not ok or not assembly_step_path.is_file():
        raise RuntimeError(f"Failed exporting multi-body STEP assembly to {assembly_step_path}")

    # 2. Copy individual shop-ready part STEP files
    part_step_paths: dict[str, Path] = {}
    individual_map = (
        ("casing", cad.casing.step_path, "casing.step"),
        ("nozzle", cad.nozzle.step_path, "nozzle.step"),
        ("forward_bulkhead_topo", bulkhead_src, "forward_bulkhead_topo.step"),
        ("aft_ring", cad.aft_ring.step_path, "aft_ring.step"),
    )
    for key, src, dst_name in individual_map:
        dst = bundle_dir / dst_name
        shutil.copy2(src, dst)
        part_step_paths[key] = dst

    # 3. Write machine-readable JSON & human-readable Markdown specs
    specs = _build_specs_payload(
        cad,
        run_id=run_id,
        exported_utc=now_utc.isoformat(),
        topology=topology,
        db_path=db_path,
    )
    specs_json_path = bundle_dir / f"polecat_{run_id}_specs.json"
    specs_json_path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")

    datasheet_md_path = bundle_dir / f"polecat_{run_id}_datasheet.md"
    datasheet_md_path.write_text(_render_datasheet_markdown(specs), encoding="utf-8")

    # 4. Compress timestamped bundle into sibling .zip archive
    zip_path = root / f"polecat_{run_id}_{stamp}.zip"
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                zf.write(
                    file_path, arcname=f"{bundle_dir.name}/{file_path.relative_to(bundle_dir)}"
                )

    return ExportedCADSpecBundle(
        run_id=run_id,
        bundle_dir=bundle_dir,
        zip_path=zip_path,
        assembly_step_path=assembly_step_path,
        part_step_paths=part_step_paths,
        specs_json_path=specs_json_path,
        datasheet_md_path=datasheet_md_path,
    )
