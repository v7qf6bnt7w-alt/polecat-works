"""Stage 32 tests: Native Rust Octree Cut-Voxel Finite Cell FEA & CalculiX C3D10 Validation."""

from __future__ import annotations

import math
from pathlib import Path

from polecat.cad.voxel_kernel import (
    build_regen_cooling_jacket_sdf,
    build_tpms_injector_core_sdf,
)
from polecat.config import MaterialId
from polecat.database import get_material_props
from polecat.fea import (
    FEA_KERNEL_AVAILABLE,
    FeaEngine,
    cross_validate_against_calculix,
    solve_native_voxel_fem,
)
from polecat.geom_sdf import SdfNode, SparseField
from polecat.gui.main_window import PolecatMainWindow


def test_thick_walled_cylinder_vs_lame_and_calculix_under_3pct(tmp_path: Path) -> None:
    """Verify native cut-voxel FEM matches analytical Lame + live CalculiX C3D10 (< 3%)."""
    assert FEA_KERNEL_AVAILABLE
    assert SparseField is not None
    assert SdfNode is not None

    # 1. Exact analytical Lame + radial Robin conduction check on Al_6061_T6
    r_i, r_o, length, p_cham = 0.020, 0.036, 0.080, 10.0e6
    h_in, t_in, h_out, t_out = 3000.0, 700.0, 500.0, 300.0
    mat = get_material_props(MaterialId.AL_6061_T6, 500.0)
    k_mat = mat.thermal_conductivity_W_mK
    denom_r = 1.0 / (h_in * r_i) + math.log(r_o / r_i) / k_mat + 1.0 / (h_out * r_o)
    q_prime = (t_in - t_out) / denom_r
    t_in_exact = t_in - q_prime / (h_in * r_i)

    k2 = (r_o / r_i) ** 2
    sr = -p_cham
    st = p_cham * (k2 + 1.0) / (k2 - 1.0)
    sz_ps = mat.poisson_ratio * (sr + st)
    vm_exact = math.sqrt(0.5 * ((sr - st) ** 2 + (st - sz_ps) ** 2 + (sz_ps - sr) ** 2))
    ur_exact = (r_i * (1.0 + mat.poisson_ratio) / mat.youngs_modulus_Pa) * (
        st * (1.0 - mat.poisson_ratio) - mat.poisson_ratio * sr
    )

    tube = SdfNode.cylinder(r_o, length).subtract(SdfNode.cylinder(r_i, length + 0.02))
    field = SparseField.from_sdf(tube, voxel_size_mm=0.55, padding_voxels=3.0)
    res = solve_native_voxel_fem(
        field,
        material_id=MaterialId.AL_6061_T6,
        material_temp_K=500.0,
        couple_thermal_strain=False,
        base_cell_size_mm=3.0,
        octree_levels=1,
        hot_wall_htc_W_m2K=h_in,
        hot_wall_temp_K=t_in,
        ambient_htc_W_m2K=h_out,
        ambient_temp_K=t_out,
        chamber_pressure_Pa=p_cham,
        fix_mode="axial_roller_both_ends",
    )
    assert res.thermal_converged
    assert res.structural_converged
    assert res.hanging_node_count > 0
    assert abs(res.S_vm_max_Pa - vm_exact) / vm_exact < 0.03
    assert abs(res.max_temp_K - t_in_exact) / t_in_exact < 0.03
    assert abs(res.max_radial_deflection_m - ur_exact) / ur_exact < 0.03

    # 2. Live CalculiX C3D10 cross-validation on Inconel_625
    xval = cross_validate_against_calculix(
        "thick_cylinder",
        output_dir=tmp_path,
        material_id=MaterialId.INCONEL_625,
    )
    assert xval.within_3pct
    assert xval.stress_rel_diff_pct < 3.0
    assert xval.temp_rel_diff_pct < 3.0
    assert xval.disp_rel_diff_pct < 3.0


def test_nozzle_cross_validation_vs_calculix_under_3pct(tmp_path: Path) -> None:
    """Verify converging-diverging nozzle native FEM matches live CalculiX C3D10 (< 3%)."""
    xval = cross_validate_against_calculix(
        "nozzle",
        output_dir=tmp_path,
        material_id=MaterialId.INCONEL_625,
    )
    assert xval.within_3pct
    assert xval.stress_rel_diff_pct < 3.0
    assert xval.temp_rel_diff_pct < 3.0
    assert xval.disp_rel_diff_pct < 3.0


def test_helical_regen_jacket_and_tpms_transient_thermo_elastic(tmp_path: Path) -> None:
    """Solve coupled transient thermal + elasticity directly on helical jacket & TPMS SDFs."""
    assert SparseField is not None

    # 1. Helical regenerative cooling jacket with transient heat soak + thermo-elastic coupling
    axial_z = [-0.045, -0.020, 0.0, 0.020, 0.045]
    r_in = [0.022, 0.022, 0.014, 0.018, 0.024]
    jacket_sdf, _ = build_regen_cooling_jacket_sdf(
        axial_z,
        r_in,
        n_channels=16,
        channel_width_m=0.0024,
        channel_height_m=0.0022,
        inner_liner_thickness_m=0.0020,
        outer_closeout_thickness_m=0.0022,
        helix_angle_deg=[15.0, 24.0, 32.0, 24.0, 16.0],
        inlet_manifold_width_m=0.005,
        inlet_manifold_height_m=0.0028,
        outlet_manifold_width_m=0.005,
        outlet_manifold_height_m=0.0028,
    )
    jacket_field = SparseField.from_sdf(jacket_sdf, voxel_size_mm=1.0, padding_voxels=3.0)
    vtk_path = tmp_path / "regen_transient.vtk"

    r_hot_mm = [(z * 1e3, r * 1e3 + 0.5) for z, r in zip(axial_z, r_in, strict=True)]
    r_out_mm = [(z * 1e3, (r + 0.0055) * 1e3) for z, r in zip(axial_z, r_in, strict=True)]

    jacket_res = solve_native_voxel_fem(
        jacket_field,
        material_id=MaterialId.INCONEL_625,
        material_temp_K=600.0,
        initial_temp_K=293.15,
        solve_thermal=True,
        couple_thermal_strain=True,
        transient_duration_s=1.2,
        transient_steps=4,
        base_cell_size_mm=3.8,
        octree_levels=1,
        hot_wall_htc_W_m2K=5500.0,
        hot_wall_temp_K=1600.0,
        coolant_htc_W_m2K=18000.0,
        coolant_temp_K=320.0,
        coolant_pressure_Pa=6.0e6,
        chamber_pressure_Pa=5.0e6,
        hot_wall_r_max_zr_mm=r_hot_mm,
        outer_wall_r_min_zr_mm=r_out_mm,
        fix_mode="clamped_z_min",
        output_vtk_path=vtk_path,
    )

    assert jacket_res.thermal_converged
    assert jacket_res.structural_converged
    assert jacket_res.cell_count > 1000
    assert jacket_res.cut_cell_count > 100
    assert len(jacket_res.temp_history_K) == 5
    temps = [v for _, v in jacket_res.temp_history_K]
    assert temps[-1] > temps[0]
    assert all(temps[i] <= temps[i + 1] + 1.0e-6 for i in range(len(temps) - 1))
    assert jacket_res.S_vm_max_Pa > 1.0e6
    assert jacket_res.max_displacement_m > 0.0
    assert vtk_path.is_file()
    vtk_text = vtk_path.read_text(encoding="utf-8")
    assert "DATASET UNSTRUCTURED_GRID" in vtk_text
    assert "von_mises_mpa" in vtk_text
    assert "temp_k" in vtk_text

    # 2. Gyroid TPMS injector core direct cut-voxel FEA (mesh-failure-proof)
    tpms_field = build_tpms_injector_core_sdf(
        radius_m=0.022,
        height_m=0.016,
        z_center_m=0.0,
        tpms_type="gyroid",
        cell_size_mm=7.5,
        base_thickness_mm=1.2,
        radial_grad_mm=0.5,
        axial_grad_mm=0.4,
        skin_thickness_mm=1.6,
    )
    tpms_sparse = SparseField.from_sdf(tpms_field.as_sdf(), voxel_size_mm=1.0, padding_voxels=3.0)
    tpms_res = solve_native_voxel_fem(
        tpms_sparse,
        material_id=MaterialId.INCONEL_625,
        material_temp_K=550.0,
        base_cell_size_mm=3.5,
        octree_levels=1,
        hot_wall_htc_W_m2K=4000.0,
        hot_wall_temp_K=950.0,
        chamber_pressure_Pa=4.0e6,
        apply_pressure_to_axial_caps=True,
        fix_mode="clamped_z_min",
    )
    assert tpms_res.thermal_converged
    assert tpms_res.structural_converged
    assert tpms_res.cut_cell_count > 100
    assert tpms_res.S_vm_max_Pa > 1.0e5


def test_gui_fea_engine_toggle_and_native_fea_preview(tmp_path: Path) -> None:
    """Verify FEA Engine selector toggle & native Voxel FEM VTK rendering in PolecatMainWindow."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    win = PolecatMainWindow(
        output_dir=tmp_path / "gui_fea",
        memory_db_path=tmp_path / "mem.db",
    )
    try:
        assert win.current_fea_engine() == FeaEngine.NATIVE_RUST_VOXEL_FEM
        win.set_fea_engine(FeaEngine.CALCULIX_TET10)
        assert win.current_fea_engine() == FeaEngine.CALCULIX_TET10
        win.set_fea_engine(FeaEngine.NATIVE_RUST_VOXEL_FEM)
        assert win.current_fea_engine() == FeaEngine.NATIVE_RUST_VOXEL_FEM

        res = win.run_native_voxel_fea_preview(base_cell_size_mm=4.5, octree_levels=1)
        assert res.thermal_converged
        assert res.structural_converged
        assert res.vtk_path is not None
        assert res.vtk_path.is_file()

        assert win.viewport_3d.active_mode == "stress"
        assert "stress_field" in win.viewport_3d.named_actor_names

        win.viewport_3d.set_view_mode("thermal")
        assert win.viewport_3d.active_mode == "thermal"
        assert "thermal_field" in win.viewport_3d.named_actor_names
    finally:
        win.close()
        app.processEvents()
