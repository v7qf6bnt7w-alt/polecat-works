"""Validation suite for Stage 15: SU2 nozzle CFD, RocketPy 6-DoF flight, and MissionTarget."""

from __future__ import annotations

import csv
from pathlib import Path

from polecat_rt.cad_bridge.generator import generate_motor_cad
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.external_solvers.rocketpy_twin import VehicleAirframeConfig, simulate_flight_mission
from polecat_rt.external_solvers.su2_nozzle import (
    find_su2_binary,
    parse_su2_nozzle_outputs,
    run_nozzle_cfd,
)
from polecat_rt.learning.optimizer import MissionTarget, optimize_engine_architecture
from polecat_rt.memory.design_store import (
    get_design_run,
    record_design_run,
    update_run_cfd_metrics,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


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


class TestStage15SU2AndRocketPy:
    def test_su2_axisymmetric_nozzle_cfd_and_design_store_feedback(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        assert find_su2_binary() is not None, "SU2_CFD must be installed and discoverable"

        req = _sample_requirements()
        cad = generate_motor_cad(req, output_dir=tmp_path / "cad", db_path=db_path)
        cfd = run_nozzle_cfd(
            cad,
            output_dir=tmp_path / "cfd",
            max_iter=260,
            omp_threads=4,
            db_path=db_path,
        )

        # Verify 2D axisymmetric SU2 mesh & config artifacts
        mesh_text = cfd.mesh.su2_mesh_path.read_text(encoding="utf-8")
        assert mesh_text.lstrip().startswith("NDIME= 2")
        for marker in ("inlet", "nozzle_wall", "axis", "farfield_top", "farfield_outlet"):
            assert marker in mesh_text

        cfg_text = cfd.config_path.read_text(encoding="utf-8")
        assert "AXISYMMETRIC= YES" in cfg_text
        assert "KIND_TURB_MODEL= SST" in cfg_text
        assert "101325.00" in cfg_text

        # Verify extracted aerodynamic/thermal metrics & Mach contour PNG
        assert cfd.iterations_completed >= 100
        assert cfd.Cf_cfd > 0.8
        assert 0.50 < cfd.eta_nozzle_cfd <= 1.15
        assert cfd.max_mach > 1.8
        assert len(cfd.wall_heat_flux_W_m2) > 10
        assert cfd.peak_wall_heat_flux_W_m2 > 1.0e4
        assert isinstance(cfd.flow_separation_detected, bool)
        assert cfd.mach_contour_path.is_file()
        assert cfd.mach_contour_path.read_bytes()[:4] == b"\x89PNG"

        # Verify eta_nozzle_cfd persistence via record_design_run & update_run_cfd_metrics
        mem_db = tmp_path / "cfd_mem.db"
        rec = record_design_run(
            cad.state,
            run_id="run-cfd-test",
            cfd_result=cfd,
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert abs(rec.solved_metrics["eta_nozzle_cfd"] - cfd.eta_nozzle_cfd) < 1e-6

        rec2 = record_design_run(
            cad.state,
            run_id="run-cfd-update",
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert "eta_nozzle_cfd" not in rec2.solved_metrics
        updated = update_run_cfd_metrics("run-cfd-update", cfd, db_path=mem_db)
        assert abs(updated.solved_metrics["eta_nozzle_cfd"] - cfd.eta_nozzle_cfd) < 1e-6
        assert (
            abs(
                get_design_run("run-cfd-update", db_path=mem_db).solved_metrics["Cf_cfd"]
                - cfd.Cf_cfd
            )
            < 1e-6
        )

        # Verify adverse pressure-jump flow-separation detector on synthetic overexpanded wall data
        sep_dir = tmp_path / "sep_check"
        sep_dir.mkdir()
        surf_csv = sep_dir / "surface_flow.csv"
        with surf_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["x", "y", "Density", "Pressure", "Heat_Flux", "Skin_Friction_Coefficient_x"]
            )
            x_th = cfd.mesh.x_throat_m
            x_ex = cfd.mesh.x_exit_m
            xs = [x_th + i * (x_ex - x_th) / 7.0 for i in range(8)]
            ps = [2.2e6, 9.0e5, 3.2e5, 1.2e5, 3.2e4, 7.8e4, 9.2e4, 9.8e4]
            cfs = [0.004, 0.003, 0.002, 0.001, -0.0005, -0.0008, -0.0004, 0.0002]
            for xv, pv, cfv in zip(xs, ps, cfs, strict=True):
                w.writerow([xv, cfd.mesh.r_exit_m, 1.2, pv, 5e4, cfv])

        sep_parsed = parse_su2_nozzle_outputs(
            cfd.mesh,
            surface_csv_path=surf_csv,
            flow_csv_path=cfd.flow_csv_path,
            history_csv_path=tmp_path / "missing_hist.csv",
            chamber_pressure_Pa=cfd.chamber_pressure_Pa,
            chamber_temp_K=cfd.chamber_temp_K,
            gamma=1.137,
        )
        assert sep_parsed[10] is True

    def test_rocketpy_6dof_flight_simulation_extracts_all_kpis(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _sample_requirements()
        sol = solve_ballistics_1d(req, db_path=db_path)
        cad = generate_motor_cad(sol.state, output_dir=tmp_path / "cad", db_path=db_path)
        af = VehicleAirframeConfig(
            airframe_mass_kg=3.0,
            caliber_m=0.085,
            length_m=1.65,
            nose_length_m=0.32,
            fin_count=4,
            rail_length_m=3.0,
            launch_altitude_m=250.0,
        )

        flight = simulate_flight_mission(
            sol,
            cad_result=cad,
            airframe=af,
            output_dir=tmp_path / "mission",
            db_path=db_path,
        )

        assert flight.apogee_m > 500.0
        assert flight.max_mach > 0.3
        assert flight.max_dynamic_pressure_Pa > 5000.0
        assert flight.rail_exit_velocity_m_s >= 20.0
        assert flight.min_static_margin_calibers > 1.0
        assert len(flight.t_s) > 50
        assert len(flight.altitude_m) == len(flight.t_s)
        assert len(flight.velocity_m_s) == len(flight.t_s)
        assert len(flight.acceleration_m_s2) == len(flight.t_s)
        assert flight.thrust_curve_csv_path is not None
        assert flight.thrust_curve_csv_path.is_file()

    def test_mission_coupled_optimizer_targets_apogee_and_constraints(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _sample_requirements()
        target = MissionTarget(
            target_apogee_m=2200.0,
            airframe=VehicleAirframeConfig(
                airframe_mass_kg=3.2,
                caliber_m=0.085,
                length_m=1.65,
                nose_length_m=0.32,
                fin_count=4,
                rail_length_m=3.0,
                launch_altitude_m=250.0,
            ),
            min_rail_exit_velocity_m_s=20.0,
            require_zero_flow_separation=True,
            run_su2_cfd_on_winner=False,
        )

        opt = optimize_engine_architecture(
            req,
            output_dir=tmp_path / "mission_opt",
            pop_size=100,
            n_generations=20,
            mission_target=target,
            seed=42,
            db_path=tmp_path / "opt_mem.db",
            propellant_db_path=db_path,
        )

        assert opt.mission_target == target
        assert opt.best_mission_result is not None
        assert opt.best_mission_result.apogee_m > 500.0
        assert opt.best_mission_result.rail_exit_velocity_m_s >= 20.0
        assert opt.best_verified.candidate.flow_separation_risk is False
