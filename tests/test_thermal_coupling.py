"""Validation suite for Bartz convective heating and CalculiX transient thermo-structural FEA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.database import get_material_props
from polecat_rt.external_solvers.thermal_coupling import (
    DEFAULT_POST_BURN_SOAK_S,
    evaluate_bartz_profile,
    run_coupled_thermo_structural_fea,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    get_design_run,
    record_design_run,
)
from polecat_rt.solvers.ballistics_1d import solve_ballistics_1d


def _sample_requirements(
    *,
    nozzle_material_id: MaterialId = MaterialId.ISOMOLDED_GRAPHITE,
    chamber_pressure_Pa: float = 5.0e6,
    burn_time_s: float = 2.0,
    max_outer_diameter_m: float = 0.075,
) -> DesignRequirements:
    return DesignRequirements(
        target_avg_thrust_N=800.0,
        burn_time_s=burn_time_s,
        max_outer_diameter_m=max_outer_diameter_m,
        design_chamber_pressure_Pa=chamber_pressure_Pa,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.AL_6061_T6,
        nozzle_material_id=nozzle_material_id,
    )


class TestBartzConvectiveCorrelation:
    def test_bartz_profile_peaks_at_sonic_throat_and_scales_with_pressure(
        self, db_path: Path
    ) -> None:
        req_5mpa = _sample_requirements(chamber_pressure_Pa=5.0e6)
        req_8mpa = _sample_requirements(chamber_pressure_Pa=8.0e6)

        prof_5 = evaluate_bartz_profile(req_5mpa, db_path=db_path)
        prof_8 = evaluate_bartz_profile(req_8mpa, db_path=db_path)

        assert np.all(np.isfinite(prof_5.h_g_W_m2K))
        assert np.all(prof_5.h_g_W_m2K > 0.0)
        assert prof_5.throat_htc_W_m2K > prof_5.chamber_htc_W_m2K * 3.0
        assert prof_5.throat_htc_W_m2K > prof_5.exit_htc_W_m2K * 2.0

        # Subsonic in chamber (M < 1), sonic at throat (M = 1), supersonic at exit (M > 1)
        throat_idx = int(np.argmin(np.abs(prof_5.z_m - prof_5.z_throat_m)))
        assert prof_5.mach[0] < 0.3
        assert prof_5.mach[throat_idx] == pytest.approx(1.0, abs=1.0e-6)
        assert prof_5.mach[-1] > 2.0
        assert prof_5.static_pressure_Pa[0] > prof_5.static_pressure_Pa[throat_idx]
        assert prof_5.static_pressure_Pa[throat_idx] > prof_5.static_pressure_Pa[-1]

        # Bartz throat HTC scales ~ P_c^0.8 (higher Pc -> higher h_g)
        assert prof_8.throat_htc_W_m2K > prof_5.throat_htc_W_m2K * 1.35


class TestCalculiXTransientHeatSoakAndThermoStructural:
    def test_graphite_nozzle_and_aluminum_casing_transient_soak_and_coupled_static(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        req = _sample_requirements(nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE)
        sol = solve_ballistics_1d(req, db_path=db_path)

        res = run_coupled_thermo_structural_fea(
            sol.state,
            output_dir=tmp_path / "coupled_graphite",
            post_burn_soak_s=DEFAULT_POST_BURN_SOAK_S,
            mesh_size_from_curvature=12,
            mesh_size_min_mm=2.8,
            mesh_size_max_mm=14.0,
            db_path=db_path,
        )

        # 1. Transient *HEAT TRANSFER ran over burn_time_s + 5.0 s soak
        assert res.thermal.heat_inp_path.is_file()
        assert res.thermal.heat_dat_path.is_file()
        assert res.thermal.times_s[0] == pytest.approx(0.0)
        assert res.thermal.times_s[-1] == pytest.approx(
            req.burn_time_s + DEFAULT_POST_BURN_SOAK_S, rel=1.0e-3
        )
        assert len(res.thermal.times_s) >= 6

        # 2. Nozzle throat heats strongly; casing continues warming during 5s post-burn soak
        assert res.thermal.peak_nozzle_temp_K > 750.0
        assert res.thermal.peak_nozzle_temp_K > res.thermal.peak_casing_temp_K
        assert res.thermal.end_of_burn_casing_max_K > 305.0
        assert res.thermal.post_soak_casing_max_K >= res.thermal.end_of_burn_casing_max_K

        # 3. Coupled *STATIC deck contains E(T), alpha(T), *TEMPERATURE, and *DLOAD
        static_text = res.static_inp_path.read_text(encoding="utf-8")
        assert "*ELASTIC" in static_text
        assert "*EXPANSION, ZERO=" in static_text
        assert "*TEMPERATURE" in static_text
        assert "*DLOAD" in static_text

        al_rt = get_material_props(MaterialId.AL_6061_T6, 297.15, db_path=db_path)
        assert al_rt.alpha_per_K == pytest.approx(23.6e-6, rel=1.0e-6)
        assert al_rt.specific_heat_J_kgK == pytest.approx(896.0, rel=1.0e-6)

        assert res.peak_casing_von_mises_Pa > 2.0e7
        assert res.peak_nozzle_von_mises_Pa > 5.0e6
        assert res.casing_thermal_margin > 0.0
        assert res.nozzle_thermal_margin > 0.0
        assert res.thermal_soak_margin > 0.0
        assert res.passed
        assert res.state.thermal is not None
        assert res.state.thermal.passed

        # 4. Verify persistence of thermal_soak_margin in polecat_memory.db
        mem_db = tmp_path / "thermal_memory.db"
        rec = record_design_run(
            res.state,
            thermal_result=res,
            run_id="thermal-pass-001",
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        fetched = get_design_run("thermal-pass-001", db_path=mem_db)
        assert rec.status is DesignRunStatus.CONVERGED
        assert fetched.thermal_soak_margin == pytest.approx(res.thermal_soak_margin, rel=1.0e-9)
        assert fetched.solved_metrics["peak_nozzle_temp_K"] == pytest.approx(
            res.thermal.peak_nozzle_temp_K, rel=1.0e-9
        )

    def test_unlined_aluminum_casing_fails_thermal_soak_and_logs_diagnostic(
        self, tmp_path: Path, db_path: Path
    ) -> None:
        # Unlined (thermal_liner_thickness_m=0.0) aluminum casing exposed directly to
        # 1600 K Bartz chamber convection over a 4.0 s burn exceeds 423.15 K T6 service limit
        req = _sample_requirements(
            nozzle_material_id=MaterialId.SS_304L,
            burn_time_s=4.0,
            max_outer_diameter_m=0.095,
        )
        res = run_coupled_thermo_structural_fea(
            req,
            output_dir=tmp_path / "unlined_fail",
            thermal_liner_thickness_m=0.0,
            mesh_size_from_curvature=10,
            mesh_size_min_mm=3.2,
            mesh_size_max_mm=15.0,
            db_path=db_path,
        )
        assert res.thermal.peak_casing_temp_K > 423.15
        assert res.thermal_soak_margin < 0.0
        assert not res.passed

        mem_db = tmp_path / "thermal_fail_memory.db"
        rec = record_design_run(
            res.state,
            thermal_result=res,
            run_id="thermal-soak-fail-001",
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert rec.status is DesignRunStatus.THERMAL_SOAK_FAIL
        assert rec.thermal_soak_margin < 0.0
