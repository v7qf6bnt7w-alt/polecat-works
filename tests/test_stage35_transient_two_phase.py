"""Stage 35 validation: v1.0.2 release, Rust two-phase CHF, chill-down & DAQ transients."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import polecat_rt_core
import pytest
from polecat_rt.config import (
    DesignRequirements,
    FeedArchitecture,
    InjectorType,
    LiquidEngineConfig,
    MaterialId,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.daq.redline_compiler import compile_and_export_redlines
from polecat_rt.database import build_database
from polecat_rt.solvers.base_propulsion import PropulsionSolution
from polecat_rt.solvers.liquid_bipropellant import (
    TwoPhaseCoolingProfile,
    solve_liquid_bipropellant,
    solve_regen_cooling_two_phase,
)
from polecat_rt.solvers.transient_startup import (
    CryoChilldownConfig,
    ValveSequenceSpec,
    optimize_valve_ramp_sequence,
    simulate_cryo_chilldown,
    simulate_ignition_and_shutdown,
)

import polecat_rt
import polecat_sk

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "materials_propellants.db"
    build_database(db_file)
    return db_file


def _solve_sample_liquid(
    db_path: Path,
    pair: PropellantPairId = PropellantPairId.LOX_RP1,
) -> PropulsionSolution:
    req = DesignRequirements(
        propulsion_regime=PropulsionRegime.LIQUID_REGEN,
        target_avg_thrust_N=2500.0,
        burn_time_s=2.5,
        max_outer_diameter_m=0.14,
        design_chamber_pressure_Pa=3.2e6,
        safety_factor=1.5,
        propellant_id=PropellantId.KNSO,
        casing_material_id=MaterialId.INCONEL_625,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        liquid_config=LiquidEngineConfig(
            propellant_pair_id=pair,
            of_ratio=2.35 if pair == PropellantPairId.LOX_RP1 else 2.8,
            feed_architecture=FeedArchitecture.PRESSURE_FED,
            injector_type=InjectorType.COAXIAL_SWIRL,
            coolant_channel_count=40,
            helical_twist_deg=15.0,
            liner_material="CuCrZr",
            l_star_m=0.95,
        ),
    )
    return solve_liquid_bipropellant(req, use_empirical_laws=False, db_path=db_path)


def test_v101_release_metadata_installer_and_readme(tmp_path: Path) -> None:
    assert polecat_rt.__version__ == "1.1.0"
    assert polecat_sk.version() == "1.1.0"
    assert polecat_rt_core.version() == "1.1.0"

    py_meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert py_meta["project"]["version"] == "1.1.0"

    gk_meta = tomllib.loads((REPO_ROOT / "polecat_gk" / "Cargo.toml").read_text(encoding="utf-8"))
    assert gk_meta["package"]["version"] == "1.1.0"

    sk_meta = tomllib.loads((REPO_ROOT / "polecat_sk" / "Cargo.toml").read_text(encoding="utf-8"))
    assert sk_meta["package"]["version"] == "1.1.0"

    sk_py = tomllib.loads((REPO_ROOT / "polecat_sk" / "pyproject.toml").read_text(encoding="utf-8"))
    assert sk_py["project"]["version"] == "1.1.0"

    rt_cargo = tomllib.loads(
        (REPO_ROOT / "polecat_rt" / "rust_compute" / "Cargo.toml").read_text(encoding="utf-8")
    )
    assert rt_cargo["package"]["version"] == "1.1.0"

    pkg_json = json.loads(
        (REPO_ROOT / "polecatworks_app" / "package.json").read_text(encoding="utf-8")
    )
    assert pkg_json["version"] == "1.1.0"

    tauri_cargo = tomllib.loads(
        (REPO_ROOT / "polecatworks_app" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    )
    assert tauri_cargo["package"]["version"] == "1.1.0"

    tauri_conf = json.loads(
        (REPO_ROOT / "polecatworks_app" / "src-tauri" / "tauri.conf.json").read_text(
            encoding="utf-8"
        )
    )
    assert tauri_conf["version"] == "1.1.0"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required_token in (
        "v1.2.0",
        "Ubuntu 26.04 LTS",
        "uv sync",
        "maturin develop",
        "cargo build",
    ):
        assert required_token in readme

    script = REPO_ROOT / "scripts" / "install_desktop.sh"
    help_proc = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_proc.returncode == 0
    assert "1.1.0" in help_proc.stdout

    env = os.environ.copy()
    env["DESKTOP_ENTRY_DIR"] = str(tmp_path / "apps")
    inst_proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert inst_proc.returncode == 0
    desktop_text = (tmp_path / "apps" / "polecat-works.desktop").read_text(encoding="utf-8")
    assert "Name=Polecat Works\n" in desktop_text
    assert "1.1.0" in desktop_text


def test_rust_two_phase_chf_and_mitigation(seeded_db: Path) -> None:
    sol = _solve_sample_liquid(seeded_db, PropellantPairId.LOX_RP1)
    rc = sol.state.regen_cooling
    assert rc is not None
    assert rc.thermal_margin_ok is True
    assert rc.chf_burnout_risk is False
    assert rc.min_chf_margin_ratio > 1.33
    assert rc.peak_chf_utilization < 0.75

    tp = sol.extra.get("two_phase_cooling")
    assert isinstance(tp, TwoPhaseCoolingProfile)
    assert len(tp.q_chf_W_m2) == len(sol.x_axial_m)
    assert len(tp.t_onb_K) == len(sol.x_axial_m)
    assert len(tp.x_vapor) == len(sol.x_axial_m)

    # Deliberately stress a channel with low flow + high throat heat flux + low pressure
    n = 30
    x = np.linspace(0.0, 0.22, n, dtype=np.float64)
    gauss = np.exp(-(((x - 0.14) / 0.03) ** 2))
    r_in = 0.032 - 0.017 * gauss
    h_g = 2800.0 + 14_000.0 * gauss
    t_aw = np.full(n, 3100.0, dtype=np.float64)

    stressed = solve_regen_cooling_two_phase(
        x_m=x,
        r_inner_m=r_in,
        h_g_W_m2K=h_g,
        t_aw_K=t_aw,
        channel_count=48,
        channel_width_m=0.0040,
        channel_height_m=0.0032,
        liner_thickness_m=0.0010,
        liner_material="CuCrZr",
        helical_twist_deg=0.0,
        mdot_coolant_kg_s=0.22,
        inlet_temp_K=340.0,
        inlet_pressure_Pa=3.0e5,
        coolant_name="Ethanol-75",
    )
    assert stressed.chf_burnout_risk is True
    assert "CHF_BURNOUT_RISK" in stressed.flags
    assert stressed.peak_chf_ratio >= 0.75
    assert stressed.nucleate_boiling_onset_detected is True
    assert stressed.recommended_channel_width_scale < 1.0
    assert stressed.recommended_helical_twist_deg > 10.0

    # Apply automatic narrowing + helical pitch tightening recommendation
    mitigated = solve_regen_cooling_two_phase(
        x_m=x,
        r_inner_m=r_in,
        h_g_W_m2K=h_g,
        t_aw_K=t_aw,
        channel_count=48,
        channel_width_m=0.0040 * stressed.recommended_channel_width_scale,
        channel_height_m=0.0032,
        liner_thickness_m=0.0010,
        liner_material="CuCrZr",
        helical_twist_deg=stressed.recommended_helical_twist_deg,
        mdot_coolant_kg_s=0.22,
        inlet_temp_K=340.0,
        inlet_pressure_Pa=3.0e5,
        coolant_name="Ethanol-75",
    )
    assert mitigated.peak_chf_ratio < stressed.peak_chf_ratio
    assert np.max(mitigated.v_cool_m_s) > np.max(stressed.v_cool_m_s)


def test_cryo_chilldown_lox_and_ln2_thermal_shock(seeded_db: Path) -> None:
    lox = simulate_cryo_chilldown(
        CryoChilldownConfig(cryo_fluid="LOX", max_duration_s=400.0, dt_s=0.2),
        db_path=seeded_db,
    )
    ln2 = simulate_cryo_chilldown(
        CryoChilldownConfig(cryo_fluid="LN2", max_duration_s=400.0, dt_s=0.2),
        db_path=seeded_db,
    )

    for res in (lox, ln2):
        assert res.chilldown_complete is True
        assert res.chilldown_time_s > 1.0
        assert res.boiloff_mass_kg > 0.05
        assert res.max_wall_cooling_rate_K_s > 0.5
        assert res.peak_injector_thermal_shock_stress_Pa > 1.0e6
        assert res.peak_liner_thermal_shock_stress_Pa > 1.0e6
        assert res.thermal_shock_safety_factor > 0.2
        assert "FILM" in res.boiling_regime
        assert "NUCLEATE" in res.boiling_regime or "TRANSITION" in res.boiling_regime

    assert ln2.t_outer_wall_K[-1] < lox.t_outer_wall_K[-1]
    assert ln2.t_sat_K < lox.t_sat_K


def test_moc_ignition_hard_start_and_valve_optimization(seeded_db: Path) -> None:
    sol = _solve_sample_liquid(seeded_db, PropellantPairId.LOX_RP1)
    chill = simulate_cryo_chilldown(CryoChilldownConfig(cryo_fluid="LOX"), db_path=seeded_db)

    bad_seq = ValveSequenceSpec(
        t_igniter_start_s=0.22,
        t_igniter_end_s=0.60,
        t_fuel_valve_open_s=0.14,
        t_ox_valve_open_s=0.08,
        fuel_ramp_s=0.04,
        ox_ramp_s=0.04,
        burn_duration_s=2.5,
    )
    bad = simulate_ignition_and_shutdown(sol, bad_seq, chilldown=chill, db_path=seeded_db)
    assert bad.hard_start_detected is True
    assert bad.ignition_classification in ("OX_RICH_HARD_START", "IGNITION_DELAY_HARD_START")
    assert bad.ignition_overshoot_ratio > 1.15

    opt = optimize_valve_ramp_sequence(sol, baseline=bad, chilldown=chill, db_path=seeded_db)
    assert opt.candidates_evaluated >= 12
    assert opt.optimal_fuel_lead_s > 0.0
    assert opt.optimized.hard_start_detected is False
    assert opt.optimized.ignition_classification == "FUEL_RICH_SMOOTH"
    assert opt.optimized.pc_peak_transient_Pa < bad.pc_peak_transient_Pa
    assert opt.optimized.shutdown_tailoff_impulse_N_s > 5.0
    assert opt.optimized.pc_Pa[-1] < 0.25 * opt.optimized.pc_nominal_Pa


def test_transient_envelope_compiled_into_cpp17_and_micropython(
    tmp_path: Path, seeded_db: Path
) -> None:
    sol = _solve_sample_liquid(seeded_db, PropellantPairId.LOX_RP1)
    opt = optimize_valve_ramp_sequence(sol, db_path=seeded_db)

    artifacts = compile_and_export_redlines(
        sol.state,
        run_id="stage35_transient",
        transient_result=opt.optimized,
        output_dir=tmp_path,
        db_path=seeded_db,
    )
    env = artifacts.envelope
    assert env.has_transient_envelope is True
    assert len(env.t_knots_s) == 32
    assert len(env.t_wall_high_K) == 32

    mpy_text = artifacts.micropython_path.read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(mpy_text, ns)
    assert ns["HAS_TRANSIENT_ENVELOPE"] is True
    check_abort = ns["check_abort"]
    abort_code = ns["AbortCode"]
    assert callable(check_abort)

    # Nominal point inside steady burn should be NOMINAL
    nominal_pc_bar = opt.optimized.pc_nominal_Pa * 1.0e-5
    t_mid = 0.5 * (env.startup_phase_end_s + env.shutdown_phase_start_s)
    res_nom = check_abort(t_mid, nominal_pc_bar, 350.0, 2.0, 5.0)
    assert res_nom == abort_code.NOMINAL  # type: ignore[attr-defined]

    # Early wall temp exceeding dynamic transient envelope T_wall_high(t) trips WALL_OVER_TEMP
    t_early = 0.25 * env.startup_phase_end_s
    tw_hi_early = float(env.t_wall_high_K[1])
    res_tw = check_abort(t_early, nominal_pc_bar * 0.5, tw_hi_early + 80.0, 2.0, 5.0)
    assert res_tw == abort_code.WALL_OVER_TEMP  # type: ignore[attr-defined]

    cpp_text = artifacts.cpp_header_path.read_text(encoding="utf-8")
    assert "kHasTransientEnvelope = true" in cpp_text
    assert "kEnvelopeTWallHighK" in cpp_text

    if shutil.which("g++") is not None:
        harness = tmp_path / "test_redline.cpp"
        exe = tmp_path / "test_redline"
        harness.write_text(
            f"""#include "{artifacts.cpp_header_path}"
int main() {{
    using namespace polecat_redlines;
    auto c1 = check_abort({t_mid:.3f}f, {nominal_pc_bar:.3f}f, 350.0f, 2.0f, 5.0f);
    if (c1 != AbortCode::NOMINAL) return 1;
    auto c2 = check_abort(
        {t_early:.3f}f, {nominal_pc_bar * 0.5:.3f}f, {tw_hi_early + 80.0:.2f}f, 2.0f, 5.0f
    );
    if (c2 != AbortCode::WALL_OVER_TEMP) return 2;
    auto c3 = check_abort(0.05f, kPcIgnitionMaxBar + 15.0f, 350.0f, 2.0f, 5.0f);
    if (c3 != AbortCode::IGNITION_HARD_START) return 3;
    return 0;
}}
""",
            encoding="utf-8",
        )
        comp = subprocess.run(
            ["g++", "-std=c++17", str(harness), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, comp.stderr
        run_cpp = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run_cpp.returncode == 0
        _ = sys.version_info
