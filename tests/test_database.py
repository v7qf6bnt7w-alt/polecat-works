"""Tests for the material/propellant property database.

Covers: schema creation & seeding, determinism, SI unit consistency (magnitude
guards that catch MPa/GPa/g-mol slips), physical sanity, temperature
interpolation (exact nodes, linearity, inclusive bounds, no extrapolation),
and propellant ballistics/thermochemistry consistency.
"""

from __future__ import annotations

import itertools
import math
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from polecat_rt.config import BRITTLE_MATERIALS, MaterialId, PropellantId

from polecat_rt import database as db

ALL_MATERIALS = tuple(MaterialId)
ALL_PROPELLANTS = tuple(PropellantId)
INTERP_FIELDS = (
    "yield_strength_Pa",
    "ultimate_strength_Pa",
    "youngs_modulus_Pa",
    "poisson_ratio",
    "thermal_conductivity_W_mK",
    "density_kg_m3",
)


def _ideal_c_star(gamma: float, T_K: float, M_kg_mol: float) -> float:
    """c* = sqrt(R T / M) / Gamma(gamma), Gamma = sqrt(g) (2/(g+1))^((g+1)/(2(g-1)))."""
    vandenkerckhove = math.sqrt(gamma) * math.pow(
        2.0 / (gamma + 1.0), (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )
    return math.sqrt(db.R_UNIVERSAL_J_molK * T_K / M_kg_mol) / vandenkerckhove


# --------------------------------------------------------------------------- #
# Seeding & schema
# --------------------------------------------------------------------------- #
class TestSeeding:
    def test_tables_exist(self, conn: sqlite3.Connection) -> None:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {
            "materials",
            "material_properties",
            "propellants",
            "propellant_burn_rate_regimes",
        } <= names

    def test_header_pragmas(self, db_path: Path) -> None:
        conn = sqlite3.connect(db_path)
        try:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
            assert conn.execute("PRAGMA application_id").fetchone()[0] == db.APPLICATION_ID
        finally:
            conn.close()

    def test_all_ids_seeded_and_match_config_enums(self, db_path: Path) -> None:
        assert set(db.list_materials(db_path)) == set(MaterialId)
        assert set(db.list_propellants(db_path)) == set(PropellantId)

    def test_row_counts_match_seed_tables(self, conn: sqlite3.Connection) -> None:
        n_points = sum(len(m.points) for m in db.MATERIAL_SEEDS)
        n_regimes = sum(len(p.regimes) for p in db.PROPELLANT_SEEDS)
        assert conn.execute("SELECT COUNT(*) FROM material_properties").fetchone()[0] == n_points
        assert (
            conn.execute("SELECT COUNT(*) FROM propellant_burn_rate_regimes").fetchone()[0]
            == n_regimes
        )

    def test_each_material_has_at_least_two_points(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT material_id, COUNT(*) FROM material_properties GROUP BY material_id"
        ).fetchall()
        assert {r[0] for r in rows} == {m.value for m in MaterialId}
        assert all(r[1] >= 2 for r in rows)

    def test_foreign_keys_consistent(self, conn: sqlite3.Connection) -> None:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

    def test_rebuild_is_deterministic(self, tmp_path: Path) -> None:
        a = db.build_database(tmp_path / "a.db")
        b = db.build_database(tmp_path / "b.db")
        db.build_database(a)  # idempotent in-place rebuild
        ca, cb = sqlite3.connect(a), sqlite3.connect(b)
        try:
            assert list(ca.iterdump()) == list(cb.iterdump())
        finally:
            ca.close()
            cb.close()

    def test_no_temp_file_left_behind(self, tmp_path: Path) -> None:
        path = db.build_database(tmp_path / "x.db")
        assert path.exists()
        assert not path.with_name(path.name + ".tmp").exists()

    def test_ensure_database_creates_missing(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "dir" / "props.db"
        assert db.ensure_database(path) == path.resolve()
        assert path.exists()

    def test_ensure_database_rebuilds_outdated_schema(self, tmp_path: Path) -> None:
        path = db.build_database(tmp_path / "old.db")
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version = 0")
        conn.commit()
        conn.close()
        db.ensure_database(path)
        conn = sqlite3.connect(path)
        try:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
        finally:
            conn.close()

    def test_refuses_to_overwrite_foreign_database(self, tmp_path: Path) -> None:
        foreign = tmp_path / "foreign.db"
        conn = sqlite3.connect(foreign)
        conn.execute("CREATE TABLE precious (x INTEGER)")
        conn.commit()
        conn.close()
        with pytest.raises(db.PropertyDatabaseError, match="refusing to overwrite"):
            db.build_database(foreign)
        conn = sqlite3.connect(foreign)
        try:
            assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("precious",)]
        finally:
            conn.close()

    def test_env_var_overrides_default_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "env.db"
        monkeypatch.setenv(db.DB_ENV_VAR, str(target))
        assert db.resolve_db_path() == target.resolve()

    def test_read_only_connection_rejects_writes(self, conn: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM materials")

    def test_cli_main(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert db.main(["--db-path", str(tmp_path / "cli.db")]) == 0
        assert "material_properties" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Schema-level unit guards
# --------------------------------------------------------------------------- #
class TestSchemaUnitGuards:
    @pytest.fixture
    def rw(self, tmp_path: Path) -> Iterator[sqlite3.Connection]:
        path = db.build_database(tmp_path / "rw.db")
        connection = db.connect(path, read_only=False)
        try:
            yield connection
        finally:
            connection.close()

    def test_rejects_strength_in_mpa(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute(
                "INSERT INTO material_properties VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("SS_304L", 350.0, 170.0, 480.0, 193e9, 0.29, 15.0, 7900.0),
            )

    def test_rejects_modulus_in_gpa(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute(
                "INSERT INTO material_properties VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("SS_304L", 350.0, 170e6, 480e6, 193.0, 0.29, 15.0, 7900.0),
            )

    def test_rejects_yield_above_ultimate(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute(
                "INSERT INTO material_properties VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("SS_304L", 350.0, 500e6, 480e6, 193e9, 0.29, 15.0, 7900.0),
            )

    def test_rejects_molar_mass_in_g_per_mol(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute("UPDATE propellants SET molar_mass_kg_mol = 39.9")

    def test_strict_table_rejects_text_in_real_column(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute("UPDATE propellants SET gamma = 'high'")

    def test_rejects_unknown_material_fk(self, rw: sqlite3.Connection) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            rw.execute(
                "INSERT INTO material_properties VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("Unobtainium", 300.0, 1e9, 2e9, 2e11, 0.3, 10.0, 5000.0),
            )


# --------------------------------------------------------------------------- #
# SI unit consistency & physical sanity of seeded data
# --------------------------------------------------------------------------- #
class TestMaterialUnitConsistency:
    @pytest.fixture
    def rows(self, conn: sqlite3.Connection) -> list[sqlite3.Row]:
        return conn.execute("SELECT * FROM material_properties").fetchall()

    def test_strengths_are_pascals(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert 1.0e6 <= r["yield_strength_Pa"] <= 3.0e9, dict(r)
            assert 1.0e6 <= r["ultimate_strength_Pa"] <= 3.0e9, dict(r)

    def test_modulus_is_pascals(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert 1.0e9 <= r["youngs_modulus_Pa"] <= 5.0e11, dict(r)

    def test_density_is_kg_per_m3(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert 1000.0 <= r["density_kg_m3"] <= 10000.0, dict(r)

    def test_conductivity_is_w_per_m_k(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert 1.0 <= r["thermal_conductivity_W_mK"] <= 500.0, dict(r)

    def test_temperatures_are_kelvin(self, rows: list[sqlite3.Row]) -> None:
        # Absolute scale: spans 77 K liquid-nitrogen cryogenics up to 2800 K graphite.
        for r in rows:
            assert 70.0 <= r["T_K"] <= 3500.0, dict(r)

    def test_poisson_ratio_physical(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert 0.0 < r["poisson_ratio"] < 0.5, dict(r)

    def test_yield_not_above_ultimate(self, rows: list[sqlite3.Row]) -> None:
        for r in rows:
            assert r["yield_strength_Pa"] <= r["ultimate_strength_Pa"], dict(r)

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_density_decreases_with_temperature(
        self, conn: sqlite3.Connection, material_id: MaterialId
    ) -> None:
        dens = [
            r[0]
            for r in conn.execute(
                "SELECT density_kg_m3 FROM material_properties WHERE material_id = ? ORDER BY T_K",
                (material_id.value,),
            )
        ]
        assert all(a > b for a, b in itertools.pairwise(dens))

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_room_temperature_density_matches_reference(
        self, db_path: Path, material_id: MaterialId
    ) -> None:
        info = db.get_material_info(material_id, db_path=db_path)
        props = db.get_material_props(material_id, info.reference_temp_K, db_path=db_path)
        assert props.density_kg_m3 == pytest.approx(info.reference_density_kg_m3, rel=1e-3)

    @pytest.mark.parametrize(
        ("material_id", "yield_MPa", "E_GPa", "rho"),
        [
            (MaterialId.AL_6061_T6, 276.0, 68.9, 2700.0),
            (MaterialId.SS_304L, 172.0, 193.0, 7900.0),
            (MaterialId.INCONEL_625, 490.0, 207.5, 8440.0),
            (MaterialId.ISOMOLDED_GRAPHITE, 25.0, 9.8, 1770.0),
        ],
    )
    def test_room_temperature_anchor_values(
        self, db_path: Path, material_id: MaterialId, yield_MPa: float, E_GPa: float, rho: float
    ) -> None:
        p = db.get_material_props(material_id, 297.15, db_path=db_path)
        assert p.yield_strength_Pa == pytest.approx(yield_MPa * 1e6, rel=0.03)
        assert p.youngs_modulus_Pa == pytest.approx(E_GPa * 1e9, rel=0.03)
        assert p.density_kg_m3 == pytest.approx(rho, rel=0.01)

    def test_brittle_flags_match_config(self, db_path: Path) -> None:
        brittle = {
            mid for mid in MaterialId if db.get_material_info(mid, db_path=db_path).is_brittle
        }
        assert brittle == set(BRITTLE_MATERIALS)

    def test_metals_lose_strength_at_temperature(self, db_path: Path) -> None:
        for mid in (MaterialId.AL_6061_T6, MaterialId.SS_304L, MaterialId.INCONEL_625):
            lo, hi = db.material_temperature_range(mid, db_path=db_path)
            cold = db.get_material_props(mid, lo, db_path=db_path)
            hot = db.get_material_props(mid, hi, db_path=db_path)
            assert hot.yield_strength_Pa < cold.yield_strength_Pa
            assert hot.youngs_modulus_Pa < cold.youngs_modulus_Pa

    def test_graphite_strengthens_at_temperature(self, db_path: Path) -> None:
        mid = MaterialId.ISOMOLDED_GRAPHITE
        lo, hi = db.material_temperature_range(mid, db_path=db_path)
        assert (
            db.get_material_props(mid, hi, db_path=db_path).ultimate_strength_Pa
            > db.get_material_props(mid, lo, db_path=db_path).ultimate_strength_Pa
        )


# --------------------------------------------------------------------------- #
# Temperature interpolation
# --------------------------------------------------------------------------- #
class TestInterpolation:
    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_exact_nodes_returned_verbatim(
        self, db_path: Path, conn: sqlite3.Connection, material_id: MaterialId
    ) -> None:
        for r in conn.execute(
            "SELECT * FROM material_properties WHERE material_id = ?", (material_id.value,)
        ):
            p = db.get_material_props(material_id, r["T_K"], db_path=db_path)
            for f in INTERP_FIELDS:
                assert getattr(p, f) == r[f]

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_midpoints_are_linear_average(
        self, db_path: Path, conn: sqlite3.Connection, material_id: MaterialId
    ) -> None:
        rows = conn.execute(
            "SELECT * FROM material_properties WHERE material_id = ? ORDER BY T_K",
            (material_id.value,),
        ).fetchall()
        for lo, hi in itertools.pairwise(rows):
            T_mid = 0.5 * (lo["T_K"] + hi["T_K"])
            p = db.get_material_props(material_id, T_mid, db_path=db_path)
            assert p.T_K == T_mid
            for f in INTERP_FIELDS:
                assert getattr(p, f) == pytest.approx(0.5 * (lo[f] + hi[f]), rel=1e-12)

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_interpolated_values_bounded_by_bracket(
        self, db_path: Path, conn: sqlite3.Connection, material_id: MaterialId
    ) -> None:
        rows = conn.execute(
            "SELECT * FROM material_properties WHERE material_id = ? ORDER BY T_K",
            (material_id.value,),
        ).fetchall()
        for lo, hi in itertools.pairwise(rows):
            for frac in (0.013, 0.25, 0.618, 0.99):
                T = lo["T_K"] + frac * (hi["T_K"] - lo["T_K"])
                p = db.get_material_props(material_id, T, db_path=db_path)
                for f in INTERP_FIELDS:
                    a, b = sorted((lo[f], hi[f]))
                    assert a <= getattr(p, f) <= b, (material_id, T, f)

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_interpolated_points_keep_yield_below_ultimate(
        self, db_path: Path, material_id: MaterialId
    ) -> None:
        lo, hi = db.material_temperature_range(material_id, db_path=db_path)
        for i in range(201):
            T = lo + (hi - lo) * i / 200.0
            p = db.get_material_props(material_id, T, db_path=db_path)
            assert p.yield_strength_Pa <= p.ultimate_strength_Pa * (1.0 + 1e-12)

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_bounds_are_inclusive(self, db_path: Path, material_id: MaterialId) -> None:
        lo, hi = db.material_temperature_range(material_id, db_path=db_path)
        assert db.get_material_props(material_id, lo, db_path=db_path).T_K == lo
        assert db.get_material_props(material_id, hi, db_path=db_path).T_K == hi

    @pytest.mark.parametrize("material_id", ALL_MATERIALS)
    def test_no_extrapolation_below_or_above_range(
        self, db_path: Path, material_id: MaterialId
    ) -> None:
        lo, hi = db.material_temperature_range(material_id, db_path=db_path)
        with pytest.raises(db.TemperatureOutOfRangeError):
            db.get_material_props(material_id, math.nextafter(lo, -math.inf), db_path=db_path)
        with pytest.raises(db.TemperatureOutOfRangeError):
            db.get_material_props(material_id, math.nextafter(hi, math.inf), db_path=db_path)

    @pytest.mark.parametrize("bad_T", [math.nan, math.inf, -math.inf, 0.0, -10.0])
    def test_rejects_non_physical_temperatures(self, db_path: Path, bad_T: float) -> None:
        with pytest.raises(db.TemperatureOutOfRangeError):
            db.get_material_props(MaterialId.SS_304L, bad_T, db_path=db_path)

    def test_out_of_range_error_is_value_error(self, db_path: Path) -> None:
        with pytest.raises(ValueError, match="extrapolation is not permitted"):
            db.get_material_props(MaterialId.AL_6061_T6, 5000.0, db_path=db_path)

    @pytest.mark.parametrize("bad_T", ["300", None, True])
    def test_rejects_non_numeric_temperature(self, db_path: Path, bad_T: object) -> None:
        with pytest.raises(TypeError):
            db.get_material_props(MaterialId.SS_304L, bad_T, db_path=db_path)  # type: ignore[arg-type]

    def test_accepts_integer_temperature(self, db_path: Path) -> None:
        p = db.get_material_props(MaterialId.SS_304L, 300, db_path=db_path)
        assert p.T_K == 300.0
        assert isinstance(p.T_K, float)

    def test_accepts_string_material_id(self, db_path: Path) -> None:
        a = db.get_material_props("Inconel_625", 700.0, db_path=db_path)
        b = db.get_material_props(MaterialId.INCONEL_625, 700.0, db_path=db_path)
        assert a == b
        assert a.material_id is MaterialId.INCONEL_625

    def test_unknown_material(self, db_path: Path) -> None:
        with pytest.raises(db.UnknownMaterialError):
            db.get_material_props("Unobtainium", 300.0, db_path=db_path)
        with pytest.raises(KeyError):
            db.get_material_props("al_6061_t6", 300.0, db_path=db_path)  # case-sensitive

    def test_known_interpolated_value(self, db_path: Path) -> None:
        # 6061-T6 between 373.15 K (262 MPa) and 423.15 K (214 MPa): 398.15 K -> 238 MPa.
        p = db.get_material_props(MaterialId.AL_6061_T6, 398.15, db_path=db_path)
        assert p.yield_strength_Pa == pytest.approx(238.0e6, rel=1e-12)

    def test_results_are_immutable(self, db_path: Path) -> None:
        p = db.get_material_props(MaterialId.SS_304L, 500.0, db_path=db_path)
        with pytest.raises(AttributeError):
            p.yield_strength_Pa = 1.0  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Propellants
# --------------------------------------------------------------------------- #
class TestPropellants:
    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_si_magnitudes(self, db_path: Path, propellant_id: PropellantId) -> None:
        p = db.get_propellant_props(propellant_id, db_path=db_path)
        assert 1500.0 <= p.density_kg_m3 <= 2100.0  # kg/m^3, not g/cm^3
        assert 500.0 <= p.c_star_ideal_m_s <= 2000.0  # m/s, not ft/s
        assert 1.0 < p.gamma < 5.0 / 3.0
        assert 1000.0 <= p.flame_temp_K <= 4000.0  # K, not degC
        assert 0.01 <= p.molar_mass_kg_mol <= 0.1  # kg/mol, not g/mol
        assert 0.0 < p.oxidizer_mass_fraction < 1.0

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_efficiency_factors_bounded(self, db_path: Path, propellant_id: PropellantId) -> None:
        p = db.get_propellant_props(propellant_id, db_path=db_path)
        for eta in (p.eta_c_star, p.eta_nozzle, p.density_ratio):
            assert 0.5 < eta <= 1.0
        assert p.c_star_delivered_m_s < p.c_star_ideal_m_s
        assert p.cast_density_kg_m3 < p.density_kg_m3

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_c_star_thermochemically_consistent(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        p = db.get_propellant_props(propellant_id, db_path=db_path)
        expected = _ideal_c_star(p.gamma, p.flame_temp_K, p.molar_mass_kg_mol)
        assert p.c_star_ideal_m_s == pytest.approx(expected, rel=0.01)

    @pytest.mark.parametrize(
        ("propellant_id", "T_K", "c_star", "M_kg_mol", "rho"),
        [
            (PropellantId.KNSO, 1600.0, 908.0, 0.03990, 1841.0),
            (PropellantId.KNDX, 1710.0, 912.0, 0.04239, 1879.0),
        ],
    )
    def test_reference_values(
        self,
        db_path: Path,
        propellant_id: PropellantId,
        T_K: float,
        c_star: float,
        M_kg_mol: float,
        rho: float,
    ) -> None:
        p = db.get_propellant_props(propellant_id, db_path=db_path)
        assert p.flame_temp_K == T_K
        assert p.c_star_ideal_m_s == c_star
        assert p.molar_mass_kg_mol == pytest.approx(M_kg_mol, rel=1e-12)
        assert p.density_kg_m3 == rho

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_burn_rate_magnitude_si(self, db_path: Path, propellant_id: PropellantId) -> None:
        # KN-sugar propellants burn at ~5-20 mm/s at 1-10 MPa.
        for P in (1.0e6, 3.0e6, 5.0e6, 7.0e6, 1.0e7):
            r = db.burn_rate_m_s(propellant_id, P, db_path=db_path)
            assert 3.0e-3 <= r <= 2.5e-2, (propellant_id, P, r)

    @pytest.mark.parametrize(
        ("propellant_id", "P_MPa", "a_mm", "n"),
        [
            (PropellantId.KNDX, 1.0, 7.553, -0.009),
            (PropellantId.KNDX, 4.0, 3.841, 0.688),
            (PropellantId.KNSO, 5.0, 3.907, 0.535),
            (PropellantId.KNSO, 0.5, 10.708, 0.625),
        ],
    )
    def test_burn_rate_matches_source_units(
        self, db_path: Path, propellant_id: PropellantId, P_MPa: float, a_mm: float, n: float
    ) -> None:
        expected_m_s = a_mm * P_MPa**n * 1e-3
        assert db.burn_rate_m_s(propellant_id, P_MPa * 1e6, db_path=db_path) == pytest.approx(
            expected_m_s, rel=1e-9
        )

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_nominal_law_is_one_of_the_regimes(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        p = db.get_propellant_props(propellant_id, db_path=db_path)
        regime = db.get_burn_rate_regime(
            propellant_id, 0.5 * (p.nominal_P_min_Pa + p.nominal_P_max_Pa), db_path=db_path
        )
        assert regime.burn_rate_coeff_a == p.burn_rate_coeff_a
        assert regime.pressure_exponent_n == p.pressure_exponent_n
        assert regime.P_min_Pa == p.nominal_P_min_Pa
        assert regime.P_max_Pa == p.nominal_P_max_Pa

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_regimes_contiguous_and_continuous(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        regimes = db.get_burn_rate_regimes(propellant_id, db_path=db_path)
        assert len(regimes) >= 2
        for lo, hi in itertools.pairwise(regimes):
            assert lo.P_max_Pa == pytest.approx(hi.P_min_Pa, rel=1e-12)
            # Empirical piecewise fits should agree within 5% at the joints.
            P = hi.P_min_Pa
            assert lo.burn_rate_m_s(P) == pytest.approx(hi.burn_rate_m_s(P), rel=0.05)

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_regime_boundaries_select_upper_regime(
        self, db_path: Path, propellant_id: PropellantId
    ) -> None:
        regimes = db.get_burn_rate_regimes(propellant_id, db_path=db_path)
        for expected in regimes[1:]:
            got = db.get_burn_rate_regime(propellant_id, expected.P_min_Pa, db_path=db_path)
            assert got == expected
        top = regimes[-1]
        assert db.get_burn_rate_regime(propellant_id, top.P_max_Pa, db_path=db_path) == top

    @pytest.mark.parametrize("propellant_id", ALL_PROPELLANTS)
    def test_pressure_out_of_range(self, db_path: Path, propellant_id: PropellantId) -> None:
        regimes = db.get_burn_rate_regimes(propellant_id, db_path=db_path)
        for bad in (
            math.nextafter(regimes[0].P_min_Pa, 0.0),
            math.nextafter(regimes[-1].P_max_Pa, math.inf),
            math.nan,
            -1.0e6,
        ):
            with pytest.raises(db.PressureOutOfRangeError):
                db.burn_rate_m_s(propellant_id, bad, db_path=db_path)

    def test_unknown_propellant(self, db_path: Path) -> None:
        with pytest.raises(db.UnknownPropellantError):
            db.get_propellant_props("APCP", db_path=db_path)

    def test_specific_gas_constant(self, db_path: Path) -> None:
        p = db.get_propellant_props(PropellantId.KNSO, db_path=db_path)
        assert p.specific_gas_constant_J_kgK == pytest.approx(8.314462618 / 0.0399, rel=1e-12)


def test_burn_coeff_conversion_round_trip() -> None:
    a_si = db._burn_coeff_to_si(3.907, 0.535)
    # r(5 MPa) via SI law equals the mm/s law converted to m/s.
    assert a_si * (5.0e6) ** 0.535 == pytest.approx(3.907e-3 * 5.0**0.535, rel=1e-12)
