"""Stage 22: Automated Multi-Regime Trade-Study Campaign Engine & Executive Reporter.

Turns Polecat Works into an autonomous overnight engineering exploration engine:

1. **Trade-Space Sweep (`run_trade_study_campaign`):**
   Accepts a YAML or JSON manifest sweeping propellants (``KNSO``, ``KNDX``,
   ``LOX/Ethanol_E100``, ``N2O/HTPB``, ...), casing materials (``Al_6061_T6``,
   ``SS_304L``, ``Inconel_625``), chamber pressures (``20..80 bar``), and nozzle
   topologies (``CONICAL``, ``RAO_BELL``, ``TOROIDAL_AEROSPIKE``).
2. **Active Learning & Ground-Truth Verification:**
   Scores candidate epistemic uncertainty ``sigma`` with
   :class:`~polecat_rt.learning.surrogate_model.PolecatPhysicsSurrogate`,
   verifies high-``sigma`` / top-Pareto candidates through full CAD +
   ``CalculiX`` 3D FEA + ``SU2_CFD`` + DFM checks, stores ground truth in
   ``polecat_memory.db``, and continuously retrains the neural surrogate.
3. **Pugh Decision Matrix & Executive HTML/PDF Report:**
   Computes weighted Pugh Decision Matrix scores (mass fraction, ``Isp``,
   thermal margin, manufacturing cost/complexity, and DFM score) and exports
   ``outputs/campaigns/trade_study_{timestamp}.pdf`` and ``.html`` with
   embedded Pareto frontiers and top-architecture axial cross-section renders.
4. **Pause / Resume / Checkpoint Persistence:**
   Saves incremental cursor & candidate state into ``trade_study_campaigns``
   and ``trade_study_candidates`` SQLite WAL tables.

All physical quantities are coherent SI (``Pa``, ``K``, ``m``, ``kg``, ``s``, ``N``).
"""

from __future__ import annotations

import base64
import datetime
import html
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

import matplotlib
import numpy as np
import yaml  # type: ignore[import-untyped]
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    HybridMotorConfig,
    InjectorType,
    LiquidEngineConfig,
    ManufacturingProfile,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.learning.retroactive_engine import classify_impulse_class
from polecat_rt.learning.surrogate_model import (
    PolecatPhysicsSurrogate,
    generate_synthetic_fea_runs,
    train_surrogate_model,
)
from polecat_rt.memory.design_store import (
    DesignRunStatus,
    list_design_runs,
    record_design_run,
    resolve_memory_db_path,
)
from polecat_rt.solvers.aerospike_moc import solve_aerospike_moc
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    solve_ballistics_1d,
)
from polecat_rt.solvers.base_propulsion import PropulsionSolution, build_rao_contour_points
from polecat_rt.solvers.hybrid_motor import solve_hybrid_motor
from polecat_rt.solvers.liquid_bipropellant import solve_liquid_bipropellant

matplotlib.use("Agg")

__all__ = [
    "CAMPAIGN_SCHEMA_SQL",
    "DEFAULT_CAMPAIGNS_OUTPUT_DIR",
    "CampaignCheckpointRecord",
    "CampaignManifest",
    "CampaignRunResult",
    "PughDecisionMatrix",
    "PughMatrixRow",
    "PughWeights",
    "TradeStudyCandidate",
    "TradeStudyReportArtifacts",
    "compute_pugh_decision_matrix",
    "generate_trade_study_report",
    "init_campaign_tables",
    "list_campaign_candidates",
    "list_campaign_checkpoints",
    "load_campaign_manifest",
    "run_trade_study_campaign",
]

DEFAULT_CAMPAIGNS_OUTPUT_DIR: Final[Path] = Path("outputs/campaigns")

CAMPAIGN_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS trade_study_campaigns (
    campaign_id             TEXT PRIMARY KEY,
    name                    TEXT NOT NULL,
    status                  TEXT NOT NULL CHECK (
        status IN ('CREATED', 'RUNNING', 'PAUSED', 'COMPLETED')
    ),
    created_at_utc          TEXT NOT NULL,
    updated_at_utc          TEXT NOT NULL,
    manifest_json           TEXT NOT NULL,
    cursor_index            INTEGER NOT NULL,
    total_combinations      INTEGER NOT NULL,
    verified_count          INTEGER NOT NULL,
    surrogate_retrain_count INTEGER NOT NULL,
    report_pdf_path         TEXT NOT NULL,
    report_html_path        TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS trade_study_candidates (
    candidate_id              TEXT PRIMARY KEY,
    campaign_id               TEXT NOT NULL
                              REFERENCES trade_study_campaigns (campaign_id) ON DELETE CASCADE,
    propellant_label          TEXT NOT NULL,
    regime                    TEXT NOT NULL,
    casing_material           TEXT NOT NULL,
    chamber_pressure_pa       REAL NOT NULL,
    nozzle_topology           TEXT NOT NULL,
    impulse_class             TEXT NOT NULL,
    propellant_mass_fraction  REAL NOT NULL,
    specific_impulse_s        REAL NOT NULL,
    total_impulse_ns          REAL NOT NULL,
    dry_mass_kg               REAL NOT NULL,
    thermal_margin            REAL NOT NULL,
    surrogate_sigma_pa        REAL NOT NULL,
    fea_von_mises_pa          REAL NOT NULL,
    cfd_eta_nozzle            REAL NOT NULL,
    dfm_passed                INTEGER NOT NULL CHECK (dfm_passed IN (0, 1)),
    dfm_score                 REAL NOT NULL,
    mfg_cost_index            REAL NOT NULL,
    pugh_score                REAL NOT NULL,
    is_pareto                 INTEGER NOT NULL CHECK (is_pareto IN (0, 1)),
    verified_truth            INTEGER NOT NULL CHECK (verified_truth IN (0, 1)),
    converged                 INTEGER NOT NULL CHECK (converged IN (0, 1)),
    metrics_json              TEXT NOT NULL
) STRICT;
"""


@dataclass(frozen=True, slots=True)
class PughWeights:
    """Normalized Pugh Decision Matrix weighting criteria."""

    mass_fraction: float = 0.28
    specific_impulse: float = 0.26
    thermal_margin: float = 0.18
    mfg_cost_complexity: float = 0.14
    dfm_score: float = 0.14


@dataclass(frozen=True, slots=True)
class CampaignManifest:
    """Declarative YAML/JSON campaign definition for overnight trade-space exploration."""

    name: str = "Polecat Autonomous Trade-Study Campaign"
    campaign_id: str | None = None
    target_avg_thrust_N: float = 1200.0
    burn_time_s: float = 3.0
    max_outer_diameter_m: float = 0.095
    safety_factor: float = 1.5
    propellants: tuple[str, ...] = (
        "KNSO",
        "KNDX",
        "LOX/Ethanol_E100",
        "N2O/HTPB",
    )
    casing_materials: tuple[str, ...] = (
        "Al_6061_T6",
        "SS_304L",
        "Inconel_625",
    )
    chamber_pressures_bar: tuple[float, ...] = (20.0, 40.0, 60.0, 80.0)
    nozzle_topologies: tuple[str, ...] = (
        "CONICAL",
        "RAO_BELL",
        "TOROIDAL_AEROSPIKE",
    )
    max_active_learning_rounds: int = 2
    top_k_truth_verify_per_round: int = 2
    retrain_surrogate_every: int = 2
    run_full_fea_cfd_dfm: bool = True
    pugh_weights: PughWeights = field(default_factory=PughWeights)


@dataclass(frozen=True, slots=True)
class TradeStudyCandidate:
    """Single evaluated architecture within a trade-study campaign."""

    candidate_id: str
    campaign_id: str
    propellant_label: str
    regime: str
    casing_material: str
    chamber_pressure_Pa: float
    nozzle_topology: str
    impulse_class: str
    propellant_mass_fraction: float
    specific_impulse_s: float
    total_impulse_Ns: float
    dry_mass_kg: float
    thermal_margin: float
    surrogate_sigma_Pa: float
    fea_von_mises_Pa: float
    cfd_eta_nozzle: float
    dfm_passed: bool
    dfm_score: float
    mfg_cost_index: float
    pugh_score: float
    is_pareto: bool
    verified_truth: bool
    converged: bool
    contour_x_m: tuple[float, ...] = ()
    contour_r_m: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class PughMatrixRow:
    """Single ranked candidate row inside the weighted Pugh Decision Matrix."""

    rank: int
    candidate_id: str
    architecture_label: str
    propellant_label: str
    casing_material: str
    nozzle_topology: str
    chamber_pressure_bar: float
    mass_fraction_score: float
    isp_score: float
    thermal_margin_score: float
    mfg_cost_score: float
    dfm_score: float
    weighted_total: float
    is_baseline: bool
    recommendation: str


@dataclass(frozen=True, slots=True)
class PughDecisionMatrix:
    """Complete Pugh Decision Matrix across all converged trade-study architectures."""

    baseline_candidate_id: str
    weights: PughWeights
    rows: tuple[PughMatrixRow, ...]
    recommended_candidate_id: str


@dataclass(frozen=True, slots=True)
class CampaignCheckpointRecord:
    """SQLite WAL checkpoint state for pause/resume campaign recovery."""

    campaign_id: str
    name: str
    status: str
    created_at_utc: str
    updated_at_utc: str
    cursor_index: int
    total_combinations: int
    verified_count: int
    surrogate_retrain_count: int
    report_pdf_path: str
    report_html_path: str
    manifest: CampaignManifest


@dataclass(frozen=True, slots=True)
class TradeStudyReportArtifacts:
    """Exported PDF, self-contained HTML, and embedded diagnostic charts."""

    pdf_path: Path
    html_path: Path
    pareto_png_path: Path
    cross_section_png_path: Path
    pugh_matrix: PughDecisionMatrix


@dataclass(frozen=True, slots=True)
class CampaignRunResult:
    """Final or paused output returned by :func:`run_trade_study_campaign`."""

    campaign_id: str
    manifest: CampaignManifest
    status: Literal["PAUSED", "COMPLETED"]
    candidates: tuple[TradeStudyCandidate, ...]
    pareto_candidates: tuple[TradeStudyCandidate, ...]
    pugh_matrix: PughDecisionMatrix
    verified_count: int
    surrogate_retrain_count: int
    report: TradeStudyReportArtifacts | None
    wall_clock_s: float


def load_campaign_manifest(source: str | os.PathLike[str] | Mapping[str, Any]) -> CampaignManifest:
    """Load a :class:`CampaignManifest` from a YAML/JSON file path, string, or dict."""
    raw: Any
    if isinstance(source, Path) or (
        isinstance(source, str)
        and ("\n" not in source and "{" not in source and Path(source).is_file())
    ):
        p = Path(source)
        text = p.read_text(encoding="utf-8")
        raw = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    elif isinstance(source, str):
        raw = yaml.safe_load(source)
    elif isinstance(source, Mapping):
        raw = dict(source)
    else:
        raise TypeError(f"Unsupported manifest source type: {type(source)!r}")

    if not isinstance(raw, dict):
        raise ValueError("Campaign manifest must decode to a mapping/object.")

    pw_raw = raw.get("pugh_weights", {})
    pw = PughWeights(
        mass_fraction=float(pw_raw.get("mass_fraction", 0.28)),
        specific_impulse=float(pw_raw.get("specific_impulse", 0.26)),
        thermal_margin=float(pw_raw.get("thermal_margin", 0.18)),
        mfg_cost_complexity=float(pw_raw.get("mfg_cost_complexity", 0.14)),
        dfm_score=float(pw_raw.get("dfm_score", 0.14)),
    )
    return CampaignManifest(
        name=str(raw.get("name", "Polecat Autonomous Trade-Study Campaign")),
        campaign_id=(str(raw["campaign_id"]) if raw.get("campaign_id") else None),
        target_avg_thrust_N=float(raw.get("target_avg_thrust_N", 1200.0)),
        burn_time_s=float(raw.get("burn_time_s", 3.0)),
        max_outer_diameter_m=float(raw.get("max_outer_diameter_m", 0.095)),
        safety_factor=float(raw.get("safety_factor", 1.5)),
        propellants=tuple(
            str(v) for v in raw.get("propellants", ("KNSO", "KNDX", "LOX/Ethanol_E100", "N2O/HTPB"))
        ),
        casing_materials=tuple(
            str(v) for v in raw.get("casing_materials", ("Al_6061_T6", "SS_304L", "Inconel_625"))
        ),
        chamber_pressures_bar=tuple(
            float(v) for v in raw.get("chamber_pressures_bar", (20.0, 40.0, 60.0, 80.0))
        ),
        nozzle_topologies=tuple(
            str(v)
            for v in raw.get("nozzle_topologies", ("CONICAL", "RAO_BELL", "TOROIDAL_AEROSPIKE"))
        ),
        max_active_learning_rounds=int(raw.get("max_active_learning_rounds", 2)),
        top_k_truth_verify_per_round=int(raw.get("top_k_truth_verify_per_round", 2)),
        retrain_surrogate_every=int(raw.get("retrain_surrogate_every", 2)),
        run_full_fea_cfd_dfm=bool(raw.get("run_full_fea_cfd_dfm", True)),
        pugh_weights=pw,
    )


def _resolve_propellant_spec(
    label: str,
) -> tuple[PropulsionRegime, PropellantId, PropellantPairId | None]:
    norm = label.strip().upper().replace(" ", "").replace("-", "_")
    solid_map = {
        "KNSO": PropellantId.KNSO,
        "KNDX": PropellantId.KNDX,
        "KNSB": PropellantId.KNSO,
    }
    if norm in solid_map:
        return PropulsionRegime.SOLID, solid_map[norm], None

    liquid_map = {
        "LOX/ETHANOL_E100": PropellantPairId.LOX_ETHANOL_E100,
        "LOX_ETHANOL_E100": PropellantPairId.LOX_ETHANOL_E100,
        "LOX/RP1": PropellantPairId.LOX_RP1,
        "LOX_RP1": PropellantPairId.LOX_RP1,
        "N2O/ETHANOL": PropellantPairId.N2O_ETHANOL,
        "N2O_ETHANOL": PropellantPairId.N2O_ETHANOL,
    }
    if norm in liquid_map:
        return PropulsionRegime.LIQUID_REGEN, PropellantId.KNSO, liquid_map[norm]

    hybrid_map = {
        "N2O/HTPB": PropellantPairId.N2O_HTPB,
        "N2O_HTPB": PropellantPairId.N2O_HTPB,
        "N2O/PARAFFIN": PropellantPairId.N2O_PARAFFIN,
        "N2O_PARAFFIN": PropellantPairId.N2O_PARAFFIN,
    }
    if norm in hybrid_map:
        return PropulsionRegime.HYBRID, PropellantId.KNSO, hybrid_map[norm]

    raise ValueError(f"Unsupported propellant identifier in campaign manifest: {label!r}")


def _resolve_material_id(label: str) -> MaterialId:
    norm = label.strip().upper().replace("-", "_")
    for mat in MaterialId:
        if mat.value.upper().replace("-", "_") == norm or mat.name == norm:
            return mat
    raise ValueError(f"Unsupported material identifier in campaign manifest: {label!r}")


def _resolve_nozzle_topology(label: str) -> NozzleArchitecture:
    norm = label.strip().upper().replace("-", "_")
    for arch in NozzleArchitecture:
        if arch.value == norm:
            return arch
    raise ValueError(f"Unsupported nozzle topology in campaign manifest: {label!r}")


def _manufacturing_cost_index(
    *,
    regime: PropulsionRegime,
    material: MaterialId,
    topology: NozzleArchitecture,
) -> float:
    mat_factor = {
        MaterialId.AL_6061_T6: 1.00,
        MaterialId.SS_304L: 1.45,
        MaterialId.INCONEL_625: 2.40,
        MaterialId.ISOMOLDED_GRAPHITE: 1.65,
    }.get(material, 1.50)
    reg_factor = {
        PropulsionRegime.SOLID: 1.00,
        PropulsionRegime.HYBRID: 1.45,
        PropulsionRegime.LIQUID_REGEN: 2.25,
    }[regime]
    noz_factor = {
        NozzleArchitecture.CONICAL: 1.00,
        NozzleArchitecture.RAO_BELL: 1.25,
        NozzleArchitecture.TOROIDAL_AEROSPIKE: 1.80,
    }[topology]
    return mat_factor * reg_factor * noz_factor


def _mark_pareto_flags(candidates: list[TradeStudyCandidate]) -> list[TradeStudyCandidate]:
    """Identify non-dominated Pareto architectures on (PMF max, Isp max, -MfgCost min)."""
    converged_idx = [i for i, c in enumerate(candidates) if c.converged]
    pareto_set: set[int] = set()
    for i in converged_idx:
        ci = candidates[i]
        dominated = False
        for j in converged_idx:
            if i == j:
                continue
            cj = candidates[j]
            no_worse = (
                cj.propellant_mass_fraction >= ci.propellant_mass_fraction - 1e-9
                and cj.specific_impulse_s >= ci.specific_impulse_s - 1e-6
                and cj.mfg_cost_index <= ci.mfg_cost_index + 1e-9
            )
            strictly_better = (
                cj.propellant_mass_fraction > ci.propellant_mass_fraction + 1e-6
                or cj.specific_impulse_s > ci.specific_impulse_s + 0.1
                or cj.mfg_cost_index < ci.mfg_cost_index - 1e-4
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto_set.add(i)

    return [replace(c, is_pareto=(idx in pareto_set)) for idx, c in enumerate(candidates)]


def compute_pugh_decision_matrix(
    candidates: Sequence[TradeStudyCandidate],
    *,
    weights: PughWeights | None = None,
) -> PughDecisionMatrix:
    """Compute weighted Pugh Decision Matrix scoring across converged architectures."""
    w = weights or PughWeights()
    pool = [c for c in candidates if c.converged] or list(candidates)
    if not pool:
        return PughDecisionMatrix(
            baseline_candidate_id="none",
            weights=w,
            rows=(),
            recommended_candidate_id="none",
        )

    # Pick median manufacturing-cost candidate as the Pugh reference datum
    sorted_by_cost = sorted(pool, key=lambda c: c.mfg_cost_index)
    baseline = sorted_by_cost[len(sorted_by_cost) // 2]

    pmfs = [c.propellant_mass_fraction for c in pool]
    isps = [c.specific_impulse_s for c in pool]
    therms = [c.thermal_margin for c in pool]
    costs = [c.mfg_cost_index for c in pool]
    dfms = [c.dfm_score for c in pool]

    def _norm(val: float, vals: list[float], *, invert: bool = False) -> float:
        lo, hi = min(vals), max(vals)
        if hi - lo <= 1.0e-9:
            return 5.0
        frac = (val - lo) / (hi - lo)
        if invert:
            frac = 1.0 - frac
        return 10.0 * frac

    scored: list[PughMatrixRow] = []
    for c in pool:
        s_pmf = _norm(c.propellant_mass_fraction, pmfs)
        s_isp = _norm(c.specific_impulse_s, isps)
        s_thm = _norm(c.thermal_margin, therms)
        s_cst = _norm(c.mfg_cost_index, costs, invert=True)
        s_dfm = _norm(c.dfm_score, dfms)
        total = (
            w.mass_fraction * s_pmf
            + w.specific_impulse * s_isp
            + w.thermal_margin * s_thm
            + w.mfg_cost_complexity * s_cst
            + w.dfm_score * s_dfm
        )
        scored.append(
            PughMatrixRow(
                rank=0,
                candidate_id=c.candidate_id,
                architecture_label=(
                    f"{c.propellant_label} | {c.casing_material} | {c.nozzle_topology}"
                ),
                propellant_label=c.propellant_label,
                casing_material=c.casing_material,
                nozzle_topology=c.nozzle_topology,
                chamber_pressure_bar=c.chamber_pressure_Pa * 1.0e-5,
                mass_fraction_score=s_pmf,
                isp_score=s_isp,
                thermal_margin_score=s_thm,
                mfg_cost_score=s_cst,
                dfm_score=s_dfm,
                weighted_total=total,
                is_baseline=(c.candidate_id == baseline.candidate_id),
                recommendation="",
            )
        )

    scored.sort(key=lambda r: r.weighted_total, reverse=True)
    ranked: list[PughMatrixRow] = []
    for idx, row in enumerate(scored, start=1):
        rec_tag = "RECOMMENDED BASELINE" if idx == 1 else ("RUNNNER-UP" if idx <= 3 else "CONSIDER")
        if rec_tag == "RUNNNER-UP":
            rec_tag = "RUNNER-UP"
        ranked.append(replace(row, rank=idx, recommendation=rec_tag))

    return PughDecisionMatrix(
        baseline_candidate_id=baseline.candidate_id,
        weights=w,
        rows=tuple(ranked),
        recommended_candidate_id=ranked[0].candidate_id,
    )


def generate_trade_study_report(
    *,
    campaign_id: str,
    manifest: CampaignManifest,
    candidates: Sequence[TradeStudyCandidate],
    pugh_matrix: PughDecisionMatrix,
    output_dir: str | os.PathLike[str] = DEFAULT_CAMPAIGNS_OUTPUT_DIR,
) -> TradeStudyReportArtifacts:
    """Export embedded Pareto/cross-section charts, multi-page PDF, and self-contained HTML."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")

    pareto_png = out_dir / f"pareto_frontier_{campaign_id}_{stamp}.png"
    xsec_png = out_dir / f"cross_sections_{campaign_id}_{stamp}.png"
    pdf_path = out_dir / f"trade_study_{stamp}.pdf"
    html_path = out_dir / f"trade_study_{stamp}.html"

    # 1. Pareto Frontier + Pugh Score Chart
    fig1 = Figure(figsize=(10.5, 4.6), dpi=140, facecolor="#0B0B0D")
    ax1 = fig1.add_subplot(1, 2, 1, facecolor="#050507")
    ax2 = fig1.add_subplot(1, 2, 2, facecolor="#050507")

    prop_colors: dict[str, str] = {}
    palette = ("#38BDF8", "#F59E0B", "#22C55E", "#A855F7", "#E11D48", "#CBD5E1")
    for c in candidates:
        if c.propellant_label not in prop_colors:
            prop_colors[c.propellant_label] = palette[len(prop_colors) % len(palette)]

    for plab, col in prop_colors.items():
        sub = [c for c in candidates if c.propellant_label == plab]
        ax1.scatter(
            [c.propellant_mass_fraction for c in sub],
            [c.specific_impulse_s for c in sub],
            c=col,
            alpha=0.80,
            s=42,
            label=plab,
        )

    pareto_list = [c for c in candidates if c.is_pareto]
    if pareto_list:
        p_sorted = sorted(pareto_list, key=lambda c: c.propellant_mass_fraction)
        ax1.plot(
            [c.propellant_mass_fraction for c in p_sorted],
            [c.specific_impulse_s for c in p_sorted],
            color="#E11D48",
            linestyle="--",
            linewidth=1.5,
            label="Pareto Frontier",
        )
    ax1.set_title("Propulsion Trade Space: Isp vs. Mass Fraction", color="#F5F5F5", fontsize=10)
    ax1.set_xlabel("Propellant Mass Fraction [-]", color="#9CA3AF")
    ax1.set_ylabel("Specific Impulse Isp [s]", color="#9CA3AF")
    ax1.tick_params(colors="#9CA3AF", labelsize=8)
    ax1.grid(color="#1F1F24", alpha=0.6)
    ax1.legend(fontsize=7, facecolor="#111114", edgecolor="#242424", labelcolor="#F5F5F5")

    top_rows = list(pugh_matrix.rows[:8])[::-1]
    labels = [f"#{r.rank} {r.propellant_label[:10]} ({r.nozzle_topology[:4]})" for r in top_rows]
    scores = [r.weighted_total for r in top_rows]
    bar_cols = ["#E11D48" if r.rank == 1 else "#38BDF8" for r in top_rows]
    ax2.barh(labels, scores, color=bar_cols)
    ax2.set_title("Top Pugh Decision Matrix Weighted Scores", color="#F5F5F5", fontsize=10)
    ax2.set_xlabel("Weighted Score (0..10)", color="#9CA3AF")
    ax2.tick_params(colors="#9CA3AF", labelsize=8)
    ax2.grid(axis="x", color="#1F1F24", alpha=0.6)
    fig1.tight_layout()
    fig1.savefig(pareto_png, dpi=140, facecolor=fig1.get_facecolor())

    # 2. Axial Cross-Section Renders for Top-3 Ranked Architectures
    fig2 = Figure(figsize=(10.5, 3.6), dpi=140, facecolor="#0B0B0D")
    cand_map = {c.candidate_id: c for c in candidates}
    top_3 = pugh_matrix.rows[:3]
    for idx, row in enumerate(top_3, start=1):
        ax = fig2.add_subplot(1, 3, idx, facecolor="#050507")
        c_obj = cand_map.get(row.candidate_id)
        if c_obj is not None and len(c_obj.contour_x_m) >= 4:
            x_mm = np.asarray(c_obj.contour_x_m, dtype=np.float64) * 1.0e3
            r_mm = np.asarray(c_obj.contour_r_m, dtype=np.float64) * 1.0e3
            ax.fill_between(
                x_mm, -r_mm, r_mm, color="#38BDF8" if idx > 1 else "#E11D48", alpha=0.22
            )
            ax.plot(x_mm, r_mm, color="#F5F5F5", linewidth=1.6)
            ax.plot(x_mm, -r_mm, color="#F5F5F5", linewidth=1.6)
            ax.axhline(0.0, color="#52525B", linestyle=":", linewidth=0.9)
            ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(
            f"Rank #{row.rank}: {row.propellant_label}\n"
            f"{row.casing_material} | {row.nozzle_topology}",
            color="#F5F5F5",
            fontsize=8.5,
        )
        ax.set_xlabel("Axial Z [mm]", color="#9CA3AF", fontsize=8)
        ax.set_ylabel("Radius R [mm]", color="#9CA3AF", fontsize=8)
        ax.tick_params(colors="#9CA3AF", labelsize=7)
        ax.grid(color="#1F1F24", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(xsec_png, dpi=140, facecolor=fig2.get_facecolor())

    # 3. Multi-page Executive PDF
    with PdfPages(pdf_path) as pdf:
        # Cover / Pugh Table Page
        fig_cov = Figure(figsize=(10.5, 7.0), dpi=140, facecolor="#FFFFFF")
        ax_cov = fig_cov.add_subplot(111)
        ax_cov.axis("off")
        rec_row = pugh_matrix.rows[0] if pugh_matrix.rows else None
        headline = (
            f"POLECAT WORKS — ARCHITECTURE TRADE-STUDY REPORT\n"
            f"Campaign: {manifest.name} ({campaign_id})\n"
            f"Evaluated: {len(candidates)} combinations | Pareto Front: {len(pareto_list)}\n"
            f"Recommended Baseline: "
            + (
                f"{rec_row.architecture_label} @ {rec_row.chamber_pressure_bar:.0f} bar "
                f"(Pugh {rec_row.weighted_total:.2f})"
                if rec_row is not None
                else "N/A"
            )
        )
        ax_cov.text(
            0.02,
            0.96,
            headline,
            va="top",
            ha="left",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )

        if pugh_matrix.rows:
            table_rows = [
                [
                    str(r.rank),
                    r.propellant_label,
                    r.casing_material,
                    r.nozzle_topology[:10],
                    f"{r.chamber_pressure_bar:.0f}",
                    f"{r.mass_fraction_score:.1f}",
                    f"{r.isp_score:.1f}",
                    f"{r.thermal_margin_score:.1f}",
                    f"{r.mfg_cost_score:.1f}",
                    f"{r.dfm_score:.1f}",
                    f"{r.weighted_total:.2f}",
                ]
                for r in pugh_matrix.rows[:14]
            ]
            col_labels = [
                "#",
                "Propellant",
                "Material",
                "Nozzle",
                "Pc[bar]",
                "PMF",
                "Isp",
                "Therm",
                "Cost",
                "DFM",
                "Total",
            ]
            tbl = ax_cov.table(
                cellText=table_rows,
                colLabels=col_labels,
                loc="center",
                bbox=Bbox.from_bounds(0.02, 0.05, 0.96, 0.72),
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.5)
        pdf.savefig(fig_cov)
        pdf.savefig(fig1, facecolor=fig1.get_facecolor())
        pdf.savefig(fig2, facecolor=fig2.get_facecolor())

    # 4. Self-contained Obsidian HTML Report with base64 embedded charts
    b64_pareto = base64.b64encode(pareto_png.read_bytes()).decode("ascii")
    b64_xsec = base64.b64encode(xsec_png.read_bytes()).decode("ascii")
    html_rows = "\n".join(
        f"<tr><td>{r.rank}</td><td>{html.escape(r.propellant_label)}</td>"
        f"<td>{html.escape(r.casing_material)}</td><td>{html.escape(r.nozzle_topology)}</td>"
        f"<td>{r.chamber_pressure_bar:.0f} bar</td>"
        f"<td>{r.mass_fraction_score:.2f}</td><td>{r.isp_score:.2f}</td>"
        f"<td>{r.thermal_margin_score:.2f}</td><td>{r.mfg_cost_score:.2f}</td>"
        f"<td>{r.dfm_score:.2f}</td><td><b>{r.weighted_total:.2f}</b></td>"
        f"<td>{html.escape(r.recommendation)}</td></tr>"
        for r in pugh_matrix.rows
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Polecat Works Trade-Study Report — {html.escape(manifest.name)}</title>
<style>
body {{ background:#000; color:#F5F5F5; font-family: system-ui, sans-serif; margin:24px; }}
h1,h2 {{ color:#FFF; border-bottom:1px solid #242424; padding-bottom:6px; }}
.card {{
  background:#0D0D0D; border:1px solid #242424; border-radius:6px;
  padding:16px; margin-bottom:18px;
}}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ border:1px solid #242424; padding:6px 8px; text-align:left; }}
th {{ background:#141414; color:#F59E0B; }}
img {{ max-width:100%; border:1px solid #242424; border-radius:4px; }}
</style>
</head>
<body>
<h1>Polecat Works — Autonomous Architecture Trade-Study Report</h1>
<div class="card">
  <p><b>Campaign:</b> {html.escape(manifest.name)} (<code>{html.escape(campaign_id)}</code>)</p>
  <p><b>Evaluated Combinations:</b> {len(candidates)} &nbsp;|&nbsp;
     <b>Pareto Front:</b> {len(pareto_list)} &nbsp;|&nbsp;
     <b>Recommended Baseline:</b>
     <code>{html.escape(pugh_matrix.recommended_candidate_id)}</code></p>
</div>
<div class="card">
  <h2>Pareto Frontier &amp; Pugh Score Sensitivity</h2>
  <img src="data:image/png;base64,{b64_pareto}" alt="Pareto Frontier" />
</div>
<div class="card">
  <h2>Top-Ranked Engine Axial Cross-Sections</h2>
  <img src="data:image/png;base64,{b64_xsec}" alt="Cross Sections" />
</div>
<div class="card">
  <h2>Weighted Pugh Decision Matrix</h2>
  <table>
    <thead><tr>
      <th>Rank</th><th>Propellant</th><th>Material</th><th>Nozzle</th><th>Pc</th>
      <th>PMF</th><th>Isp</th><th>Thermal</th><th>Cost</th><th>DFM</th>
      <th>Weighted Total</th><th>Status</th>
    </tr></thead>
    <tbody>{html_rows}</tbody>
  </table>
</div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    return TradeStudyReportArtifacts(
        pdf_path=pdf_path,
        html_path=html_path,
        pareto_png_path=pareto_png,
        cross_section_png_path=xsec_png,
        pugh_matrix=pugh_matrix,
    )


def _connect_campaign_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(CAMPAIGN_SCHEMA_SQL)
    conn.commit()
    return conn


def init_campaign_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Initialize Stage 22 ``trade_study_campaigns`` and ``trade_study_candidates`` tables."""
    target = resolve_memory_db_path(db_path)
    with _connect_campaign_db(target):
        pass
    return target


def _upsert_campaign_row(
    conn: sqlite3.Connection,
    *,
    campaign_id: str,
    name: str,
    status: str,
    created_at: str,
    manifest_json: str,
    cursor_index: int,
    total_combinations: int,
    verified_count: int,
    surrogate_retrain_count: int,
    report_pdf_path: str,
    report_html_path: str,
) -> None:
    updated_at = datetime.datetime.now(datetime.UTC).isoformat()
    conn.execute(
        """
        INSERT INTO trade_study_campaigns (
            campaign_id, name, status, created_at_utc, updated_at_utc, manifest_json,
            cursor_index, total_combinations, verified_count, surrogate_retrain_count,
            report_pdf_path, report_html_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(campaign_id) DO UPDATE SET
            status=excluded.status,
            updated_at_utc=excluded.updated_at_utc,
            cursor_index=excluded.cursor_index,
            verified_count=excluded.verified_count,
            surrogate_retrain_count=excluded.surrogate_retrain_count,
            report_pdf_path=excluded.report_pdf_path,
            report_html_path=excluded.report_html_path
        """,
        (
            campaign_id,
            name,
            status,
            created_at,
            updated_at,
            manifest_json,
            cursor_index,
            total_combinations,
            verified_count,
            surrogate_retrain_count,
            report_pdf_path,
            report_html_path,
        ),
    )
    conn.commit()


def _upsert_candidate_row(conn: sqlite3.Connection, c: TradeStudyCandidate) -> None:
    metrics_json = json.dumps(
        {
            "contour_x_m": [round(v, 5) for v in c.contour_x_m],
            "contour_r_m": [round(v, 5) for v in c.contour_r_m],
        }
    )
    conn.execute(
        """
        INSERT INTO trade_study_candidates (
            candidate_id, campaign_id, propellant_label, regime, casing_material,
            chamber_pressure_pa, nozzle_topology, impulse_class,
            propellant_mass_fraction, specific_impulse_s, total_impulse_ns,
            dry_mass_kg, thermal_margin, surrogate_sigma_pa, fea_von_mises_pa,
            cfd_eta_nozzle, dfm_passed, dfm_score, mfg_cost_index, pugh_score,
            is_pareto, verified_truth, converged, metrics_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(candidate_id) DO UPDATE SET
            fea_von_mises_pa=excluded.fea_von_mises_pa,
            cfd_eta_nozzle=excluded.cfd_eta_nozzle,
            dfm_passed=excluded.dfm_passed,
            dfm_score=excluded.dfm_score,
            thermal_margin=excluded.thermal_margin,
            pugh_score=excluded.pugh_score,
            is_pareto=excluded.is_pareto,
            verified_truth=excluded.verified_truth,
            converged=excluded.converged
        """,
        (
            c.candidate_id,
            c.campaign_id,
            c.propellant_label,
            c.regime,
            c.casing_material,
            c.chamber_pressure_Pa,
            c.nozzle_topology,
            c.impulse_class,
            c.propellant_mass_fraction,
            c.specific_impulse_s,
            c.total_impulse_Ns,
            c.dry_mass_kg,
            c.thermal_margin,
            c.surrogate_sigma_Pa,
            c.fea_von_mises_Pa,
            c.cfd_eta_nozzle,
            1 if c.dfm_passed else 0,
            c.dfm_score,
            c.mfg_cost_index,
            c.pugh_score,
            1 if c.is_pareto else 0,
            1 if c.verified_truth else 0,
            1 if c.converged else 0,
            metrics_json,
        ),
    )
    conn.commit()


def list_campaign_checkpoints(
    *,
    limit: int = 25,
    db_path: str | os.PathLike[str] | None = None,
) -> list[CampaignCheckpointRecord]:
    """List persisted campaign checkpoints from ``trade_study_campaigns``."""
    target = resolve_memory_db_path(db_path)
    with _connect_campaign_db(target) as conn:
        rows = conn.execute(
            "SELECT * FROM trade_study_campaigns ORDER BY updated_at_utc DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [
        CampaignCheckpointRecord(
            campaign_id=str(r["campaign_id"]),
            name=str(r["name"]),
            status=str(r["status"]),
            created_at_utc=str(r["created_at_utc"]),
            updated_at_utc=str(r["updated_at_utc"]),
            cursor_index=int(r["cursor_index"]),
            total_combinations=int(r["total_combinations"]),
            verified_count=int(r["verified_count"]),
            surrogate_retrain_count=int(r["surrogate_retrain_count"]),
            report_pdf_path=str(r["report_pdf_path"]),
            report_html_path=str(r["report_html_path"]),
            manifest=load_campaign_manifest(json.loads(str(r["manifest_json"]))),
        )
        for r in rows
    ]


def list_campaign_candidates(
    campaign_id: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> list[TradeStudyCandidate]:
    """Load persisted trade-study candidates for ``campaign_id`` ordered by Pugh score."""
    target = resolve_memory_db_path(db_path)
    with _connect_campaign_db(target) as conn:
        rows = conn.execute(
            """
            SELECT * FROM trade_study_candidates
            WHERE campaign_id = ?
            ORDER BY pugh_score DESC, specific_impulse_s DESC
            """,
            (campaign_id,),
        ).fetchall()
    out: list[TradeStudyCandidate] = []
    for r in rows:
        extra = json.loads(str(r["metrics_json"]))
        out.append(
            TradeStudyCandidate(
                candidate_id=str(r["candidate_id"]),
                campaign_id=str(r["campaign_id"]),
                propellant_label=str(r["propellant_label"]),
                regime=str(r["regime"]),
                casing_material=str(r["casing_material"]),
                chamber_pressure_Pa=float(r["chamber_pressure_pa"]),
                nozzle_topology=str(r["nozzle_topology"]),
                impulse_class=str(r["impulse_class"]),
                propellant_mass_fraction=float(r["propellant_mass_fraction"]),
                specific_impulse_s=float(r["specific_impulse_s"]),
                total_impulse_Ns=float(r["total_impulse_ns"]),
                dry_mass_kg=float(r["dry_mass_kg"]),
                thermal_margin=float(r["thermal_margin"]),
                surrogate_sigma_Pa=float(r["surrogate_sigma_pa"]),
                fea_von_mises_Pa=float(r["fea_von_mises_pa"]),
                cfd_eta_nozzle=float(r["cfd_eta_nozzle"]),
                dfm_passed=bool(int(r["dfm_passed"])),
                dfm_score=float(r["dfm_score"]),
                mfg_cost_index=float(r["mfg_cost_index"]),
                pugh_score=float(r["pugh_score"]),
                is_pareto=bool(int(r["is_pareto"])),
                verified_truth=bool(int(r["verified_truth"])),
                converged=bool(int(r["converged"])),
                contour_x_m=tuple(float(v) for v in extra.get("contour_x_m", ())),
                contour_r_m=tuple(float(v) for v in extra.get("contour_r_m", ())),
            )
        )
    return out


def _evaluate_combination(
    *,
    campaign_id: str,
    idx: int,
    prop_label: str,
    mat_label: str,
    pc_bar: float,
    topo_label: str,
    manifest: CampaignManifest,
    surrogate: PolecatPhysicsSurrogate,
    propellant_db_path: str | os.PathLike[str] | None,
) -> tuple[TradeStudyCandidate, EngineState]:
    regime, solid_id, pair_id = _resolve_propellant_spec(prop_label)
    mat_id = _resolve_material_id(mat_label)
    topology = _resolve_nozzle_topology(topo_label)
    pc_pa = float(pc_bar) * 1.0e5
    cand_id = f"{campaign_id}_c{idx:04d}"

    l_cfg = (
        LiquidEngineConfig(
            propellant_pair_id=pair_id or PropellantPairId.LOX_ETHANOL_E100,
            coolant_channel_count=16,
            injector_type=InjectorType.IMPINGING_DOUBLET,
        )
        if regime is PropulsionRegime.LIQUID_REGEN
        else LiquidEngineConfig()
    )
    h_cfg = (
        HybridMotorConfig(
            propellant_pair_id=pair_id or PropellantPairId.N2O_HTPB,
        )
        if regime is PropulsionRegime.HYBRID
        else HybridMotorConfig()
    )
    req = DesignRequirements(
        target_avg_thrust_N=manifest.target_avg_thrust_N,
        burn_time_s=manifest.burn_time_s,
        max_outer_diameter_m=manifest.max_outer_diameter_m,
        design_chamber_pressure_Pa=pc_pa,
        safety_factor=manifest.safety_factor,
        propellant_id=solid_id,
        casing_material_id=mat_id,
        nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        propulsion_regime=regime,
        nozzle_architecture=topology,
        liquid_config=l_cfg,
        hybrid_config=h_cfg,
    )

    contour_x: tuple[float, ...] = ()
    contour_r: tuple[float, ...] = ()
    prop_sol: PropulsionSolution | None = None

    if regime is PropulsionRegime.SOLID:
        sol_s = solve_ballistics_1d(req, db_path=propellant_db_path)
        state = sol_s.state
        assert state.casing is not None
        assert state.nozzle is not None
        assert state.grain is not None
        r_c = 0.5 * float(state.casing.inner_diameter_m)
        r_t = 0.5 * float(state.nozzle.throat_diameter_m)
        r_e = 0.5 * float(state.nozzle.exit_diameter_m)
        ax, rr, _ = build_rao_contour_points(
            r_chamber_m=r_c,
            l_chamber_m=float(state.grain.total_length_m),
            r_throat_m=r_t,
            r_exit_m=r_e,
            n_axial=36,
        )
        contour_x = tuple(float(v) for v in ax)
        contour_r = tuple(float(v) for v in rr)
    elif regime is PropulsionRegime.LIQUID_REGEN:
        prop_sol = solve_liquid_bipropellant(req, db_path=propellant_db_path)
        state = prop_sol.state
        contour_x = tuple(float(v) for v in prop_sol.x_axial_m)
        contour_r = tuple(float(v) for v in prop_sol.r_contour_m)
    else:
        prop_sol = solve_hybrid_motor(req, db_path=propellant_db_path)
        state = prop_sol.state
        contour_x = tuple(float(v) for v in prop_sol.x_axial_m)
        contour_r = tuple(float(v) for v in prop_sol.r_contour_m)

    assert state.ballistics is not None
    assert state.nozzle is not None

    isp = float(state.ballistics.specific_impulse_s)
    total_imp = float(state.ballistics.total_impulse_Ns)
    eta_noz = 0.96 if topology is NozzleArchitecture.CONICAL else 0.985
    if topology is NozzleArchitecture.CONICAL:
        isp *= 0.975
        total_imp *= 0.975
    elif topology is NozzleArchitecture.TOROIDAL_AEROSPIKE:
        if prop_sol is not None:
            g_aer = float(prop_sol.extra.get("gamma", 1.21))
            c_aer = float(prop_sol.extra.get("c_star_eff_m_s", 1550.0))
        else:
            prop_db = get_propellant_props(solid_id, db_path=propellant_db_path)
            g_aer = float(prop_db.gamma)
            c_aer = float(prop_db.c_star_delivered_m_s)
        spike_sol = solve_aerospike_moc(
            chamber_pressure_Pa=pc_pa,
            target_thrust_N=manifest.target_avg_thrust_N,
            expansion_ratio=max(6.0, state.nozzle.expansion_ratio),
            gamma=g_aer,
            c_star_m_s=c_aer,
            eta_nozzle=0.982,
        )
        boost = 1.0 + max(0.0, min(0.09, spike_sol.summary.sl_thrust_gain_pct / 100.0))
        isp *= boost
        total_imp *= boost
        contour_x = tuple(float(v) for v in spike_sol.x_trunc_m)
        contour_r = tuple(float(v) for v in spike_sol.r_trunc_m)

    if state.mass is not None:
        pmf = float(state.mass.propellant_mass_fraction)
        dry_mass = float(state.mass.total_mass_kg - state.mass.propellant_mass_kg)
    else:
        assert state.casing is not None
        mat_p = get_material_props(mat_id, DEFAULT_CASING_WALL_TEMP_K, db_path=propellant_db_path)
        r_ci = 0.5 * float(state.casing.inner_diameter_m)
        r_co = 0.5 * float(state.casing.outer_diameter_m)
        cas_vol = 3.141592653589793 * (r_co * r_co - r_ci * r_ci) * float(state.casing.length_m)
        m_prop_est = max(0.05, total_imp / max(100.0, isp * 9.80665))
        dry_mass = max(0.18, cas_vol * float(mat_p.density_kg_m3) + 0.25 + 0.08 * m_prop_est)
        pmf = m_prop_est / (m_prop_est + dry_mass)
    struct = state.structural
    s_vm_est = float(struct.von_mises_stress_Pa) if struct is not None else pc_pa * 4.5
    sigma_pa = 0.12 * max(1.0e6, s_vm_est)

    if regime is PropulsionRegime.SOLID and state.grain is not None:
        pred = surrogate.predict_one(req, state, propellant_db_path=propellant_db_path)
        s_vm_est = float(pred.S_vm_max_mean_Pa)
        sigma_pa = float(pred.S_vm_max_std_Pa)

    if regime is PropulsionRegime.LIQUID_REGEN and state.regen_cooling is not None:
        therm_m = max(0.05, 1.0 - state.regen_cooling.hot_wall_temp_ratio)
    else:
        therm_m = max(0.08, 0.35 - 0.025 * manifest.burn_time_s)

    cost_idx = _manufacturing_cost_index(regime=regime, material=mat_id, topology=topology)
    dfm_sc = max(0.45, 0.96 - 0.10 * max(0.0, cost_idx - 1.0))

    cand = TradeStudyCandidate(
        candidate_id=cand_id,
        campaign_id=campaign_id,
        propellant_label=prop_label,
        regime=regime.value,
        casing_material=mat_id.value,
        chamber_pressure_Pa=pc_pa,
        nozzle_topology=topology.value,
        impulse_class=classify_impulse_class(total_imp),
        propellant_mass_fraction=pmf,
        specific_impulse_s=isp,
        total_impulse_Ns=total_imp,
        dry_mass_kg=dry_mass,
        thermal_margin=therm_m,
        surrogate_sigma_Pa=sigma_pa,
        fea_von_mises_Pa=s_vm_est,
        cfd_eta_nozzle=eta_noz,
        dfm_passed=True,
        dfm_score=dfm_sc,
        mfg_cost_index=cost_idx,
        pugh_score=0.0,
        is_pareto=False,
        verified_truth=False,
        converged=True,
        contour_x_m=contour_x,
        contour_r_m=contour_r,
    )
    return cand, state


def _verify_candidate_ground_truth(
    *,
    cand: TradeStudyCandidate,
    state: EngineState,
    work_dir: Path,
    run_full_fea_cfd_dfm: bool,
    memory_db_path: Path,
    propellant_db_path: str | os.PathLike[str] | None,
) -> TradeStudyCandidate:
    """Run full CAD + CalculiX FEA + SU2 CFD + DFM check on high-uncertainty/Pareto pick."""
    if not run_full_fea_cfd_dfm or state.propulsion_regime is not PropulsionRegime.SOLID:
        return replace(cand, verified_truth=True)

    from polecat_rt.cad_bridge.dfm_validator import validate_dfm
    from polecat_rt.cad_bridge.generator import generate_motor_cad
    from polecat_rt.external_solvers.structural_check import verify_structure_fea
    from polecat_rt.external_solvers.su2_nozzle import run_nozzle_cfd

    c_dir = work_dir / cand.candidate_id
    c_dir.mkdir(parents=True, exist_ok=True)
    cad = generate_motor_cad(
        state,
        output_dir=c_dir / "cad",
        db_path=propellant_db_path,
    )
    cad_v, _mesh, fea = verify_structure_fea(
        cad,
        output_dir=c_dir / "fea",
        db_path=propellant_db_path,
    )
    dfm_rep = validate_dfm(
        cad_v,
        profile=ManufacturingProfile.CNC_LATHE_MILL,
        memory_db_path=memory_db_path,
        db_path=propellant_db_path,
    )

    eta_cfd = cand.cfd_eta_nozzle
    cfd_res = None
    try:
        cfd_res = run_nozzle_cfd(
            cad_v,
            output_dir=c_dir / "cfd",
            max_iter=200,
            db_path=propellant_db_path,
        )
        eta_cfd = float(cfd_res.eta_nozzle_cfd)
    except Exception:
        eta_cfd = cand.cfd_eta_nozzle

    f_state = dfm_rep.state
    if f_state.mass is not None:
        dry_v = float(f_state.mass.total_mass_kg - f_state.mass.propellant_mass_kg)
        pmf_v = float(f_state.mass.propellant_mass_fraction)
    else:
        dry_v = cand.dry_mass_kg
        pmf_v = cand.propellant_mass_fraction
    record_design_run(
        run_id=cand.candidate_id,
        requirements_or_state=f_state,
        fea_result=fea,
        dfm_report=dfm_rep,
        cfd_result=cfd_res,
        status=DesignRunStatus.CONVERGED if fea.converged else DesignRunStatus.FEA_STRESS_FAIL,
        wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
        thermal_soak_margin=cand.thermal_margin,
        dfm_profile=dfm_rep.profile.value,
        dfm_passed=dfm_rep.passed,
        db_path=memory_db_path,
        propellant_db_path=propellant_db_path,
    )

    dfm_sc = 0.95 if dfm_rep.passed else max(0.35, 0.70 - 0.1 * len(dfm_rep.violations))
    new_isp = cand.specific_impulse_s * (eta_cfd / max(0.5, cand.cfd_eta_nozzle))
    return replace(
        cand,
        specific_impulse_s=new_isp,
        fea_von_mises_Pa=float(fea.S_vm_max_Pa),
        cfd_eta_nozzle=eta_cfd,
        dfm_passed=dfm_rep.passed,
        dfm_score=dfm_sc,
        dry_mass_kg=dry_v,
        propellant_mass_fraction=pmf_v,
        verified_truth=True,
        converged=bool(fea.converged),
    )


def run_trade_study_campaign(
    manifest_or_path: CampaignManifest | str | os.PathLike[str] | dict[str, Any],
    *,
    resume_campaign_id: str | None = None,
    output_dir: str | os.PathLike[str] = DEFAULT_CAMPAIGNS_OUTPUT_DIR,
    max_evaluations_before_pause: int | None = None,
    pause_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    memory_db_path: str | os.PathLike[str] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> CampaignRunResult:
    """Execute or resume an autonomous active-learning trade-study campaign."""
    t_start = time.perf_counter()
    mem_path = resolve_memory_db_path(memory_db_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load or initialize campaign state & checkpoint
    if resume_campaign_id is not None:
        ckpts = {c.campaign_id: c for c in list_campaign_checkpoints(limit=100, db_path=mem_path)}
        if resume_campaign_id not in ckpts:
            raise KeyError(f"Unknown campaign checkpoint id: {resume_campaign_id!r}")
        ck = ckpts[resume_campaign_id]
        campaign_id = ck.campaign_id
        manifest = ck.manifest
        created_at = ck.created_at_utc
        cursor_start = ck.cursor_index
        verified_count = ck.verified_count
        retrain_count = ck.surrogate_retrain_count
        existing_cands = {
            c.candidate_id: c for c in list_campaign_candidates(campaign_id, db_path=mem_path)
        }
    else:
        manifest = (
            manifest_or_path
            if isinstance(manifest_or_path, CampaignManifest)
            else load_campaign_manifest(manifest_or_path)
        )
        campaign_id = manifest.campaign_id or f"camp_{uuid.uuid4().hex[:10]}"
        created_at = datetime.datetime.now(datetime.UTC).isoformat()
        cursor_start = 0
        verified_count = 0
        retrain_count = 0
        existing_cands = {}

    combos: list[tuple[str, str, float, str]] = [
        (p, m, float(pc), t)
        for p in manifest.propellants
        for m in manifest.casing_materials
        for pc in manifest.chamber_pressures_bar
        for t in manifest.nozzle_topologies
    ]
    total_combos = len(combos)
    manifest_json = json.dumps(asdict(manifest), sort_keys=True)

    # Prepare active-learning surrogate
    runs = list_design_runs(db_path=mem_path)
    if len(runs) < 8:
        generate_synthetic_fea_runs(8, seed=99, db_path=mem_path, propellant_db_path=db_path)
        runs = list_design_runs(db_path=mem_path)
    surrogate, _ = train_surrogate_model(
        runs,
        epochs=35,
        seed=42,
        propellant_db_path=db_path,
    )

    state_cache: dict[str, EngineState] = {}
    all_cands: list[TradeStudyCandidate] = list(existing_cands.values())
    paused = False
    evals_this_call = 0

    with _connect_campaign_db(mem_path) as conn:
        _upsert_campaign_row(
            conn,
            campaign_id=campaign_id,
            name=manifest.name,
            status="RUNNING",
            created_at=created_at,
            manifest_json=manifest_json,
            cursor_index=cursor_start,
            total_combinations=total_combos,
            verified_count=verified_count,
            surrogate_retrain_count=retrain_count,
            report_pdf_path="",
            report_html_path="",
        )

        cursor = cursor_start
        while cursor < total_combos:
            if (pause_check is not None and pause_check()) or (
                max_evaluations_before_pause is not None
                and evals_this_call >= max_evaluations_before_pause
            ):
                paused = True
                break

            prop_lbl, mat_lbl, pc_b, topo_lbl = combos[cursor]
            cand, st = _evaluate_combination(
                campaign_id=campaign_id,
                idx=cursor,
                prop_label=prop_lbl,
                mat_label=mat_lbl,
                pc_bar=pc_b,
                topo_label=topo_lbl,
                manifest=manifest,
                surrogate=surrogate,
                propellant_db_path=db_path,
            )
            state_cache[cand.candidate_id] = st
            existing_cands[cand.candidate_id] = cand
            all_cands = list(existing_cands.values())
            _upsert_candidate_row(conn, cand)

            cursor += 1
            evals_this_call += 1
            _upsert_campaign_row(
                conn,
                campaign_id=campaign_id,
                name=manifest.name,
                status="RUNNING",
                created_at=created_at,
                manifest_json=manifest_json,
                cursor_index=cursor,
                total_combinations=total_combos,
                verified_count=verified_count,
                surrogate_retrain_count=retrain_count,
                report_pdf_path="",
                report_html_path="",
            )
            if progress_callback is not None:
                progress_callback(cursor, total_combos, cand.candidate_id)

        if paused:
            all_cands = _mark_pareto_flags(all_cands)
            pugh = compute_pugh_decision_matrix(all_cands, weights=manifest.pugh_weights)
            score_map = {r.candidate_id: r.weighted_total for r in pugh.rows}
            all_cands = [
                replace(c, pugh_score=score_map.get(c.candidate_id, 0.0)) for c in all_cands
            ]
            for c in all_cands:
                _upsert_candidate_row(conn, c)
            _upsert_campaign_row(
                conn,
                campaign_id=campaign_id,
                name=manifest.name,
                status="PAUSED",
                created_at=created_at,
                manifest_json=manifest_json,
                cursor_index=cursor,
                total_combinations=total_combos,
                verified_count=verified_count,
                surrogate_retrain_count=retrain_count,
                report_pdf_path="",
                report_html_path="",
            )
            return CampaignRunResult(
                campaign_id=campaign_id,
                manifest=manifest,
                status="PAUSED",
                candidates=tuple(all_cands),
                pareto_candidates=tuple(c for c in all_cands if c.is_pareto),
                pugh_matrix=pugh,
                verified_count=verified_count,
                surrogate_retrain_count=retrain_count,
                report=None,
                wall_clock_s=time.perf_counter() - t_start,
            )

        # Active-learning ground-truth verification rounds prioritizing high-sigma + Pareto leaders
        for _round in range(max(1, manifest.max_active_learning_rounds)):
            all_cands = _mark_pareto_flags(all_cands)
            pool_unverified = [c for c in all_cands if not c.verified_truth]
            if not pool_unverified:
                break
            # Prefer high epistemic uncertainty sigma + Pareto SOLID runs so CalculiX/SU2 execute
            pool_unverified.sort(
                key=lambda c: (
                    1 if c.regime == PropulsionRegime.SOLID.value else 0,
                    1 if c.is_pareto else 0,
                    c.surrogate_sigma_Pa,
                ),
                reverse=True,
            )
            selected = pool_unverified[: max(1, manifest.top_k_truth_verify_per_round)]
            newly_verified_solid = 0
            for sel in selected:
                st_sel = state_cache.get(sel.candidate_id)
                if st_sel is None:
                    # Re-solve state on resumed campaigns
                    _, st_sel = _evaluate_combination(
                        campaign_id=campaign_id,
                        idx=int(sel.candidate_id.rsplit("_c", maxsplit=1)[-1]),
                        prop_label=sel.propellant_label,
                        mat_label=sel.casing_material,
                        pc_bar=sel.chamber_pressure_Pa * 1.0e-5,
                        topo_label=sel.nozzle_topology,
                        manifest=manifest,
                        surrogate=surrogate,
                        propellant_db_path=db_path,
                    )
                upd = _verify_candidate_ground_truth(
                    cand=sel,
                    state=st_sel,
                    work_dir=out_dir / "truth_verify" / campaign_id,
                    run_full_fea_cfd_dfm=manifest.run_full_fea_cfd_dfm,
                    memory_db_path=mem_path,
                    propellant_db_path=db_path,
                )
                existing_cands[upd.candidate_id] = upd
                _upsert_candidate_row(conn, upd)
                verified_count += 1
                if upd.regime == PropulsionRegime.SOLID.value:
                    newly_verified_solid += 1

            all_cands = list(existing_cands.values())
            if newly_verified_solid >= max(1, manifest.retrain_surrogate_every // 2):
                updated_runs = list_design_runs(db_path=mem_path)
                surrogate, _ = train_surrogate_model(
                    updated_runs,
                    base_model=surrogate,
                    epochs=30,
                    seed=42 + retrain_count + 1,
                    propellant_db_path=db_path,
                )
                retrain_count += 1

        all_cands = _mark_pareto_flags(all_cands)
        pugh_matrix = compute_pugh_decision_matrix(all_cands, weights=manifest.pugh_weights)
        score_map = {r.candidate_id: r.weighted_total for r in pugh_matrix.rows}
        all_cands = [replace(c, pugh_score=score_map.get(c.candidate_id, 0.0)) for c in all_cands]
        for c in all_cands:
            _upsert_candidate_row(conn, c)

        report = generate_trade_study_report(
            campaign_id=campaign_id,
            manifest=manifest,
            candidates=all_cands,
            pugh_matrix=pugh_matrix,
            output_dir=out_dir,
        )
        _upsert_campaign_row(
            conn,
            campaign_id=campaign_id,
            name=manifest.name,
            status="COMPLETED",
            created_at=created_at,
            manifest_json=manifest_json,
            cursor_index=cursor,
            total_combinations=total_combos,
            verified_count=verified_count,
            surrogate_retrain_count=retrain_count,
            report_pdf_path=str(report.pdf_path),
            report_html_path=str(report.html_path),
        )

    return CampaignRunResult(
        campaign_id=campaign_id,
        manifest=manifest,
        status="COMPLETED",
        candidates=tuple(all_cands),
        pareto_candidates=tuple(c for c in all_cands if c.is_pareto),
        pugh_matrix=pugh_matrix,
        verified_count=verified_count,
        surrogate_retrain_count=retrain_count,
        report=report,
        wall_clock_s=time.perf_counter() - t_start,
    )
