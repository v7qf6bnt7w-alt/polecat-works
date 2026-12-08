"""Stage 34: Causal & Loss-Budget Revision Delta Analyzer and Immutable Release Vault.

Compares any two persisted engine revisions in ``polecat_memory.db`` across:
1. Governing input requirements & active discovered symbolic empirical laws.
2. Subsystem safety & stability margins (``FoS_structural``, ``FoS_thermal``,
   ``chugging_phase_margin_deg``, and ``Perfection_Index_pct``).
3. Mass, efficiency, and flight performance budgets (``delta_dry_mass_g``,
   ``delta_Isp_s``, ``delta_apogee_m``).
4. Optional 3D Rust SDF spatial deviation & diverging ``.glb`` heatmap.
5. Immutable PLM release tagging (``DRAFT`` -> ``PEER_REVIEWED`` -> ``FLIGHT_QUALIFIED``)
   backed by SHA-256 artifact checksums and JSON ``.step`` / ``.ngc`` lockfiles.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, cast

from polecat_rt.config import DesignRequirements
from polecat_rt.database import get_material_props, get_propellant_props
from polecat_rt.geom_sdf import (
    SdfDiffReportProtocol,
    SparseField,
    build_revolved_nozzle_sdf,
    diff_sparse_fields,
)
from polecat_rt.memory.design_store import (
    DesignRunRecord,
    get_design_run,
    init_memory_db,
    resolve_memory_db_path,
)
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    STANDARD_GRAVITY_M_S2,
)

__all__ = [
    "DEFAULT_RELEASE_VAULT_DIR",
    "VAULT_SCHEMA_SQL",
    "ArtifactChecksum",
    "DeltaAssessment",
    "DesignReleaseRecord",
    "EmpiricalLawSnapshot",
    "ImmutableReleaseError",
    "LockfileVerificationResult",
    "ReleaseState",
    "RevisionDeltaItem",
    "RevisionDiffReport",
    "SpatialDiffSummary",
    "build_motor_sdf_from_run",
    "compare_design_revisions",
    "compute_file_sha256",
    "create_design_release",
    "get_design_release",
    "init_revision_vault_tables",
    "list_design_releases",
    "promote_design_release",
    "update_draft_release",
    "verify_release_lockfile",
]

DEFAULT_RELEASE_VAULT_DIR: Final[Path] = Path("outputs/releases")
type DeltaAssessment = Literal["IMPROVED", "DEGRADED", "NEUTRAL", "CHANGED"]

VAULT_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS design_releases (
    release_id         TEXT PRIMARY KEY,
    run_id             TEXT NOT NULL
                       REFERENCES design_runs (run_id) ON DELETE RESTRICT,
    revision_tag       TEXT NOT NULL UNIQUE,
    release_state      TEXT NOT NULL CHECK (
                           release_state IN ('DRAFT', 'PEER_REVIEWED', 'FLIGHT_QUALIFIED')
                       ),
    parent_release_id  TEXT REFERENCES design_releases (release_id) ON DELETE SET NULL,
    reviewer_name      TEXT NOT NULL,
    review_notes       TEXT NOT NULL,
    created_at_utc     TEXT NOT NULL,
    promoted_at_utc    TEXT NOT NULL,
    artifacts_json     TEXT NOT NULL,
    empirical_laws_json TEXT NOT NULL,
    manifest_sha256    TEXT NOT NULL,
    lockfile_path      TEXT NOT NULL,
    is_locked          INTEGER NOT NULL DEFAULT 0 CHECK (is_locked IN (0, 1))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_design_releases_run
    ON design_releases (run_id, created_at_utc DESC);

CREATE TABLE IF NOT EXISTS revision_diff_audits (
    diff_id            TEXT PRIMARY KEY,
    run_id_a           TEXT NOT NULL REFERENCES design_runs (run_id) ON DELETE CASCADE,
    run_id_b           TEXT NOT NULL REFERENCES design_runs (run_id) ON DELETE CASCADE,
    created_at_utc     TEXT NOT NULL,
    delta_dry_mass_g   REAL NOT NULL,
    delta_isp_s        REAL NOT NULL,
    delta_apogee_m     REAL NOT NULL,
    report_json        TEXT NOT NULL
) STRICT;
"""


class ReleaseState(StrEnum):
    """Lifecycle release state enforced by the Polecat Works immutable team vault."""

    DRAFT = "DRAFT"
    PEER_REVIEWED = "PEER_REVIEWED"
    FLIGHT_QUALIFIED = "FLIGHT_QUALIFIED"


_ALLOWED_TRANSITIONS: Final[dict[ReleaseState, frozenset[ReleaseState]]] = {
    ReleaseState.DRAFT: frozenset({ReleaseState.PEER_REVIEWED, ReleaseState.FLIGHT_QUALIFIED}),
    ReleaseState.PEER_REVIEWED: frozenset({ReleaseState.FLIGHT_QUALIFIED}),
    ReleaseState.FLIGHT_QUALIFIED: frozenset(),
}


class ImmutableReleaseError(ValueError):
    """Raised when attempting to overwrite, downgrade, or tamper with a locked release."""


@dataclass(frozen=True, slots=True)
class ArtifactChecksum:
    """SHA-256 verification metadata for a manufacturing or telemetry file in a release."""

    filename: str
    relative_path: str
    absolute_path: str
    artifact_kind: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "relative_path": self.relative_path,
            "absolute_path": self.absolute_path,
            "artifact_kind": self.artifact_kind,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class EmpiricalLawSnapshot:
    """Versioned symbolic physical law snapshot linked to a revision or release."""

    law_id: str
    law_name: str
    target_symbol: str
    sympy_expr: str
    r_squared: float
    sample_count: int
    updated_at_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "law_id": self.law_id,
            "law_name": self.law_name,
            "target_symbol": self.target_symbol,
            "sympy_expr": self.sympy_expr,
            "r_squared": self.r_squared,
            "sample_count": self.sample_count,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True, slots=True)
class DesignReleaseRecord:
    """Tagged engineering revision in the PLM team vault."""

    release_id: str
    run_id: str
    revision_tag: str
    release_state: ReleaseState
    parent_release_id: str | None
    reviewer_name: str
    review_notes: str
    created_at_utc: str
    promoted_at_utc: str
    artifacts: tuple[ArtifactChecksum, ...]
    empirical_laws: tuple[EmpiricalLawSnapshot, ...]
    manifest_sha256: str
    lockfile_path: Path
    is_locked: bool


@dataclass(frozen=True, slots=True)
class LockfileVerificationResult:
    """Integrity audit result verifying lockfile digest and artifact SHA-256 checksums."""

    release_id: str
    revision_tag: str
    lockfile_exists: bool
    manifest_digest_valid: bool
    all_checksums_valid: bool
    verified_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]
    missing_files: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RevisionDeltaItem:
    """Single row of the side-by-side causal, margin, input, or budget delta table."""

    category: Literal["Governing Input", "Empirical Law", "Subsystem Margin", "Mass & Impulse"]
    name: str
    unit: str
    value_a: str
    value_b: str
    delta: str
    pct_change: float | None
    assessment: DeltaAssessment


@dataclass(frozen=True, slots=True)
class SpatialDiffSummary:
    """Aggregated 3D SDF deviation metrics returned from Rust ``diff.rs``."""

    max_added_material_mm: float
    max_removed_material_mm: float
    rms_surface_deviation_mm: float
    mean_signed_deviation_mm: float
    volume_a_cm3: float
    volume_b_cm3: float
    volume_delta_cm3: float
    unchanged_area_pct: float
    added_area_pct: float
    removed_area_pct: float
    vertex_count: int
    triangle_count: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class RevisionDiffReport:
    """Full causal, physics-margin, mass/impulse, and optional 3D SDF revision comparison."""

    diff_id: str
    run_id_a: str
    run_id_b: str
    created_at_utc: str
    release_tag_a: str | None
    release_tag_b: str | None
    input_deltas: tuple[RevisionDeltaItem, ...]
    margin_deltas: tuple[RevisionDeltaItem, ...]
    budget_deltas: tuple[RevisionDeltaItem, ...]
    empirical_law_changes: tuple[str, ...]
    delta_dry_mass_g: float
    delta_Isp_s: float
    delta_apogee_m: float
    delta_fos_structural: float
    delta_fos_thermal: float
    delta_chugging_phase_margin_deg: float
    delta_perfection_index_pct: float
    spatial_diff: SpatialDiffSummary | None
    diff_glb_path: Path | None
    causal_narrative: str
    raw_sdf_diff: SdfDiffReportProtocol | None = None

    @property
    def all_delta_items(self) -> tuple[RevisionDeltaItem, ...]:
        """Unified sequence of inputs, margins, and budgets for GUI inspection."""
        return self.input_deltas + self.margin_deltas + self.budget_deltas


# --------------------------------------------------------------------------- #
# SQLite Connection & Initialization
# --------------------------------------------------------------------------- #
def init_revision_vault_tables(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Ensure ``design_runs`` and Stage 34 revision vault/diff tables exist."""
    path = init_memory_db(db_path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.executescript(VAULT_SCHEMA_SQL)
    finally:
        conn.close()
    return path


def _connect_vault(db_path: str | os.PathLike[str] | None = None) -> sqlite3.Connection:
    path = init_revision_vault_tables(db_path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


# --------------------------------------------------------------------------- #
# Checksums, Artifact Manifests & Symbolic Law Snapshots
# --------------------------------------------------------------------------- #
def compute_file_sha256(path: str | os.PathLike[str]) -> str:
    """Return lowercase hexadecimal SHA-256 digest for file at ``path``."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Artifact file not found for SHA-256 hashing: {target}")
    hasher = hashlib.sha256()
    with target.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _infer_artifact_kind(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".step": "CAD_BREP_STEP",
        ".stp": "CAD_BREP_STEP",
        ".ngc": "CAM_GCODE_NGC",
        ".nc": "CAM_GCODE_NGC",
        ".cli": "LPBF_SLICE_CLI",
        ".svg": "LPBF_SLICE_SVG",
        ".glb": "MESH_GLB",
        ".stl": "MESH_STL",
        ".vtk": "FEA_VTK",
        ".dxf": "DRAWING_DXF",
        ".pdf": "DOSSIER_PDF",
        ".md": "DOSSIER_MD",
    }
    return mapping.get(ext, ext.lstrip(".").upper() or "ARTIFACT")


def _hash_artifacts(
    artifact_paths: Sequence[str | os.PathLike[str]],
    base_dir: Path,
) -> tuple[ArtifactChecksum, ...]:
    items: list[ArtifactChecksum] = []
    seen_abs: set[Path] = set()
    for raw in artifact_paths:
        resolved = Path(raw).resolve()
        if resolved in seen_abs:
            continue
        seen_abs.add(resolved)
        digest = compute_file_sha256(resolved)
        size = int(resolved.stat().st_size)
        try:
            rel = str(resolved.relative_to(base_dir.resolve()))
        except ValueError:
            rel = resolved.name
        items.append(
            ArtifactChecksum(
                filename=resolved.name,
                relative_path=rel,
                absolute_path=str(resolved),
                artifact_kind=_infer_artifact_kind(resolved),
                sha256=digest,
                size_bytes=size,
            )
        )
    items.sort(key=lambda a: (a.filename, a.sha256))
    return tuple(items)


def _fetch_active_symbolic_laws(conn: sqlite3.Connection) -> tuple[EmpiricalLawSnapshot, ...]:
    if not _table_exists(conn, "discovered_symbolic_laws"):
        return ()
    rows = conn.execute(
        """
        SELECT law_id, law_name, target_symbol, sympy_expr, r_squared, sample_count, updated_at_utc
        FROM discovered_symbolic_laws
        WHERE is_active = 1
        ORDER BY law_name ASC, updated_at_utc DESC
        """
    ).fetchall()
    return tuple(
        EmpiricalLawSnapshot(
            law_id=str(r["law_id"]),
            law_name=str(r["law_name"]),
            target_symbol=str(r["target_symbol"]),
            sympy_expr=str(r["sympy_expr"]),
            r_squared=float(r["r_squared"]),
            sample_count=int(r["sample_count"]),
            updated_at_utc=str(r["updated_at_utc"]),
        )
        for r in rows
    )


def _compute_manifest_sha256(
    *,
    release_id: str,
    run_id: str,
    revision_tag: str,
    calibration_version: str,
    artifacts: Sequence[ArtifactChecksum],
    empirical_laws: Sequence[EmpiricalLawSnapshot],
) -> str:
    payload = {
        "release_id": release_id,
        "run_id": run_id,
        "revision_tag": revision_tag,
        "calibration_version": calibration_version,
        "artifacts": [a.to_dict() for a in artifacts],
        "empirical_laws": [law.to_dict() for law in empirical_laws],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_lockfile(record: DesignReleaseRecord, *, calibration_version: str) -> None:
    record.lockfile_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "polecat-works/lockfile/v1",
        "release_id": record.release_id,
        "run_id": record.run_id,
        "revision_tag": record.revision_tag,
        "release_state": record.release_state.value,
        "is_locked": record.is_locked,
        "parent_release_id": record.parent_release_id,
        "calibration_version": calibration_version,
        "reviewer_name": record.reviewer_name,
        "review_notes": record.review_notes,
        "created_at_utc": record.created_at_utc,
        "promoted_at_utc": record.promoted_at_utc,
        "manifest_sha256": record.manifest_sha256,
        "artifacts": [a.to_dict() for a in record.artifacts],
        "empirical_laws": [law.to_dict() for law in record.empirical_laws],
    }
    record.lockfile_path.write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _row_to_release_record(row: sqlite3.Row) -> DesignReleaseRecord:
    raw_arts = json.loads(str(row["artifacts_json"]))
    arts = tuple(
        ArtifactChecksum(
            filename=str(item["filename"]),
            relative_path=str(item["relative_path"]),
            absolute_path=str(item["absolute_path"]),
            artifact_kind=str(item["artifact_kind"]),
            sha256=str(item["sha256"]),
            size_bytes=int(item["size_bytes"]),
        )
        for item in raw_arts
    )
    raw_laws = json.loads(str(row["empirical_laws_json"]))
    laws = tuple(
        EmpiricalLawSnapshot(
            law_id=str(item["law_id"]),
            law_name=str(item["law_name"]),
            target_symbol=str(item["target_symbol"]),
            sympy_expr=str(item["sympy_expr"]),
            r_squared=float(item["r_squared"]),
            sample_count=int(item["sample_count"]),
            updated_at_utc=str(item["updated_at_utc"]),
        )
        for item in raw_laws
    )
    return DesignReleaseRecord(
        release_id=str(row["release_id"]),
        run_id=str(row["run_id"]),
        revision_tag=str(row["revision_tag"]),
        release_state=ReleaseState(str(row["release_state"])),
        parent_release_id=(
            str(row["parent_release_id"]) if row["parent_release_id"] is not None else None
        ),
        reviewer_name=str(row["reviewer_name"]),
        review_notes=str(row["review_notes"]),
        created_at_utc=str(row["created_at_utc"]),
        promoted_at_utc=str(row["promoted_at_utc"]),
        artifacts=arts,
        empirical_laws=laws,
        manifest_sha256=str(row["manifest_sha256"]),
        lockfile_path=Path(str(row["lockfile_path"])),
        is_locked=bool(row["is_locked"]),
    )


# --------------------------------------------------------------------------- #
# Immutable Release Vault Lifecycle API
# --------------------------------------------------------------------------- #
def create_design_release(
    run_id: str,
    revision_tag: str,
    *,
    reviewer_name: str,
    review_notes: str = "",
    artifact_paths: Sequence[str | os.PathLike[str]] = (),
    lockfile_dir: str | os.PathLike[str] | None = None,
    release_state: ReleaseState | str = ReleaseState.DRAFT,
    parent_release_id: str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignReleaseRecord:
    """Tag a persisted ``DesignRunRecord`` in the PLM vault with SHA-256 lockfile."""
    tag = revision_tag.strip()
    if not tag:
        raise ValueError("revision_tag cannot be empty.")
    reviewer = reviewer_name.strip()
    if not reviewer:
        raise ValueError("reviewer_name cannot be empty.")

    state_enum = ReleaseState(release_state)
    run_rec = get_design_run(run_id, db_path=db_path)
    if run_rec is None:
        raise KeyError(f"Design run '{run_id}' does not exist in memory store.")

    vault_dir = (
        Path(lockfile_dir).resolve()
        if lockfile_dir is not None
        else (resolve_memory_db_path(db_path).parent / "releases" / tag)
    )
    vault_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
    lockfile_path = vault_dir / f"{safe_tag}.lock.json"

    artifacts = _hash_artifacts(artifact_paths, vault_dir)
    if state_enum is ReleaseState.FLIGHT_QUALIFIED and not artifacts:
        raise ImmutableReleaseError(
            "FLIGHT_QUALIFIED release requires at least one verified artifact (.step/.ngc/.glb)."
        )

    conn = _connect_vault(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM design_releases WHERE revision_tag = ?",
            (tag,),
        ).fetchone()
        if existing is not None:
            ex_rec = _row_to_release_record(existing)
            if ex_rec.is_locked or ex_rec.release_state is not ReleaseState.DRAFT:
                raise ImmutableReleaseError(
                    f"Release tag '{tag}' is already locked ({ex_rec.release_state.value}) "
                    "and cannot be overwritten."
                )
            raise ImmutableReleaseError(
                f"Release tag '{tag}' already exists as DRAFT; use update_draft_release() or "
                "promote_design_release()."
            )

        release_id = f"rel_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        laws = _fetch_active_symbolic_laws(conn)
        manifest_sha = _compute_manifest_sha256(
            release_id=release_id,
            run_id=run_id,
            revision_tag=tag,
            calibration_version=run_rec.calibration_version,
            artifacts=artifacts,
            empirical_laws=laws,
        )
        is_locked = state_enum is not ReleaseState.DRAFT
        rec = DesignReleaseRecord(
            release_id=release_id,
            run_id=run_id,
            revision_tag=tag,
            release_state=state_enum,
            parent_release_id=parent_release_id,
            reviewer_name=reviewer,
            review_notes=review_notes,
            created_at_utc=now_iso,
            promoted_at_utc=now_iso,
            artifacts=artifacts,
            empirical_laws=laws,
            manifest_sha256=manifest_sha,
            lockfile_path=lockfile_path,
            is_locked=is_locked,
        )
        with conn:
            conn.execute(
                """
                INSERT INTO design_releases (
                    release_id, run_id, revision_tag, release_state, parent_release_id,
                    reviewer_name, review_notes, created_at_utc, promoted_at_utc,
                    artifacts_json, empirical_laws_json, manifest_sha256, lockfile_path, is_locked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.release_id,
                    rec.run_id,
                    rec.revision_tag,
                    rec.release_state.value,
                    rec.parent_release_id,
                    rec.reviewer_name,
                    rec.review_notes,
                    rec.created_at_utc,
                    rec.promoted_at_utc,
                    json.dumps([a.to_dict() for a in rec.artifacts]),
                    json.dumps([law.to_dict() for law in rec.empirical_laws]),
                    rec.manifest_sha256,
                    str(rec.lockfile_path),
                    1 if rec.is_locked else 0,
                ),
            )
    finally:
        conn.close()

    _write_lockfile(rec, calibration_version=run_rec.calibration_version)
    return rec


def _lookup_release_row(conn: sqlite3.Connection, release_id_or_tag: str) -> sqlite3.Row | None:
    row = conn.execute(
        "SELECT * FROM design_releases WHERE release_id = ? OR revision_tag = ?",
        (release_id_or_tag, release_id_or_tag),
    ).fetchone()
    return cast(sqlite3.Row | None, row)


def update_draft_release(
    release_id_or_tag: str,
    *,
    reviewer_name: str | None = None,
    review_notes: str | None = None,
    artifact_paths: Sequence[str | os.PathLike[str]] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignReleaseRecord:
    """Update a mutable ``DRAFT`` release; raises :class:`ImmutableReleaseError` once locked."""
    conn = _connect_vault(db_path)
    try:
        row = _lookup_release_row(conn, release_id_or_tag)
        if row is None:
            raise KeyError(f"Release '{release_id_or_tag}' not found.")
        cur = _row_to_release_record(row)
        if cur.is_locked or cur.release_state is not ReleaseState.DRAFT:
            raise ImmutableReleaseError(
                f"Release '{cur.revision_tag}' is immutable in state "
                f"{cur.release_state.value}; cannot modify draft fields or artifacts."
            )

        run_rec = get_design_run(cur.run_id, db_path=db_path)
        assert run_rec is not None
        new_artifacts = (
            _hash_artifacts(artifact_paths, cur.lockfile_path.parent)
            if artifact_paths is not None
            else cur.artifacts
        )
        new_laws = _fetch_active_symbolic_laws(conn)
        new_reviewer = (
            reviewer_name.strip()
            if reviewer_name is not None and reviewer_name.strip()
            else cur.reviewer_name
        )
        new_notes = review_notes if review_notes is not None else cur.review_notes
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        manifest_sha = _compute_manifest_sha256(
            release_id=cur.release_id,
            run_id=cur.run_id,
            revision_tag=cur.revision_tag,
            calibration_version=run_rec.calibration_version,
            artifacts=new_artifacts,
            empirical_laws=new_laws,
        )
        updated = DesignReleaseRecord(
            release_id=cur.release_id,
            run_id=cur.run_id,
            revision_tag=cur.revision_tag,
            release_state=cur.release_state,
            parent_release_id=cur.parent_release_id,
            reviewer_name=new_reviewer,
            review_notes=new_notes,
            created_at_utc=cur.created_at_utc,
            promoted_at_utc=now_iso,
            artifacts=new_artifacts,
            empirical_laws=new_laws,
            manifest_sha256=manifest_sha,
            lockfile_path=cur.lockfile_path,
            is_locked=False,
        )
        with conn:
            conn.execute(
                """
                UPDATE design_releases
                SET reviewer_name = ?, review_notes = ?, promoted_at_utc = ?,
                    artifacts_json = ?, empirical_laws_json = ?, manifest_sha256 = ?
                WHERE release_id = ?
                """,
                (
                    updated.reviewer_name,
                    updated.review_notes,
                    updated.promoted_at_utc,
                    json.dumps([a.to_dict() for a in updated.artifacts]),
                    json.dumps([law.to_dict() for law in updated.empirical_laws]),
                    updated.manifest_sha256,
                    updated.release_id,
                ),
            )
    finally:
        conn.close()

    _write_lockfile(updated, calibration_version=run_rec.calibration_version)
    return updated


def promote_design_release(
    release_id_or_tag: str,
    target_state: ReleaseState | str,
    *,
    reviewer_name: str,
    review_notes: str = "",
    artifact_paths: Sequence[str | os.PathLike[str]] | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignReleaseRecord:
    """Promote ``DRAFT -> PEER_REVIEWED -> FLIGHT_QUALIFIED`` and seal SHA-256 lockfile."""
    target = ReleaseState(target_state)
    reviewer = reviewer_name.strip()
    if not reviewer:
        raise ValueError("reviewer_name cannot be empty for release promotion.")

    conn = _connect_vault(db_path)
    try:
        row = _lookup_release_row(conn, release_id_or_tag)
        if row is None:
            raise KeyError(f"Release '{release_id_or_tag}' not found.")
        cur = _row_to_release_record(row)

        if target not in _ALLOWED_TRANSITIONS[cur.release_state]:
            raise ImmutableReleaseError(
                f"Forbidden transition for '{cur.revision_tag}': "
                f"{cur.release_state.value} -> {target.value}."
            )
        if cur.is_locked and artifact_paths is not None:
            raise ImmutableReleaseError(
                f"Release '{cur.revision_tag}' already has locked artifact checksums in state "
                f"{cur.release_state.value}; cannot swap artifact paths."
            )

        run_rec = get_design_run(cur.run_id, db_path=db_path)
        assert run_rec is not None

        if artifact_paths is not None:
            final_artifacts = _hash_artifacts(artifact_paths, cur.lockfile_path.parent)
        else:
            # Verify existing tracked artifacts have not been deleted or altered on disk
            for art in cur.artifacts:
                p = Path(art.absolute_path)
                if not p.is_file():
                    raise ImmutableReleaseError(
                        f"Cannot promote '{cur.revision_tag}': missing artifact {art.filename}"
                    )
                if compute_file_sha256(p) != art.sha256:
                    raise ImmutableReleaseError(
                        f"Cannot promote '{cur.revision_tag}': SHA-256 mismatch on {art.filename}"
                    )
            final_artifacts = cur.artifacts

        if target is ReleaseState.FLIGHT_QUALIFIED and not final_artifacts:
            raise ImmutableReleaseError(
                "Cannot promote to FLIGHT_QUALIFIED without verified STEP/NGC release artifacts."
            )

        final_laws = cur.empirical_laws if cur.is_locked else _fetch_active_symbolic_laws(conn)
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        combined_notes = (
            f"{cur.review_notes}\n[{target.value} | {reviewer}] {review_notes}".strip()
            if review_notes
            else cur.review_notes
        )
        manifest_sha = _compute_manifest_sha256(
            release_id=cur.release_id,
            run_id=cur.run_id,
            revision_tag=cur.revision_tag,
            calibration_version=run_rec.calibration_version,
            artifacts=final_artifacts,
            empirical_laws=final_laws,
        )
        promoted = DesignReleaseRecord(
            release_id=cur.release_id,
            run_id=cur.run_id,
            revision_tag=cur.revision_tag,
            release_state=target,
            parent_release_id=cur.parent_release_id,
            reviewer_name=reviewer,
            review_notes=combined_notes,
            created_at_utc=cur.created_at_utc,
            promoted_at_utc=now_iso,
            artifacts=final_artifacts,
            empirical_laws=final_laws,
            manifest_sha256=manifest_sha,
            lockfile_path=cur.lockfile_path,
            is_locked=True,
        )
        with conn:
            conn.execute(
                """
                UPDATE design_releases
                SET release_state = ?, reviewer_name = ?, review_notes = ?,
                    promoted_at_utc = ?, artifacts_json = ?, empirical_laws_json = ?,
                    manifest_sha256 = ?, is_locked = 1
                WHERE release_id = ?
                """,
                (
                    promoted.release_state.value,
                    promoted.reviewer_name,
                    promoted.review_notes,
                    promoted.promoted_at_utc,
                    json.dumps([a.to_dict() for a in promoted.artifacts]),
                    json.dumps([law.to_dict() for law in promoted.empirical_laws]),
                    promoted.manifest_sha256,
                    promoted.release_id,
                ),
            )
    finally:
        conn.close()

    _write_lockfile(promoted, calibration_version=run_rec.calibration_version)
    return promoted


def get_design_release(
    release_id_or_tag: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> DesignReleaseRecord | None:
    """Fetch a single release record by ``release_id`` or ``revision_tag``."""
    conn = _connect_vault(db_path)
    try:
        row = _lookup_release_row(conn, release_id_or_tag)
        return _row_to_release_record(row) if row is not None else None
    finally:
        conn.close()


def list_design_releases(
    *,
    run_id: str | None = None,
    db_path: str | os.PathLike[str] | None = None,
) -> list[DesignReleaseRecord]:
    """List tagged releases newest-first (optionally filtered to one ``run_id``)."""
    conn = _connect_vault(db_path)
    try:
        if run_id is not None:
            rows = conn.execute(
                "SELECT * FROM design_releases WHERE run_id = ? ORDER BY created_at_utc DESC",
                (run_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM design_releases ORDER BY created_at_utc DESC"
            ).fetchall()
        return [_row_to_release_record(r) for r in rows]
    finally:
        conn.close()


def verify_release_lockfile(
    release_id_or_tag: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> LockfileVerificationResult:
    """Verify JSON lockfile manifest digest and all artifact SHA-256 checksums on disk."""
    rec = get_design_release(release_id_or_tag, db_path=db_path)
    if rec is None:
        raise KeyError(f"Release '{release_id_or_tag}' not found.")

    lockfile_exists = rec.lockfile_path.is_file()
    manifest_valid = False
    if lockfile_exists:
        try:
            doc = json.loads(rec.lockfile_path.read_text(encoding="utf-8"))
            manifest_valid = (
                str(doc.get("manifest_sha256", "")) == rec.manifest_sha256
                and str(doc.get("release_state", "")) == rec.release_state.value
            )
        except json.JSONDecodeError:
            manifest_valid = False

    verified: list[str] = []
    mismatched: list[str] = []
    missing: list[str] = []
    for art in rec.artifacts:
        p = Path(art.absolute_path)
        if not p.is_file():
            missing.append(art.filename)
            continue
        actual_sha = compute_file_sha256(p)
        if actual_sha == art.sha256:
            verified.append(art.filename)
        else:
            mismatched.append(art.filename)

    all_ok = lockfile_exists and manifest_valid and not mismatched and not missing
    return LockfileVerificationResult(
        release_id=rec.release_id,
        revision_tag=rec.revision_tag,
        lockfile_exists=lockfile_exists,
        manifest_digest_valid=manifest_valid,
        all_checksums_valid=all_ok,
        verified_files=tuple(verified),
        mismatched_files=tuple(mismatched),
        missing_files=tuple(missing),
    )


# --------------------------------------------------------------------------- #
# Causal, Margin & Loss-Budget Delta Analyzer
# --------------------------------------------------------------------------- #
def build_motor_sdf_from_run(
    record: DesignRunRecord,
    *,
    voxel_size_mm: float = 0.85,
) -> SparseField:  # type: ignore[valid-type]
    """Construct an axisymmetric motor casing + de Laval nozzle ``SparseField`` from a run."""
    if SparseField is None:
        raise RuntimeError("polecat_core SDF kernel is not built; run maturin develop --release.")
    gp = record.geometry_params
    r_in = max(0.005, float(gp.get("r_inner_m", 0.025)))
    r_out = max(r_in + 0.0015, float(gp.get("r_outer_m", r_in + 0.004)))
    wall_t = max(0.0015, r_out - r_in)
    c_len = max(0.04, float(gp.get("casing_length_m", 0.22)))
    r_th = max(0.0025, min(0.85 * r_in, 0.5 * float(gp.get("throat_diameter_m", 0.012))))
    r_ex = max(r_th + 0.002, min(r_out, 0.5 * float(gp.get("exit_diameter_m", 0.032))))

    noz_len = max(0.025, 1.8 * r_in)
    z_list = [
        -0.5 * c_len,
        0.5 * c_len - noz_len,
        0.5 * c_len - 0.55 * noz_len,
        0.5 * c_len - 0.35 * noz_len,
        0.5 * c_len,
    ]
    r_list = [r_in, r_in, 0.65 * (r_in + r_th), r_th, r_ex]
    node = build_revolved_nozzle_sdf(
        z_list,
        r_list,
        wall_thickness_m=wall_t,
        interpolation="cubic",
        axis_is_x=False,
    )
    return SparseField.from_sdf(node, voxel_size_mm=voxel_size_mm, padding_voxels=4.0)


@dataclass(frozen=True, slots=True)
class _RunTelemetrySnapshot:
    dry_mass_kg: float
    prop_mass_kg: float
    total_impulse_Ns: float
    isp_s: float
    apogee_m: float
    fos_structural: float
    fos_thermal: float
    chugging_phase_margin_deg: float
    perfection_index_pct: float
    release_tag: str | None


def _estimate_single_stage_apogee_m(
    dry_motor_kg: float,
    prop_mass_kg: float,
    total_impulse_Ns: float,
    burn_time_s: float,
    outer_diam_m: float,
) -> float:
    """Analytical ballistic launch + vertical drag apogee estimator [m] for delta tracking."""
    airframe_kg = max(1.2, 2.2 * outer_diam_m * 10.0)
    m_wet = dry_motor_kg + prop_mass_kg + airframe_kg
    m_bo = dry_motor_kg + airframe_kg
    m_avg = max(1.0, 0.5 * (m_wet + m_bo))
    tb = max(0.2, burn_time_s)
    f_avg = total_impulse_Ns / tb
    if f_avg <= m_avg * STANDARD_GRAVITY_M_S2:
        return 0.0

    # Impulse-momentum velocity at burnout including gravity & aerodynamic drag loss
    area_ref = math.pi * (0.5 * outer_diam_m) ** 2
    cd = 0.45
    v_bo_vac = max(0.0, (total_impulse_Ns / m_avg) - STANDARD_GRAVITY_M_S2 * tb)
    k_drag = (0.5 * 1.15 * cd * area_ref) / max(1.0, m_bo)
    v_bo = v_bo_vac / (1.0 + 0.5 * k_drag * v_bo_vac * tb)
    z_burn = 0.5 * (v_bo / tb) * tb * tb
    v_t2 = STANDARD_GRAVITY_M_S2 / max(1.0e-7, k_drag)
    z_coast = (v_t2 / (2.0 * STANDARD_GRAVITY_M_S2)) * math.log(1.0 + (v_bo * v_bo) / v_t2)
    return max(0.0, z_burn + z_coast)


def _extract_telemetry_snapshot(
    conn: sqlite3.Connection,
    rec: DesignRunRecord,
    *,
    propellant_db_path: str | os.PathLike[str] | None,
) -> _RunTelemetrySnapshot:
    sm = rec.solved_metrics
    gp = rec.geometry_params
    req: DesignRequirements = rec.requirements

    cas_mat = get_material_props(
        req.casing_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=propellant_db_path
    )
    noz_mat = get_material_props(
        req.nozzle_material_id, DEFAULT_CASING_WALL_TEMP_K, db_path=propellant_db_path
    )

    dry_kg = float(sm.get("dry_mass_kg", 0.0))
    if dry_kg <= 0.0:
        r_in_est = max(0.005, float(gp.get("r_inner_m", 0.025)))
        t_wall_est = max(5.0e-4, float(gp.get("wall_thickness_m", 0.003)))
        c_len_est = max(0.04, float(gp.get("casing_length_m", 0.22)))
        noz_vol = 1.8 * r_in_est * math.pi * (r_in_est**2 - (0.5 * r_in_est) ** 2) * 0.45
        dry_kg = (
            math.pi
            * ((r_in_est + t_wall_est) ** 2 - r_in_est**2)
            * c_len_est
            * cas_mat.density_kg_m3
            + noz_vol * noz_mat.density_kg_m3
            + 0.06
        )

    prop_kg = float(sm.get("propellant_mass_kg", 0.0))
    it_ns = float(sm.get("total_impulse_Ns", req.target_total_impulse_Ns))
    if "specific_impulse_s" in sm:
        isp_s = float(sm["specific_impulse_s"])
    elif prop_kg > 1.0e-6:
        isp_s = it_ns / (prop_kg * STANDARD_GRAVITY_M_S2)
    else:
        prop = get_propellant_props(req.propellant_id, db_path=propellant_db_path)
        a_e_at = max(1.5, float(gp.get("A_e_over_A_t", 6.0)))
        cf_est = 1.22 + 0.085 * math.log(a_e_at)
        isp_s = (prop.c_star_delivered_m_s * cf_est) / STANDARD_GRAVITY_M_S2
    if prop_kg <= 0.0:
        prop_kg = it_ns / max(100.0, isp_s * STANDARD_GRAVITY_M_S2)

    if "apogee_m" in sm:
        apogee_m = float(sm["apogee_m"])
    else:
        apogee_m = _estimate_single_stage_apogee_m(
            dry_kg, prop_kg, it_ns, req.burn_time_s, req.max_outer_diameter_m
        )
    peak_vm = float(sm.get("peak_von_mises_stress_Pa", sm.get("barlow_hoop_stress_Pa", 0.0)))
    if peak_vm > 1.0:
        fos_struct = cas_mat.yield_strength_Pa / peak_vm
    else:
        fos_struct = (1.0 + float(sm.get("safety_margin", 0.0))) * req.safety_factor

    fos_thermal = 1.0 + float(sm.get("thermal_soak_margin", rec.thermal_soak_margin))

    # Optional chugging & causal diagnostics rows linked by run_id
    chug_pm = 42.0
    if _table_exists(conn, "combustion_stability_runs"):
        crow = conn.execute(
            """
            SELECT chugging_phase_margin_deg
            FROM combustion_stability_runs
            WHERE run_id = ?
            ORDER BY created_at_utc DESC LIMIT 1
            """,
            (rec.run_id,),
        ).fetchone()
        if crow is not None:
            chug_pm = float(crow["chugging_phase_margin_deg"])
    else:
        kn_val = float(sm.get("K_n_max", 180.0))
        chug_pm = max(5.0, min(85.0, 52.0 - 0.05 * max(0.0, kn_val - 150.0)))

    # Perfection index [%]
    perfection_pct = 0.0
    if _table_exists(conn, "causal_diagnostics_runs"):
        drow = conn.execute(
            """
            SELECT overall_perfection_pct, report_json
            FROM causal_diagnostics_runs
            WHERE run_id = ?
            ORDER BY created_at_utc DESC LIMIT 1
            """,
            (rec.run_id,),
        ).fetchone()
        if drow is not None:
            perfection_pct = float(drow["overall_perfection_pct"])
    if perfection_pct <= 0.0:
        prop = get_propellant_props(req.propellant_id, db_path=propellant_db_path)
        isp_ideal = (prop.c_star_ideal_m_s * 1.48) / STANDARD_GRAVITY_M_S2
        isp_eff = min(1.0, isp_s / max(1.0, isp_ideal))
        r_in = max(0.005, float(gp.get("r_inner_m", 0.025)))
        t_wall = max(1.0e-4, float(gp.get("wall_thickness_m", 0.003)))
        c_len = max(0.02, float(gp.get("casing_length_m", 0.2)))
        p_max = float(sm.get("peak_Pc_Pa", req.design_chamber_pressure_Pa))
        t_ideal = max(2.0e-4, (p_max * r_in * req.safety_factor) / cas_mat.yield_strength_Pa)
        m_ideal_casing = 2.0 * math.pi * r_in * t_ideal * c_len * cas_mat.density_kg_m3
        m_actual_casing = math.pi * ((r_in + t_wall) ** 2 - r_in**2) * c_len * cas_mat.density_kg_m3
        mass_eff = min(1.0, (m_ideal_casing + 0.02) / max(0.02, m_actual_casing + 0.02))
        perfection_pct = max(0.0, min(100.0, 50.0 * (isp_eff + mass_eff)))

    rel_row = conn.execute(
        """
        SELECT revision_tag
        FROM design_releases
        WHERE run_id = ?
        ORDER BY is_locked DESC, created_at_utc DESC LIMIT 1
        """,
        (rec.run_id,),
    ).fetchone()
    rel_tag = str(rel_row["revision_tag"]) if rel_row is not None else None

    return _RunTelemetrySnapshot(
        dry_mass_kg=dry_kg,
        prop_mass_kg=prop_kg,
        total_impulse_Ns=it_ns,
        isp_s=isp_s,
        apogee_m=apogee_m,
        fos_structural=fos_struct,
        fos_thermal=fos_thermal,
        chugging_phase_margin_deg=chug_pm,
        perfection_index_pct=perfection_pct,
        release_tag=rel_tag,
    )


def _num_delta_item(
    category: Literal["Governing Input", "Empirical Law", "Subsystem Margin", "Mass & Impulse"],
    name: str,
    unit: str,
    val_a: float,
    val_b: float,
    *,
    higher_is_better: bool | None,
    precision: int = 3,
    tol: float = 1.0e-6,
) -> RevisionDeltaItem:
    diff = val_b - val_a
    pct = (100.0 * diff / abs(val_a)) if abs(val_a) > 1.0e-9 else None
    if abs(diff) <= tol:
        assess: DeltaAssessment = "NEUTRAL"
    elif higher_is_better is None:
        assess = "CHANGED"
    elif (diff > 0.0 and higher_is_better) or (diff < 0.0 and not higher_is_better):
        assess = "IMPROVED"
    else:
        assess = "DEGRADED"
    fmt = f"{{:.{precision}f}}"
    return RevisionDeltaItem(
        category=category,
        name=name,
        unit=unit,
        value_a=fmt.format(val_a),
        value_b=fmt.format(val_b),
        delta=f"{diff:+.{precision}f}",
        pct_change=pct,
        assessment=assess,
    )


def compare_design_revisions(
    run_id_a: str,
    run_id_b: str,
    *,
    db_path: str | os.PathLike[str] | None = None,
    field_a: SparseField | None = None,  # type: ignore[valid-type]
    field_b: SparseField | None = None,  # type: ignore[valid-type]
    compute_spatial_diff: bool = False,
    voxel_size_mm: float = 0.85,
    tolerance_mm: float = 0.05,
    export_diff_glb_path: str | os.PathLike[str] | None = None,
    persist_audit: bool = True,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> RevisionDiffReport:
    """Compare two engine revisions across inputs, empirical laws, margins, budgets, & 3D SDF."""
    rec_a = get_design_run(run_id_a, db_path=db_path)
    if rec_a is None:
        raise KeyError(f"Revision A run '{run_id_a}' not found in polecat_memory.db.")
    rec_b = get_design_run(run_id_b, db_path=db_path)
    if rec_b is None:
        raise KeyError(f"Revision B run '{run_id_b}' not found in polecat_memory.db.")

    conn = _connect_vault(db_path)
    try:
        snap_a = _extract_telemetry_snapshot(conn, rec_a, propellant_db_path=propellant_db_path)
        snap_b = _extract_telemetry_snapshot(conn, rec_b, propellant_db_path=propellant_db_path)
        active_laws = _fetch_active_symbolic_laws(conn)

        req_a, req_b = rec_a.requirements, rec_b.requirements
        gp_a, gp_b = rec_a.geometry_params, rec_b.geometry_params

        input_items: list[RevisionDeltaItem] = [
            _num_delta_item(
                "Governing Input",
                "Target Avg Thrust",
                "N",
                req_a.target_avg_thrust_N,
                req_b.target_avg_thrust_N,
                higher_is_better=None,
                precision=1,
            ),
            _num_delta_item(
                "Governing Input",
                "Design Chamber Pressure",
                "MPa",
                req_a.design_chamber_pressure_Pa * 1e-6,
                req_b.design_chamber_pressure_Pa * 1e-6,
                higher_is_better=None,
                precision=2,
            ),
            _num_delta_item(
                "Governing Input",
                "Burn Time",
                "s",
                req_a.burn_time_s,
                req_b.burn_time_s,
                higher_is_better=None,
                precision=2,
            ),
            _num_delta_item(
                "Governing Input",
                "Casing Wall Thickness",
                "mm",
                float(gp_a.get("wall_thickness_m", 0.0)) * 1e3,
                float(gp_b.get("wall_thickness_m", 0.0)) * 1e3,
                higher_is_better=None,
                precision=2,
            ),
            RevisionDeltaItem(
                category="Governing Input",
                name="Materials / Propellant",
                unit="-",
                value_a=f"{req_a.propellant_id.value} / {req_a.casing_material_id.value}",
                value_b=f"{req_b.propellant_id.value} / {req_b.casing_material_id.value}",
                delta="Same"
                if (
                    req_a.propellant_id == req_b.propellant_id
                    and req_a.casing_material_id == req_b.casing_material_id
                )
                else "Material/Prop Changed",
                pct_change=None,
                assessment="NEUTRAL"
                if (
                    req_a.propellant_id == req_b.propellant_id
                    and req_a.casing_material_id == req_b.casing_material_id
                )
                else "CHANGED",
            ),
            RevisionDeltaItem(
                category="Empirical Law",
                name="Calibration / Empirical Version",
                unit="-",
                value_a=rec_a.calibration_version,
                value_b=rec_b.calibration_version,
                delta="Unchanged"
                if rec_a.calibration_version == rec_b.calibration_version
                else f"{rec_a.calibration_version} -> {rec_b.calibration_version}",
                pct_change=None,
                assessment="NEUTRAL"
                if rec_a.calibration_version == rec_b.calibration_version
                else "CHANGED",
            ),
        ]

        law_changes: list[str] = []
        if rec_a.calibration_version != rec_b.calibration_version:
            law_changes.append(
                f"Calibration version shifted: {rec_a.calibration_version} -> "
                f"{rec_b.calibration_version}"
            )
        for law in active_laws:
            law_changes.append(
                f"Active law [{law.target_symbol}] {law.law_name}: {law.sympy_expr} "
                f"(R^2={law.r_squared:.3f}, n={law.sample_count})"
            )

        margin_items: list[RevisionDeltaItem] = [
            _num_delta_item(
                "Subsystem Margin",
                "FoS_structural",
                "-",
                snap_a.fos_structural,
                snap_b.fos_structural,
                higher_is_better=True,
                precision=3,
            ),
            _num_delta_item(
                "Subsystem Margin",
                "FoS_thermal",
                "-",
                snap_a.fos_thermal,
                snap_b.fos_thermal,
                higher_is_better=True,
                precision=3,
            ),
            _num_delta_item(
                "Subsystem Margin",
                "Chugging Phase Margin",
                "deg",
                snap_a.chugging_phase_margin_deg,
                snap_b.chugging_phase_margin_deg,
                higher_is_better=True,
                precision=2,
            ),
            _num_delta_item(
                "Subsystem Margin",
                "Perfection Index",
                "%",
                snap_a.perfection_index_pct,
                snap_b.perfection_index_pct,
                higher_is_better=True,
                precision=2,
            ),
        ]

        d_dry_g = (snap_b.dry_mass_kg - snap_a.dry_mass_kg) * 1000.0
        d_isp_s = snap_b.isp_s - snap_a.isp_s
        d_apogee_m = snap_b.apogee_m - snap_a.apogee_m
        d_fos_struct = snap_b.fos_structural - snap_a.fos_structural
        d_fos_therm = snap_b.fos_thermal - snap_a.fos_thermal
        d_chug_pm = snap_b.chugging_phase_margin_deg - snap_a.chugging_phase_margin_deg
        d_perf = snap_b.perfection_index_pct - snap_a.perfection_index_pct

        budget_items: list[RevisionDeltaItem] = [
            _num_delta_item(
                "Mass & Impulse",
                "Dry Mass",
                "g",
                snap_a.dry_mass_kg * 1000.0,
                snap_b.dry_mass_kg * 1000.0,
                higher_is_better=False,
                precision=1,
            ),
            _num_delta_item(
                "Mass & Impulse",
                "Delivered Specific Impulse (Isp)",
                "s",
                snap_a.isp_s,
                snap_b.isp_s,
                higher_is_better=True,
                precision=2,
            ),
            _num_delta_item(
                "Mass & Impulse",
                "Total Impulse",
                "N*s",
                snap_a.total_impulse_Ns,
                snap_b.total_impulse_Ns,
                higher_is_better=True,
                precision=1,
            ),
            _num_delta_item(
                "Mass & Impulse",
                "Predicted Single-Stage Apogee",
                "m",
                snap_a.apogee_m,
                snap_b.apogee_m,
                higher_is_better=True,
                precision=1,
            ),
        ]

        # 3D Spatial SDF diff (provided fields or synthesized from persisted geometry_params)
        spatial_summary: SpatialDiffSummary | None = None
        raw_diff: SdfDiffReportProtocol | None = None
        glb_out: Path | None = None
        if (field_a is not None and field_b is not None) or compute_spatial_diff:
            fa = (
                field_a
                if field_a is not None
                else build_motor_sdf_from_run(rec_a, voxel_size_mm=voxel_size_mm)
            )
            fb = (
                field_b
                if field_b is not None
                else build_motor_sdf_from_run(rec_b, voxel_size_mm=voxel_size_mm)
            )
            raw_diff = diff_sparse_fields(fa, fb, tolerance_mm=tolerance_mm)
            spatial_summary = SpatialDiffSummary(
                max_added_material_mm=float(raw_diff.max_added_material_mm),
                max_removed_material_mm=float(raw_diff.max_removed_material_mm),
                rms_surface_deviation_mm=float(raw_diff.rms_surface_deviation_mm),
                mean_signed_deviation_mm=float(raw_diff.mean_signed_deviation_mm),
                volume_a_cm3=float(raw_diff.volume_a_cm3),
                volume_b_cm3=float(raw_diff.volume_b_cm3),
                volume_delta_cm3=float(raw_diff.volume_delta_cm3),
                unchanged_area_pct=float(raw_diff.unchanged_area_pct),
                added_area_pct=float(raw_diff.added_area_pct),
                removed_area_pct=float(raw_diff.removed_area_pct),
                vertex_count=int(raw_diff.vertex_count),
                triangle_count=int(raw_diff.triangle_count),
                elapsed_ms=float(raw_diff.elapsed_ms),
            )
            if export_diff_glb_path is not None:
                glb_out = Path(export_diff_glb_path)
                glb_out.parent.mkdir(parents=True, exist_ok=True)
                raw_diff.export_glb(glb_out)

        narrative_parts = [
            f"Revision {run_id_a[:8]} -> {run_id_b[:8]}: "
            f"delta_dry_mass={d_dry_g:+.1f} g, delta_Isp={d_isp_s:+.2f} s, "
            f"delta_apogee={d_apogee_m:+.1f} m.",
            f"Margins: dFoS_struct={d_fos_struct:+.3f}, dFoS_therm={d_fos_therm:+.3f}, "
            f"dChugPM={d_chug_pm:+.2f} deg, dPerfection={d_perf:+.2f}%.",
        ]
        if spatial_summary is not None:
            narrative_parts.append(
                f"3D SDF Diff: +{spatial_summary.max_added_material_mm:.2f} mm added / "
                f"-{spatial_summary.max_removed_material_mm:.2f} mm removed "
                f"(RMS={spatial_summary.rms_surface_deviation_mm:.3f} mm, "
                f"dVol={spatial_summary.volume_delta_cm3:+.2f} cm^3)."
            )
        narrative = " ".join(narrative_parts)

        diff_id = f"diff_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        report = RevisionDiffReport(
            diff_id=diff_id,
            run_id_a=run_id_a,
            run_id_b=run_id_b,
            created_at_utc=now_iso,
            release_tag_a=snap_a.release_tag,
            release_tag_b=snap_b.release_tag,
            input_deltas=tuple(input_items),
            margin_deltas=tuple(margin_items),
            budget_deltas=tuple(budget_items),
            empirical_law_changes=tuple(law_changes),
            delta_dry_mass_g=d_dry_g,
            delta_Isp_s=d_isp_s,
            delta_apogee_m=d_apogee_m,
            delta_fos_structural=d_fos_struct,
            delta_fos_thermal=d_fos_therm,
            delta_chugging_phase_margin_deg=d_chug_pm,
            delta_perfection_index_pct=d_perf,
            spatial_diff=spatial_summary,
            diff_glb_path=glb_out,
            causal_narrative=narrative,
            raw_sdf_diff=raw_diff,
        )

        if persist_audit:
            audit_payload: Mapping[str, object] = {
                "diff_id": diff_id,
                "delta_dry_mass_g": d_dry_g,
                "delta_Isp_s": d_isp_s,
                "delta_apogee_m": d_apogee_m,
                "delta_fos_structural": d_fos_struct,
                "delta_fos_thermal": d_fos_therm,
                "delta_chugging_phase_margin_deg": d_chug_pm,
                "delta_perfection_index_pct": d_perf,
                "empirical_law_changes": list(law_changes),
                "causal_narrative": narrative,
            }
            with conn:
                conn.execute(
                    """
                    INSERT INTO revision_diff_audits (
                        diff_id, run_id_a, run_id_b, created_at_utc,
                        delta_dry_mass_g, delta_isp_s, delta_apogee_m, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        diff_id,
                        run_id_a,
                        run_id_b,
                        now_iso,
                        d_dry_g,
                        d_isp_s,
                        d_apogee_m,
                        json.dumps(audit_payload),
                    ),
                )
        return report
    finally:
        conn.close()
