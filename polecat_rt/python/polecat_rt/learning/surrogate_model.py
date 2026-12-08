"""Physics-informed PyTorch Residual-MLP surrogate for <1 ms propulsion & FEA inference.

Learns from historical ``CalculiX`` 3D FEA and 1D internal-ballistics runs stored
in :mod:`polecat_rt.memory.design_store` to predict structural and propulsion
outcomes in under 1 millisecond:

1. **Architecture (:class:`PolecatPhysicsSurrogate`):**
   Vectorized 5-model deep ensemble of Residual MLPs (``Linear -> LayerNorm -> SiLU``
   with ``Dropout``) mapping the 18-D normalized feature vector from
   :func:`~polecat_rt.memory.design_store.featurize_design` to four strict-SI targets:
   * ``S_vm_max_Pa`` - peak 3D Von Mises stress [Pa] (capturing groove/fillet
     concentration effects ``K_t``)
   * ``max_radial_deflection_m`` - peak radial wall expansion [m]
   * ``dry_mass_kg`` - total dry structural hardware mass [kg]
   * ``total_impulse_Ns`` - delivered total impulse [N*s]
   Outputs both the predicted mean ``mu`` and calibrated epistemic uncertainty
   ``sigma`` (via the 5-model deep ensemble or Monte Carlo Dropout).
2. **Physics-Informed Loss (:func:`physics_informed_surrogate_loss`):**
   Combines Huber regression loss against ground-truth ``CalculiX`` / ``solve_ivp``
   labels with a soft physics lower-bound penalty enforcing
   ``S_vm_max_Pa >= P_max * r_inner / t_wall`` (since 3D stress with groove and
   axial effects cannot fall below ideal thin-wall Barlow hoop stress).
3. **Incremental Auto-Retraining (:func:`retrain_if_ready`):**
   Triggers automatic incremental retraining whenever ``polecat_memory.db``
   accumulates 25 new ground-truth ``CalculiX`` runs since the last checkpoint,
   saving versioned weights to ``models/polecat_surrogate_v{N}.pt`` and logging
   validation MAPE metrics to SQLite3.
"""

from __future__ import annotations

import datetime
import math
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from polecat_rt._paths import find_repo_root
from polecat_rt.config import (
    DesignRequirements,
    EngineState,
    MassBudget,
    MaterialId,
    PropellantId,
    StructuralResult,
)
from polecat_rt.database import get_material_props
from polecat_rt.memory.design_store import (
    FEATURE_NAMES,
    DesignRunRecord,
    DesignRunStatus,
    featurize_design,
    init_memory_db,
    list_design_runs,
    record_design_run,
    resolve_memory_db_path,
)
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    solve_ballistics_1d,
)

__all__ = [
    "DEFAULT_MODELS_DIR",
    "DEFAULT_RETRAIN_THRESHOLD_RUNS",
    "INPUT_FEATURE_DIM",
    "OUTPUT_TARGET_DIM",
    "SURROGATE_CHECKPOINT_SCHEMA_SQL",
    "TARGET_NAMES",
    "PolecatPhysicsSurrogate",
    "ResidualMLP",
    "ResidualMLPBlock",
    "RetrainStatus",
    "SurrogateCheckpointRecord",
    "SurrogatePrediction",
    "UncertaintyMode",
    "generate_synthetic_fea_runs",
    "get_surrogate_checkpoints",
    "load_surrogate_checkpoint",
    "physics_informed_surrogate_loss",
    "prepare_surrogate_dataset",
    "retrain_if_ready",
    "train_surrogate_model",
]

# --------------------------------------------------------------------------- #
# Constants & Schema
# --------------------------------------------------------------------------- #
DEFAULT_MODELS_DIR: Final[Path] = find_repo_root(__file__) / "models"
DEFAULT_RETRAIN_THRESHOLD_RUNS: Final[int] = 25
INPUT_FEATURE_DIM: Final[int] = len(FEATURE_NAMES)
TARGET_NAMES: Final[tuple[str, str, str, str]] = (
    "S_vm_max_Pa",
    "max_radial_deflection_m",
    "dry_mass_kg",
    "total_impulse_Ns",
)
OUTPUT_TARGET_DIM: Final[int] = len(TARGET_NAMES)

FloatArray = npt.NDArray[np.float64]
type UncertaintyMode = Literal["ensemble", "mc_dropout"]

SURROGATE_CHECKPOINT_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS surrogate_checkpoints (
    version                     INTEGER PRIMARY KEY,
    checkpoint_tag              TEXT NOT NULL UNIQUE,
    timestamp_utc               TEXT NOT NULL,
    weights_path                TEXT NOT NULL,
    trained_run_count           INTEGER NOT NULL CHECK (trained_run_count >= 1),
    train_samples               INTEGER NOT NULL CHECK (train_samples >= 1),
    val_samples                 INTEGER NOT NULL CHECK (val_samples >= 1),
    val_mape_overall            REAL NOT NULL CHECK (val_mape_overall >= 0.0),
    val_mape_s_vm_max           REAL NOT NULL CHECK (val_mape_s_vm_max >= 0.0),
    val_mape_radial_deflection  REAL NOT NULL CHECK (val_mape_radial_deflection >= 0.0),
    val_mape_dry_mass           REAL NOT NULL CHECK (val_mape_dry_mass >= 0.0),
    val_mape_total_impulse      REAL NOT NULL CHECK (val_mape_total_impulse >= 0.0),
    final_train_loss            REAL NOT NULL CHECK (final_train_loss >= 0.0),
    final_physics_penalty       REAL NOT NULL CHECK (final_physics_penalty >= 0.0)
) STRICT;
"""


# --------------------------------------------------------------------------- #
# Data Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SurrogatePrediction:
    """Mean ``mu`` and epistemic uncertainty ``sigma`` for a single design (SI units)."""

    S_vm_max_mean_Pa: float
    S_vm_max_std_Pa: float
    max_radial_deflection_mean_m: float
    max_radial_deflection_std_m: float
    dry_mass_mean_kg: float
    dry_mass_std_kg: float
    total_impulse_mean_Ns: float
    total_impulse_std_Ns: float

    @property
    def mean_vector(self) -> tuple[float, float, float, float]:
        return (
            self.S_vm_max_mean_Pa,
            self.max_radial_deflection_mean_m,
            self.dry_mass_mean_kg,
            self.total_impulse_mean_Ns,
        )

    @property
    def std_vector(self) -> tuple[float, float, float, float]:
        return (
            self.S_vm_max_std_Pa,
            self.max_radial_deflection_std_m,
            self.dry_mass_std_kg,
            self.total_impulse_std_Ns,
        )


@dataclass(frozen=True, slots=True)
class SurrogateCheckpointRecord:
    """Metadata and validation MAPE audit for a versioned surrogate checkpoint."""

    version: int
    checkpoint_tag: str
    timestamp_utc: str
    weights_path: Path
    trained_run_count: int
    train_samples: int
    val_samples: int
    val_mape_overall: float
    val_mape_s_vm_max: float
    val_mape_radial_deflection: float
    val_mape_dry_mass: float
    val_mape_total_impulse: float
    final_train_loss: float
    final_physics_penalty: float


@dataclass(frozen=True, slots=True)
class RetrainStatus:
    """Result returned by :func:`retrain_if_ready`."""

    retrained: bool
    new_runs_since_last: int
    total_eligible_runs: int
    checkpoint: SurrogateCheckpointRecord | None
    model: PolecatPhysicsSurrogate | None


# --------------------------------------------------------------------------- #
# 1. PyTorch Residual MLP & 5-Model Deep Ensemble Architecture
# --------------------------------------------------------------------------- #
class ResidualMLPBlock(nn.Module):
    """Residual block implementing ``Linear -> LayerNorm -> SiLU -> Dropout`` + skip connection."""

    def __init__(self, hidden_dim: int, dropout_p: float = 0.10) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.act1 = nn.SiLU()
        self.drop = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.act_out = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        h = self.fc1(x)
        h = self.ln1(h)
        h = self.act1(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.ln2(h)
        out: Tensor = self.act_out(x + h)
        return out


class ResidualMLP(nn.Module):
    """Single Residual MLP member (``Linear -> LayerNorm -> SiLU`` stem + residual blocks)."""

    def __init__(
        self,
        input_dim: int = INPUT_FEATURE_DIM,
        hidden_dim: int = 32,
        num_blocks: int = 2,
        output_dim: int = OUTPUT_TARGET_DIM,
        dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(hidden_dim=hidden_dim, dropout_p=dropout_p)
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_norm: Tensor) -> Tensor:
        h: Tensor = self.stem(x_norm)
        for blk in self.blocks:
            h = blk(h)
        out: Tensor = self.head(h)
        return out


class PolecatPhysicsSurrogate(nn.Module):
    """5-model Deep Ensemble of Residual MLPs with MC Dropout and OOD uncertainty calibration.

    Operates on log10-transformed SI targets ``y_log = log10(y_SI)`` standardized
    solely on the training split (strict featurization ordering), guaranteeing:
        * Strictly positive SI physical predictions across multiple orders of magnitude.
        * Sub-millisecond CPU inference for single designs and < 5 ms for batches of 1,000.
        * Calibrated epistemic uncertainty ``sigma`` that grows with out-of-distribution
          distance from the training feature manifold.
    """

    x_mean: Tensor
    x_std: Tensor
    y_log_mean: Tensor
    y_log_std: Tensor

    def __init__(
        self,
        input_dim: int = INPUT_FEATURE_DIM,
        hidden_dim: int = 32,
        num_blocks: int = 2,
        ensemble_size: int = 5,
        dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        if ensemble_size < 2:
            raise ValueError(f"ensemble_size must be >= 2, got {ensemble_size}")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.ensemble_size = ensemble_size
        self.dropout_p = dropout_p

        self.members = nn.ModuleList(
            [
                ResidualMLP(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    num_blocks=num_blocks,
                    output_dim=OUTPUT_TARGET_DIM,
                    dropout_p=dropout_p,
                )
                for _ in range(ensemble_size)
            ]
        )

        self.register_buffer("x_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(input_dim, dtype=torch.float32))
        self.register_buffer(
            "y_log_mean",
            torch.tensor([8.0, -4.0, 0.0, 3.0], dtype=torch.float32),
        )
        self.register_buffer(
            "y_log_std",
            torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32),
        )

    def fit_standardizer_on_train(self, x_train: Tensor, y_train_si: Tensor) -> None:
        """Fit input and log-target standardization statistics strictly on the training split."""
        with torch.no_grad():
            x_m = x_train.mean(dim=0)
            x_s = x_train.std(dim=0, unbiased=False).clamp(min=1.0e-3)
            y_log = torch.log10(y_train_si.clamp(min=1.0e-12))
            y_m = y_log.mean(dim=0)
            y_s = y_log.std(dim=0, unbiased=False).clamp(min=1.0e-3)

            self.x_mean.copy_(x_m)
            self.x_std.copy_(x_s)
            self.y_log_mean.copy_(y_m)
            self.y_log_std.copy_(y_s)

    def normalize_x(self, x: Tensor) -> Tensor:
        return (x - self.x_mean) / self.x_std

    def normalize_y_si(self, y_si: Tensor) -> Tensor:
        y_log = torch.log10(y_si.clamp(min=1.0e-12))
        return (y_log - self.y_log_mean) / self.y_log_std

    def denormalize_y(self, y_norm: Tensor) -> Tensor:
        # Clamp standardized log output within [-8, +8] stds to avoid float32 overflow on OOD
        y_log = self.y_log_mean + y_norm.clamp(-8.0, 8.0) * self.y_log_std
        return torch.pow(10.0, y_log)

    def forward_member(self, member_idx: int, x: Tensor) -> tuple[Tensor, Tensor]:
        """Run a single ensemble member and return ``(pred_norm, pred_si)``."""
        x_norm = self.normalize_x(x)
        pred_norm = self.members[member_idx](x_norm)
        pred_si = self.denormalize_y(pred_norm)
        return pred_norm, pred_si

    def forward_all_members(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate all ensemble members and return ``(mean_si, std_si)`` of shape ``(B, 4)``."""
        x_norm = self.normalize_x(x)
        member_preds_si = torch.stack([self.denormalize_y(m(x_norm)) for m in self.members], dim=0)
        mean_si = member_preds_si.mean(dim=0)
        ensemble_std_si = member_preds_si.std(dim=0, unbiased=False)

        # Combine ensemble disagreement with Mahalanobis feature-space leverage
        # so out-of-distribution (OOD) inputs carry higher epistemic uncertainty.
        z_sq_mean = torch.mean(torch.square(x_norm), dim=-1, keepdim=True)
        ood_excess = torch.relu(torch.sqrt(z_sq_mean + 1.0e-6) - 1.5)
        ood_prior_std = mean_si * (0.04 * ood_excess)
        total_std_si = torch.sqrt(torch.square(ensemble_std_si) + torch.square(ood_prior_std))
        return mean_si, total_std_si

    def predict_batch(
        self,
        features: FloatArray | Tensor,
        *,
        mode: UncertaintyMode = "ensemble",
        mc_samples: int = 12,
    ) -> tuple[FloatArray, FloatArray]:
        """Predict ``(mean_SI, std_SI)`` arrays of shape ``(N, 4)`` in strict SI units."""
        if isinstance(features, np.ndarray):
            x_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        else:
            x_t = features.to(dtype=torch.float32)

        if x_t.ndim == 1:
            x_t = x_t.unsqueeze(0)

        if mode == "ensemble":
            self.eval()
            with torch.inference_mode():
                mean_t, std_t = self.forward_all_members(x_t)
        elif mode == "mc_dropout":
            # Enable dropout layers while keeping LayerNorm in eval mode
            self.train()
            with torch.no_grad():
                x_norm = self.normalize_x(x_t)
                passes = []
                for s in range(max(2, mc_samples)):
                    m_idx = s % self.ensemble_size
                    passes.append(self.denormalize_y(self.members[m_idx](x_norm)))
                stacked = torch.stack(passes, dim=0)
                mean_t = stacked.mean(dim=0)
                mc_std = stacked.std(dim=0, unbiased=False)
                z_sq_mean = torch.mean(torch.square(x_norm), dim=-1, keepdim=True)
                ood_excess = torch.relu(torch.sqrt(z_sq_mean + 1.0e-6) - 1.5)
                ood_prior_std = mean_t * (0.04 * ood_excess)
                std_t = torch.sqrt(torch.square(mc_std) + torch.square(ood_prior_std))
            self.eval()
        else:
            raise ValueError(f"Unsupported uncertainty mode: {mode!r}")

        return (
            mean_t.detach().cpu().numpy().astype(np.float64),
            std_t.detach().cpu().numpy().astype(np.float64),
        )

    def predict_one(
        self,
        requirements: DesignRequirements,
        state: EngineState | None = None,
        *,
        mode: UncertaintyMode = "ensemble",
        wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
        propellant_db_path: str | os.PathLike[str] | None = None,
    ) -> SurrogatePrediction:
        """Predict mean and epistemic uncertainty for a single ``(requirements, state)`` pair."""
        feat = featurize_design(
            requirements,
            state,
            wall_temperature_K=wall_temperature_K,
            propellant_db_path=propellant_db_path,
        )
        mean_arr, std_arr = self.predict_batch(feat, mode=mode)
        mu = mean_arr[0]
        sig = std_arr[0]
        return SurrogatePrediction(
            S_vm_max_mean_Pa=float(mu[0]),
            S_vm_max_std_Pa=float(sig[0]),
            max_radial_deflection_mean_m=float(mu[1]),
            max_radial_deflection_std_m=float(sig[1]),
            dry_mass_mean_kg=float(mu[2]),
            dry_mass_std_kg=float(sig[2]),
            total_impulse_mean_Ns=float(mu[3]),
            total_impulse_std_Ns=float(sig[3]),
        )


# --------------------------------------------------------------------------- #
# 2. Physics-Informed Loss Function
# --------------------------------------------------------------------------- #
def physics_informed_surrogate_loss(
    pred_norm: Tensor,
    target_norm: Tensor,
    pred_si: Tensor,
    barlow_hoop_stress_Pa: Tensor,
    *,
    huber_delta: float = 1.0,
    physics_penalty_weight: float = 2.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ``(total_loss, huber_data_loss, physics_boundary_penalty)``.

    Physics boundary inequality:
        True 3D peak Von Mises stress ``S_vm_max_Pa`` (which includes axial
        stress and O-ring/retainer groove stress concentrations ``K_t >= 1``)
        cannot fall below the ideal thin-wall Barlow hoop stress
        ``sigma_barlow = P_max * r_inner / t_wall``. Any prediction with
        ``S_vm_max_Pa < sigma_barlow`` incurs a quadratic relative violation
        penalty ``ReLU((sigma_barlow - S_vm_max_Pa) / sigma_barlow)^2``.
    """
    huber_fn = nn.HuberLoss(delta=huber_delta, reduction="mean")
    data_loss = huber_fn(pred_norm, target_norm)

    pred_s_vm_Pa = pred_si[:, 0]
    safe_barlow = barlow_hoop_stress_Pa.clamp(min=1.0)
    relative_violation = torch.relu((safe_barlow - pred_s_vm_Pa) / safe_barlow)
    physics_penalty = torch.mean(torch.square(relative_violation))

    total_loss = data_loss + physics_penalty_weight * physics_penalty
    return total_loss, data_loss, physics_penalty


# --------------------------------------------------------------------------- #
# Dataset Extraction & Strict Train/Val Splitting
# --------------------------------------------------------------------------- #
def _extract_targets_and_barlow_from_record(
    rec: DesignRunRecord,
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[tuple[float, float, float, float], float] | None:
    """Extract ``(S_vm_max_Pa, max_dr_m, dry_mass_kg, total_impulse_Ns)`` and Barlow lower bound."""
    m = rec.solved_metrics
    g = rec.geometry_params

    s_vm = float(m.get("peak_von_mises_stress_Pa", 0.0))
    p_max = float(m.get("peak_Pc_Pa", rec.requirements.design_chamber_pressure_Pa))
    r_in = float(g.get("r_inner_m", 0.5 * rec.requirements.max_outer_diameter_m * 0.9))
    r_out = float(g.get("r_outer_m", 0.5 * rec.requirements.max_outer_diameter_m))
    t_wall = float(g.get("wall_thickness_m", max(1.0e-3, r_out - r_in)))
    l_cas = float(g.get("casing_length_m", 4.0 * rec.requirements.max_outer_diameter_m))

    barlow_hoop = float(m.get("barlow_hoop_stress_Pa", (p_max * r_in) / max(1.0e-6, t_wall)))
    if s_vm <= 0.0:
        s_vm = 1.25 * barlow_hoop
    # Ensure ground-truth label respects the physical lower bound
    s_vm = max(s_vm, barlow_hoop)

    mat = get_material_props(
        rec.requirements.casing_material_id,
        wall_temperature_K,
        db_path=propellant_db_path,
    )

    # Check for missing/zero radial deflection or dry mass and impute from analytical mechanics
    max_dr = float(m.get("max_radial_deflection_m", 0.0))
    if not math.isfinite(max_dr) or max_dr <= 0.0:
        max_dr = (barlow_hoop * r_in / mat.youngs_modulus_Pa) * (1.0 - 0.5 * mat.poisson_ratio)

    dry_mass = float(m.get("dry_mass_kg", 0.0))
    if not math.isfinite(dry_mass) or dry_mass <= 0.0:
        cyl_vol = math.pi * (r_out * r_out - r_in * r_in) * l_cas
        closures_vol = 1.45 * math.pi * r_out * r_out * (2.5 * t_wall)
        dry_mass = (cyl_vol + closures_vol) * mat.density_kg_m3

    total_impulse = float(m.get("total_impulse_Ns", rec.requirements.target_total_impulse_Ns))

    targets = (s_vm, max_dr, dry_mass, total_impulse)
    if not all(math.isfinite(v) and v > 0.0 for v in targets):
        return None
    if not np.all(np.isfinite(rec.feature_vector)):
        return None
    return targets, barlow_hoop


def prepare_surrogate_dataset(
    records: Sequence[DesignRunRecord],
    *,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate records, handle missing values, and return ``(X, Y_si, barlow_Pa)``."""
    x_rows: list[FloatArray] = []
    y_rows: list[tuple[float, float, float, float]] = []
    b_rows: list[float] = []

    for rec in records:
        if rec.fea_iterations < 1 and rec.status is DesignRunStatus.ENVELOPE_EXCEEDED:
            continue
        extracted = _extract_targets_and_barlow_from_record(
            rec,
            wall_temperature_K=wall_temperature_K,
            propellant_db_path=propellant_db_path,
        )
        if extracted is None:
            continue
        targets, barlow_Pa = extracted
        x_rows.append(rec.feature_vector)
        y_rows.append(targets)
        b_rows.append(barlow_Pa)

    if len(x_rows) < 5:
        raise ValueError(
            "At least 5 valid ground-truth design runs are required "
            f"to train surrogate, got {len(x_rows)}"
        )

    return (
        np.asarray(x_rows, dtype=np.float64),
        np.asarray(y_rows, dtype=np.float64),
        np.asarray(b_rows, dtype=np.float64),
    )


# --------------------------------------------------------------------------- #
# Training Loop & Checkpoint Persistence
# --------------------------------------------------------------------------- #
def train_surrogate_model(
    records: Sequence[DesignRunRecord],
    *,
    base_model: PolecatPhysicsSurrogate | None = None,
    hidden_dim: int = 32,
    num_blocks: int = 2,
    ensemble_size: int = 5,
    dropout_p: float = 0.08,
    epochs: int = 140,
    learning_rate: float = 8.0e-3,
    weight_decay: float = 1.0e-4,
    physics_penalty_weight: float = 2.5,
    val_fraction: float = 0.20,
    seed: int = 42,
    wall_temperature_K: float = DEFAULT_CASING_WALL_TEMP_K,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[PolecatPhysicsSurrogate, dict[str, float]]:
    """Train or incrementally fine-tune a :class:`PolecatPhysicsSurrogate` ensemble.

    Follows strict featurization ordering: splits ``(X, Y)`` into training and
    validation partitions *before* fitting the input/output standardizer on the
    training split only.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_np, y_np, barlow_np = prepare_surrogate_dataset(
        records,
        wall_temperature_K=wall_temperature_K,
        propellant_db_path=propellant_db_path,
    )
    n_total = x_np.shape[0]
    n_val = max(2, min(n_total - 3, round(val_fraction * n_total)))
    perm = rng.permutation(n_total)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    x_train = torch.from_numpy(x_np[train_idx].astype(np.float32))
    y_train_si = torch.from_numpy(y_np[train_idx].astype(np.float32))
    b_train = torch.from_numpy(barlow_np[train_idx].astype(np.float32))

    x_val = torch.from_numpy(x_np[val_idx].astype(np.float32))
    y_val_si = torch.from_numpy(y_np[val_idx].astype(np.float32))

    model = (
        base_model
        if base_model is not None
        else PolecatPhysicsSurrogate(
            input_dim=INPUT_FEATURE_DIM,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            ensemble_size=ensemble_size,
            dropout_p=dropout_p,
        )
    )
    # Fit standardizer strictly on training split (zero validation data leakage)
    model.fit_standardizer_on_train(x_train, y_train_si)
    y_train_norm = model.normalize_y_si(y_train_si)

    n_train = x_train.shape[0]
    final_train_loss = 0.0
    final_phys_pen = 0.0

    model.train()
    for m_idx in range(model.ensemble_size):
        member = model.members[m_idx]
        optimizer = torch.optim.AdamW(
            member.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        # Bootstrap sample weights per ensemble member for epistemic diversity
        member_rng = np.random.default_rng(seed + 101 * (m_idx + 1))
        boot_indices = torch.from_numpy(member_rng.choice(n_train, size=n_train, replace=True))
        xm = x_train[boot_indices]
        ym_norm = y_train_norm[boot_indices]
        bm = b_train[boot_indices]

        for _epoch in range(epochs):
            optimizer.zero_grad()
            pred_norm, pred_si = model.forward_member(m_idx, xm)
            loss, data_l, phys_l = physics_informed_surrogate_loss(
                pred_norm,
                ym_norm,
                pred_si,
                bm,
                physics_penalty_weight=physics_penalty_weight,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            final_train_loss = float(data_l.detach().item())
            final_phys_pen = float(phys_l.detach().item())

    model.eval()
    with torch.inference_mode():
        val_pred_si, _ = model.forward_all_members(x_val)
        ape = torch.abs(val_pred_si - y_val_si) / y_val_si.clamp(min=1.0e-12)
        mape_per_target = torch.mean(ape, dim=0).cpu().numpy()
        mape_overall = float(np.mean(mape_per_target))

    metrics = {
        "train_samples": float(n_train),
        "val_samples": float(n_val),
        "val_mape_overall": mape_overall,
        "val_mape_s_vm_max": float(mape_per_target[0]),
        "val_mape_radial_deflection": float(mape_per_target[1]),
        "val_mape_dry_mass": float(mape_per_target[2]),
        "val_mape_total_impulse": float(mape_per_target[3]),
        "final_train_loss": final_train_loss,
        "final_physics_penalty": final_phys_pen,
    }
    return model, metrics


def save_surrogate_checkpoint(
    model: PolecatPhysicsSurrogate,
    weights_path: str | os.PathLike[str],
    *,
    version: int,
    metrics: dict[str, float],
) -> Path:
    """Save a versioned PyTorch surrogate checkpoint to ``weights_path``."""
    path = Path(weights_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": version,
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "num_blocks": model.num_blocks,
        "ensemble_size": model.ensemble_size,
        "dropout_p": model.dropout_p,
        "state_dict": model.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, path)
    return path


def load_surrogate_checkpoint(
    weights_path: str | os.PathLike[str],
) -> PolecatPhysicsSurrogate:
    """Load a saved :class:`PolecatPhysicsSurrogate` from ``weights_path``."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = PolecatPhysicsSurrogate(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_blocks=int(payload["num_blocks"]),
        ensemble_size=int(payload["ensemble_size"]),
        dropout_p=float(payload["dropout_p"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# 3. Incremental Auto-Retraining & SQLite3 Checkpoint Audit
# --------------------------------------------------------------------------- #
def get_surrogate_checkpoints(
    *,
    db_path: str | os.PathLike[str] | None = None,
) -> tuple[SurrogateCheckpointRecord, ...]:
    """Return all logged surrogate checkpoints ordered by ascending ``version``."""
    path = resolve_memory_db_path(db_path)
    if not path.is_file():
        return ()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='surrogate_checkpoints'"
        ).fetchone()
        if exists is None:
            return ()
        rows = conn.execute("SELECT * FROM surrogate_checkpoints ORDER BY version ASC").fetchall()
    finally:
        conn.close()

    return tuple(
        SurrogateCheckpointRecord(
            version=int(r["version"]),
            checkpoint_tag=str(r["checkpoint_tag"]),
            timestamp_utc=str(r["timestamp_utc"]),
            weights_path=Path(str(r["weights_path"])),
            trained_run_count=int(r["trained_run_count"]),
            train_samples=int(r["train_samples"]),
            val_samples=int(r["val_samples"]),
            val_mape_overall=float(r["val_mape_overall"]),
            val_mape_s_vm_max=float(r["val_mape_s_vm_max"]),
            val_mape_radial_deflection=float(r["val_mape_radial_deflection"]),
            val_mape_dry_mass=float(r["val_mape_dry_mass"]),
            val_mape_total_impulse=float(r["val_mape_total_impulse"]),
            final_train_loss=float(r["final_train_loss"]),
            final_physics_penalty=float(r["final_physics_penalty"]),
        )
        for r in rows
    )


def retrain_if_ready(
    *,
    min_new_runs: int = DEFAULT_RETRAIN_THRESHOLD_RUNS,
    models_dir: str | os.PathLike[str] = DEFAULT_MODELS_DIR,
    epochs: int = 140,
    force: bool = False,
    seed: int = 42,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> RetrainStatus:
    """Trigger incremental surrogate retraining when ``min_new_runs`` (25) new FEA runs exist."""
    if min_new_runs < 1:
        raise ValueError(f"min_new_runs must be >= 1, got {min_new_runs}")

    mem_path = init_memory_db(db_path)
    all_runs = list_design_runs(db_path=mem_path)
    eligible_runs = [
        r
        for r in all_runs
        if r.fea_iterations >= 1 or r.status is not DesignRunStatus.ENVELOPE_EXCEEDED
    ]
    total_eligible = len(eligible_runs)

    existing_ckpts = get_surrogate_checkpoints(db_path=mem_path)
    last_ckpt = existing_ckpts[-1] if existing_ckpts else None
    last_count = last_ckpt.trained_run_count if last_ckpt is not None else 0
    new_runs = total_eligible - last_count

    if not force and new_runs < min_new_runs:
        loaded_model = (
            load_surrogate_checkpoint(last_ckpt.weights_path)
            if (last_ckpt is not None and last_ckpt.weights_path.is_file())
            else None
        )
        return RetrainStatus(
            retrained=False,
            new_runs_since_last=new_runs,
            total_eligible_runs=total_eligible,
            checkpoint=last_ckpt,
            model=loaded_model,
        )

    next_version = (last_ckpt.version + 1) if last_ckpt is not None else 1
    base_model = (
        load_surrogate_checkpoint(last_ckpt.weights_path)
        if (last_ckpt is not None and last_ckpt.weights_path.is_file())
        else None
    )

    model, metrics = train_surrogate_model(
        eligible_runs,
        base_model=base_model,
        epochs=epochs,
        seed=seed + next_version,
        propellant_db_path=propellant_db_path,
    )

    out_models_dir = Path(models_dir)
    out_models_dir.mkdir(parents=True, exist_ok=True)
    tag = f"polecat_surrogate_v{next_version}"
    weights_path = save_surrogate_checkpoint(
        model,
        out_models_dir / f"{tag}.pt",
        version=next_version,
        metrics=metrics,
    )

    now_utc = datetime.datetime.now(datetime.UTC).isoformat()
    ckpt_rec = SurrogateCheckpointRecord(
        version=next_version,
        checkpoint_tag=tag,
        timestamp_utc=now_utc,
        weights_path=weights_path,
        trained_run_count=total_eligible,
        train_samples=int(metrics["train_samples"]),
        val_samples=int(metrics["val_samples"]),
        val_mape_overall=metrics["val_mape_overall"],
        val_mape_s_vm_max=metrics["val_mape_s_vm_max"],
        val_mape_radial_deflection=metrics["val_mape_radial_deflection"],
        val_mape_dry_mass=metrics["val_mape_dry_mass"],
        val_mape_total_impulse=metrics["val_mape_total_impulse"],
        final_train_loss=metrics["final_train_loss"],
        final_physics_penalty=metrics["final_physics_penalty"],
    )

    conn = sqlite3.connect(mem_path)
    try:
        with conn:
            conn.executescript(SURROGATE_CHECKPOINT_SCHEMA_SQL)
            conn.execute(
                """
                INSERT INTO surrogate_checkpoints VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    ckpt_rec.version,
                    ckpt_rec.checkpoint_tag,
                    ckpt_rec.timestamp_utc,
                    str(ckpt_rec.weights_path),
                    ckpt_rec.trained_run_count,
                    ckpt_rec.train_samples,
                    ckpt_rec.val_samples,
                    ckpt_rec.val_mape_overall,
                    ckpt_rec.val_mape_s_vm_max,
                    ckpt_rec.val_mape_radial_deflection,
                    ckpt_rec.val_mape_dry_mass,
                    ckpt_rec.val_mape_total_impulse,
                    ckpt_rec.final_train_loss,
                    ckpt_rec.final_physics_penalty,
                ),
            )
    finally:
        conn.close()

    return RetrainStatus(
        retrained=True,
        new_runs_since_last=new_runs,
        total_eligible_runs=total_eligible,
        checkpoint=ckpt_rec,
        model=model,
    )


# --------------------------------------------------------------------------- #
# Synthetic Ground-Truth FEA Run Seeder (for testing & cold-start bootstrapping)
# --------------------------------------------------------------------------- #
def generate_synthetic_fea_runs(
    count: int = 30,
    *,
    seed: int = 42,
    db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
) -> tuple[DesignRunRecord, ...]:
    """Populate ``polecat_memory.db`` with ``count`` physically consistent FEA + ballistics runs."""
    rng = np.random.default_rng(seed)
    materials = (MaterialId.AL_6061_T6, MaterialId.SS_304L, MaterialId.INCONEL_625)
    propellants = (PropellantId.KNSO, PropellantId.KNDX)

    records: list[DesignRunRecord] = []
    for i in range(count):
        thrust_N = float(rng.uniform(400.0, 1400.0))
        burn_time_s = float(rng.uniform(1.4, 2.2))
        max_od_m = float(rng.uniform(0.080, 0.115))
        pc_Pa = float(rng.uniform(3.5e6, 5.8e6))
        fos = float(rng.uniform(1.35, 1.80))
        mat_id = materials[i % len(materials)]
        prop_id = propellants[i % len(propellants)]

        req = DesignRequirements(
            target_avg_thrust_N=thrust_N,
            burn_time_s=burn_time_s,
            max_outer_diameter_m=max_od_m,
            design_chamber_pressure_Pa=pc_Pa,
            safety_factor=fos,
            propellant_id=prop_id,
            casing_material_id=mat_id,
            nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        )
        sol = solve_ballistics_1d(req, db_path=propellant_db_path)
        st = sol.state
        assert st.casing is not None
        assert st.structural is not None
        assert st.grain is not None
        assert st.nozzle is not None

        mat = get_material_props(mat_id, DEFAULT_CASING_WALL_TEMP_K, db_path=propellant_db_path)
        r_in = 0.5 * st.casing.inner_diameter_m
        r_out = 0.5 * st.casing.outer_diameter_m
        t_wall = st.casing.wall_thickness_m
        p_max = st.structural.governing_pressure_Pa

        barlow_hoop = (p_max * r_in) / t_wall
        # Realistic 3D FEA stress concentration factor K_t in [1.22, 1.42] at O-ring groove
        kt_groove = 1.24 + 0.12 * (t_wall / r_in) / 0.08
        s_vm_3d = kt_groove * barlow_hoop
        margin = (mat.yield_strength_Pa / (fos * s_vm_3d)) - 1.0

        cyl_vol = math.pi * (r_out * r_out - r_in * r_in) * st.casing.length_m
        casing_mass = cyl_vol * mat.density_kg_m3
        closures_mass = 0.55 * casing_mass
        nozzle_mass = 0.22 * casing_mass

        st_enriched = st.evolve(
            structural=StructuralResult(
                governing_pressure_Pa=p_max,
                wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
                hoop_stress_Pa=barlow_hoop,
                axial_stress_Pa=0.5 * barlow_hoop,
                von_mises_stress_Pa=s_vm_3d,
                allowable_stress_Pa=mat.yield_strength_Pa,
                burst_pressure_Pa=st.structural.burst_pressure_Pa,
                margin_of_safety=margin,
            ),
            mass=MassBudget(
                propellant_mass_kg=sol.ode.initial_propellant_mass_kg,
                casing_mass_kg=casing_mass,
                nozzle_mass_kg=nozzle_mass,
                closures_mass_kg=closures_mass,
            ),
        )
        status = DesignRunStatus.CONVERGED if margin >= 0.0 else DesignRunStatus.FEA_STRESS_FAIL
        rec = record_design_run(
            st_enriched,
            status=status,
            fea_iterations=1 if margin >= 0.0 else 2,
            wall_clock_s=1.8,
            db_path=db_path,
            propellant_db_path=propellant_db_path,
        )
        records.append(rec)

    return tuple(records)
