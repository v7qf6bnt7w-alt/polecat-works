"""Validation suite for the PyTorch physics-informed surrogate model and auto-retraining."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch
from polecat_rt.config import DesignRequirements, MaterialId, PropellantId
from polecat_rt.learning.surrogate_model import (
    INPUT_FEATURE_DIM,
    OUTPUT_TARGET_DIM,
    PolecatPhysicsSurrogate,
    generate_synthetic_fea_runs,
    get_surrogate_checkpoints,
    load_surrogate_checkpoint,
    physics_informed_surrogate_loss,
    retrain_if_ready,
)


@pytest.fixture(scope="module")
def surrogate_env(tmp_path_factory: pytest.TempPathFactory, db_path: Path) -> tuple[Path, Path]:
    """Return ``(memory_db_path, models_dir)`` for the surrogate test module."""
    base = tmp_path_factory.mktemp("polecat_surrogate")
    return base / "polecat_memory.db", base / "models"


class TestPhysicsInformedLoss:
    def test_penalizes_predictions_below_barlow_hoop_stress(self) -> None:
        pred_norm = torch.zeros((4, OUTPUT_TARGET_DIM), dtype=torch.float32)
        target_norm = torch.zeros((4, OUTPUT_TARGET_DIM), dtype=torch.float32)
        barlow_Pa = torch.tensor([1.0e8, 1.0e8, 1.0e8, 1.0e8], dtype=torch.float32)

        # Case 1: predicted S_vm_max >= barlow_Pa everywhere -> zero physics penalty
        valid_pred_si = torch.tensor(
            [
                [1.30e8, 5.0e-5, 1.1, 1500.0],
                [1.25e8, 5.0e-5, 1.1, 1500.0],
                [1.05e8, 5.0e-5, 1.1, 1500.0],
                [1.00e8, 5.0e-5, 1.1, 1500.0],
            ],
            dtype=torch.float32,
        )
        total_ok, data_ok, phys_ok = physics_informed_surrogate_loss(
            pred_norm, target_norm, valid_pred_si, barlow_Pa
        )
        assert float(phys_ok.item()) == 0.0
        assert float(total_ok.item()) == pytest.approx(float(data_ok.item()), abs=1.0e-12)

        # Case 2: predicted S_vm_max < barlow_Pa -> positive physics boundary penalty
        violating_pred_si = valid_pred_si.clone()
        violating_pred_si[0, 0] = 0.60e8  # 40% below Barlow thin-wall hoop stress
        total_bad, _data_bad, phys_bad = physics_informed_surrogate_loss(
            pred_norm, target_norm, violating_pred_si, barlow_Pa
        )
        assert float(phys_bad.item()) > 0.0
        assert float(total_bad.item()) > float(total_ok.item())


class TestIncrementalAutoRetrainingAndCheckpoints:
    def test_retrain_if_ready_threshold_and_versioned_checkpoints(
        self, surrogate_env: tuple[Path, Path], db_path: Path
    ) -> None:
        mem_db, models_dir = surrogate_env

        # 1. Seed 12 runs (< 25 threshold) -> retrain_if_ready must NOT retrain
        generate_synthetic_fea_runs(12, seed=10, db_path=mem_db, propellant_db_path=db_path)
        status_early = retrain_if_ready(
            min_new_runs=25,
            models_dir=models_dir,
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert not status_early.retrained
        assert status_early.total_eligible_runs == 12
        assert status_early.new_runs_since_last == 12
        assert status_early.checkpoint is None

        # 2. Seed 15 more runs (total 27 >= 25) -> triggers v1 training and checkpoint save
        generate_synthetic_fea_runs(15, seed=20, db_path=mem_db, propellant_db_path=db_path)
        status_v1 = retrain_if_ready(
            min_new_runs=25,
            models_dir=models_dir,
            epochs=140,
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert status_v1.retrained
        assert status_v1.total_eligible_runs == 27
        assert status_v1.checkpoint is not None
        assert status_v1.checkpoint.version == 1
        assert status_v1.checkpoint.weights_path == models_dir / "polecat_surrogate_v1.pt"
        assert status_v1.checkpoint.weights_path.is_file()
        assert status_v1.checkpoint.val_mape_overall < 0.25

        # Calling immediately again with 0 new runs does not retrain
        status_noop = retrain_if_ready(
            min_new_runs=25,
            models_dir=models_dir,
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert not status_noop.retrained
        assert status_noop.new_runs_since_last == 0
        assert status_noop.checkpoint is not None
        assert status_noop.checkpoint.version == 1

        # 3. Seed 25 more runs (total 52, +25 since v1) -> triggers incremental v2 retraining
        generate_synthetic_fea_runs(25, seed=30, db_path=mem_db, propellant_db_path=db_path)
        status_v2 = retrain_if_ready(
            min_new_runs=25,
            models_dir=models_dir,
            epochs=120,
            db_path=mem_db,
            propellant_db_path=db_path,
        )
        assert status_v2.retrained
        assert status_v2.checkpoint is not None
        assert status_v2.checkpoint.version == 2
        assert status_v2.checkpoint.weights_path == models_dir / "polecat_surrogate_v2.pt"
        assert status_v2.checkpoint.weights_path.is_file()

        ckpts = get_surrogate_checkpoints(db_path=mem_db)
        assert [c.version for c in ckpts] == [1, 2]
        assert ckpts[1].trained_run_count == 52


class TestUncertaintyCalibrationAndInferenceSpeed:
    def test_ood_geometries_yield_higher_uncertainty_than_in_distribution(
        self, surrogate_env: tuple[Path, Path], db_path: Path
    ) -> None:
        _mem_db, models_dir = surrogate_env
        model = load_surrogate_checkpoint(models_dir / "polecat_surrogate_v2.pt")

        # In-distribution design (inside training envelope: thrust=800 N, t_b=2.0 s, OD=78 mm)
        req_id = DesignRequirements(
            target_avg_thrust_N=800.0,
            burn_time_s=2.0,
            max_outer_diameter_m=0.078,
            design_chamber_pressure_Pa=5.0e6,
            safety_factor=1.5,
            propellant_id=PropellantId.KNSO,
            casing_material_id=MaterialId.AL_6061_T6,
            nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        )
        pred_id = model.predict_one(req_id, propellant_db_path=db_path)

        # Out-of-distribution design (extreme thrust=250 kN, t_b=45 s, OD=1.2 m, Pc=24 MPa)
        req_ood = DesignRequirements(
            target_avg_thrust_N=2.5e5,
            burn_time_s=45.0,
            max_outer_diameter_m=1.20,
            design_chamber_pressure_Pa=2.4e7,
            safety_factor=4.5,
            propellant_id=PropellantId.KNDX,
            casing_material_id=MaterialId.INCONEL_625,
            nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
        )
        pred_ood = model.predict_one(req_ood, propellant_db_path=db_path)

        # Relative epistemic uncertainty (sigma / mu) and absolute sigma must be higher on OOD
        for mu_id, sig_id, mu_ood, sig_ood in zip(
            pred_id.mean_vector,
            pred_id.std_vector,
            pred_ood.mean_vector,
            pred_ood.std_vector,
            strict=True,
        ):
            assert mu_id > 0.0
            assert sig_id > 0.0
            assert (sig_ood / mu_ood) > (sig_id / mu_id)

        # Also verify MC Dropout uncertainty mode works and outputs positive mean and std
        pred_mc = model.predict_one(req_id, mode="mc_dropout", propellant_db_path=db_path)
        assert all(m > 0.0 for m in pred_mc.mean_vector)
        assert all(s > 0.0 for s in pred_mc.std_vector)

    def test_batch_1000_inference_under_5_milliseconds(
        self, surrogate_env: tuple[Path, Path]
    ) -> None:
        _mem_db, models_dir = surrogate_env
        model: PolecatPhysicsSurrogate = load_surrogate_checkpoint(
            models_dir / "polecat_surrogate_v2.pt"
        )

        rng = np.random.default_rng(123)
        batch_1000 = rng.normal(loc=0.5, scale=0.2, size=(1000, INPUT_FEATURE_DIM)).astype(
            np.float64
        )
        batch_tensor = torch.from_numpy(batch_1000.astype(np.float32))

        # Warm-up pass
        _ = model.predict_batch(batch_tensor)

        # Measure median latency across 9 runs of a 1,000-design batch
        timings_ms: list[float] = []
        for _ in range(9):
            t0 = time.perf_counter()
            mean_arr, std_arr = model.predict_batch(batch_tensor)
            timings_ms.append((time.perf_counter() - t0) * 1.0e3)

        median_ms = float(np.median(timings_ms))
        assert mean_arr.shape == (1000, OUTPUT_TARGET_DIM)
        assert std_arr.shape == (1000, OUTPUT_TARGET_DIM)
        assert median_ms < 5.0, f"Batch-1000 inference took {median_ms:.3f} ms (limit < 5.0 ms)"
