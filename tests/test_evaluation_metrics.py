from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from scripts.evaluate_frame_models import density_groups, ground_truth_count, metric_summary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSRNET_METRICS_PATH = PROJECT_ROOT / "outputs" / "csrnet" / "metrics.json"
TILED_METRICS_PATH = PROJECT_ROOT / "outputs" / "frame_evaluation_tiled" / "frame_metrics.json"


def test_metric_summary_matches_hand_calculated_values() -> None:
    rows = [
        {"ground_truth": 10, "pred": 12, "ms": 20.0},
        {"ground_truth": 250, "pred": 240, "ms": 30.0},
        {"ground_truth": 600, "pred": 580, "ms": 40.0},
    ]

    summary = metric_summary(rows, prediction_key="pred", time_key="ms")

    assert summary["MAE"] == pytest.approx(32.0 / 3.0)
    assert summary["RMSE"] == pytest.approx(math.sqrt(168.0))
    assert summary["bias"] == pytest.approx(-28.0 / 3.0)
    assert summary["mean_inference_ms_per_image"] == pytest.approx(30.0)
    assert summary["throughput_fps"] == pytest.approx(1000.0 / 30.0)


def test_density_groups_bins_and_computes_per_model_errors() -> None:
    rows = [
        {"ground_truth": 100, "yolo_count": 90, "csrnet_count": 105.0},
        {"ground_truth": 300, "yolo_count": 150, "csrnet_count": 290.0},
        {"ground_truth": 700, "yolo_count": 100, "csrnet_count": 680.0},
        {"ground_truth": 1100, "yolo_count": 50, "csrnet_count": 1000.0},
    ]

    groups = density_groups(rows)

    assert [g["density_group_people"] for g in groups] == ["<200", "200-499", "500-999", ">=1000"]
    assert groups[0]["yolo_bias"] == pytest.approx(-10.0)
    assert groups[0]["csrnet_bias"] == pytest.approx(5.0)
    assert groups[3]["yolo_MAE"] == pytest.approx(1050.0)
    assert groups[3]["csrnet_MAE"] == pytest.approx(100.0)


def test_ground_truth_count_reads_shanghaitech_mat_and_rejects_bad_format(tmp_path: Path) -> None:
    points = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]])
    mat_path = tmp_path / "GT_IMG_1.mat"
    sio.savemat(mat_path, {"image_info": np.array([[{"location": points}]])})

    assert ground_truth_count(mat_path) == 4

    bad_mat = tmp_path / "GT_BAD.mat"
    sio.savemat(bad_mat, {"other": np.array([1, 2, 3])})
    with pytest.raises(ValueError, match="Unrecognized ShanghaiTech annotation"):
        ground_truth_count(bad_mat)


def test_report_integrity_guard_saved_evaluation_thresholds() -> None:
    """Report integrity guard on saved ShanghaiTech Part A test artifacts (does not re-run models)."""
    csrnet_metrics = json.loads(CSRNET_METRICS_PATH.read_text(encoding="utf-8"))
    tiled_metrics = json.loads(TILED_METRICS_PATH.read_text(encoding="utf-8"))

    assert csrnet_metrics["images"] == 182
    assert csrnet_metrics["MAE"] <= 70.0
    assert csrnet_metrics["RMSE"] <= 110.0

    assert tiled_metrics["images"] == 182
    assert tiled_metrics["csrnet"]["MAE"] <= 70.0
    assert tiled_metrics["csrnet"]["RMSE"] <= 110.0
    assert tiled_metrics["yolo"]["bias"] < 0.0
    assert tiled_metrics["yolo"]["MAE"] <= 420.0


def test_report_integrity_guard_cross_checks_csrnet_metrics() -> None:
    """Cross-check CSRNet MAE/RMSE consistency between standalone and tiled comparison reports."""
    csrnet_metrics = json.loads(CSRNET_METRICS_PATH.read_text(encoding="utf-8"))
    tiled_metrics = json.loads(TILED_METRICS_PATH.read_text(encoding="utf-8"))

    assert tiled_metrics["csrnet"]["MAE"] == pytest.approx(csrnet_metrics["MAE"], abs=1e-3)
    assert tiled_metrics["csrnet"]["RMSE"] == pytest.approx(csrnet_metrics["RMSE"], abs=1e-3)


@pytest.mark.slow
def test_evaluate_real_models_on_shanghaitech_subset_slow() -> None:
    """Slow integration check for real YOLO/CSRNet weights; skipped unless dataset path is provided."""
    dataset_root = os.environ.get("CROWDVISION_SHANGHAITECH_ROOT")
    if not dataset_root or not Path(dataset_root).is_dir():
        pytest.skip("CROWDVISION_SHANGHAITECH_ROOT is not configured locally.")
    from src.crowd_counting import CSRNetCounter

    csr_weights = PROJECT_ROOT / "models" / "csrnet" / "PartAmodel_best.pth.tar"
    if not csr_weights.is_file():
        pytest.skip("Local CSRNet checkpoint is not available.")
    image_dir = Path(dataset_root) / "part_A_final" / "test_data" / "images"
    sample = next(iter(sorted(image_dir.glob("*.jpg"))), None)
    if sample is None:
        pytest.skip("No test images found under CROWDVISION_SHANGHAITECH_ROOT.")

    counter = CSRNetCounter(csr_weights, device="cpu")
    prediction = counter.predict(sample)
    assert prediction.count >= 0.0
