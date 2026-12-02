from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.crowd_counting.analysis import (
    DenseRegion,
    annotate_density_frame,
    density_heatmap,
    draw_dense_regions,
    find_dense_regions,
    overlay_density,
)
from src.crowd_counting.csrnet import CrowdPrediction, CSRNet, CSRNetCounter


@pytest.fixture
def csrnet_checkpoint(tmp_path: Path) -> Path:
    """Save a valid CSRNet state_dict wrapped with DataParallel 'module.' prefixes."""
    model = CSRNet()
    prefixed_state = {f"module.{k}": v for k, v in model.state_dict().items()}
    path = tmp_path / "csrnet_test.pth.tar"
    torch.save({"state_dict": prefixed_state}, path)
    return path


def test_csrnet_forward_downsamples_by_8() -> None:
    model = CSRNet()
    x = torch.zeros((1, 3, 64, 80), dtype=torch.float32)

    out = model(x)

    assert out.shape == (1, 1, 8, 10)


def test_csrnet_counter_loads_prefixed_and_raw_checkpoints(tmp_path: Path, csrnet_checkpoint: Path) -> None:
    counter = CSRNetCounter(csrnet_checkpoint, device="cpu")
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)

    prediction = counter.predict_rgb(rgb)

    assert isinstance(prediction, CrowdPrediction)
    assert prediction.density_map.shape == (8, 8)
    assert prediction.count == pytest.approx(max(0.0, float(prediction.density_map.sum())))
    assert np.array_equal(prediction.image_rgb, rgb)

    raw_path = tmp_path / "raw_state.pth"
    torch.save(CSRNet().state_dict(), raw_path)
    raw_counter = CSRNetCounter(raw_path, device="cpu")
    assert raw_counter.predict_rgb(rgb).density_map.shape == (8, 8)


def test_csrnet_counter_predict_reads_image_file(tmp_path: Path, csrnet_checkpoint: Path) -> None:
    image_path = tmp_path / "crowd.png"
    Image.new("RGB", (64, 64), color=(100, 150, 200)).save(image_path)
    counter = CSRNetCounter(csrnet_checkpoint, device="cpu")

    prediction = counter.predict(image_path)

    assert prediction.density_map.shape == (8, 8)
    assert prediction.image_rgb.shape == (64, 64, 3)


def test_csrnet_counter_rejects_missing_or_invalid_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CSRNetCounter(tmp_path / "missing.pth.tar", device="cpu")

    bad_path = tmp_path / "bad.pth"
    torch.save([1, 2, 3], bad_path)
    with pytest.raises(ValueError, match="state_dict"):
        CSRNetCounter(bad_path, device="cpu")


@pytest.mark.parametrize(
    "bad_image",
    [
        None,
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 4), dtype=np.uint8),
        np.zeros((0, 32, 3), dtype=np.uint8),
    ],
)
def test_csrnet_counter_rejects_invalid_rgb_images(
    csrnet_checkpoint: Path, bad_image: np.ndarray | None
) -> None:
    counter = CSRNetCounter(csrnet_checkpoint, device="cpu")

    with pytest.raises(ValueError, match="HxWx3"):
        counter.predict_rgb(bad_image)  # type: ignore[arg-type]


def test_density_heatmap_and_overlay_handle_nan_negative_and_zero() -> None:
    density_map = np.array([[np.nan, -2.0], [0.0, 4.0]], dtype=np.float32)
    image = np.full((20, 20, 3), 50, dtype=np.uint8)

    heat = density_heatmap(density_map, (20, 20))
    zero_heat = density_heatmap(np.zeros((4, 4), dtype=np.float32), (20, 20))
    overlay = overlay_density(image, density_map, alpha=0.5)

    assert heat.shape == (20, 20, 3) and heat.dtype == np.uint8
    assert zero_heat.shape == (20, 20, 3)
    assert overlay.shape == image.shape
    # Top-left quadrant has density <= 0 so original pixels are preserved.
    assert np.array_equal(overlay[:5, :5], image[:5, :5])
    assert not np.array_equal(overlay[12:, 12:], image[12:, 12:])


@pytest.mark.parametrize("bad_alpha", [-0.1, 1.1])
def test_overlay_density_validates_alpha(bad_alpha: float) -> None:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    density = np.ones((4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="alpha"):
        overlay_density(image, density, alpha=bad_alpha)


def test_find_dense_regions_ranks_top_k_and_handles_fine_grid() -> None:
    density_map = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 2.0],
            [np.nan, -1.0, 0.0, 3.0],
            [0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    regions = find_dense_regions(density_map, (40, 40), grid_rows=2, grid_cols=2, top_k=2)

    assert len(regions) == 2
    assert regions[0].estimated_count == pytest.approx(7.0)
    assert regions[1].estimated_count == pytest.approx(3.0)
    assert regions[0].to_dict()["estimated_count"] == pytest.approx(7.0)

    # When grid_rows > density_map height, empty slices are skipped safely.
    fine_regions = find_dense_regions(np.ones((2, 2), dtype=np.float32), (20, 20), grid_rows=5, grid_cols=5, top_k=10)
    assert len(fine_regions) == 4


@pytest.mark.parametrize(
    ("grid_rows", "grid_cols", "top_k"),
    [(0, 4, 3), (4, 0, 3), (4, 4, 0)],
)
def test_find_dense_regions_validates_positive_params(grid_rows: int, grid_cols: int, top_k: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        find_dense_regions(np.ones((4, 4), dtype=np.float32), (16, 16), grid_rows, grid_cols, top_k)


def test_draw_dense_regions_and_annotate_density_frame() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    density = np.full((12, 25), 0.2, dtype=np.float32)
    prediction = CrowdPrediction(count=60.0, density_map=density, image_rgb=image.copy())
    regions = [DenseRegion(10, 10, 80, 60, 25.0)]

    with_regions = draw_dense_regions(image, regions)
    annotated = annotate_density_frame(image, prediction, regions=regions, sampled_at_seconds=1.5)

    assert with_regions.shape == image.shape and not np.array_equal(with_regions, image)
    assert annotated.shape == image.shape and not np.array_equal(annotated, image)

