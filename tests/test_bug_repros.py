from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import count_line_crossing
from src.counting.line_counter import LineCounter
from src.counting.zone_monitor import load_zones
from src.crowd_counting.csrnet import CSRNet, CSRNetCounter


def test_bug_002_load_zones_rejects_case_insensitive_duplicate_names(tmp_path: Path) -> None:
    config = {
        "zones": [
            {"name": "Zone A", "capacity": 5, "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.4]]},
            {"name": "zone a", "capacity": 5, "polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]]},
        ]
    }
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_zones(path)


def test_load_zones_allows_distinct_zone_names(tmp_path: Path) -> None:
    config = {
        "zones": [
            {"name": "Zone A", "capacity": 5, "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.4]]},
            {"name": "Zone B", "capacity": 6, "polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]]},
        ]
    }
    path = tmp_path / "zones_ok.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    zones = load_zones(path)
    assert [z.name for z in zones] == ["Zone A", "Zone B"]


def test_bug_003_line_counter_and_cli_docs_describe_vertical_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = (LineCounter.update.__doc__ or "").lower()
    assert "vertical" in doc and "rightward" in doc and "leftward" in doc

    monkeypatch.setattr(sys, "argv", ["count_line_crossing.py", "--help"])
    with pytest.raises(SystemExit):
        count_line_crossing.parse_args()
    help_text = capsys.readouterr().out.lower()
    assert "horizontal or vertical" in help_text


@pytest.mark.xfail(
    strict=True,
    reason="BUG-004: CSRNetCounter.predict_rgb returns unclamped negative sum when density map is negative",
)
def test_bug_004_csrnet_counter_clamps_negative_density_count(tmp_path: Path) -> None:
    model = CSRNet()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        assert model.output_layer.bias is not None
        model.output_layer.bias.fill_(-1.0)

    checkpoint = tmp_path / "negative_bias.pth"
    torch.save(model.state_dict(), checkpoint)
    counter = CSRNetCounter(checkpoint, device="cpu")

    prediction = counter.predict_rgb(np.zeros((64, 64, 3), dtype=np.uint8))

    assert prediction.count >= 0.0

