from __future__ import annotations

import math

import pytest

from src.ui.zone_helpers import (
    add_or_update_zone,
    clamp_normalized_point,
    delete_zone,
    parse_manual_coordinates,
    pixel_to_normalized,
    rect_points_to_polygon,
)


def test_clamp_and_pixel_to_normalized() -> None:
    assert clamp_normalized_point(0.25, 0.75) == [0.25, 0.75]
    assert clamp_normalized_point(-0.2, 1.4, clamp=True) == [0.0, 1.0]

    with pytest.raises(ValueError, match="0.0 đến 1.0"):
        clamp_normalized_point(1.1, 0.5, clamp=False)

    with pytest.raises(ValueError, match="NaN"):
        clamp_normalized_point(math.nan, 0.5)

    assert pixel_to_normalized(0, 0, 101, 201) == [0.0, 0.0]
    assert pixel_to_normalized(100, 200, 101, 201) == [1.0, 1.0]
    assert pixel_to_normalized(150, -10, 101, 201, clamp=True) == [1.0, 0.0]

    with pytest.raises(ValueError, match="lớn hơn 0"):
        pixel_to_normalized(10, 10, 0, 100)


def test_rect_points_to_polygon_handles_reverse_clicks_and_errors() -> None:
    forward = rect_points_to_polygon([0.1, 0.2], [0.8, 0.9])
    reverse = rect_points_to_polygon([0.8, 0.9], [0.1, 0.2])
    cross = rect_points_to_polygon([0.8, 0.2], [0.1, 0.9])
    expected = [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9]]
    assert forward == expected
    assert reverse == expected
    assert cross == expected

    # Out-of-bounds clamped vs strict error
    clamped = rect_points_to_polygon([-0.1, 0.2], [1.2, 0.8], clamp=True)
    assert clamped == [[0.0, 0.2], [1.0, 0.2], [1.0, 0.8], [0.0, 0.8]]
    with pytest.raises(ValueError, match="0.0 đến 1.0"):
        rect_points_to_polygon([-0.1, 0.2], [0.8, 0.8], clamp=False)

    # Identical or collinear points -> ValueError
    with pytest.raises(ValueError, match="trùng nhau"):
        rect_points_to_polygon([0.5, 0.5], [0.5, 0.5])
    with pytest.raises(ValueError, match="trùng nhau"):
        rect_points_to_polygon([0.5, 0.2], [0.5, 0.8])
    with pytest.raises(ValueError, match="đúng 2 tọa độ"):
        rect_points_to_polygon([0.5], [0.8, 0.8])


def test_add_update_delete_zone_and_casefold_duplicate_check() -> None:
    poly = rect_points_to_polygon([0.1, 0.1], [0.5, 0.5])
    zones = add_or_update_zone([], "Cổng chính", 10, poly)
    assert len(zones) == 1
    assert zones[0]["name"] == "Cổng chính"

    # Case-insensitive duplicate (BUG-002 consistency)
    with pytest.raises(ValueError, match="đã tồn tại"):
        add_or_update_zone(zones, "cổng chính", 5, poly)

    # Updating existing zone with same name (different case) succeeds
    updated = add_or_update_zone(zones, "CỔNG CHÍNH", 15, poly, edit_name="Cổng chính")
    assert len(updated) == 1
    assert updated[0]["capacity"] == 15

    # Invalid name / capacity / polygon
    with pytest.raises(ValueError, match="trống"):
        add_or_update_zone(zones, "   ", 5, poly)
    with pytest.raises(ValueError, match="Sức chứa"):
        add_or_update_zone(zones, "Khu B", 0, poly)
    with pytest.raises(ValueError, match="Sức chứa"):
        add_or_update_zone(zones, "Khu B", True, poly)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3 đỉnh"):
        add_or_update_zone(zones, "Khu B", 5, [[0.1, 0.1], [0.2, 0.2]])
    with pytest.raises(ValueError, match="diện tích"):
        add_or_update_zone(zones, "Khu B", 5, [[0.1, 0.1], [0.2, 0.1], [0.3, 0.1]])

    # Delete
    remaining = delete_zone(updated, "cổng chính")
    assert remaining == []


def test_parse_manual_coordinates() -> None:
    pts = parse_manual_coordinates("0.1, 0.2\n0.8 0.9\n")
    assert pts == [[0.1, 0.2], [0.8, 0.9]]

    with pytest.raises(ValueError, match="Chưa nhập"):
        parse_manual_coordinates("   \n ")
    with pytest.raises(ValueError, match="không hợp lệ"):
        parse_manual_coordinates("0.1")
    with pytest.raises(ValueError, match="số thực"):
        parse_manual_coordinates("abc, 0.2")
    with pytest.raises(ValueError, match="0.0 đến 1.0"):
        parse_manual_coordinates("1.5, 0.2")
