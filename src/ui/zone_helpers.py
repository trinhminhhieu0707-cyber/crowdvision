from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def clamp_normalized_point(x: float, y: float, *, clamp: bool = True) -> list[float]:
    """Validate and optionally clamp a normalized (x, y) point to [0.0, 1.0]."""
    xf, yf = float(x), float(y)
    if any(math.isnan(v) or math.isinf(v) for v in (xf, yf)):
        raise ValueError("Tọa độ điểm không hợp lệ (NaN/Inf).")
    if not clamp and (not 0.0 <= xf <= 1.0 or not 0.0 <= yf <= 1.0):
        raise ValueError("Tọa độ chuẩn hóa phải nằm trong khoảng 0.0 đến 1.0.")
    return [round(float(np.clip(xf, 0.0, 1.0)), 6), round(float(np.clip(yf, 0.0, 1.0)), 6)]


def pixel_to_normalized(
    px: float,
    py: float,
    width: int,
    height: int,
    *,
    clamp: bool = True,
) -> list[float]:
    """Convert pixel coordinates on a preview image to normalized [0.0, 1.0] coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Kích thước ảnh phải lớn hơn 0.")
    nx = float(px) / max(width - 1, 1)
    ny = float(py) / max(height - 1, 1)
    return clamp_normalized_point(nx, ny, clamp=clamp)


def rect_points_to_polygon(
    p1: Sequence[float],
    p2: Sequence[float],
    *,
    clamp: bool = True,
) -> list[list[float]]:
    """Convert two opposite corner clicks into a 4-vertex normalized rectangle polygon."""
    if len(p1) != 2 or len(p2) != 2:
        raise ValueError("Mỗi điểm góc phải gồm đúng 2 tọa độ (x, y).")
    x1, y1 = clamp_normalized_point(p1[0], p1[1], clamp=clamp)
    x2, y2 = clamp_normalized_point(p2[0], p2[1], clamp=clamp)
    if math.isclose(x1, x2, abs_tol=1e-6) or math.isclose(y1, y2, abs_tol=1e-6):
        raise ValueError("Hai điểm không thể trùng nhau hoặc thẳng hàng; hãy chọn hai góc đối diện.")
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]


def add_or_update_zone(
    zones: list[dict],
    name: str,
    capacity: int,
    polygon: list[list[float]],
    *,
    edit_name: str | None = None,
) -> list[dict]:
    """Validate and insert or update a zone in the configuration list."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Tên vùng không được để trống.")
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
        raise ValueError("Sức chứa phải là số nguyên dương (> 0).")
    if len(polygon) < 3:
        raise ValueError("Vùng cần có ít nhất 3 đỉnh.")

    normalized_poly = [clamp_normalized_point(pt[0], pt[1], clamp=False) for pt in polygon]
    xs = [pt[0] for pt in normalized_poly]
    ys = [pt[1] for pt in normalized_poly]
    area = 0.5 * abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs))))
    if area < 1e-6:
        raise ValueError("Vùng vẽ phải có diện tích lớn hơn 0.")

    edit_key = edit_name.strip().casefold() if edit_name else None
    for zone in zones:
        existing_key = str(zone["name"]).strip().casefold()
        if existing_key == clean_name.casefold() and existing_key != edit_key:
            raise ValueError(f"Tên vùng '{clean_name}' đã tồn tại.")

    updated = [dict(z) for z in zones]
    new_entry = {"name": clean_name, "capacity": capacity, "polygon": normalized_poly}
    if edit_key is not None:
        for idx, zone in enumerate(updated):
            if str(zone["name"]).strip().casefold() == edit_key:
                updated[idx] = new_entry
                return updated
    updated.append(new_entry)
    return updated


def delete_zone(zones: list[dict], name: str) -> list[dict]:
    """Remove the zone matching ``name`` (case-insensitive) and return a new list."""
    target = name.strip().casefold()
    return [dict(z) for z in zones if str(z["name"]).strip().casefold() != target]


def parse_manual_coordinates(text: str) -> list[list[float]]:
    """Parse newline-separated normalized 'x, y' coordinates for manual fallback input."""
    points: list[list[float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.replace(";", ",").split(",") if p.strip()]
        if len(parts) != 2:
            parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Dòng tọa độ không hợp lệ: '{raw_line}'. Dùng định dạng 'x, y' (ví dụ: 0.1, 0.2).")
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError as error:
            raise ValueError(f"Tọa độ phải là số thực: '{raw_line}'.") from error
        points.append(clamp_normalized_point(x, y, clamp=False))
    if not points:
        raise ValueError("Chưa nhập tọa độ nào.")
    return points
