from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.counting.line_counter import LineCounter
from src.counting.zone_monitor import Zone, assign_tracks
from src.tracking.tracker import TrackedPerson

_track_strategy = st.builds(
    TrackedPerson,
    track_id=st.integers(min_value=1, max_value=12),
    x1=st.integers(min_value=0, max_value=80),
    y1=st.integers(min_value=0, max_value=80),
    x2=st.integers(min_value=81, max_value=120),
    y2=st.integers(min_value=81, max_value=120),
    confidence=st.floats(min_value=0.1, max_value=1.0),
)


@settings(max_examples=60, deadline=None)
@given(
    orientation=st.sampled_from(["horizontal", "vertical"]),
    line_coord=st.integers(min_value=20, max_value=100),
    margin=st.integers(min_value=0, max_value=15),
    frames=st.lists(
        st.lists(_track_strategy, max_size=8, unique_by=lambda t: t.track_id),
        min_size=1,
        max_size=25,
    ),
)
def test_line_counter_invariants_across_arbitrary_trajectories(
    orientation: str,
    line_coord: int,
    margin: int,
    frames: list[list[TrackedPerson]],
) -> None:
    counter = (
        LineCounter(line_y=line_coord, crossing_margin=margin)
        if orientation == "horizontal"
        else LineCounter(line_x=line_coord, crossing_margin=margin)
    )

    for frame_tracks in frames:
        counts = counter.update(frame_tracks)
        assert counts.entered >= 0
        assert counts.exited >= 0
        assert counts.total == counts.entered + counts.exited
        assert counts.net == counts.entered - counts.exited


@settings(max_examples=60, deadline=None)
@given(
    tracks=st.lists(_track_strategy, max_size=15, unique_by=lambda t: t.track_id),
)
def test_assign_tracks_disjoint_and_bounded_by_unique_ids(
    tracks: list[TrackedPerson],
) -> None:
    zones = [
        Zone("left", ((0.0, 0.0), (0.6, 0.0), (0.6, 1.0), (0.0, 1.0)), capacity=10),
        Zone("right", ((0.4, 0.0), (1.0, 0.0), (1.0, 1.0), (0.4, 1.0)), capacity=10),
    ]

    assigned = assign_tracks(tracks, zones, width=128, height=128)

    # First matching zone wins: a Track ID cannot belong to more than one zone per frame.
    assert assigned["left"].isdisjoint(assigned["right"])
    unique_ids = {t.track_id for t in tracks}
    total_assigned = sum(len(ids) for ids in assigned.values())
    assert total_assigned <= len(unique_ids)
