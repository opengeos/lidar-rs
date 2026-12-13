"""Tests for Python ExecutionControl progress/cancellation and Rust-backed WKB export."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

import lidar_rs

TEST_DATA = Path(__file__).resolve().parent.parent.parent / "test_data"


def _synthetic_nested_dem() -> np.ndarray:
    """Build a 30x30 DEM with two nested depressions inside a larger compound bowl."""
    h, w = 30, 30
    dem = np.full((h, w), 10.0, dtype=np.float64)
    dem[0, :] = 0.0
    dem[-1, :] = 0.0
    dem[:, 0] = 0.0
    dem[:, -1] = 0.0
    dem[3:27, 3:27] = 6.0
    dem[5:13, 5:13] = 2.0
    dem[17:25, 17:25] = 3.0
    return dem


def test_depressions_to_wkb_valid_iso_wkb_and_enclosing():
    dem = _synthetic_nested_dem()
    sinks = lidar_rs.extract_sinks_array(dem, min_size=10)
    res = lidar_rs.delineate_depressions_merge_tree(
        sinks["sink"],
        dem_arr=sinks["dem_refined"],
        min_size=10,
        min_depth=0.2,
    )
    assert len(res["depressions"]) >= 2

    wkb_enclosing = lidar_rs.depressions_to_wkb(
        res["depression_id"],
        res["depressions"],
        geotransform=res["geotransform"],
        crs=res["crs"],
        include_enclosing=True,
    )
    wkb_slices = lidar_rs.depressions_to_wkb(
        res["depression_id"],
        res["depressions"],
        geotransform=res["geotransform"],
        crs=res["crs"],
        include_enclosing=False,
    )
    assert len(wkb_enclosing) == len(res["depressions"])
    assert len(wkb_slices) == len(res["depressions"])

    for dep in res["depressions"]:
        did = dep["id"]
        raw = wkb_enclosing[did]
        assert isinstance(raw, bytes)
        assert len(raw) >= 13
        byte_order = raw[0]
        wkb_type = struct.unpack("<I", raw[1:5])[0]
        assert byte_order == 1  # little-endian NDR
        assert wkb_type in (3, 6)  # Polygon or MultiPolygon

    # Verify optional shapely.from_wkb round-trip when shapely is installed.
    try:
        import shapely

        if hasattr(shapely, "from_wkb"):
            for raw in wkb_enclosing.values():
                geom = shapely.from_wkb(raw)
                assert not geom.is_empty
                assert geom.area > 0.0
    except ImportError:
        pass


def test_progress_callback_emits_monotonic_events(tmp_path: Path):
    dem_path = TEST_DATA / "dem.tif"
    events: list[tuple[str, float, str | None]] = []

    def on_progress(stage: str, fraction: float, message: str | None) -> None:
        events.append((stage, fraction, message))

    res = lidar_rs.run_pipeline(
        dem_path,
        tmp_path / "pipe",
        min_size=500,
        min_depth=0.3,
        interval=0.3,
        rain_duration_h=4.0,
        time_step_h=1.0,
        delineation_method="merge_tree",
        progress_callback=on_progress,
    )
    assert res["num_depressions"] >= 1
    assert len(events) >= 4
    fractions = [f for _, f, _ in events]
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert fractions == sorted(fractions)

    # Also verify simulate_inundation_array progress callback.
    arr_events: list[tuple[str, float, str | None]] = []
    dem = _synthetic_nested_dem()
    sim = lidar_rs.simulate_inundation_array(
        dem,
        kernel_size=0,
        min_size=10,
        min_depth=0.2,
        interval=0.5,
        rain_duration_h=4.0,
        time_step_h=1.0,
        delineation_method="merge_tree",
        progress_callback=lambda s, f, m: arr_events.append((s, f, m)),
    )
    assert len(sim["depressions"]) >= 2
    assert len(arr_events) >= 3


def test_progress_callback_cancellation_and_exception_propagation(tmp_path: Path):
    dem_path = TEST_DATA / "dem.tif"

    # Returning False cooperatively cancels the Rust workflow.
    with pytest.raises(RuntimeError, match="(?i)cancel"):
        lidar_rs.run_pipeline(
            dem_path,
            tmp_path / "cancel_false",
            min_size=500,
            min_depth=0.3,
            delineation_method="merge_tree",
            progress_callback=lambda _s, _f, _m: False,
        )

    # Raising a custom exception in progress_callback propagates that exact exception.
    class CustomAbortError(Exception):
        pass

    def abort_cb(_s: str, _f: float, _m: str | None) -> None:
        raise CustomAbortError("user requested abort")

    with pytest.raises(CustomAbortError, match="user requested abort"):
        lidar_rs.delineate_depressions_tiled(
            dem_path,
            tmp_path / "cancel_exc",
            tile_size=256,
            overlap=32,
            min_size=500,
            min_depth=0.3,
            delineation_method="merge_tree",
            progress_callback=abort_cb,
        )

    # Non-callable progress_callback raises ValueError upfront.
    with pytest.raises(ValueError, match="callable"):
        lidar_rs.delineate_depressions_array(
            _synthetic_nested_dem(),
            min_size=10,
            progress_callback="not_a_callable",  # type: ignore[arg-type]
        )
