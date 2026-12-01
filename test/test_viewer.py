"""Headless tests for the browse viewer's level-of-detail and windowed reads.

The viewer must never hold a whole multi-gigabyte log in memory: on every range
change it should pick a pyramid level coarse enough for the viewport and read
only that level's row window from the (lazy) store. These tests hand LogViewer
recording stand-ins for the lazy arrays so the exact slice requests are
observable, and run Qt offscreen.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pg = pytest.importorskip("pyqtgraph")

from deeplogger.config import DataType
from deeplogger.gui.viewer import LogViewer

_VIEWPORT_PX = 800


class RecordingLevel:
    """A lazy-array stand-in that records every slice request it serves."""

    def __init__(self, shape, dtype=np.float32):
        self.shape = shape
        self.dtype = dtype
        self.requests = []

    def __getitem__(self, key):
        self.requests.append(key)
        if isinstance(key, slice):
            n = len(range(*key.indices(self.shape[0])))
        else:
            n = self.shape[0]
        return np.zeros((n, self.shape[1]), dtype=self.dtype)

    def requested_rows(self, index=-1):
        """Number of rows served by one request (default: the latest)."""
        key = self.requests[index]
        if isinstance(key, slice):
            return len(range(*key.indices(self.shape[0])))
        return self.shape[0]


def _pyramid_shapes(n_rows: int, min_rows: int = 2048) -> list[int]:
    """Mirror build_depth_pyramid: halve until at or below min_rows."""
    shapes = []
    n = n_rows
    while True:
        shapes.append(n)
        if n <= min_rows:
            return shapes
        n = max(1, n // 2)


@pytest.fixture(scope="module")
def qapp():
    """A single offscreen QApplication for the whole module."""
    return pg.mkQApp("deeplogger-test-viewer")


def make_viewer(n_rows=140_000, n_az=360, descending=False):
    """A LogViewer over recording levels with a fixed 800 px viewport."""
    depth = np.linspace(1.0, 300.0, n_rows)
    if descending:
        depth = np.ascontiguousarray(depth[::-1])
    levels = [RecordingLevel((rows, n_az)) for rows in _pyramid_shapes(n_rows)]
    attrs = {"data_type": DataType.ATV, "n_azimuth": n_az, "factor": 2}
    viewer = LogViewer(levels, depth, attrs)
    # Qt geometry is meaningless offscreen; pin the viewport so level selection
    # depends only on the visible row count.
    viewer._viewport_px = lambda: _VIEWPORT_PX
    # Discard the construction-time refresh so each test sees only its own.
    for level in levels:
        level.requests.clear()
    return viewer, levels


def test_zoomed_out_reads_a_coarse_level_window_only(qapp):
    """Viewing the whole log must not touch level 0 nor read whole levels."""
    viewer, levels = make_viewer()
    viewer._plot.setYRange(1.0, 300.0, padding=0)
    viewer._refresh()

    level = viewer._current_level
    assert level == viewer.n_levels - 1          # coarsest available
    rows = levels[level].requested_rows()
    assert _VIEWPORT_PX <= rows < 5000           # ~viewport-sized, not 140k
    assert levels[0].requests == []              # full-res never touched


def test_zoomed_in_reads_full_resolution_window_only(qapp):
    """A small depth window must read exactly that window at level 0."""
    viewer, levels = make_viewer()
    viewer._plot.setYRange(150.0, 150.5, padding=0)   # ~234 rows at this step
    viewer._refresh()

    assert viewer._current_level == 0
    rows = levels[0].requested_rows()
    assert 100 < rows < 1000
    assert all(lvl.requests == [] for lvl in levels[1:])


def test_level_selection_is_monotone_in_zoom(qapp):
    """Wider spans must pick coarser levels; a middle span a middle level."""
    viewer, _levels = make_viewer()
    picked = []
    for span in (300.0, 40.0, 4.0, 0.4):
        viewer._plot.setYRange(150.0, min(300.0, 150.0 + span), padding=0)
        viewer._refresh()
        picked.append(viewer._current_level)
    assert picked == sorted(picked, reverse=True)
    assert picked[0] > picked[1] > picked[2] > picked[3]
    assert 0 < picked[1] < viewer.n_levels - 1   # a genuine middle level


def test_panning_reads_only_the_new_window(qapp):
    """Panning to a new depth range must issue a fresh bounded window read."""
    viewer, levels = make_viewer()
    viewer._plot.setYRange(10.0, 11.0, padding=0)
    viewer._refresh()
    first = levels[viewer._current_level].requests[-1]
    viewer._plot.setYRange(200.0, 201.0, padding=0)
    viewer._refresh()
    second = levels[viewer._current_level].requests[-1]
    assert first != second
    assert levels[viewer._current_level].requested_rows() < 5000


def test_full_resolution_not_loaded_at_open(qapp):
    """Opening must not materialise level 0 (the SVD control's only need)."""
    viewer, _levels = make_viewer()
    assert viewer._raw_cache is None


def test_svd_materialises_full_resolution_on_demand(qapp):
    """Only touching the SVD control may load the whole log."""
    viewer, _levels = make_viewer(n_rows=2000)
    assert viewer._raw_cache is None
    viewer._apply_svd(1)
    assert viewer._raw_cache is not None
    assert viewer._svd_removed == 1
    viewer._apply_svd(0)
    assert viewer._svd_removed == 0


def test_descending_cache_is_rejected(qapp):
    """A depth-descending pyramid cannot drive the depth axis; say so clearly."""
    with pytest.raises(ValueError, match="depth-descending"):
        make_viewer(descending=True)


def test_current_window_is_bounded_and_full_resolution(qapp):
    """current_window serves the visible rows at level 0 for labeling."""
    viewer, _levels = make_viewer()
    viewer._plot.setYRange(150.0, 150.5, padding=0)
    viewer._refresh()
    image, depth = viewer.current_window()
    assert image.shape[0] == depth.shape[0]
    assert 100 < image.shape[0] < 1000
    assert image.shape[1] == 360
