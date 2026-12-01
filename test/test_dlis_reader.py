"""Tests for deeplogger.dlis_reader.

dlisio is read-only, so there is no way to synthesise a DLIS fixture the way
test_las_reader.py synthesises a LAS one. The pure functions are therefore tested
against hand-built arrays, and the file-level tests run against a real WellCAD
export when one is reachable, skipping otherwise (same convention as the
``_REAL_ATV`` tests in test_las_reader.py).

Point ``DEEPLOGGER_DLSI_DIR`` at a directory of WellCAD DLIS exports to enable the
real-data tests, e.g.::

    DEEPLOGGER_DLSI_DIR="/path/to/GTB logging data" pytest test/test_dlis_reader.py
"""

import os
import textwrap
from pathlib import Path

import numpy as np
import pytest

from deeplogger.config import DataType
from deeplogger.dlis_reader import (
    DlisBoreholeLog,
    DlisHeader,
    _unpack_otv,
    read_dlis_data,
    read_dlis_header,
)

_DLSI_DIR = Path(os.environ.get("DEEPLOGGER_DLSI_DIR", "data/GTB_logging_data"))
_REAL_ATV = _DLSI_DIR / "MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis"
_REAL_OTV = _DLSI_DIR / "MB1_20191010_OPTV_ETH_UP_1_Image.dlis"
_real_atv = pytest.mark.skipif(not _REAL_ATV.is_file(), reason="real DLIS data not present")
_real_otv = pytest.mark.skipif(not _REAL_OTV.is_file(), reason="real DLIS data not present")


def _stub_header(**overrides) -> DlisHeader:
    """A DlisHeader with the MB1 ATV values, overridable per test."""
    values = dict(
        start_depth=294.8169,
        stop_depth=1.1294,
        step=-0.0020833,
        null_value=-999.0,
        data_type=DataType.ATV,
        n_azimuth=360,
        frame_name="F0000",
        index_channel="DEPTH",
        image_channel="AMPLITUDE",
        index_units="m",
        direction="DECREASING",
        version="1.0",
    )
    values.update(overrides)
    return DlisHeader(**values)


# --- _unpack_otv --------------------------------------------------------------


def test_unpack_otv_known_pixels():
    """0x00RRGGBB samples should unpack to (R, G, B) in that channel order."""
    packed = np.array([[0x00010203, 0x00AABBCC, 0x00000000]], dtype=np.uint32)
    rgb = _unpack_otv(packed)
    assert rgb.shape == (1, 3, 3)
    assert rgb.dtype == np.uint8
    assert rgb[0, 0].tolist() == [1, 2, 3]
    assert rgb[0, 1].tolist() == [0xAA, 0xBB, 0xCC]
    assert rgb[0, 2].tolist() == [0, 0, 0]


def test_unpack_otv_absent_element_is_white():
    """The RP66 absent sentinel 0xFFFFFFFF should surface as white, not as NaN."""
    rgb = _unpack_otv(np.array([[0xFFFFFFFF]], dtype=np.uint32))
    assert rgb[0, 0].tolist() == [255, 255, 255]


def test_unpack_otv_preserves_row_structure():
    """Unpacking should keep depth as axis 0 and azimuth as axis 1."""
    packed = np.arange(6, dtype=np.uint32).reshape(2, 3) * 0x00010101
    rgb = _unpack_otv(packed)
    assert rgb.shape == (2, 3, 3)
    assert rgb[1, 2].tolist() == [5, 5, 5]


# --- header validation --------------------------------------------------------


def test_read_dlis_header_missing_file(tmp_path: Path):
    """A nonexistent path should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_dlis_header(tmp_path / "does_not_exist.dlis")


def test_read_dlis_header_rejects_non_dlis(tmp_path: Path):
    """A text file wearing a .dlis extension should raise ValueError, not dlisio internals."""
    p = tmp_path / "not_dlis.dlis"
    p.write_text("this is not an RP66 file\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a readable RP66 DLIS file"):
        read_dlis_header(p)


# --- read_dlis_data argument handling ----------------------------------------


@pytest.mark.parametrize("bad", [(2, 1), (-1, 3), (1, 1)])
def test_read_dlis_data_invalid_slice(tmp_path: Path, bad):
    """Invalid row slices should raise ValueError before any file access."""
    p = tmp_path / "unused.dlis"
    with pytest.raises(ValueError, match="row_slice"):
        read_dlis_data(p, header=_stub_header(), row_slice=bad)


# --- DlisBoreholeLog coordinate mapping --------------------------------------


def _log_with_depth(depth: np.ndarray, **header_kw) -> DlisBoreholeLog:
    """A DlisBoreholeLog with an injected depth vector (no file access)."""
    descending = depth.size > 1 and depth[0] > depth[-1]
    header = _stub_header(
        start_depth=float(depth[0]) if depth.size else 0.0,
        stop_depth=float(depth[-1]) if depth.size else 0.0,
        direction="DECREASING" if descending else "INCREASING",
        **header_kw,
    )
    return DlisBoreholeLog(
        path=Path("unused.dlis"), header=header, _depth_vector=depth
    )


def test_depth_to_row_descending():
    """depth_to_row must work on a DECREASING (up-pass) depth vector."""
    log = _log_with_depth(np.array([30.0, 20.0, 10.0, 0.0]))
    assert log.direction == "DECREASING"
    assert log.depth_to_row(30.0) == 0   # shallowest sample is row 0
    assert log.depth_to_row(0.0) == 3    # deepest sample is the last row
    assert log.depth_to_row(20.1) == 1   # 20 is nearer than 30
    assert log.depth_to_row(19.9) == 1   # 20 is nearer than 10
    assert log.row_to_depth(2) == 10.0


def test_depth_to_row_descending_nearest_neighbour():
    """The nearer of the two bracketing rows should win, in storage order."""
    log = _log_with_depth(np.array([100.0, 90.0, 80.0, 70.0]))
    assert log.depth_to_row(94.0) == 1   # 90 is nearer than 100
    assert log.depth_to_row(96.0) == 0   # 100 is nearer than 90
    assert log.depth_to_row(85.0) == 2   # 80 is nearer than 90


def test_depth_to_row_clamps_out_of_range():
    """Depths outside the logged interval should clamp to the first/last row."""
    log = _log_with_depth(np.array([30.0, 20.0, 10.0]))
    assert log.depth_to_row(999.0) == 0   # shallower than the whole log
    assert log.depth_to_row(-999.0) == 2  # deeper than the whole log


def test_depth_to_row_ascending_matches_las_semantics():
    """On an INCREASING vector the mapping should behave like BoreholeLog's."""
    log = _log_with_depth(np.array([0.0, 10.0, 20.0, 30.0]))
    assert log.direction == "INCREASING"
    assert log.depth_to_row(0.0) == 0
    assert log.depth_to_row(30.0) == 3
    assert log.depth_to_row(14.0) == 1


def test_depth_to_row_empty_log():
    """An empty depth vector should map any depth to row 0 without raising."""
    log = _log_with_depth(np.array([]))
    assert log.n_rows == 0
    assert log.depth_to_row(12.0) == 0


def test_row_to_depth_out_of_range():
    """row_to_depth should raise IndexError outside [0, n_rows)."""
    log = _log_with_depth(np.array([30.0, 20.0]))
    assert log.row_to_depth(0) == 30.0
    with pytest.raises(IndexError):
        log.row_to_depth(2)
    with pytest.raises(IndexError):
        log.row_to_depth(-1)


def test_header_passthroughs():
    """The BoreholeLog-style properties should forward to the header."""
    log = DlisBoreholeLog(path=Path("x.dlis"), header=_stub_header(), diameter=0.076)
    assert log.data_type is DataType.ATV
    assert log.n_azimuth == 360
    assert log.start_depth == pytest.approx(294.8169)
    assert log.stop_depth == pytest.approx(1.1294)
    assert log.direction == "DECREASING"
    assert log.diameter == 0.076


def test_to_zarr_writes_pyramid_and_records_direction(tmp_path: Path, monkeypatch):
    """to_zarr should flip a descending log to ascending and record its direction.

    Uses a stubbed read() so the wiring is tested without a multi-hundred-MB
    DLIS file. The cache must come back depth-ascending (the pyramid, viewer
    and labeler all assume that) with the rows reversed accordingly.
    """
    from deeplogger.pyramid import read_zarr_pyramid

    depth = np.array([30.0, 20.0, 10.0, 0.0])
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    log = DlisBoreholeLog(
        path=Path("MB1_Amplitude.dlis"),
        header=_stub_header(
            start_depth=30.0, stop_depth=0.0, n_azimuth=4
        ),
        diameter=0.076,
    )
    monkeypatch.setattr(log, "read", lambda row_slice=None: (depth, data))

    store = log.to_zarr(tmp_path / "cache", min_rows=1)
    assert store == tmp_path / "cache" / "MB1_Amplitude.zarr"

    levels, z_depth, attrs = read_zarr_pyramid(store)
    np.testing.assert_array_equal(levels[0][:], data[::-1])
    np.testing.assert_allclose(z_depth, depth[::-1])
    assert bool(np.all(np.diff(z_depth) > 0))   # cache is depth-ascending
    assert attrs["data_type"] is DataType.ATV
    assert attrs["n_azimuth"] == 4
    assert attrs["diameter"] == 0.076
    assert attrs["direction"] == "DECREASING"   # source direction preserved
    assert attrs["n_levels"] == 3


# --- real-data tests ----------------------------------------------------------


@_real_atv
def test_real_atv_header():
    """The MB1 ATV amplitude export should report 360 azimuths, descending."""
    h = read_dlis_header(_REAL_ATV)
    assert h.data_type is DataType.ATV
    assert h.n_azimuth == 360
    assert h.direction == "DECREASING"
    assert h.index_channel == "DEPTH"
    assert h.image_channel == "AMPLITUDE"
    assert h.index_units == "m"
    assert h.null_value == pytest.approx(-999.0)
    assert h.version == "1.0"
    assert h.start_depth == pytest.approx(294.8169, abs=1e-3)
    assert h.stop_depth == pytest.approx(1.1294, abs=1e-3)
    assert h.step == pytest.approx(-1.0 / 480.0, rel=1e-4)


@_real_atv
def test_real_atv_window_shape_and_order():
    """A windowed read should be (N, 360) float32 with depth descending."""
    h = read_dlis_header(_REAL_ATV)
    depth, data = read_dlis_data(_REAL_ATV, header=h, row_slice=(0, 512))
    assert depth.shape == (512,)
    assert data.shape == (512, 360)
    assert data.dtype == np.float32
    assert depth.dtype == np.float64
    assert bool(np.all(np.diff(depth) < 0))
    assert depth[0] == pytest.approx(h.start_depth, abs=1e-3)


@_real_atv
def test_real_atv_absent_elements_become_nan():
    """The -999.0 ABSENT-ELEMENT sentinel should be mapped to NaN."""
    _h, data = read_dlis_data(_REAL_ATV, row_slice=(0, 2048))
    assert not np.any(data == np.float32(-999.0))
    assert np.isnan(data).any()


@_real_atv
def test_real_atv_slice_past_end_is_empty():
    """A slice beyond the frame should yield empty arrays of the right shape."""
    h = read_dlis_header(_REAL_ATV)
    depth, data = read_dlis_data(_REAL_ATV, header=h, row_slice=(10**7, 10**7 + 5))
    assert depth.shape == (0,)
    assert data.shape == (0, 360)
    assert data.dtype == np.float32


@_real_atv
def test_real_atv_borehole_log_roundtrip():
    """depth_to_row / row_to_depth should invert on the real descending log."""
    log = DlisBoreholeLog.open(_REAL_ATV, diameter=0.076)
    assert log.n_rows > 100000
    row = log.depth_to_row(150.0)
    assert abs(log.row_to_depth(row) - 150.0) < abs(log.header.step) * 1.5


@_real_atv
def test_real_atv_matches_las_reader_bitwise(tmp_path: Path):
    """Writing a DLIS window out as LAS 3.0 and reading it back with the LAS
    reader must reproduce the same arrays, proving the two readers agree."""
    from deeplogger.las_reader import read_las_data

    depth, data = read_dlis_data(_REAL_ATV, row_slice=(1000, 1400))
    las = _write_las3_atv(tmp_path / "roundtrip.las", depth, data)

    las_depth, las_data = read_las_data(las)
    assert las_data.shape == data.shape
    assert las_data.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(las_data), np.isnan(data))
    np.testing.assert_array_equal(las_data[~np.isnan(data)], data[~np.isnan(data)])
    np.testing.assert_allclose(las_depth, depth, rtol=0, atol=1e-6)


@_real_otv
def test_real_otv_header_and_window():
    """The OTV RGB export should be 900 packed pixels per row, unpacked to uint8."""
    h = read_dlis_header(_REAL_OTV)
    assert h.data_type is DataType.OTV
    assert h.n_azimuth == 900
    assert h.image_channel == "IMAGE"
    depth, data = read_dlis_data(_REAL_OTV, header=h, row_slice=(0, 64))
    assert depth.shape == (64,)
    assert data.shape == (64, 900, 3)
    assert data.dtype == np.uint8


def _write_las3_atv(path: Path, depth: np.ndarray, data: np.ndarray) -> Path:
    """Write an (N, A) float32 image as a LAS 3.0 file the repo reader accepts.

    Values are emitted with 9 significant digits, which round-trips float32
    exactly, so a bitwise comparison against the DLIS array is meaningful.
    """
    null = -99999.0
    header = textwrap.dedent(f"""\
        ~VERSION INFORMATION
        VERS.               3.0  :CWLS LOG ASCII STANDARD - VERSION 3.0
        WRAP.                NO  :ONE LINE PER DEPTH STEP
        DLM.              COMMA  :DELIMITER
        ~WELL INFORMATION
        STRT.M          {depth[0]:.9g}  :FIRST INDEX VALUE
        STOP.M          {depth[-1]:.9g}  :LAST INDEX VALUE
        STEP.M          0.00000  :STEP
        NULL.            {null}  :NULL VALUE
        ~LOG_DEFINITION
        DEPTH.M                  :Depth      {{F}}
        ~LOG_DATA | LOG_DEFINITION
        """)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        nan = np.isnan(data)
        out = np.where(nan, null, data.astype(np.float64))
        for d, row in zip(depth, out):
            f.write(f"{d:.9g}," + ",".join(f"{v:.9g}" for v in row) + "\n")
    return path
