"""Tests for deeplogger.log_io extension-based reader dispatch."""

import os
import shutil
from pathlib import Path

import pytest

from deeplogger.dlis_reader import DlisBoreholeLog
from deeplogger.las_reader import BoreholeLog
from deeplogger.log_io import SUPPORTED_EXTENSIONS, open_log

_DLSI_DIR = Path(os.environ.get("DEEPLOGGER_DLSI_DIR", "data/GTB_logging_data"))
_REAL_DLSI = _DLSI_DIR / "MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis"
_REAL_LAS = Path("data/Bedretto_Input_HS/MB7/MB7_ATV_unknown.las")
_real_dlis = pytest.mark.skipif(not _REAL_DLSI.is_file(), reason="real DLIS data not present")

_SHARED_INTERFACE = (
    "read", "depth_vector", "n_rows", "depth_to_row", "row_to_depth",
    "to_zarr", "data_type", "n_azimuth", "start_depth", "stop_depth",
)


def test_open_log_las_returns_the_polars_reader():
    log = open_log(_REAL_LAS)
    assert isinstance(log, BoreholeLog)
    assert not isinstance(log, DlisBoreholeLog)
    assert log.n_azimuth == 360


@_real_dlis
def test_open_log_dlis_returns_the_dlisio_reader():
    log = open_log(_REAL_DLSI)
    assert isinstance(log, DlisBoreholeLog)
    assert log.direction == "DECREASING"
    assert log.n_azimuth == 360


def test_dispatch_is_case_insensitive(tmp_path: Path):
    upper = tmp_path / "MB7_ATV_unknown.LAS"
    shutil.copyfile(_REAL_LAS, upper)
    assert isinstance(open_log(upper), BoreholeLog)


def test_open_log_rejects_unknown_extensions(tmp_path: Path):
    p = tmp_path / "log.txt"
    p.write_text("not a log\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported log extension"):
        open_log(p)


def test_open_log_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        open_log(tmp_path / "absent.las")


def test_both_readers_expose_the_same_interface():
    """open_log's result must be usable without knowing which reader it is."""
    log = open_log(_REAL_LAS)
    for attr in _SHARED_INTERFACE:
        assert hasattr(log, attr), attr


def test_supported_extensions_are_the_two_readers():
    assert SUPPORTED_EXTENSIONS == (".las", ".dlis")
