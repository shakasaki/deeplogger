"""Format dispatch for borehole televiewer logs.

The Bedretto/VALTER data arrives as LAS (2.0 and 3.0) and as RP66 v1 DLIS, and
WellCAD splits a single acquisition run across both. Callers should not have to
know which: :func:`open_log` picks the reader from the file extension and
returns an object with the shared ``BoreholeLog``-style interface
(``read``, ``depth_vector``, ``depth_to_row``, ``to_zarr``, ...).
"""

from __future__ import annotations

from pathlib import Path

from deeplogger.dlis_reader import DlisBoreholeLog
from deeplogger.las_reader import BoreholeLog

SUPPORTED_EXTENSIONS = (".las", ".dlis")


def open_log(path: str | Path, diameter: float | None = None):
    """Open a televiewer log, choosing the reader by file extension.

    Args:
        path: Path to a ``.las`` log (LAS 2.0 or 3.0) or a ``.dlis`` log
            (RP66 v1).
        diameter: Optional borehole diameter in meters. Not stored in either
            file format; it is carried for fracture picking downstream.

    Returns:
        A :class:`~deeplogger.las_reader.BoreholeLog` for ``.las`` or a
        :class:`~deeplogger.dlis_reader.DlisBoreholeLog` for ``.dlis``. Both
        expose the same read and coordinate-mapping interface, so callers can
        treat the result uniformly.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the extension is neither ``.las`` nor ``.dlis``.

    Examples:
        >>> log = open_log("MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis")
        >>> log.n_azimuth, log.direction
        (360, 'DECREASING')
        >>> log = open_log("MB7_ATV_unknown.las")
        >>> log.n_azimuth, log.direction
        (360, 'INCREASING')

    See Also:
        deeplogger.las_reader.BoreholeLog: The LAS-side object returned.
        deeplogger.dlis_reader.DlisBoreholeLog: The DLIS-side object returned.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".las":
        return BoreholeLog.open(path, diameter=diameter)
    if suffix == ".dlis":
        return DlisBoreholeLog.open(path, diameter=diameter)
    raise ValueError(
        f"Unsupported log extension {path.suffix!r} for {path.name}; "
        f"expected one of {SUPPORTED_EXTENSIONS}"
    )
