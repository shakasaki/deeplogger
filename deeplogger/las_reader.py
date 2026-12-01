"""LAS reader for borehole televiewer data (polars-based), LAS 3.0 and 2.0.

Parses Acoustic (ATV) and Optical (OTV) Televiewer logs in the CWLS LAS ASCII
formats used by the Bedretto/VALTER datasets. Both revisions are supported
because the data arrives in both:

* **LAS 3.0** — the Polybox ``data/Bedretto_Input_HS`` image logs. Data-section
  marker ``~LOG_DATA``, per-column definitions in ``~LOG_DEFINITION``, and an
  explicit ``DLM`` delimiter (COMMA in these files).
* **LAS 2.0** — the WellCAD 1-D curve exports (azimuth, tilt, GR, temperature).
  Data-section marker ``~A``, curve mnemonics in ``~CURVE INFORMATION``, no
  ``DLM`` mnemonic, and fields padded with arbitrary runs of whitespace.

The revision is detected from the data-section marker rather than from ``VERS``,
which is the more reliable of the two in practice. For a LAS 2.0 curve file the
value columns are the curves named in ``~CURVE INFORMATION``, so ``n_azimuth``
reads as "number of non-depth columns" and ``data_type`` is ATV.

This is the reader used by the GUI, the preparation scripts and the notebooks.
The legacy pandas reader ``importLASv3.py`` was retired on 2026-12-01: it
skipped the first data row of every log (see CHANGELOG 2026-11-30).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from deeplogger.config import DataType

# DLM. mnemonic values mapped to the actual field separator used in the data
# section. Bedretto files use COMMA; the others are supported for robustness.
_DELIMITER_MAP = {"COMMA": ",", "SPACE": " ", "TAB": "\t"}

# Number of leading data rows inspected to infer ATV vs OTV. More than one is
# needed because an OTV log can open on a fully null row, whose cells hold the
# sentinel rather than "R.G.B" and would be misread as single-channel ATV.
_CLASSIFY_ROWS = 32


@dataclass
class LasHeader:
    """Structured metadata parsed from a LAS header (3.0 or 2.0).

    Attributes:
        start_depth: First index (depth) value in meters (STRT).
        stop_depth: Last index (depth) value in meters (STOP).
        step: Depth step in meters (STEP). A value of 0.0 signals irregular
            sampling, in which case the true depth must be read from the data
            column rather than reconstructed from start/step.
        null_value: Sentinel value marking missing measurements (NULL).
        delimiter: Field separator for the data section. Decoded from DLM for
            LAS 3.0; a single space for LAS 2.0, which has no DLM mnemonic and
            is treated as arbitrary-whitespace separated.
        data_type: DataType.ATV for single-channel amplitude logs,
            DataType.OTV for three-channel optical (RGB) logs.
        n_azimuth: Number of value columns (data fields excluding depth). For a
            LAS 2.0 curve file this is the number of curves, not an azimuth
            count; it is 0 for a depth-only export.
        first_data_line: Number of leading lines to skip to reach the first
            data row — the 1-based **LF-delimited** line number of the
            data-section marker (``~LOG_DATA`` for LAS 3.0, ``~A`` for LAS 2.0).
            Counted on LF rather than universal newlines because that is how
            polars splits the file; see :func:`read_las_header`.
        version: LAS format version string (VERS).
        curves: Mnemonics of the value columns in order, read from
            ``~CURVE INFORMATION`` (LAS 2.0) or ``~LOG_DEFINITION`` (LAS 3.0),
            with the depth/index mnemonic first. Empty if neither section was
            present. For a LAS 3.0 image log there is one entry per azimuth
            column, e.g. ``AMPLITUDE-HS[1]`` … ``AMPLITUDE-HS[360]``.
    """

    start_depth: float
    stop_depth: float
    step: float
    null_value: float
    delimiter: str
    data_type: DataType
    n_azimuth: int
    first_data_line: int
    version: str
    curves: list[str] = field(default_factory=list)


def _parse_mnemonic_line(line: str) -> tuple[str, str] | None:
    """Extract the mnemonic and its value from a LAS header line.

    A LAS header line has the form ``MNEM.UNIT  VALUE : DESCRIPTION``. Only the
    first dot (separating the mnemonic from its unit) is consumed, so any
    decimal point inside VALUE is preserved.

    Args:
        line: A single raw header line.

    Returns:
        A (mnemonic, value) tuple with surrounding whitespace stripped, or None
        if the line is not a mnemonic definition (no dot before the colon).

    Examples:
        >>> _parse_mnemonic_line("STRT.M          1.57816  :FIRST INDEX VALUE")
        ('STRT', '1.57816')
        >>> _parse_mnemonic_line("DLM.              COMMA  :DELIMITER")
        ('DLM', 'COMMA')
    """
    left = line.split(":", 1)[0]
    if "." not in left:
        return None
    mnem, rest = left.split(".", 1)
    rest = rest.strip()
    parts = rest.split(None, 1)
    if len(parts) == 2:
        value = parts[1].strip()  # parts[0] is the unit token; keep the value
    elif len(parts) == 1:
        value = parts[0]  # no unit token (e.g. "DLM.  COMMA")
    else:
        value = ""
    return mnem.strip(), value


def _split_data_row(row: str, delimiter: str) -> list[str]:
    """Split one data-section row on the header's delimiter.

    A whitespace delimiter means arbitrary runs of spaces (LAS 2.0 padding),
    which ``str.split()`` handles but ``str.split(" ")`` does not.

    Args:
        row: A raw data row.
        delimiter: Field separator from :class:`LasHeader`.

    Returns:
        The row's fields, in column order.
    """
    return row.split() if delimiter.isspace() else row.split(delimiter)


def read_las_header(path: str | Path) -> LasHeader:
    """Parse a LAS televiewer header without loading the data body.

    Scans only the header sections plus the first few data rows, so it is cheap
    even for multi-gigabyte logs. The LAS revision is taken from the
    data-section marker (``~LOG_DATA`` for 3.0, ``~A`` for 2.0), which also
    fixes the delimiter: LAS 3.0 declares one via ``DLM``, while LAS 2.0 has no
    such mnemonic and pads fields with arbitrary whitespace.

    The data type and column count are inferred from the data rows rather than
    from the definition section: an RGB-packed cell such as "131.120.46"
    contains two dots and marks an OTV log. Up to ``_CLASSIFY_ROWS`` rows are
    inspected so an OTV log that opens on a fully null row is not mistaken for
    a single-channel ATV log.

    Args:
        path: Path to a ``.las`` file in CWLS LAS 3.0 or 2.0 format.

    Returns:
        A LasHeader with depth bounds, sampling step, null sentinel, delimiter,
        inferred data type, value column count, data-section offset, format
        version and curve mnemonics.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If no data-section marker is present, no data row follows
            it, the required STRT/STOP keys are missing, or the data rows have
            no fields at all.

    Examples:
        >>> header = read_las_header("data/Bedretto_Input_HS/MB7/MB7_ATV_unknown.las")
        >>> header.data_type, header.n_azimuth, header.version
        (<DataType.ATV: 'atv'>, 360, '3.0')

    See Also:
        read_las_data: Reads the data body these offsets point to.
        deeplogger.log_io.open_log: Extension-based dispatch to this reader or
            to :mod:`deeplogger.dlis_reader`.
    """
    path = Path(path)
    keys: dict[str, str] = {}
    curves: list[str] = []
    section = ""
    marker_line: int | None = None
    is_v3 = False
    data_rows: list[str] = []

    # newline="\n" makes Python split lines exactly where polars' read_csv does.
    # WellCAD LAS 3.0 headers mix endings: the preamble is CRLF but the
    # ~LOG_DEFINITION block (one line per azimuth column) is bare-CR terminated,
    # so universal-newline iteration counts n_azimuth more lines than polars
    # sees and the data body would be entered that many rows late. Sub-lines are
    # still split on "\r" below so those header entries remain individually
    # parseable.
    with open(path, encoding="utf-8", errors="ignore", newline="\n") as f:
        for lineno, chunk in enumerate(f, start=1):
            for sub in chunk.split("\r"):
                stripped = sub.strip()
                if not stripped:
                    continue
                if marker_line is None:
                    if stripped.startswith(("~LOG_DATA", "~A")):
                        marker_line = lineno
                        is_v3 = stripped.startswith("~LOG_DATA")
                    elif stripped.startswith("~"):
                        section = stripped.upper()
                    elif not stripped.startswith("#"):
                        parsed = _parse_mnemonic_line(sub)
                        if parsed is not None:
                            keys[parsed[0]] = parsed[1]
                            if section.startswith(("~CURVE", "~LOG_DEFINITION")):
                                curves.append(parsed[0])
                else:
                    # Past the marker: only collecting rows to classify the log.
                    data_rows.append(stripped)
                    if len(data_rows) >= _CLASSIFY_ROWS:
                        break
            if len(data_rows) >= _CLASSIFY_ROWS:
                break

    if marker_line is None:
        raise ValueError(
            f"No '~LOG_DATA' (LAS 3.0) or '~A' (LAS 2.0) marker found in {path}"
        )
    if not data_rows:
        raise ValueError(f"No data rows found after the marker in {path}")
    for required in ("STRT", "STOP"):
        if required not in keys:
            raise ValueError(f"Missing required header key '{required}' in {path}")

    if is_v3:
        delimiter = _DELIMITER_MAP.get(keys.get("DLM", "COMMA").upper(), ",")
    else:
        delimiter = " "  # LAS 2.0 has no DLM; fields are whitespace-separated

    rows = [_split_data_row(r, delimiter) for r in data_rows]
    rows = [fields for fields in rows if fields]
    if not rows:
        raise ValueError(f"Data rows have no fields at all in {path}")
    # n_azimuth is 0 for a depth-only export (a ~CURVE INFORMATION section with
    # nothing but DEPT); that is valid LAS, it just carries no image.
    n_azimuth = len(rows[0]) - 1
    # An RGB-packed OTV cell ("R.G.B") has two dots; an ATV amplitude has <= 1,
    # and so does a null sentinel -- hence scanning more than one row.
    data_type = DataType.ATV
    for fields in rows:
        if any(cell.strip().count(".") >= 2 for cell in fields[1:]):
            data_type = DataType.OTV
            break

    return LasHeader(
        start_depth=float(keys["STRT"]),
        stop_depth=float(keys["STOP"]),
        step=float(keys.get("STEP", 0.0)),
        null_value=float(keys.get("NULL", "nan")),
        delimiter=delimiter,
        data_type=data_type,
        n_azimuth=n_azimuth,
        first_data_line=marker_line,
        version=keys.get("VERS", ""),
        curves=curves,
    )


def _read_atv_data(df: pl.DataFrame, header: LasHeader) -> np.ndarray:
    """Convert the string columns of an ATV data frame to a float32 image.

    Args:
        df: Data frame whose columns are the raw string fields (depth first).
        header: Parsed header, used for the null sentinel.

    Returns:
        Amplitude array of shape (N, n_azimuth), dtype float32, with cells equal
        to the null sentinel replaced by NaN.
    """
    azimuth_cols = df.columns[1:]
    data = (
        df.select(azimuth_cols)
        .with_columns(pl.all().str.strip_chars().cast(pl.Float32))
        .to_numpy()
        .astype(np.float32, copy=False)
    )
    if not data.flags.writeable:
        # A single-value-column frame comes back as a zero-copy, read-only view
        # of its Arrow buffer. LAS 2.0 curve files (one curve per file) take
        # that path, so the null masking below would raise without this copy.
        data = data.copy()
    if not np.isnan(header.null_value):
        data[data == np.float32(header.null_value)] = np.nan
    return data


def _read_otv_data(df: pl.DataFrame, header: LasHeader) -> np.ndarray:
    """Convert the "R.G.B" string columns of an OTV data frame to a uint8 image.

    Rows the camera did not acquire hold the null sentinel (``-99999.0`` in the
    Bedretto logs) in every azimuth cell instead of a colour. Such a cell splits
    into fewer than three parts and cannot be cast to uint8, so it is detected
    structurally — a missing second or third part — and mapped to white
    ``(255, 255, 255)``, matching how :mod:`deeplogger.dlis_reader` surfaces an
    absent OTV sample. A ``uint8`` image cannot carry a NaN.

    Args:
        df: Data frame whose columns are the raw string fields (depth first);
            each azimuth cell is a dot-packed RGB triplet such as "131.120.46".
        header: Parsed header, used for the azimuth count.

    Returns:
        RGB array of shape (N, n_azimuth, 3), dtype uint8, with null rows white.
    """
    exprs = []
    white = pl.lit(255, dtype=pl.UInt8)
    for i, col in enumerate(df.columns[1:]):
        rgb = pl.col(col).str.split_exact(".", 2)  # -> struct(field_0, field_1, field_2)
        parts = [rgb.struct.field(f"field_{j}") for j in range(3)]
        # Anything short of a full R.G.B triplet is the null sentinel, not a colour.
        absent = parts[1].is_null() | parts[2].is_null()
        for j, part in enumerate(parts):
            exprs.append(
                pl.when(absent)
                .then(white)
                .otherwise(part.cast(pl.UInt8, strict=False).fill_null(255))
                .alias(f"c{i}_{j}")
            )
    flat = df.select(exprs).to_numpy().astype(np.uint8, copy=False)
    # Columns are laid out r,g,b per azimuth, in azimuth order -> (N, n_az, 3).
    return flat.reshape(flat.shape[0], header.n_azimuth, 3)


def _read_whitespace_frame(
    path: Path, skip_rows: int, n_rows: int | None
) -> pl.DataFrame | None:
    """Read a whitespace-separated LAS data section into a string DataFrame.

    LAS 2.0 pads fields with arbitrary runs of spaces, which polars cannot
    express as a single-character separator. The wanted lines are re-joined with
    single spaces and parsed from memory. Only curve-sized files take this path;
    the multi-gigabyte LAS 3.0 image logs are comma-delimited and stream
    straight through polars.

    Args:
        path: Path to the ``.las`` file.
        skip_rows: Number of leading lines to skip, up to and including the
            data-section marker.
        n_rows: Maximum number of data rows to read, or None for all.

    Returns:
        A string DataFrame of the data rows, or None if the slice falls past the
        end of the data section.
    """
    lines: list[str] = []
    # newline="\n" so the skipped-line count matches first_data_line, which is
    # itself an LF-line number (see read_las_header).
    with open(path, encoding="utf-8", errors="ignore", newline="\n") as f:
        for _ in range(skip_rows):
            if next(f, None) is None:
                return None
        for line in f:
            if n_rows is not None and len(lines) >= n_rows:
                break
            stripped = line.strip()
            if stripped.startswith("~"):
                break  # a following section terminates the data body
            if stripped:
                lines.append(" ".join(stripped.split()))
    if not lines:
        return None
    return pl.read_csv(
        io.StringIO("\n".join(lines)),
        has_header=False,
        separator=" ",
        infer_schema_length=0,  # read every column as a string
    )


def read_las_data(
    path: str | Path,
    header: LasHeader | None = None,
    row_slice: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the data section of a LAS televiewer log into numpy arrays.

    Reads either the whole log (the conversion path) or a contiguous range of
    rows (the lazy, windowed path). The data body is read as strings via polars
    because the whitespace-padded ATV numerics defeat numeric type inference and
    OTV cells must be split on "." regardless.

    Args:
        path: Path to a ``.las`` file in CWLS LAS 3.0 or 2.0 format.
        header: A precomputed LasHeader to avoid re-parsing; read from ``path``
            if None.
        row_slice: Half-open ``(start, stop)`` row indices into the data section
            (0-based). None reads all rows.

    Returns:
        A ``(depth, data)`` tuple:
          - ``depth``: float64 array of shape (N,), the real depth column.
          - ``data``: for ATV, a float32 array of shape (N, n_azimuth) with the
            null sentinel mapped to NaN; for OTV, a uint8 array of shape
            (N, n_azimuth, 3) with null rows white.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If ``row_slice`` is invalid (start < 0 or stop <= start), or
            a data row's field count does not match ``n_azimuth + 1``.

    Examples:
        >>> header = read_las_header("log.las")
        >>> depth, data = read_las_data("log.las", header, row_slice=(0, 360))
        >>> depth.shape, data.shape
        ((360,), (360, 360))

    See Also:
        read_las_header: Parses the metadata used to locate the data section.
    """
    path = Path(path)
    if header is None:
        header = read_las_header(path)

    if row_slice is not None:
        start, stop = row_slice
        if start < 0 or stop <= start:
            raise ValueError(f"Invalid row_slice {row_slice}: need 0 <= start < stop")
        skip_rows = header.first_data_line + start
        n_rows: int | None = stop - start
    else:
        skip_rows = header.first_data_line
        n_rows = None

    try:
        if header.delimiter.isspace():
            df = _read_whitespace_frame(path, skip_rows, n_rows)
        else:
            df = pl.read_csv(
                path,
                has_header=False,
                separator=header.delimiter,
                skip_rows=skip_rows,
                n_rows=n_rows,
                infer_schema_length=0,  # read every column as a string
            )
    except pl.exceptions.NoDataError:
        df = None  # the requested slice falls past the end of the data section
    except pl.exceptions.PolarsError as exc:  # ragged/corrupt data section
        raise ValueError(f"Failed to parse data section of {path}: {exc}") from exc

    if df is None or df.height == 0:
        depth = np.empty((0,), dtype=np.float64)
        if header.data_type is DataType.OTV:
            return depth, np.empty((0, header.n_azimuth, 3), dtype=np.uint8)
        return depth, np.empty((0, header.n_azimuth), dtype=np.float32)

    if df.width != header.n_azimuth + 1:
        raise ValueError(
            f"Expected {header.n_azimuth + 1} columns but found {df.width} in {path}"
        )

    depth = df[df.columns[0]].str.strip_chars().cast(pl.Float64).to_numpy()
    if header.n_azimuth == 0:
        # Depth-only export: a valid LAS file with no value curve to return.
        return depth, np.empty((depth.shape[0], 0), dtype=np.float32)
    if header.data_type is DataType.OTV:
        return depth, _read_otv_data(df, header)
    return depth, _read_atv_data(df, header)


@dataclass
class BoreholeLog:
    """A single televiewer log, bundling its metadata with data access.

    This is the object the GUI holds per opened log. It is a thin façade over
    the module-level reader functions: it caches the header (and, on first use,
    the depth column) and offers windowed reads plus depth/row coordinate
    mapping, so callers need not thread loose arrays and parameters around.

    The depth vector is assumed to increase monotonically down the borehole,
    which holds for the Bedretto logs.

    Attributes:
        path: Path to the source ``.las`` file.
        header: Parsed LAS header.
        diameter: Borehole diameter in meters. Not stored in the LAS file; it is
            supplied separately and is required for sinusoidal fracture picking.
    """

    path: Path
    header: LasHeader
    diameter: float | None = None
    _depth_vector: np.ndarray | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def open(cls, path: str | Path, diameter: float | None = None) -> "BoreholeLog":
        """Open a log and parse its header.

        Args:
            path: Path to a ``.las`` file in CWLS LAS 3.0 format.
            diameter: Optional borehole diameter in meters (for picking).

        Returns:
            A BoreholeLog with its header parsed; data is read on demand.

        Examples:
            >>> log = BoreholeLog.open("log.las", diameter=0.076)
            >>> log.data_type
            <DataType.ATV: 'atv'>
        """
        path = Path(path)
        return cls(path=path, header=read_las_header(path), diameter=diameter)

    @property
    def data_type(self) -> DataType:
        """The log's data type (ATV or OTV)."""
        return self.header.data_type

    @property
    def n_azimuth(self) -> int:
        """Number of azimuth columns."""
        return self.header.n_azimuth

    @property
    def start_depth(self) -> float:
        """First index depth in meters (from the header)."""
        return self.header.start_depth

    @property
    def stop_depth(self) -> float:
        """Last index depth in meters (from the header)."""
        return self.header.stop_depth

    def read(
        self, row_slice: tuple[int, int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read the whole log or a contiguous range of rows.

        Args:
            row_slice: Half-open ``(start, stop)`` row indices, or None for all.

        Returns:
            A ``(depth, data)`` tuple, as returned by :func:`read_las_data`.
        """
        return read_las_data(self.path, header=self.header, row_slice=row_slice)

    @property
    def depth_vector(self) -> np.ndarray:
        """Full depth column in meters, read once and cached.

        Reads only the first column of the data section, so it touches the file
        once per log. Needed for coordinate mapping and ``n_rows``.

        For a delimited (LAS 3.0) log only the first column is parsed. A
        whitespace-separated (LAS 2.0) log has no fixed field offsets to select
        on, so the data section is read whole and the depth column kept; those
        files are curve-sized, so the cost is of the same order.
        """
        if self._depth_vector is None:
            if self.header.delimiter.isspace():
                self._depth_vector = read_las_data(self.path, header=self.header)[0]
            else:
                df = pl.read_csv(
                    self.path,
                    has_header=False,
                    separator=self.header.delimiter,
                    skip_rows=self.header.first_data_line,
                    columns=[0],
                    infer_schema_length=0,
                )
                self._depth_vector = (
                    df[df.columns[0]].str.strip_chars().cast(pl.Float64).to_numpy()
                )
        return self._depth_vector

    @property
    def n_rows(self) -> int:
        """Number of data rows (depth samples)."""
        return int(self.depth_vector.shape[0])

    def depth_to_row(self, depth_m: float) -> int:
        """Return the row index whose depth is closest to ``depth_m``.

        Args:
            depth_m: Target depth in meters.

        Returns:
            The nearest row index, clamped to ``[0, n_rows - 1]``.
        """
        depth = self.depth_vector
        idx = int(np.searchsorted(depth, depth_m))
        if idx <= 0:
            return 0
        if idx >= depth.shape[0]:
            return depth.shape[0] - 1
        # searchsorted gives the left insertion point; pick the closer neighbour.
        return idx if (depth[idx] - depth_m) < (depth_m - depth[idx - 1]) else idx - 1

    def row_to_depth(self, row: int) -> float:
        """Return the depth in meters at a given row index.

        Args:
            row: Row index in ``[0, n_rows - 1]``.

        Returns:
            The depth in meters at that row.

        Raises:
            IndexError: If ``row`` is out of range.
        """
        if row < 0 or row >= self.n_rows:
            raise IndexError(f"row {row} out of range [0, {self.n_rows})")
        return float(self.depth_vector[row])

    def to_zarr(
        self,
        cache_dir: str | Path,
        min_rows: int = 2048,
        factor: int = 2,
        chunk_rows: int = 4096,
    ) -> Path:
        """Convert this log to a cached multiscale zarr pyramid.

        Reads the whole log, builds a depth-axis pyramid, and writes it (with a
        depth vector and metadata) to ``<cache_dir>/<stem>.zarr``. This is the
        "Convert & cache" action; it loads the full log into memory once.

        Args:
            cache_dir: Directory for the zarr cache (created if needed).
            min_rows: Coarsest-level target row count for the pyramid.
            factor: Per-level depth downsampling factor.
            chunk_rows: Chunk size along the depth axis in the zarr store.

        Returns:
            Path to the written zarr group.

        See Also:
            deeplogger.pyramid.build_depth_pyramid, write_zarr_pyramid.
        """
        from deeplogger.pyramid import build_depth_pyramid, write_zarr_pyramid

        depth, data = self.read()
        levels = build_depth_pyramid(data, min_rows=min_rows, factor=factor)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        store_path = cache_dir / f"{self.path.stem}.zarr"
        write_zarr_pyramid(
            store_path,
            levels,
            depth,
            data_type=self.data_type,
            n_azimuth=self.n_azimuth,
            diameter=self.diameter,
            start_depth=self.start_depth,
            stop_depth=self.stop_depth,
            factor=factor,
            chunk_rows=chunk_rows,
        )
        return store_path
