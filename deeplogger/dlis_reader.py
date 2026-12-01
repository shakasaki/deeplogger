"""DLIS (RP66 v1) reader for borehole televiewer data (dlisio-based).

WellCAD exports the Bedretto/VALTER televiewer runs with the 2-D images as DLIS
(``ImageFloat4`` for the ATV amplitude/travel-time tracks, ``RGB`` for the OTV
colour image) and the 1-D curves as LAS. This module reads the DLIS side and
returns the same contract as :mod:`deeplogger.las_reader`, so either source can
feed the same pyramid cache, dataloader and viewer.

Two format differences are load-bearing and are surfaced rather than hidden:

* **Storage order.** Every WellCAD DLIS in the Bedretto set was written by an
  *upward* tool pass, so ``Frame.DIRECTION`` is ``DECREASING`` and row 0 is the
  *deepest* sample. The LAS image logs in ``data/Bedretto_Input_HS`` are all
  depth-ascending. Like :func:`~deeplogger.las_reader.read_las_data`, this
  reader returns rows in file order; check :attr:`DlisHeader.direction` before
  handing a log to code that assumes depth increases with the row index.
* **Missing samples.** RP66 flags absent samples with a channel-level
  ``ABSENT-ELEMENT`` value (``-999.0`` on the ATV image tracks, ``0xFFFFFFFF``
  on the OTV RGB track) instead of a NaN. dlisio reports attributes it does not
  model through ``BasicObject.stash``. ATV absent elements are mapped to NaN to
  match the LAS reader; OTV absent elements unpack to white ``(255, 255, 255)``
  because a ``uint8`` image cannot carry a NaN.

Note on random access: dlisio 1.x reads a whole ``Frame`` in one go
(:meth:`Frame.curves`) and offers no row-windowed read, so a ``row_slice``
still costs a full scan of the file. Callers that need repeated windows should
convert once with :meth:`DlisBoreholeLog.to_zarr` and read from the cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dlisio import dlis

from deeplogger.config import DataType

# RP66 marks missing samples per channel with an ABSENT-ELEMENT attribute. It is
# not one of the attributes dlisio models, so it arrives via BasicObject.stash.
_ABSENT_ELEMENT = "ABSENT-ELEMENT"


@dataclass
class DlisHeader:
    """Structured metadata parsed from the first frame of a DLIS file.

    Field names and meanings deliberately mirror
    :class:`~deeplogger.las_reader.LasHeader` so the two readers are
    interchangeable downstream; the DLIS-specific fields (frame and channel
    names, index direction) have no LAS counterpart.

    Attributes:
        start_depth: Depth in meters of the *first stored row*, i.e. the frame's
            ``INDEX-MAX`` for a ``DECREASING`` frame and ``INDEX-MIN`` for an
            ``INCREASING`` one. Matches ``LasHeader.start_depth`` (STRT), which
            is likewise the first index value rather than the shallowest depth.
        stop_depth: Depth in meters of the *last stored row*.
        step: Signed nominal depth step in meters (``Frame.SPACING``), negative
            for a ``DECREASING`` frame. Nominal only: depths are stored as
            float32, so consecutive differences quantise around this value and
            the true depth must be read from the index channel.
        null_value: The image channel's ``ABSENT-ELEMENT`` sentinel, or NaN if
            the channel declares none.
        data_type: DataType.ATV for a floating-point image channel (amplitude,
            travel time), DataType.OTV for an integer one (RGB colour image).
        n_azimuth: Number of azimuth samples per depth row, i.e. the image
            channel's ``DIMENSION``. For OTV each sample is one pixel packed as
            ``0x00RRGGBB``, so this is already the pixel count, not 3x it.
        frame_name: Name of the frame read (``F0000`` in the WellCAD exports).
        index_channel: Mnemonic of the depth/index channel (``DEPTH``).
        image_channel: Mnemonic of the image channel (``AMPLITUDE``,
            ``TRAVELTIME``, ``IMAGE``, and their ``-HS``/``-NM`` variants).
        index_units: Physical unit of the index channel (``m``).
        direction: ``Frame.DIRECTION`` upper-cased: ``"DECREASING"`` or
            ``"INCREASING"``.
        version: DLIS version from the storage label (``1.0``).
    """

    start_depth: float
    stop_depth: float
    step: float
    null_value: float
    data_type: DataType
    n_azimuth: int
    frame_name: str
    index_channel: str
    image_channel: str
    index_units: str
    direction: str
    version: str


def _open_dlis(path: Path):
    """Open a DLIS file, translating dlisio's parse failures into ValueError.

    dlisio raises ``EOFError`` or ``RuntimeError`` depending on where its scan of
    the file gives up; both mean the same thing to a caller. Normalising them
    matches how :mod:`deeplogger.las_reader` turns polars parse errors into
    ``ValueError``.

    Args:
        path: Path to the DLIS file.

    Returns:
        The :class:`dlisio.dlis.PhysicalFile`, usable as a context manager.

    Raises:
        ValueError: If the file is not a readable RP66 DLIS file.
    """
    try:
        return dlis.load(str(path))
    except (EOFError, RuntimeError) as exc:
        raise ValueError(f"{path.name} is not a readable RP66 DLIS file: {exc}") from exc


def _storage_version(logical_file) -> str:
    """Return the DLIS version recorded in the storage label, or "" if absent.

    Args:
        logical_file: An open :class:`dlisio.dlis.LogicalFile`.

    Returns:
        The version string (e.g. ``"1.0"``), or an empty string when the file
        has no storage unit label to read it from.
    """
    try:
        return str(logical_file.storage_label().get("version", ""))
    except Exception:  # noqa: BLE001 - a missing SUL must not block a data read
        return ""


def _absent_element(channel) -> float:
    """Return a channel's ABSENT-ELEMENT sentinel, or NaN if it declares none.

    Args:
        channel: A :class:`dlisio.dlis.Channel`.

    Returns:
        The sentinel as a float. NaN means "no sentinel declared", in which case
        no value is masked out.
    """
    absent = channel.stash.get(_ABSENT_ELEMENT)
    if not absent:
        return float("nan")
    return float(absent[0])


def _resolve_frame(logical_file, frame_name: str | None = None):
    """Return the frame to read from an open logical file.

    Args:
        logical_file: An open :class:`dlisio.dlis.LogicalFile`.
        frame_name: Frame to look up by name; the first frame is used when None.

    Returns:
        The matching :class:`dlisio.dlis.Frame`.

    Raises:
        ValueError: If the logical file has no frames, or ``frame_name`` does
            not match any of them.
    """
    frames = list(logical_file.frames)
    if not frames:
        raise ValueError(f"No frames in DLIS file {logical_file.storage_label()}")
    if frame_name is None:
        return frames[0]
    for frame in frames:
        if frame.name == frame_name:
            return frame
    raise ValueError(
        f"Frame {frame_name!r} not found; available: {[f.name for f in frames]}"
    )


def read_dlis_header(path: str | Path) -> DlisHeader:
    """Parse a DLIS televiewer header without reading the image data.

    Only the metadata objects are parsed, so this stays cheap even for the
    half-gigabyte OTV logs. ``dlis.load`` still scans the file once to build its
    record index (well under a second for the Bedretto logs).

    WellCAD writes one logical file holding one frame with two channels: the
    depth index and the image. The image channel is taken to be the frame's
    first non-index channel, and its element dtype decides the data type —
    floating point for the ATV amplitude/travel-time tracks, unsigned integer
    for the packed-RGB OTV track.

    Args:
        path: Path to a ``.dlis`` file in RP66 v1 format.

    Returns:
        A DlisHeader with depth bounds in storage order, signed step, absent
        sentinel, inferred data type, azimuth count, frame/channel names, index
        direction and DLIS version.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a readable RP66 DLIS file, holds no
            logical file, its first logical file has no frame, the frame has no
            channel other than its index, or the frame records neither
            ``INDEX-MIN`` nor ``INDEX-MAX``.

    Examples:
        >>> h = read_dlis_header("MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis")
        >>> h.data_type, h.n_azimuth, h.direction
        (<DataType.ATV: 'atv'>, 360, 'DECREASING')
        >>> round(h.start_depth, 4), round(h.stop_depth, 4)
        (294.8169, 1.1294)

    See Also:
        read_dlis_data: Reads the frame data this header describes.
        deeplogger.las_reader.read_las_header: The LAS-side counterpart.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such DLIS file: {path}")

    with _open_dlis(path) as files:
        if len(files) == 0:
            raise ValueError(f"No logical files found in {path}")
        # WellCAD writes a single logical file per export; a multi-file DLIS is
        # read from its first logical file, matching how the LAS reader treats
        # one file as one log.
        logical_file = files[0]
        frame = _resolve_frame(logical_file)
        channels = list(frame.channels)
        if not channels:
            raise ValueError(f"Frame {frame.name} in {path} has no channels")

        index_name = frame.index or channels[0].name
        image_channel = next((c for c in channels if c.name != index_name), None)
        if image_channel is None:
            raise ValueError(
                f"Frame {frame.name} in {path} holds only the index channel "
                f"{index_name!r}; expected a separate image channel"
            )
        index_channel = next((c for c in channels if c.name == index_name), channels[0])

        if frame.index_min is None or frame.index_max is None:
            raise ValueError(
                f"Frame {frame.name} in {path} records no INDEX-MIN/INDEX-MAX, "
                f"so the depth bounds cannot be determined without reading the data"
            )

        direction = str(frame.direction or "INCREASING").upper()
        index_min = float(frame.index_min)
        index_max = float(frame.index_max)
        descending = direction == "DECREASING"

        # Strip the subarray shape (e.g. ('<f4', (360,))) to get the element type.
        element_dtype = np.dtype(image_channel.dtype).base
        data_type = (
            DataType.OTV
            if np.issubdtype(element_dtype, np.unsignedinteger)
            else DataType.ATV
        )
        dimension = image_channel.dimension
        n_azimuth = int(dimension[0]) if dimension else 1

        return DlisHeader(
            start_depth=index_max if descending else index_min,
            stop_depth=index_min if descending else index_max,
            step=float(frame.spacing) if frame.spacing is not None else 0.0,
            null_value=_absent_element(image_channel),
            data_type=data_type,
            n_azimuth=n_azimuth,
            frame_name=frame.name,
            index_channel=index_channel.name,
            image_channel=image_channel.name,
            index_units=index_channel.units or "",
            direction=direction,
            version=_storage_version(logical_file),
        )


def _unpack_otv(raw: np.ndarray) -> np.ndarray:
    """Unpack ``0x00RRGGBB`` pixel samples into an (N, n_azimuth, 3) uint8 image.

    The WellCAD ``RGB`` track stores one 24-bit colour per azimuth sample in an
    unsigned integer, so the azimuth count is the channel dimension itself. An
    absent element (``0xFFFFFFFF``) unpacks to white ``(255, 255, 255)``.

    Args:
        raw: Integer array of shape (N, n_azimuth) of packed pixels.

    Returns:
        RGB array of shape (N, n_azimuth, 3), dtype uint8, channel order R, G, B
        to match :func:`deeplogger.las_reader.read_las_data`.
    """
    packed = np.asarray(raw, dtype=np.uint32)
    rgb = np.empty(packed.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = (packed >> 16) & 0xFF
    rgb[..., 1] = (packed >> 8) & 0xFF
    rgb[..., 2] = packed & 0xFF
    return rgb


def read_dlis_data(
    path: str | Path,
    header: DlisHeader | None = None,
    row_slice: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read the frame data of a DLIS televiewer log into numpy arrays.

    Rows come back in file order, which for the Bedretto up-pass logs means
    depth-descending (see :attr:`DlisHeader.direction`). Unlike the LAS reader,
    a ``row_slice`` does not avoid reading the whole frame: dlisio 1.x has no
    row-windowed access, so the full frame is read and then sliced.

    Args:
        path: Path to a ``.dlis`` file in RP66 v1 format.
        header: A precomputed DlisHeader to avoid re-parsing; read from ``path``
            if None.
        row_slice: Half-open ``(start, stop)`` row indices into the frame
            (0-based, in storage order). None reads all rows.

    Returns:
        A ``(depth, data)`` tuple:
          - ``depth``: float64 array of shape (N,), the real index-channel
            values, not reconstructed from start/step.
          - ``data``: for ATV, a float32 array of shape (N, n_azimuth) with the
            absent sentinel mapped to NaN; for OTV, a uint8 array of shape
            (N, n_azimuth, 3).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a readable RP66 DLIS file,
            ``row_slice`` is invalid (start < 0 or stop <= start), or the frame
            named by ``header`` cannot be found.

    Examples:
        >>> header = read_dlis_header("MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis")
        >>> depth, data = read_dlis_data(
        ...     "MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis", header, row_slice=(0, 512)
        ... )
        >>> depth.shape, data.shape
        ((512,), (512, 360))
        >>> float(depth[0]) > float(depth[-1])   # up-pass: depth decreases
        True

    See Also:
        read_dlis_header: Parses the metadata used to locate the image channel.
    """
    path = Path(path)
    if header is None:
        header = read_dlis_header(path)

    if row_slice is not None:
        start, stop = row_slice
        if start < 0 or stop <= start:
            raise ValueError(f"Invalid row_slice {row_slice}: need 0 <= start < stop")
    else:
        start = stop = None

    with _open_dlis(path) as files:
        if len(files) == 0:
            raise ValueError(f"No logical files found in {path}")
        frame = _resolve_frame(files[0], header.frame_name)
        curves = frame.curves()
        depth = np.asarray(curves[header.index_channel], dtype=np.float64).reshape(-1)
        raw = np.asarray(curves[header.image_channel])

    if start is not None:
        depth = depth[start:stop]
        raw = raw[start:stop]

    depth = np.ascontiguousarray(depth)
    if depth.shape[0] == 0:
        empty_shape = (0, header.n_azimuth)
        if header.data_type is DataType.OTV:
            return depth, np.empty(empty_shape + (3,), dtype=np.uint8)
        return depth, np.empty(empty_shape, dtype=np.float32)

    if header.data_type is DataType.OTV:
        return depth, _unpack_otv(raw)

    data = np.array(raw, dtype=np.float32)
    if not np.isnan(header.null_value):
        data[data == np.float32(header.null_value)] = np.nan
    return depth, data


@dataclass
class DlisBoreholeLog:
    """A single DLIS televiewer log, bundling its metadata with data access.

    Drop-in peer of :class:`~deeplogger.las_reader.BoreholeLog`: same attribute
    and method names, same ``(depth, data)`` return contract, so a DLIS log can
    be converted to the zarr pyramid the viewer and labeler consume.

    Unlike ``BoreholeLog``, the depth vector is *not* assumed to increase with
    the row index — WellCAD writes these logs from an upward pass, so row 0 is
    the deepest sample. :meth:`depth_to_row` handles either direction.

    Attributes:
        path: Path to the source ``.dlis`` file.
        header: Parsed DLIS header.
        diameter: Borehole diameter in meters. Not stored in the DLIS file; it
            is supplied separately and is required for sinusoidal fracture
            picking.
    """

    path: Path
    header: DlisHeader
    diameter: float | None = None
    _depth_vector: np.ndarray | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def open(
        cls, path: str | Path, diameter: float | None = None
    ) -> "DlisBoreholeLog":
        """Open a DLIS log and parse its header.

        Args:
            path: Path to a ``.dlis`` file in RP66 v1 format.
            diameter: Optional borehole diameter in meters (for picking).

        Returns:
            A DlisBoreholeLog with its header parsed; data is read on demand.

        Examples:
            >>> log = DlisBoreholeLog.open("MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis")
            >>> log.data_type, log.n_azimuth, log.direction
            (<DataType.ATV: 'atv'>, 360, 'DECREASING')
        """
        path = Path(path)
        return cls(path=path, header=read_dlis_header(path), diameter=diameter)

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
        """Depth in meters of the first stored row."""
        return self.header.start_depth

    @property
    def stop_depth(self) -> float:
        """Depth in meters of the last stored row."""
        return self.header.stop_depth

    @property
    def direction(self) -> str:
        """Depth direction of the stored rows (``"DECREASING"`` for up-passes)."""
        return self.header.direction

    def read(
        self, row_slice: tuple[int, int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read the whole log or a contiguous range of rows.

        Args:
            row_slice: Half-open ``(start, stop)`` row indices, or None for all.
                Either way the full frame is read from disk first.

        Returns:
            A ``(depth, data)`` tuple, as returned by :func:`read_dlis_data`.
        """
        return read_dlis_data(self.path, header=self.header, row_slice=row_slice)

    @property
    def depth_vector(self) -> np.ndarray:
        """Full depth column in meters, read once and cached.

        Costs a full frame read (dlisio has no column-only access) and is
        therefore far more expensive than the LAS equivalent; prefer
        :meth:`read` when the image is needed anyway.
        """
        if self._depth_vector is None:
            depth, _ = self.read()
            self._depth_vector = depth
        return self._depth_vector

    @property
    def n_rows(self) -> int:
        """Number of data rows (depth samples)."""
        return int(self.depth_vector.shape[0])

    def depth_to_row(self, depth_m: float) -> int:
        """Return the row index whose depth is closest to ``depth_m``.

        Works for both storage directions: a ``DECREASING`` frame is searched
        through its reversed (ascending) view and the index mapped back.

        Args:
            depth_m: Target depth in meters.

        Returns:
            The nearest row index, clamped to ``[0, n_rows - 1]``.
        """
        depth = self.depth_vector
        if depth.shape[0] == 0:
            return 0
        flipped = depth[0] > depth[-1]
        ascending = depth[::-1] if flipped else depth
        idx = int(np.searchsorted(ascending, depth_m))
        if idx <= 0:
            pos = 0
        elif idx >= ascending.shape[0]:
            pos = ascending.shape[0] - 1
        else:
            # searchsorted gives the left insertion point; pick the closer neighbour.
            nearer = (ascending[idx] - depth_m) < (depth_m - ascending[idx - 1])
            pos = idx if nearer else idx - 1
        return int(ascending.shape[0] - 1 - pos) if flipped else pos

    def row_to_depth(self, row: int) -> float:
        """Return the depth in meters at a given row index.

        Args:
            row: Row index in ``[0, n_rows - 1]``, in storage order.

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

        Reads the whole log once, builds a depth-axis pyramid, and writes it to
        ``<cache_dir>/<stem>.zarr``. A ``DECREASING`` (up-pass) log is flipped to
        depth-ascending here, because the pyramid, viewer and labeler all assume
        depth increases with the row index; the source direction is preserved in
        the store's ``direction`` attribute. :meth:`read` itself still returns
        rows in storage order.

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
        if self.direction == "DECREASING":
            # Consumers of the cache (pyramid, viewer, labeler, rasteriser) all
            # index depth as increasing with the row; normalise at this boundary
            # rather than in read(), which stays faithful to the file.
            depth = np.ascontiguousarray(depth[::-1])
            data = np.ascontiguousarray(data[::-1])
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
            extra_attrs={"direction": self.direction},
        )
        return store_path
