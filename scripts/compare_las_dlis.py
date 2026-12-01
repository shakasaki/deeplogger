#!/usr/bin/env python3
"""Compare the DLIS and LAS exports of one WellCAD televiewer run.

WellCAD exports the Bedretto GTB logging data with the 2-D televiewer images as
DLIS and the 1-D curves as LAS, sharing a run prefix but never a filename:

    MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis   (image, 360 azimuths)
    MB1_20191010_ATV_ETH_UP_3_Azimuth.las      (curve, LAS 2.0)

So the two readers can only be cross-checked on the quantity both files carry —
the depth index of the same acquisition. This script reports that comparison and,
optionally, the azimuth-reference relationship between the ``Amplitude``,
``-HS`` and ``-NM`` image variants of the run.

Both sides go through the repo's own readers: ``deeplogger.dlis_reader`` for the
image and ``deeplogger.las_reader`` for the curve (these exports are LAS 2.0,
which ``las_reader`` supports alongside the LAS 3.0 image logs).

Bitwise agreement between the two *readers* is asserted separately by
``test/test_dlis_reader.py::test_real_atv_matches_las_reader_bitwise``.

Usage:
    python scripts/compare_las_dlis.py --dlis-dir "/path/to/GTB logging data"
    python scripts/compare_las_dlis.py --dlis-dir ... --variants
"""

import argparse
import os
from pathlib import Path

import numpy as np

from deeplogger.dlis_reader import read_dlis_data, read_dlis_header
from deeplogger.las_reader import read_las_data, read_las_header

DEFAULT_RUN = "MB1_20191010_ATV_ETH_UP_3"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--dlis-dir",
        default=os.environ.get("DEEPLOGGER_DLSI_DIR", "data/GTB_logging_data"),
        help="Directory holding the WellCAD exports (default: $DEEPLOGGER_DLSI_DIR)",
    )
    p.add_argument("--run", default=DEFAULT_RUN, help=f"Run prefix (default: {DEFAULT_RUN})")
    p.add_argument("--image", default="Amplitude", help="Image track to compare (default: Amplitude)")
    p.add_argument("--curve", default="Azimuth", help="LAS curve to compare against (default: Azimuth)")
    p.add_argument("--n-probes", type=int, default=2001, help="Probe depths for the residual scan")
    p.add_argument(
        "--variants", action="store_true",
        help="Also report the azimuth roll between the plain/-HS/-NM image variants (slow)",
    )
    return p.parse_args()


def read_las_curve(path: Path, curve: str):
    """Read one named curve from a LAS file via :mod:`deeplogger.las_reader`.

    Args:
        path: Path to the ``.las`` file (LAS 3.0 or 2.0).
        curve: Mnemonic of the wanted value column, e.g. ``"Azimuth"``.

    Returns:
        A ``(header, depth, values)`` tuple, where ``values`` is the single
        requested column with null sentinels already mapped to NaN.

    Raises:
        SystemExit: If the file has no value column with that mnemonic.
    """
    header = read_las_header(path)
    names = [c.upper() for c in header.curves[1:]]  # drop the depth/index mnemonic
    if curve.upper() not in names:
        raise SystemExit(f"curve {curve!r} not in {path.name}; it has {header.curves}")
    depth, data = read_las_data(path, header=header)
    return header, depth, data[:, names.index(curve.upper())]


def describe(name: str, d: np.ndarray) -> dict:
    """Summarise a depth vector: count, order, step, extent."""
    diffs = np.diff(d.astype(np.float64))
    return {
        "name": name,
        "n": d.size,
        "first": float(d[0]),
        "last": float(d[-1]),
        "min": float(d.min()),
        "max": float(d.max()),
        "order": "descending" if diffs[0] < 0 else "ascending",
        "step_median": float(np.median(np.abs(diffs))),
        "step_mean": float(np.abs(diffs).mean()),
        "n_distinct_steps": int(np.unique(np.round(diffs, 12)).size),
        "monotonic": bool(np.all(diffs < 0) or np.all(diffs > 0)),
    }


def print_summary(s: dict) -> None:
    print(f"  {s['name']}")
    print(f"    rows          : {s['n']}")
    print(f"    first -> last : {s['first']:.6f} -> {s['last']:.6f} m   ({s['order']})")
    print(f"    extent        : [{s['min']:.6f}, {s['max']:.6f}] m")
    print(f"    step          : median {s['step_median']:.10f} m (1/{1/s['step_median']:.1f})"
          f"   mean {s['step_mean']:.10f} m")
    print(f"    distinct steps: {s['n_distinct_steps']}   strictly monotonic: {s['monotonic']}")


def best_roll(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """Cyclic azimuth roll k of ``b`` maximising the Pearson r against ``a``."""
    best_k, best_r = 0, -2.0
    for k in range(b.shape[1]):
        br = np.roll(b, k, axis=1)
        ok = np.isfinite(a) & np.isfinite(br)
        x, y = a[ok], br[ok]
        if x.size < 50 or x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best_r:
            best_k, best_r = k, r
    return best_k, best_r


def compare_variants(directory: Path, run: str, image: str) -> None:
    """Report the azimuth relationship between the plain/-HS/-NM image variants."""
    paths = {
        "plain": directory / f"{run}_{image}.dlis",
        "HS": directory / f"{run}_{image}-HS.dlis",
        "NM": directory / f"{run}_{image}-NM.dlis",
    }
    missing = [k for k, v in paths.items() if not v.is_file()]
    if missing:
        print(f"\n  skipped, missing variant file(s): {missing}")
        return

    grids, images = {}, {}
    for key, path in paths.items():
        depth, data = read_dlis_data(path)
        grids[key], images[key] = depth, data

    print("\n" + "=" * 78)
    print(f"AZIMUTH REFERENCE — {run} {image} / -HS / -NM")
    print("=" * 78)
    print(f"  depth grids identical: HS={np.array_equal(grids['plain'], grids['HS'])}"
          f"  NM={np.array_equal(grids['plain'], grids['NM'])}")

    step = max(1, grids["plain"].size // 300)
    sel = np.arange(0, grids["plain"].size, step)
    print(f"  comparing {sel.size} sampled rows\n")
    for key in ("HS", "NM"):
        a, b = images["plain"][sel], images[key][sel]
        # A per-row cyclic rotation preserves each row's multiset of values.
        same = sum(
            1 for i in range(a.shape[0])
            if np.allclose(np.sort(a[i][np.isfinite(a[i])]),
                           np.sort(b[i][np.isfinite(b[i])]), rtol=1e-5, atol=1e-3)
        )
        k, r = best_roll(a, b)
        per_row = [best_roll(a[i:i + 1], b[i:i + 1]) for i in range(0, a.shape[0], 12)]
        rolls = np.array([pk for pk, _ in per_row])
        rs = np.array([pr for _, pr in per_row])
        print(f"  plain vs {key:>2}:")
        print(f"    rows that are a pure cyclic permutation : {same}/{a.shape[0]}")
        print(f"    best single roll over all sampled rows  : k={k}  r={r:+.6f}")
        print(f"    per-row best roll  : median={np.median(rolls):.0f}"
              f"  range=[{rolls.min()}, {rolls.max()}]  std={rolls.std():.1f}")
        print(f"    r at the per-row best roll: median={np.median(rs):+.6f} min={rs.min():+.6f}")
        print(f"    -> a roll that DRIFTS with depth is tool-roll referencing;"
              f" r=1.0 means the samples are identical, only rotated\n")


def main() -> None:
    args = parse_args()
    directory = Path(args.dlis_dir)
    dlis_path = directory / f"{args.run}_{args.image}.dlis"
    las_path = directory / f"{args.run}_{args.curve}.las"

    for p in (dlis_path, las_path):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")

    header = read_dlis_header(dlis_path)

    print("=" * 78)
    print(f"LAS vs DLIS — run {args.run}")
    print("=" * 78)
    print(f"\nDLIS  {dlis_path.name}  ({dlis_path.stat().st_size/1e6:.0f} MB)")
    print(f"  frame={header.frame_name}  index={header.index_channel!r} ({header.index_units})"
          f"  image={header.image_channel!r}")
    print(f"  data_type={header.data_type.value}  n_azimuth={header.n_azimuth}"
          f"  direction={header.direction}  DLIS version={header.version}")
    print(f"  nominal step={header.step:.10f} m  absent-element={header.null_value}")
    print(f"  header depth bounds (storage order): {header.start_depth:.6f}"
          f" -> {header.stop_depth:.6f} m")

    print(f"\nLAS   {las_path.name}  ({las_path.stat().st_size/1e6:.0f} MB)")
    las_header, las_depth, las_values = read_las_curve(las_path, args.curve)
    print(f"  LAS version={las_header.version}  delimiter={las_header.delimiter!r}"
          f"  NULL={las_header.null_value}")
    print(f"  STRT={las_header.start_depth}  STOP={las_header.stop_depth}"
          f"  STEP={las_header.step}")
    print(f"  curves={las_header.curves}")
    n_null = int(np.isnan(las_values).sum())
    print(f"  curve {args.curve!r}: {las_values.size} rows, {n_null} null"
          f" ({100*n_null/las_values.size:.3f}%)")
    print(f"  header STRT matches the first row read: "
          f"{abs(las_depth[0] - las_header.start_depth) < 1e-6}")

    dlis_depth, dlis_image = read_dlis_data(dlis_path, header=header)
    print(f"\n  read_dlis_data -> depth {dlis_depth.shape} {dlis_depth.dtype},"
          f" image {dlis_image.shape} {dlis_image.dtype}")
    print(f"  image NaN (absent-element mapped): {int(np.isnan(dlis_image).sum())}"
          f" / {dlis_image.size} ({100*np.isnan(dlis_image).mean():.4f}%)")
    print(f"  header bounds match the data: "
          f"{abs(dlis_depth[0] - header.start_depth) < 1e-3} / "
          f"{abs(dlis_depth[-1] - header.stop_depth) < 1e-3}")

    print("\n" + "=" * 78)
    print("DEPTH INDEX COMPARISON (the only quantity both files carry)")
    print("=" * 78)
    s_dlis = describe(f"DLIS {header.image_channel} (storage order)", dlis_depth)
    s_las = describe(f"LAS DEPT (storage order)", las_depth)
    print_summary(s_dlis)
    print_summary(s_las)

    d_asc = dlis_depth[::-1] if s_dlis["order"] == "descending" else dlis_depth
    print(f"\n  row counts      : DLIS {s_dlis['n']} vs LAS {s_las['n']}"
          f"   (LAS - DLIS = {s_las['n'] - s_dlis['n']})")
    print(f"  storage order   : DLIS {s_dlis['order']} vs LAS {s_las['order']}")
    lo, hi = max(d_asc[0], las_depth[0]), min(d_asc[-1], las_depth[-1])
    print(f"  common interval : [{lo:.6f}, {hi:.6f}] = {hi - lo:.3f} m")

    exact = int(np.isin(np.round(las_depth, 6), np.round(d_asc, 6)).sum())
    print(f"  LAS depths landing exactly on a DLIS depth: {exact} / {las_depth.size}"
          f" ({100*exact/las_depth.size:.2f}%)")

    probes = np.linspace(lo, hi, args.n_probes)
    i_d = np.clip(np.searchsorted(d_asc, probes), 0, d_asc.size - 1)
    i_l = np.clip(np.searchsorted(las_depth, probes), 0, las_depth.size - 1)
    res = d_asc[i_d] - las_depth[i_l]
    half = 0.5 * (s_dlis["step_median"] + s_las["step_median"])
    print(f"\n  nearest-neighbour depth residual over {probes.size} probes:")
    print(f"    mean {res.mean():+.9f} m   rms {np.sqrt((res**2).mean()):.9f} m"
          f"   max |.| {np.abs(res).max():.9f} m")
    print(f"    mean half-sample of the two grids = {half:.9f} m"
          f"   -> residual is {'WITHIN' if np.abs(res).max() <= half * 1.5 else 'BEYOND'} one sample")
    print(f"    row index at the same depth: DLIS {int(np.median(i_d))} vs LAS {int(np.median(i_l))}"
          f" (offset {int(np.median(i_d)) - int(np.median(i_l)):+d} rows)"
          f"   -> join on DEPTH, never on row index")

    if args.variants:
        compare_variants(directory, args.run, args.image)

    print("=" * 78)
    print("Reader equivalence (bitwise) is covered by")
    print("  test/test_dlis_reader.py::test_real_atv_matches_las_reader_bitwise")
    print("=" * 78)


if __name__ == "__main__":
    main()
