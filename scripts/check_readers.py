#!/usr/bin/env python3
"""Cross-check DeepLogger's log readers against each other and the raw files.

Two readers are in play:

    las_reader.py    polars, LAS 3.0 + LAS 2.0
    dlis_reader.py   dlisio, RP66 v1 DLIS

The retired pandas reader ``importLASv3.py`` (removed 2026-12-01) is replicated
inline in check 2 so its historical row-offset bug stays auditable.

Each check below answers one question with numbers rather than assertion:

    1  Does dlis_reader return exactly what dlisio returns?   (wrapper is lossless)
    2  Where does each LAS 3.0 reader start reading, and which is right?
    3  Does the LAS 2.0 path reproduce an independent parse?
    4  Do the LAS and DLIS readers agree bitwise on the same array?
    5  Do the DLIS image and the LAS curve of one run agree on depth?
    6  What exists in which format, per run, across both deposits?
    7  How are the image variants related in azimuth?

Usage:
    python scripts/check_readers.py --gtb "/path/to/GTB logging data"
    python scripts/check_readers.py --gtb ... --checks 1,2,3,4
    python scripts/check_readers.py --gtb ... --figure /tmp/readers.png
"""

import argparse
import io
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from deeplogger.config import DataType
from deeplogger.dlis_reader import read_dlis_data, read_dlis_header
from deeplogger.las_reader import read_las_data, read_las_header

REPO_LAS_DIR = Path("data/Bedretto_Input_HS")
DEFAULT_RUN = "MB1_20191010_ATV_ETH_UP_3"

RULE = "=" * 92


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--gtb",
        default=os.environ.get("DEEPLOGGER_DLSI_DIR", "data/GTB_logging_data"),
        help="Directory of WellCAD GTB exports (default: $DEEPLOGGER_DLSI_DIR)",
    )
    p.add_argument("--run", default=DEFAULT_RUN, help=f"Run prefix (default: {DEFAULT_RUN})")
    p.add_argument(
        "--checks", default="1,2,3,4,5,6,7",
        help="Comma-separated checks to run (default: all)",
    )
    p.add_argument("--figure", default=None, help="Write a PNG image comparison to this path")
    return p.parse_args()


def true_first_data_row(path: Path) -> tuple[int, float]:
    """Independently locate the first data row: (universal-newline lineno, depth).

    Deliberately avoids both readers so it can arbitrate between them.
    """
    with open(path, encoding="utf-8", errors="ignore") as f:
        for lineno, line in enumerate(f, start=1):
            if line.strip().startswith(("~LOG_DATA", "~A")):
                nxt = next(f, None)
                while nxt is not None and not nxt.strip():
                    nxt = next(f, None)
                if nxt is None:
                    raise ValueError(f"no data after the marker in {path}")
                sep = "," if "," in nxt else None
                first = nxt.split(sep)[0] if sep else nxt.split()[0]
                return lineno + 1, float(first.strip())
    raise ValueError(f"no data-section marker in {path}")


def _legacy_first_data_linenumber(path: Path) -> int:
    """Replica of the retired ``importLASv3.get_first_data_linenumber``.

    Kept inline so the historical audit stays reproducible after the legacy
    module's removal (2026-12-01). It counts universal-newline lines and returns
    the marker's line number plus one, which makes pandas skip the first data
    row; combined with pandas splitting on bare CR (unlike polars) this is why
    the legacy reader was off by exactly one row while the pre-fix polars
    reader was off by ``n_azimuth``.
    """
    with open(path, encoding="utf8", errors="ignore") as f:
        for num, line in enumerate(f, 1):
            if "~LOG_DATA | LOG_DEFINITION" in line:
                return num + 1
    raise ValueError(f"no '~LOG_DATA | LOG_DEFINITION' marker in {path}")


# ---------------------------------------------------------------- check 1
def check_dlis_wrapper(gtb: Path, run: str) -> None:
    """Compare read_dlis_data against a raw dlisio read of the same frame."""
    from dlisio import dlis

    print(RULE)
    print("CHECK 1 — dlis_reader vs raw dlisio  (is the wrapper lossless?)")
    print(RULE)
    for track in ("Amplitude", "TravelTime"):
        path = gtb / f"{run}_{track}.dlis"
        if not path.is_file():
            print(f"  skip {track}: {path.name} not present")
            continue
        header = read_dlis_header(path)
        depth, data = read_dlis_data(path, header=header, row_slice=(0, 512))

        with dlis.load(str(path)) as files:
            curves = files[0].frames[0].curves()
            raw_d = np.asarray(curves[header.index_channel], dtype=np.float64).reshape(-1)[:512]
            raw_a = np.asarray(curves[header.image_channel])[:512]
            absent = header.null_value

        # The only intended transformation: sentinel -> NaN, and a copy to float32.
        expect = np.array(raw_a, dtype=np.float32)
        if not np.isnan(absent):
            expect[expect == np.float32(absent)] = np.nan

        same_depth = np.array_equal(depth, raw_d)
        same_nan = np.array_equal(np.isnan(data), np.isnan(expect))
        same_val = np.array_equal(data[~np.isnan(data)], expect[~np.isnan(expect)])
        print(f"  {track:<11} rows={depth.size} n_az={header.n_azimuth} "
              f"dir={header.direction} absent={absent}")
        print(f"              depth identical to dlisio      : {same_depth}")
        print(f"              NaN mask identical             : {same_nan}")
        print(f"              finite values bitwise identical: {same_val}")
        print(f"              dtype {data.dtype}, shape {data.shape}")


# ---------------------------------------------------------------- check 2
def check_las3_offsets() -> None:
    """Audit where each LAS 3.0 reader starts, against an independent ground truth."""
    import pandas as pd

    print()
    print(RULE)
    print("CHECK 2 — LAS 3.0 row offset: las_reader vs retired legacy (replicated) vs truth")
    print(RULE)
    print(f"  {'file':<34} {'n_az':>5} {'truth':>7} {'new':>6} {'legacy':>7} "
          f"{'new d0':>10} {'legacy d0':>10} {'true d0':>10}")
    bad_new = bad_legacy = 0
    for path in sorted(REPO_LAS_DIR.rglob("*.las")):
        header = read_las_header(path)
        truth_line, truth_depth = true_first_data_row(path)
        legacy_line = _legacy_first_data_linenumber(path)

        new_d0 = float(read_las_data(path, header=header, row_slice=(0, 1))[0][0])
        legacy_d0 = float(
            pd.read_csv(path, skiprows=legacy_line, usecols=[0], header=None, nrows=1)
            .to_numpy(dtype=float)
            .ravel()[0]
        )
        new_ok = abs(new_d0 - truth_depth) < 1e-6
        legacy_ok = abs(legacy_d0 - truth_depth) < 1e-6
        bad_new += not new_ok
        bad_legacy += not legacy_ok
        print(f"  {path.name[:33]:<34} {header.n_azimuth:>5} {truth_line:>7} "
              f"{header.first_data_line:>6} {legacy_line:>7} "
              f"{new_d0:>10.5f} {legacy_d0:>10.5f} {truth_depth:>10.5f}"
              f"   new={'OK' if new_ok else 'OFF'} legacy={'OK' if legacy_ok else 'OFF'}")
    print(f"\n  new reader wrong on {bad_new} file(s); legacy reader wrong on {bad_legacy}")


# ---------------------------------------------------------------- check 3
def check_las2_against_loadtxt(gtb: Path) -> None:
    """Compare the LAS 2.0 path against an independent np.loadtxt parse."""
    print()
    print(RULE)
    print("CHECK 3 — LAS 2.0: las_reader vs np.loadtxt  (new whitespace path)")
    print(RULE)
    paths = sorted(gtb.glob("*.las"))
    print(f"  {len(paths)} LAS files in the GTB deposit\n")
    print(f"  {'file':<44} {'v':<4} {'curves':<26} {'rows':>7} {'depth=':>7} {'values~':>8}")
    worst = 0.0
    n_bad = 0
    for path in paths:
        header = read_las_header(path)
        depth, data = read_las_data(path, header=header)

        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        m = next(i for i, l in enumerate(lines) if l.strip().startswith("~A"))
        ref = np.asarray(np.loadtxt(io.StringIO("\n".join(l for l in lines[m + 1:] if l.strip()))))
        if ref.ndim == 1:
            ref = ref[:, None]          # depth-only export
        ref_d, ref_v = ref[:, 0], ref[:, 1:]

        depth_eq = depth.shape == ref_d.shape and np.array_equal(depth, ref_d)
        filled = np.where(np.isnan(data), header.null_value, data).astype(np.float64)
        if ref_v.size == 0:
            max_err = 0.0 if filled.shape == ref_v.shape else float("nan")
        else:
            max_err = float(np.abs(filled - ref_v).max()) if filled.shape == ref_v.shape else float("nan")
        worst = max(worst, max_err if max_err == max_err else 0.0)
        ok = depth_eq and max_err < 1e-3
        n_bad += not ok
        print(f"  {path.name[:43]:<44} {header.version:<4} "
              f"{','.join(header.curves[1:])[:25]:<26} {depth.size:>7} "
              f"{str(depth_eq):>7} {max_err:>8.2e}  {'OK' if ok else 'MISMATCH'}")
    print(f"\n  worst |reader - loadtxt| = {worst:.3e} (float32 rounding); "
          f"mismatches: {n_bad} / {len(paths)}")


# ---------------------------------------------------------------- check 4
def check_roundtrip(gtb: Path, run: str, out_dir: Path) -> None:
    """DLIS -> LAS 3.0 -> las_reader, compared bitwise against the DLIS read."""
    print()
    print(RULE)
    print("CHECK 4 — cross-reader equivalence: DLIS -> LAS 3.0 -> las_reader")
    print(RULE)
    path = gtb / f"{run}_Amplitude.dlis"
    header = read_dlis_header(path)
    depth, data = read_dlis_data(path, header=header, row_slice=(2000, 2400))

    out_dir.mkdir(parents=True, exist_ok=True)
    las = write_las3_atv(out_dir / f"{run}_roundtrip.las", depth, data)
    las_header = read_las_header(las)
    las_depth, las_data = read_las_data(las, header=las_header)

    print(f"  wrote {las.name}: {las.stat().st_size/1e6:.2f} MB, "
          f"{las_header.n_azimuth} azimuth columns, version {las_header.version}")
    print(f"  las_reader classified it as : {las_header.data_type.value.upper()}")
    print(f"  first_data_line             : {las_header.first_data_line}")
    print(f"  curves parsed               : {len(las_header.curves)} "
          f"(1 depth + {las_header.n_azimuth} azimuth)")
    dmax = float(np.abs(las_depth - depth).max())
    print(f"  depth bitwise identical     : {np.array_equal(las_depth, depth)}")
    print(f"  max |depth difference|      : {dmax:.3e} m "
          f"({'float32 storage noise' if dmax < 1e-6 else 'LARGER THAN float32 - INVESTIGATE'})")
    print(f"  NaN masks identical         : {np.array_equal(np.isnan(las_data), np.isnan(data))}")
    finite = ~np.isnan(data)
    identical = np.array_equal(las_data[finite], data[finite])
    print(f"  image values BITWISE equal  : {identical}")
    if not identical:
        print(f"    max |difference| = {np.abs(las_data[finite] - data[finite]).max():.3e}")
    print(f"  shapes: DLIS {data.shape} {data.dtype} | LAS {las_data.shape} {las_data.dtype}")
    las.unlink(missing_ok=True)


def write_las3_atv(path: Path, depth: np.ndarray, data: np.ndarray) -> Path:
    """Write an (N, A) float32 image as a LAS 3.0 file, 9 significant digits.

    9 digits round-trips float32 exactly, so a bitwise comparison is meaningful.
    """
    null = -99999.0
    lines = [
        "~VERSION INFORMATION",
        " VERS.               3.0  :CWLS LOG ASCII STANDARD - VERSION 3.0",
        " WRAP.                NO  :ONE LINE PER DEPTH STEP",
        " DLM.              COMMA  :DELIMITER",
        "~WELL INFORMATION",
        f" STRT.M          {depth[0]:.9g}  :FIRST INDEX VALUE",
        f" STOP.M          {depth[-1]:.9g}  :LAST INDEX VALUE",
        " STEP.M          0.00000  :STEP",
        f" NULL.            {null}  :NULL VALUE",
        "~LOG_DEFINITION",
        " DEPTH.M                  :Depth      {F}",
    ]
    lines += [f" AMPLITUDE[{i}].         :Amplitude  {{AF;{i}.0}}" for i in range(1, data.shape[1] + 1)]
    lines.append("~LOG_DATA | LOG_DEFINITION")
    out = np.where(np.isnan(data), null, data.astype(np.float64))
    body = [f"{d:.9g}," + ",".join(f"{v:.9g}" for v in row) for d, row in zip(depth, out)]
    path.write_text("\n".join(lines + body) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- check 5
def check_same_run_depth(gtb: Path, run: str) -> None:
    """Compare the depth axis of the DLIS image and the LAS curve of one run."""
    print()
    print(RULE)
    print(f"CHECK 5 — same-run depth axis: DLIS image vs LAS curve  ({run})")
    print(RULE)
    dlis_path = gtb / f"{run}_Amplitude.dlis"
    header = read_dlis_header(dlis_path)
    d_depth, d_img = read_dlis_data(dlis_path, header=header)
    d_asc = d_depth[::-1] if d_depth[0] > d_depth[-1] else d_depth

    for curve in ("Azimuth", "Tilt"):
        las_path = gtb / f"{run}_{curve}.las"
        if not las_path.is_file():
            continue
        lh = read_las_header(las_path)
        l_depth, _ = read_las_data(las_path, header=lh)
        lo, hi = max(d_asc[0], l_depth[0]), min(d_asc[-1], l_depth[-1])
        probes = np.linspace(lo, hi, 2001)
        i_d = np.clip(np.searchsorted(d_asc, probes), 0, d_asc.size - 1)
        i_l = np.clip(np.searchsorted(l_depth, probes), 0, l_depth.size - 1)
        res = d_asc[i_d] - l_depth[i_l]
        exact = int(np.isin(np.round(l_depth, 6), np.round(d_asc, 6)).sum())
        print(f"\n  {curve}: DLIS {d_asc.size} rows {header.direction.lower()} "
              f"@1/{abs(header.step):.6f} vs LAS {l_depth.size} rows @~"
              f"{np.median(np.abs(np.diff(l_depth))):.6f} m")
        print(f"    common interval      : [{lo:.6f}, {hi:.6f}] = {hi-lo:.3f} m")
        print(f"    depths coinciding    : {exact} / {l_depth.size} ({100*exact/l_depth.size:.2f}%)")
        print(f"    residual mean/rms/max: {res.mean():+.3e} / {np.sqrt((res**2).mean()):.3e}"
              f" / {np.abs(res).max():.3e} m")
        print(f"    half-sample          : {0.5*(abs(header.step)+np.median(np.abs(np.diff(l_depth)))):.3e} m")
    print(f"\n  DLIS image NaN fraction: {np.isnan(d_img).mean():.5%}")


# ---------------------------------------------------------------- check 6
def check_inventory(gtb: Path) -> None:
    """Tabulate every log in both deposits, grouped by run and format."""
    print()
    print(RULE)
    print("CHECK 6 — inventory: what exists in which format, per run")
    print(RULE)

    runs = defaultdict(lambda: {"dlis": {}, "las": {}})
    for path in sorted(gtb.glob("*.dlis")):
        run, _, track = path.stem.rpartition("_")
        h = read_dlis_header(path)
        runs[run]["dlis"][track] = h
    for path in sorted(gtb.glob("*.las")):
        run, _, track = path.stem.rpartition("_")
        h = read_las_header(path)
        runs[run]["las"][track] = h

    print(f"\n  GTB deposit: {len(runs)} runs, "
          f"{sum(len(r['dlis']) for r in runs.values())} DLIS, "
          f"{sum(len(r['las']) for r in runs.values())} LAS\n")
    print(f"  {'run':<34} {'DLIS tracks (n_az/dir)':<40} {'LAS tracks (curves)'}")
    for run in sorted(runs):
        d = runs[run]["dlis"]
        l = runs[run]["las"]
        dtxt = ", ".join(
            f"{t}({h.n_azimuth}{'/OTV' if h.data_type is DataType.OTV else ''}"
            f"{'/desc' if h.direction == 'DECREASING' else '/asc'})"
            for t, h in sorted(d.items())
        ) or "-"
        ltxt = ", ".join(f"{t}[{','.join(h.curves[1:])}]" for t, h in sorted(l.items())) or "-"
        print(f"  {run[:33]:<34} {dtxt[:39]:<40} {ltxt[:60]}")

    both = [r for r in runs if runs[r]["dlis"] and runs[r]["las"]]
    print(f"\n  runs having BOTH formats: {len(both)} / {len(runs)}")
    stems_dlis = {p.stem for p in gtb.glob('*.dlis')}
    stems_las = {p.stem for p in gtb.glob('*.las')}
    print(f"  stems present in both formats: {len(stems_dlis & stems_las)} (none expected)")

    print(f"\n  repo deposit {REPO_LAS_DIR}:")
    print(f"  {'file':<36} {'v':<4} {'type':<4} {'n_az':>5} {'rows':>8} "
          f"{'depth range':>22} {'order':>6}")
    for path in sorted(REPO_LAS_DIR.rglob("*.las")):
        h = read_las_header(path)
        d, _ = read_las_data(path, header=h, row_slice=(0, 1))
        first = float(d[0]) if d.size else float("nan")
        order = "asc" if h.stop_depth >= h.start_depth else "desc"
        print(f"  {path.name[:35]:<36} {h.version:<4} {h.data_type.value:<4} "
              f"{h.n_azimuth:>5} {'-':>8} {first:>9.4f}-{h.stop_depth:<12.4f} {order:>6}")


# ---------------------------------------------------------------- check 7
def check_azimuth(gtb: Path, run: str) -> None:
    """Show how the image variants, and the repo LAS log, relate in azimuth."""
    print()
    print(RULE)
    print("CHECK 7 — azimuth reference: plain / -HS / -NM, and the repo LAS log")
    print(RULE)
    variants = {}
    for suffix, channel in (("", "AMPLITUDE"), ("-HS", "AMPLITUDE-HS"), ("-NM", "AMPLITUDE-NM")):
        path = gtb / f"{run}_Amplitude{suffix}.dlis"
        if not path.is_file():
            continue
        d, a = read_dlis_data(path)
        variants[suffix or "plain"] = (d[::-1].copy(), a[::-1].copy())

    if len(variants) > 1:
        base_d, base_a = variants["plain"]
        same_grid = all(np.array_equal(base_d, d) for d, _ in variants.values())
        print(f"\n  identical depth grids across variants: {same_grid}")
        step = max(1, base_d.size // 250)
        sel = np.arange(0, base_d.size, step)
        for name, (d, a) in variants.items():
            if name == "plain":
                continue
            rolls, rs, perms = [], [], 0
            for i in sel[::8]:
                x, y = base_a[i], a[i]
                m = np.isfinite(x) & np.isfinite(y)
                if m.sum() < 100 or np.allclose(np.sort(x[m]), np.sort(y[m]), rtol=1e-5, atol=1e-3):
                    perms += 1
                k, r = best_roll_row(x, y)
                rolls.append(k)
                rs.append(r)
            print(f"  plain vs {name:>5}: cyclic permutations {perms}/{len(rolls)}"
                  f" | roll median {np.median(rolls):.0f} range [{min(rolls)},{max(rolls)}]"
                  f" | r at best roll median {np.median(rs):+.6f} min {min(rs):+.6f}")

    las_path = REPO_LAS_DIR / "CB1" / "CB1_ATV_centralized_20191010.las"
    if las_path.is_file() and "plain" in variants:
        lh = read_las_header(las_path)
        l_depth, l_img = read_las_data(las_path, header=lh)
        d_asc, a_asc = variants["plain"]
        lo, hi = max(l_depth[0], d_asc[0]), min(l_depth[-1], d_asc[-1])
        edges = np.linspace(lo + 1, hi - 1, 13)
        print(f"\n  repo LAS {las_path.name} vs DLIS {run}_Amplitude.dlis")
        print(f"    (LAS n_az={lh.n_azimuth}, {lh.version}; both cover [{lo:.2f}, {hi:.2f}] m)")
        print(f"    {'block depth':>22} {'roll':>6} {'r':>9}")
        rolls = []
        for i in range(12):
            probes = np.linspace(edges[i], edges[i + 1], 20)
            il = np.clip(np.searchsorted(l_depth, probes), 0, l_depth.size - 1)
            idn = np.clip(np.searchsorted(d_asc, probes), 0, d_asc.size - 1)
            k, r = best_roll_block(l_img[il].astype(np.float64), a_asc[idn].astype(np.float64))
            rolls.append(k)
            print(f"    {edges[i]:9.1f}-{edges[i+1]:<10.1f} {k:>6} {r:>+9.4f}")
        print(f"    roll spread: {min(rolls)}-{max(rolls)} (std {np.std(rolls):.2f})"
              f" -> {'CONSTANT (same run, re-oriented)' if np.std(rolls) < 6 else 'VARIES (different runs)'}")


def best_roll_row(x: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    """Best cyclic roll of y against x for a single row."""
    best_k, best_r = 0, -2.0
    for k in range(x.size):
        yr = np.roll(y, k)
        m = np.isfinite(x) & np.isfinite(yr)
        a, b = x[m], yr[m]
        if a.size < 20 or a.std() == 0 or b.std() == 0:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if r > best_r:
            best_k, best_r = k, r
    return best_k, best_r


def best_roll_block(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    """Best single cyclic roll of b against a over a block of rows."""
    best_k, best_r = 0, -2.0
    for k in range(a.shape[1]):
        br = np.roll(b, k, axis=1)
        m = np.isfinite(a) & np.isfinite(br)
        x, y = a[m], br[m]
        if x.size < 50 or x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best_r:
            best_k, best_r = k, r
    return best_k, best_r


# ---------------------------------------------------------------- figure
def make_figure(gtb: Path, run: str, out: Path) -> None:
    """Render the DLIS image against the repo LAS image at a matched depth window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d_depth, d_img = read_dlis_data(gtb / f"{run}_Amplitude.dlis", row_slice=(60000, 61200))
    las_path = REPO_LAS_DIR / "CB1" / "CB1_ATV_centralized_20191010.las"
    l_depth, l_img = read_las_data(las_path)
    l_asc_d = l_depth
    l_asc = l_img
    d_asc_d = d_depth[::-1]
    d_asc = d_img[::-1]

    # Interpolate the LAS onto the DLIS depth grid, rolled to align azimuths.
    idx = np.clip(np.searchsorted(l_asc_d, d_asc_d), 1, l_asc_d.size - 1)
    w = (d_asc_d - l_asc_d[idx - 1]) / np.maximum(l_asc_d[idx] - l_asc_d[idx - 1], 1e-12)
    interp = np.empty_like(d_asc)
    for c in range(d_asc.shape[1]):
        a0 = l_asc[idx - 1, c].astype(np.float64)
        a1 = l_asc[idx, c].astype(np.float64)
        interp[:, c] = a0 + w * (a1 - a0)

    roll = 92
    interp_rolled = np.roll(interp, -roll, axis=1)

    fig, axes = plt.subplots(1, 4, figsize=(19, 8))
    ext = [0, 360, float(d_asc_d[-1]), float(d_asc_d[0])]
    for ax, arr, title in [
        (axes[0], d_asc, f"DLIS  {run}\nAmplitude (as stored, descending)"),
        (axes[1], l_asc[idx], "LAS 3.0  CB1_ATV_centralized_20191010\nresampled to the DLIS depth grid"),
        (axes[2], interp_rolled, f"LAS, azimuth rolled by {-roll} deg\nto the DLIS reference"),
        (axes[3], d_asc - interp_rolled, "difference (DLIS - rolled LAS)"),
    ]:
        im = ax.imshow(arr, aspect="auto", extent=ext, cmap="afmhot" if ax is not axes[3] else "RdBu_r")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("azimuth column")
        ax.set_ylabel("depth (m)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Reader cross-check: the same MB1 2019-10-10 ATV up-pass 3 log, two formats", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"\n  figure written to {out}")


def main() -> None:
    args = parse_args()
    gtb = Path(args.gtb)
    if not gtb.is_dir():
        raise SystemExit(f"--gtb directory not found: {gtb}")
    wanted = {c.strip() for c in args.checks.split(",")}

    print(f"GTB deposit : {gtb}")
    print(f"repo deposit: {REPO_LAS_DIR.resolve()}")
    print(f"run         : {args.run}")
    print(f"checks      : {sorted(wanted)}")
    print(f"python      : {sys.version.split()[0]}")
    import polars, dlisio, pandas
    print(f"polars {polars.__version__} | pandas {pandas.__version__} | dlisio {dlisio.__version__}")

    if "1" in wanted:
        check_dlis_wrapper(gtb, args.run)
    if "2" in wanted:
        check_las3_offsets()
    if "3" in wanted:
        check_las2_against_loadtxt(gtb)
    if "4" in wanted:
        check_roundtrip(gtb, args.run, Path("output/check_readers"))
    if "5" in wanted:
        check_same_run_depth(gtb, args.run)
    if "6" in wanted:
        check_inventory(gtb)
    if "7" in wanted:
        check_azimuth(gtb, args.run)
    if args.figure:
        make_figure(gtb, args.run, Path(args.figure))


if __name__ == "__main__":
    main()
