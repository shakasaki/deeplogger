# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DeepLogger is a deep learning tool for borehole televiewer data interpretation. It uses U-Net neural networks to detect and characterize fractures in borehole images from ATV (Acoustic Televiewer) and OTV (Optical Televiewer) data. The project is research-stage, developed at ETH Zürich for the VALTER/Bedretto underground laboratory.

## Setup & Commands

```bash
# Install (editable mode)
python -m pip install -e .

# Download data from Polybox
python deeplogger/download_data.py

# Run all tests
pytest test/

# Run a single test
pytest test/test_filters.py -v

# Launch the Streamlit GUI (interactive preprocessing + inference)
streamlit run app.py

# Run the end-to-end CLI inference demo
python examples/inference_demo.py --sample-id 0 --threshold 0.5
```

Recommended: conda environment with Python 3.12.

## Architecture

**Data pipeline:**
LAS / DLIS files → `log_io.open_log` (dispatch by extension) → `las_reader.py` / `dlis_reader.py` (parse; the legacy pandas `importLASv3.py` was retired 2026-12-01) → `labels.py` (rasterize fractures) → `image_processing.py` / `filters.py` (preprocess) → `dataloader.py` (PyTorch Dataset) → U-Net model → trained `.pt` weights

**Two data streams with shared architecture:**
- **ATV:** single-channel amplitude data → `model_architectures_ATV.py` (`UNetOTV`, 1-channel input)
- **OTV:** 3-channel RGB optical data → `model_architectures_OTV.py` (`UNetOTV`, 3-channel input)

Footgun: both modules export a class named `UNetOTV`. Disambiguate by import alias (the GUI imports the ATV variant `as UNetATV`) and by detecting input channels from the saved state dict (`encoder1.enc1conv1.weight.shape[1]`) — see `app.py:detect_model_channels`.

Footgun (log readers): the two file formats disagree on points that silently corrupt results if assumed away.
- **Depth direction.** WellCAD DLIS frames come from an *upward* pass, so `DIRECTION = DECREASING` and **row 0 is the deepest sample**; every `data/Bedretto_Input_HS` LAS image log is depth-ascending. `BoreholeLog.depth_to_row` assumes ascending, `DlisBoreholeLog.depth_to_row` handles both. `pyramid.py`, `labels.py` and the viewer still assume ascending.
- **Missing samples.** RP66 uses a per-channel `ABSENT-ELEMENT` (`-999.0` on the ATV image tracks, `0xFFFFFFFF` on the OTV RGB track); LAS uses a file-level `NULL` of `-99999`. ATV absent values are mapped to NaN by both readers. A `uint8` OTV image cannot hold NaN, so absent OTV pixels come back white `(255,255,255)` in both readers.
- **Mixed line endings.** WellCAD LAS 3.0 headers terminate the `~LOG_DEFINITION` block (one line per azimuth column) with a bare CR while the rest of the header uses CRLF. The data-section line number must therefore be counted on LF — the way polars splits the file — not on Python universal newlines, or the first `n_azimuth` rows are silently skipped. `read_las_header` opens with `newline="\n"` for this reason.
- **Azimuth reference.** `Amplitude`, `Amplitude-HS` and `Amplitude-NM` of one run hold identical samples cyclically rotated in azimuth (tool-relative vs high-side vs magnetic-north). Any fracture-azimuth number must record which track it came from. See CHANGELOG 2026-11-30.

**Key modules in `deeplogger/`:**
- `common_helpers.py` — file I/O, data validation, label reading, tensor inspection
- `las_reader.py` — modern polars-based LAS reader (`LasHeader`, `read_las_header`, `read_las_data`, `BoreholeLog`, `to_zarr`). Handles **both** LAS 3.0 (`~LOG_DATA`, `DLM` delimiter — the `data/Bedretto_Input_HS` image logs) and LAS 2.0 (`~A`, whitespace-padded — the WellCAD 1-D curve exports); the revision is detected from the data-section marker, not from `VERS`.
- `dlis_reader.py` — RP66 v1 (DLIS) reader via `dlisio>=1.0` (`DlisHeader`, `read_dlis_header`, `read_dlis_data`, `DlisBoreholeLog`). Same `(depth, data)` contract as `las_reader`, so either source feeds `pyramid.py` and the viewer. Needed because WellCAD exports the 2-D televiewer images as DLIS and only the 1-D curves as LAS.
- `log_io.py` — `open_log(path)`: picks `las_reader` or `dlis_reader` by file extension (`.las` / `.dlis`) and returns the matching `*BoreholeLog`. The single entry point new code should use; the GUI dispatches through it.
- `pyramid.py` — multiscale depth-axis image pyramids and the zarr read/write used by the viewer's cache (`<dir>/.cache/<stem>.zarr`).
- `gui/` — the napari/pyqtgraph desktop app (`viewer.py`, `labeler.py`, `inferencer.py`, `launcher.py`, `bundle_inspector.py`). Supersedes the legacy Streamlit `app.py`.
- `config.py` — dataclasses (`Borehole`, `Fracture`, `TrainingConfig`) and enums (`DataType`, `LossType`, `OptimizerType`) for structured configuration with serialization
- `train.py` — unified `train(config)` function that supersedes the per-loss/per-architecture scripts in `model/`
- `labels.py` — fracture label generation (rasterization from depth/azimuth/dip parameters)
- `image_processing.py` — SVD removal, mean removal, FFT high-pass filtering, Radon transforms
- `filters.py` — Gaussian blur, neighbor dilation filter, custom convolution
- `loss_functions.py` — DiceLoss, smooth Gaussian-weighted pooling (PyTorch + JAX variants)
- `dataloader.py` — `BoreholeDataset` PyTorch Dataset (with `from_directory()` classmethod); `Dataset` and `Dataset_np` are kept as backward-compatible aliases
- `download_data.py` — automated data download via pooch from ETH Polybox
- `plotting.py` — ATV/OTV visualization and comparison plots
- `utils/logger.py` — custom logger. There is no `logger` PyPI package; do not add one (the name conflicts with stdlib `logging`)

**Directory path constants** are defined in `deeplogger/__init__.py`: `DATA_DIR`, `OUTPUT_DIR`, `MODEL_DIR`, `TUTORIAL_DIR`, `TEST_DIR`.

**Training scripts** in `model/` are legacy per-loss/per-architecture variants (BCE, Dice, BCE+Dice, ResNet101). New training work should extend `deeplogger/train.py` and pass a `TrainingConfig`, not copy-paste from `model/`.

**Notebooks** in `notebooks/` are used for exploratory analysis and data preparation.

**GUI entry point** is `app.py` (Streamlit). It loads weights from `models/` at the repo root, auto-detects ATV vs OTV from the state dict, and stacks single-channel ATV into pseudo-RGB when feeding a 3-channel model.

## Testing

Tests use pytest (68 tests across `test_config.py`, `test_dataloader.py`, `test_filters.py`, `test_image_processing.py`, `test_labels.py`, `test_loss_functions.py`). `test/conftest.py` forces the non-interactive matplotlib backend. Test data are `.pt` files (PyTorch tensor bundles of `[image, mask]`); tests validate mathematical properties like sum preservation and NaN absence, and `test_image_processing.py` writes before/after images to `test/output/` for manual inspection. Files prefixed `exploratory_*.py` in `test/` are analysis scripts with hardcoded paths — they are intentionally not collected by pytest; don't treat them as tests. There is no CI/CD pipeline.

## Dependencies

Core (as declared in `pyproject.toml`): torch, torchvision, numpy, scipy, pandas, polars, scikit-image, scikit-learn, matplotlib, rasterio, shapely, openpyxl, pooch, opencv-python, dlisio. Some modules optionally use JAX (`loss_functions.py`). Optional extras are `[dev]` (pytest, pytest-cov), `[jax]`, and `[gui]` (streamlit, pyqtgraph, napari, magicgui, zarr). `pexpect` appears in the `requirements-lock-*.txt` snapshots only as a transitive dependency, not as a declared one.

Reader dependencies carry two non-obvious floors:
- `dlisio>=1.0` — the 1.0 release replaced `dlis.file()` and `channel[start:stop]` slicing with `dlis.load()` and `Frame.curves()`; `dlis_reader.py` uses the new API. dlisio has **no row-windowed read**, so a `row_slice` still costs a full frame scan.
- `polars` — `las_reader.py` reads the data body as strings through polars, because whitespace-padded numerics defeat type inference and OTV cells must be split on `.`.

## Project state & docs

- `CHANGELOG.md` is the source of truth for what changed and *why*. It doubles as source material for the planned scientific manuscript, so log methodological decisions (not just code changes) there.
- `TODO.md` tracks open work items, dated.
- Repository is hosted on GitHub (`github.com/shakasaki/deeplogger`).
