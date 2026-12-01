## 2026-11-30 — DLIS reader added; LAS reader fixed for v2 + two data-loss bugs

- [x] **`las_reader` now reads LAS 2.0 as well as 3.0.** Done 2026-11-30: revision detected from the data-section marker (`~LOG_DATA` vs `~A`), whitespace bodies re-joined and parsed via `_read_whitespace_frame`, `LasHeader.curves` added so multi-curve files are identifiable. All 61 curve files in the GTB deposit are now readable. `scripts/compare_las_dlis.py` uses the repo reader for both sides.
- [x] **Fix `_read_otv_data` null handling.** Done 2026-11-30: cells that are not a full `R.G.B` triplet (the `-99999` sentinel written for rows the camera missed) are detected structurally and mapped to white `(255,255,255)` instead of raising `InvalidOperationError`. `MB7_OTV_unknown.las` reads again.
- [ ] **Regenerate / re-validate anything indexed by absolute LAS row.** Fixing the bare-CR `first_data_line` bug shifted every LAS 3.0 row index by +`n_azimuth` (360 for ATV, 720/900 for OTV) and restored the top 0.75–1.5 m of each log. Existing `data/Bedretto_Output/*.pt` `[image, mask]` bundles were built self-consistently under the old offset, so they are internally valid but no longer start at row 0 of the source log. Check whether the trained models' depth registration and the `Structures_HS_*` interpretation spreadsheets (which carry absolute depths) still line up, and re-cut bundles if they were extracted by row index.
- [x] **`importLASv3.py` retired.** Done 2026-12-01: the module is deleted and every live caller (3 preparation scripts, `test/exploratory_labelling.py`, `notebooks/.../02_Plot_labels_and_data.py`, 5 notebooks) now uses `las_reader` / `log_io.open_log`. Its off-by-one (dropped first data row, 15/15 files) dies with it. `scripts/check_readers.py` keeps an inline replica of its line-number formula so the audit stays reproducible.
- [ ] **Two notebooks still name the retired reader and are unopenable anyway.** `notebooks/04_Data_generation_simulation.ipynb` and `notebooks/0_Exploratory_Notebooks/02_Loop_create_tensor_labels.ipynb` carry unresolved git conflict markers committed at `init repo` (c38d3da), so they are not valid JSON and could not be migrated. Resolve the conflicts or delete them.
- [x] **`.dlis` wired into the GUI.** Done 2026-12-01: `viewer.open_viewer` dispatches through `log_io.open_log` (extension-based) and the launcher dialog offers `*.dlis`. Verified headless end-to-end on the real MB1 amplitude DLIS (dispatch → 8-level pyramid → viewer → zoom levels).
- [x] **Viewer level-of-detail and windowed reads confirmed.** Already baked in (`select_pyramid_level` + `level_window` + lazy zarr slices); now pinned by `test/test_viewer.py`. Fully zoomed out on the 141k-row MB1 DLIS loads 1101 rows; a 0.2 m window loads 96 rows at level 0. The one eager full-res load (`_raw`, for the SVD control) is now a lazy property.
- [ ] **Decide how descending depth flows through the *training* pipeline.** Settled for the GUI: `DlisBoreholeLog.to_zarr` flips up-pass logs to depth-ascending at the cache boundary and records the source `direction` in the store attrs, while the readers stay faithful to file order. Still open for `labels.py` / `dataloader.py` if a DLIS log is ever fed to training without going through the zarr cache — those still assume ascending.
- [ ] **Confirm the CB1/MB1 provenance question.** `data/Bedretto_Input_HS/CB1/CB1_ATV_centralized_20191010.las` matches `MB1_20191010_ATV_ETH_UP_3_Amplitude.dlis` after a *constant* ~93° azimuth roll (89–97° over 292 m, per-block r ≈ 0.99) with near-identical amplitude marginals — evidence of the same tool run re-oriented, not a different run — yet it is filed under **CB1**. Resolve before treating the two as interchangeable, since labels/structure interpretations would carry across.
- [ ] **Record the azimuth reference with every fracture-azimuth number.** `Amplitude`, `-HS` and `-NM` of a run are the same samples cyclically rotated (301/301 sampled rows an exact permutation; r = +1.000000 at each row's best roll), with plain→HS ≈ 268° and plain→NM ≈ 42°, both drifting a few bins with depth (tool roll). Amplitudes are frame-independent; azimuth origins are not.
- [ ] **dlisio 1.x has no row-windowed read.** `read_dlis_data(row_slice=...)` reads the whole frame and then slices, so a window costs a full scan. Acceptable for the one-shot `to_zarr` conversion (the only current caller pattern), too slow for interactive windowed reads.
- [x] **`AGENTS.md` updated** (2026-11-30, after explicit authorisation): key-modules list now covers `las_reader.py`, `dlis_reader.py`, `pyramid.py` and `gui/`; Dependencies lists `polars` and `dlisio`.
- [env] **Scratch venv at `.venv/`** (gitignored): uv + Python 3.12 with numpy, polars, dlisio, zarr, matplotlib, pytest and an editable `deeplogger --no-deps`. No torch/scipy/scikit-image, so `test_dataloader.py`, `test_filters.py`, `test_inferencer.py`, `test_labeler.py`, `test_labels.py` and `test_loss_functions.py` cannot be collected there. Real-data DLIS tests need `DEEPLOGGER_DLSI_DIR` pointed at the GTB folder. Delete `.venv/` if unwanted.

## 2026-06-05 — napari labeler made usable (live-verified over VNC)

- [ ] **Sinusoid picking geometry — WIP.** User flagged the pick gesture/curve still needs work; default curve no longer drawn on open. Open sub-items: drag-gesture sensitivity (azimuth full-width=360°, dip from vertical swing), and the `get_label` (band=±aperture/2 + corrections) vs `apply_label` (±aperture, no corrections) mismatch; labeler uses `get_label`. Also the curve uses amplitude `(D/2)·sec(dip)` while standard borehole geometry is `(D/2)·tan(dip)` — reconcile.
- [ ] **Verify the depth ruler + aspect on a real log** (built this session, relaunch was flaky so not eyeballed): yellow depth labels down the left edge readable, ~4.8× depth stretch feels right for picking, nearest-interp pixels crisp. Dial `row_scale` if sinusoids look off.
- [ ] **Inferencer not yet exercised under the napari/PyQt6 + scaled-layer setup** — only the labeler was driven live. Apply the same depth-aspect scale + ruler there for consistency.
- [env] **GUI run deps on this box (`shakasaki`/miniforge `deeplogger` env):** PyQt6's bundled Qt needs the xcb stack that isn't system-installed. Installed via conda-forge into the env: `xcb-util-cursor xcb-util-wm xcb-util-keysyms libxkbcommon` (+ deps). Must run with `LD_LIBRARY_PATH=$CONDA_PREFIX/lib QT_QPA_PLATFORM=xcb`. `launch_deeplogger.sh` still hardcodes `~/miniconda3` (this box has `miniforge3`) — fix the script or add the LD_LIBRARY_PATH export.

## 2026-06-04 — GUI PyQt6 fixes + literature review (session close)

- [x] **GUI stuck / "event loop already running"** — fixed 2026-06-05, **loader verified working live over VNC**. Two causes: (1) nested event loop despite `367052c` — fixed by a single loop (non-modal launcher, dispatch on `accepted`, `open_viewer()` with no loop inside one `pg.exec()`); (2) whole-LAS re-conversion every open (`to_zarr` `mode="w"`) — fixed by reusing `<dir>/.cache/<stem>.zarr` + wait cursor. First-convert of a multi-GB log is still slow-but-progressing (synchronous pyramid build).
- [x] **Implement Tversky / Focal-Tversky** in `deeplogger/loss_functions.py` (α=0.3, β=0.7, γ=4/3). Done 2026-06-05: `FocalTverskyLoss` (γ=1 → Tversky, γ=4/3 → Focal-Tversky), `LossType.TVERSKY`/`FOCAL_TVERSKY`, wired in `train.py`, 14 tests. See `.wiki/methods.md §2.4`.
- [ ] **Exercise napari labeler + inferencer under PyQt6** — only `launcher.py`/`bundle_inspector.py` were fixed/scanned; `viewer.py`, `labeler.py`, `inferencer.py` run downstream code not yet exercised under PyQt6 (may hit more enum/`exec_` renames).

## 2026-06-04 — Wiki migrated to .wiki/ research-wiki submodule

- [x] **Wire `.wiki/` private remote.** Done 2026-06-04: `.wiki/` registered as submodule of `git@github.com:shakasaki/deeplogger-wiki.git` (full migrated wiki pulled from remote). `.wiki` removed from `.gitignore`; `.gitmodules` added.
- [x] Commit parent gitlink. Done: `.gitignore`/`.gitmodules` committed (`1591933`, `ab59583`); `.wiki` gitlink bumped to wiki commit `f5660c9` in the session-close commit.

## 2026-06-02

- [issue] Sine/sinusoid picker not functioning properly — drag gesture and/or curve preview unreliable on real data; needs manual testing on actual log to diagnose (interaction with napari event loop? coordinate mapping issue?).
- [issue] Labeler + inferencer napari UI layout not user-friendly — dock panel arrangement, widget sizing, and workflow order need UX pass.
- [issue] Inference predictions poor quality — likely a training data / model limitation rather than code bug; all available models are OTV 3-ch, trained on limited Bedretto dataset. Need better-trained models before the inferencer is useful for science.
- [ ] Install DeepLogger on cluster and run proper model training — better GPU, more epochs, possibly more data. See `environment.yml` for deps; `deeplogger/train.py:train(TrainingConfig)` is the entry point.

## 2026-05-29 — GUI redesign: Napari desktop app (design finalized, see CHANGELOG "Design Decisions")

Data layer (DONE — `deeplogger/las_reader.py`, `deeplogger/pyramid.py`, 117 tests):
- [x] GUI deps in `[gui]` extra: `pyqtgraph`, `napari`, `magicgui`, `zarr` (+ `polars` core)
- [x] LAS reader via polars: `read_las_header` (STRT/STOP/STEP/null/delim, ATV/OTV + azimuth from first data row) and `read_las_data` (ATV float32 NULL→NaN, OTV uint8 RGB, windowed reads)
- [x] `BoreholeLog` container: open/read/depth_vector/n_rows/depth↔row mapping; `to_zarr` convert action
- [x] Multiscale pyramid: `build_depth_pyramid` (×2 depth-axis block mean) + `write_zarr_pyramid`/`read_zarr_pyramid` (lazy zarr levels) into cache dir

Route 1 — View / Pick data (GUI, in progress):
- [x] **Fast browse viewer = pyqtgraph** (`deeplogger/gui/viewer.py`, `LogViewer`): real-depth Y axis, azimuth (X) locked, depth-only scroll/zoom swapping pyramid level/window, colormap dropdown + auto-contrast (ColorBarItem). Interactively confirmed good.
- [x] Processing in viewer — SVD destripe spinbox (`remove_svd_components`, economy SVD); reprocesses full-res + re-pyramids for live preview (~1.6 s on real ATV)
- [x] Save processed data to a new zarr (so processed logs can be reloaded directly) — `LogViewer.save_processed()` + "Save processed…" button (file dialog); records `svd_removed` provenance in the store attrs
- [ ] More processing steps if needed (median, bandpass/"bumper") — reuse in-repo `image_processing.py`/`filters.py`, port from `gdp` only what's missing
- [ ] Lazy-LAS (no-convert) viewer source (currently zarr only)
- [ ] Import flow with explicit user choice: **Convert & cache** (→ to_zarr) vs **Open directly (lazy)** (window-on-demand reads)
- [x] "Label window…" button → hands the **visible depth window** (full-res, cap 20k rows, warn to zoom in) to napari (`deeplogger/gui/labeler.py:launch_labeler`). Uses display bounds, not a separate ROI drag.
- [ ] Start menu: [View / Pick data] | [Inference + Correct]
- [x] Napari labeling (small window only) — mask mode: Labels layer freehand painting
- [x] Napari labeling — sinusoid mode: **interactive** mouse picking ("Pick structure": click=depth, drag x=azimuth/phase, drag y=dip/amplitude), live curve on a Shapes layer; per-log diameter + aperture fields. Replaced the slider interface.
- [x] Save the label as a `[image, mask]` .pt bundle (`<borehole>_<start>m_<end>m.pt`) and save picks to `<borehole>_picks.csv` (Borehole/Depth/Dip/Azimuth, append). Direct-to-OUTPUT_DIR by default; editable in the Output settings panel.
- [ ] Manual-verify the napari flow on a real log (Pick structure drag gesture, paint, save label + picks); headless tests cover only the pure helpers + window cap. Verify gesture sensitivity feels right (azimuth full-width=360°, dip from vertical swing).
- [ ] Add aperture column to the picks CSV? (interactive pick has an aperture field but CSV omits it by design)
- [ ] Reconcile `get_label` vs `apply_label` geometry mismatch (band = ±aperture/2 + corrections vs ±aperture, no corrections); labeler uses `get_label`

Route 2 — Inference + Correct (DONE 2026-06-03):
- [x] Run inference on a log window → probability map + binary overlay in napari (`deeplogger/gui/inferencer.py`)
- [x] Human correction loop: user edits overlay → "Save correction" saves `[image, mask]` bundle
- [x] Fine-tune from corrections: `train.py:finetune()` + "Fine-tune model" button in inferencer
- [issue] All saved models are 3-ch OTV architecture, not the ATV 1-ch model from the thesis. ATV training data (1709 snippets) is at `~/DATA/Bedretto varia/Data_Msc_Thesis_Perritaz/data/Training_data_manually_Drawn_labels/atv_data_label/`. Must retrain before inference is useful on ATV data.

## 2026-06-03

- [ ] Write `docs/DESIGN.md` — technical design document covering: problem & data, preprocessing, model architectures (UNetATV v1/v2, AttentionUNetATV), loss functions (BCE, Dice, BCE+Dice), training strategy (splits, optimizer, scheduler), inference & GUI pipeline, fine-tuning loop. Section 8 = complete reference list (all papers cited in code + Perritaz thesis).
- [ ] Retrain ATV model: `TrainingConfig(model_type=ModelType.UNET_ATV_V2, data_dir="~/DATA/.../atv_data_label/", loss_type=LossType.BCE_DICE, optimizer_type=OptimizerType.ADAM)` on GPU. Also train `AttentionUNetATV` and compare validation Dice + F1. Best model from thesis used Adam + BCE, epoch 75 — now reproducible via `train.py`.
- [ ] Add dataset split by borehole (not random) to `train.py` to prevent spatial-correlation leakage — test set should be whole boreholes (SB/BFE), not random snippets.
- [ ] Start menu item "Inspect Bundles" verified working end-to-end (launcher → bundle_inspector).
- [ ] Manual-verify napari labeler flow on a real log (sinusoid pick gesture, paint, save).

## 2026-04-03
- [ ] Fix GUI to run models successfully on all data types (ATV inference still failing in Streamlit)
- [ ] ~~Fix UI layout — plot all panels in one line~~ (superseded by Napari pivot — Streamlit retired)
- [ ] ~~Allow loading raw LAS data with a depth range selector~~ (folded into Napari Route 1 above)
- [ ] ~~Add depth mode toggle (real depth vs pixel index)~~ (resolved by design: depth read from LAS, real-meter axes)
- [ ] CI/CD pipeline (GitLab CI)
- [ ] Train dedicated ATV model
