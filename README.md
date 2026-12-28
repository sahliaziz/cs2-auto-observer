# auto-observer

Learn how professional Counter-Strike 2 human observers choose which player POV to broadcast by aligning tournament VODs to HLTV/GOTV `.dem` files, extracting strictly causal 4 Hz spatio-temporal game features, training factorized observer models (`ST-ObsNet` and LightGBM), and running sub-millisecond pure-Rust inference over live CS2 Game State Integration (GSI).

---

## Why VOD-to-Demo Alignment?

Standard HLTV/GOTV `.dem` files only record Valve's server auto-director (`hltv_chase` / `hltv_fixed`), **not** the human tournament observer's camera choices. To obtain ground-truth pro observer labels, this pipeline extracts the observed player and round state from broadcast VODs, aligns each round independently to its exact demo ticks, gates every round with automated QA checks, and joins the resulting tick intervals with full 64-tick-aggregated demo features.

---

## Architecture Overview

1. **Fast 4-Pass VOD Processing & Per-Round Alignment (`src/auto_observer/vod/`, `src/auto_observer/align/`):**
   - **Declarative HUD Profiles:** Resolution-independent 16:9 normalized YAML profiles ([configs/huds/esl_2026.yaml](configs/huds/esl_2026.yaml), [configs/huds/template_hud.yaml](configs/huds/template_hud.yaml)).
   - **Pass 1–2 (Coarse Scan & Half-Level Roster Lock):** `0.5 fps` FFmpeg keyframe-skipping scan (`-skip_frame noref`) at 480p width (`854px`) with score/round-label anchoring and Hungarian bipartite matching to lock sidebar slots to demo players across halves.
   - **Pass 3 (Fine Extraction & Sub-Second Sync):** Dual-cue observed-player fusion combining sidebar active-slot highlight with change-gated `RapidOCR` bottom nameplate readings accelerated by a bright-text `NameplateTemplateCache` (~4.3× fewer OCR calls overall), parallel FFmpeg round decoders sharing a thread-locked OCR engine, evenly strided full-round timer sampling (`timer_stride_s`), Timer RANSAC + 10-player death-step cross-correlation, and bomb-plant onset verification.
   - **Pass 4 (Automated QA & Tick-Interval Labels):** Per-round gating (`passed` / `review` / `rejected`) via `alive_consistency_rate`, `timer_rmse_ms`, and `timer_vs_death_lag_ms`. Labels are stored as resolution-independent demo-tick intervals (`labels.parquet`) preserving `in_eye`, `free_cam`, and `non_live`.

2. **Strictly Causal 4 Hz Demo Feature Engine (`src/auto_observer/demo/`, `src/auto_observer/features/`):**
   - Canonical **4 Hz sampling grid (`sample_every_ticks=16` = 250 ms)** with **full 64-tick causal event aggregations** (`kills`, `damages`, `shots`, `blinds`, `bomb`, `grenades`).
   - **63 player features**, **13 pairwise edge features**, **17 global round-state features**, and **9 observer-state features**.
   - Map-agnostic spatial & tactical signals via `awpy 3.x` `VisibilityChecker` (3D raycasts + active smoke-sphere occlusion + 0.5 s / 1.0 s velocity-extrapolated imminent peek LOS) and cached `NavMesh` shortest-path distances.

3. **Factorized Models & Closed-Loop Decoding (`src/auto_observer/models/`, `src/auto_observer/train/`, `src/auto_observer/eval/`):**
   - **Factorized Scoring:** $s_t(i) = u_t(i) + \lambda_{\text{stay}} b_{\text{stay}}(i) + b_{\text{trans}}(y_{t-1} \to i)$, trained with a dual loss (intrinsic + policy), switch-moment upweighting, slot permutation equivariance, and scheduled sampling to prevent `y_{t-1}` copy collapse. `free_cam`, `non_live`, and post-death linger frames are masked out of the loss.
   - **Baselines:** Valve `hltv_chase` auto-director and a CS2 domain heuristic observer.
   - **Factorized LightGBM:** Two-stage `LGBMRanker` with gain feature importances.
   - **`ST-ObsNet`:** Permutation-equivariant Edge-Biased Spatial Attention + strictly causal per-player GRU (with `encode_step` for $O(1)$ online causal inference, optional `--use-map-spatial` map-conditioned Fourier radar branch with automatic `trained_map_mask` unseen-map fallback, and optional `--lookahead-steps` offline ablation flag).
   - **Closed-Loop Evaluation:** Autoregressive rollout evaluation tracking Exact Match Accuracy, Intrinsic Top-3 Accuracy, Kill-Capture Rate (`KCR-Killer` / `KCR-Duel` vs. human reference), switches/min, and median dwell time, plus timeline and radar diagnostic plots.

4. **Native Rust Live Observer Client (`rust-client/`):**
   - Standalone `eframe`/`egui` desktop GUI (`auto-observer-rs`) with a local CS2 Game State Integration (`tiny_http`) listener, real-time online feature tracker, and **pure-Rust `ST-ObsNet` inference** (no Python or PyTorch runtime required at runtime).
   - Loads single-file `.obsbin` model bundles exported from trained PyTorch checkpoints via [scripts/export_rust_model.py](scripts/export_rust_model.py).
   - Supports `netcon` (`-netconport`), `keypress` (`fkeys` / `numpad` / `toprow`), and `dryrun` camera backends, plus automatic CS2 GSI & observer-bind config generation on Windows.

---

## Option A — Google Colab Workflow (Dataset Creation & GPU Training)

The pipeline is split into two self-contained notebooks so you can run CPU-heavy dataset creation without burning GPU quota, then train on a T4/L4 GPU:

1. **[01_dataset_creation_colab.ipynb](01_dataset_creation_colab.ipynb) (CPU runtime):**
   - Reads your match catalog from `WORK_DIR/matches.json` (auto-created as an empty starter template on first run, or generated via `scripts/generate_matches_json.py`).
   - Organizes all assets symmetrically by `[archive_name]/`:
     ```text
     WORK_DIR/
     ├── matches.json
     ├── demos/<archive_name>/<map_name>.dem
     ├── vods/<archive_name>/<map_name>.mp4       # 480p H.264-preferred slices
     ├── features/<archive_name>/<map_name>/
     ├── aligned/<archive_name>/<map_name>/
     └── dataset/
         ├── dataset_meta.json
         ├── dataset_index.parquet
         ├── norm_stats.npz
         └── rounds/<match_id>_r01.npz
     ```
   - Extracts `.rar`/`.zip` demo archives flat into `demos/[archive_name]/`, downloads low-res (`480p`) H.264-preferred VOD slices via `yt-dlp`, automatically discovers all `(demo, vod)` pairs ready for alignment (skipping cached ones), builds the match-split `.npz` dataset, and includes **Section 11** to inspect any round `.npz` and export a readable 4 Hz CSV timeline.
   - Use [scripts/generate_matches_json.py](scripts/generate_matches_json.py) to auto-populate `vod_start_sec` / `vod_end_sec` from YouTube chapters and description timestamps without downloading any video:
     ```bash
     uv run python scripts/generate_matches_json.py \
       --add "<series_name>=<vod_url>" \
       --demos-dir auto_observer_work/demos
     ```

2. **[02_training_colab.ipynb](02_training_colab.ipynb) (GPU runtime):**
   - Loads `WORK_DIR/dataset/` (from Google Drive or an uploaded `.zip`), trains `ST-ObsNet` with mixed precision (automatic native-`bf16` vs `fp16` detection + fp32 cuDNN GRU stability for Colab T4) + scheduled sampling, calibrates closed-loop stickiness (`stay_scale`) on validation rounds, evaluates closed-loop test metrics, and exports `st_obsnet.pt`.

---

## Automatic Match Collection

`auto_observer.collect` finds an event's official ESL broadcasts, matches them to public replays, and builds a dataset from the maps that pass QA. It needs `ffmpeg`, Deno or Node, and `pip install "yt-dlp[default]"`. Plain `yt-dlp` lacks a component, and YouTube then answers 403. No replay links or start and end times have to be typed in.

```bash
# See what would be collected. Metadata only.
python -m auto_observer.collect --event "IEM Rio 2026" --find-only

# Collect the first 10 maps, then raise the number to go on
python -m auto_observer.collect --event "IEM Rio 2026" --max-maps 10 --remove-video
```

To add replays you downloaded by hand, for example from HLTV, put the `.dem`, `.zip`, `.rar` or `.tgz` files in a folder:

```bash
python -m auto_observer.collect --replays ~/Downloads/replays --root auto_observer_work/collect-local --max-maps 10
```

Event, teams, map number and map are read from HLTV-style names, such as `iem-beijing-2026-navi-vs-furia-bo3/navi-vs-furia-m1-mirage.dem`. For renamed files, the teams and map are read from the replay, and `--event` supplies the event. The originals are only read, never changed or deleted. Reading `.rar` needs `unrar`, `bsdtar` or `7z`.

Run the same command again to resume. Finished maps are reused and nothing is downloaded twice.

- **Sources:** replays come from `blanchon/opencs2_dataset_demo` and `cs2povarchive/cs2-demos` on Hugging Face. Downloads are checked against the listed size and SHA-256.
- **Matching:** teams, map, map number and event must all agree. Anything else goes to `review.json` with the reason: split replays, rematches, missing or unclear chapters, and broadcasts that stop mid-map.
- **`matches.json`** can also be loaded by notebook 01, which ignores the extra fields (`series_id`, `event`, `map_name`, `demo_bytes`, `sha256`).
- **Queue:** `queue.json` holds a status and reason per map. A failed map is skipped, and the dataset is built from the maps that passed. Use `--retry-failed` to try failed maps again. Failed downloads are always tried again on the next run, and three in a row stop the run.
- **Exit codes:** `0` every selected map passed, `2` some passed, `1` none passed, `3` stopped at a disk limit.
- **Disk:** everything in `auto_observer_work` counts towards `--max-disk-gb` (default 200), and `--reserve-gb` (default 50) always stays free. Both are checked before each download. Allow about 2 GB per map, plus the broadcast.
- **`--remove-video`** deletes a clip once its map has passed, and a broadcast once every map using it has passed. **`--remove-replays`** does the same for replays. Both only delete unchanged files that this collection downloaded and recorded in `downloads.json`.
- **`--map-geometry`** adds line of sight and walking distance. It is off by default because the live client has neither. Do not mix both kinds in one `--root`.
- Maps of one series always share a split. Adding matches can move a series to another split, so rebuild and retrain together.

**Several computers:** split `matches.json` by whole series into one file per computer, and run each part with its own `--root` and the same code version. Then copy each part's `queue.json`, `features/` and `aligned/` back, without videos or replays, and import them:

```bash
python -m auto_observer.collect --root auto_observer_work/collect --max-maps 999 \
  --import-from incoming/pc2 --import-from incoming/pc3
```

The main `--root` needs a `matches.json` with all series. Maps made with other code, settings or source files are refused, and checksums are verified before and after copying. Runs that share one `--workspace` download one broadcast at a time. Building the dataset loads all rounds into memory, about 3 MB per round.

Only ESL's 2026 graphics are supported (`configs/huds/esl_2026.yaml`).

---

## Option B — Local CLI Workflow

Requires [uv](https://docs.astral.sh/uv/), `ffmpeg`/`ffprobe`, and Python 3.14+ (CUDA 13.2 PyTorch index is configured in [pyproject.toml](pyproject.toml); adjust `[tool.uv.sources]` if running CPU-only).

```bash
uv sync

# 1. (Optional) Download a VOD slice from a match manifest (see configs/example_manifest.yaml)
uv run auto-observer fetch-vod data/manifests/match.yaml

# 2. Verify/calibrate HUD ROIs on a live VOD frame
uv run auto-observer calibrate-hud data/raw/vods/match.mp4 configs/huds/esl_2026.yaml \
  --time-sec 120 --out data/calibration/esl

# 3. Extract strictly causal 4 Hz features from a .dem file
uv run auto-observer extract-features data/raw/demos/series/map1.dem \
  --out data/features/map1

# 4. Run 4-pass VOD-to-demo alignment and automated QA
uv run auto-observer align-match data/manifests/match.yaml \
  --out data/aligned/map1

# 5. Build a match-split dataset from aligned pairs
uv run auto-observer build-dataset data/pairs.json --out data/dataset

# 6. Train Factorized LightGBM and ST-ObsNet
uv run auto-observer train-lgbm data/dataset --out runs/lgbm
uv run auto-observer train-nn data/dataset --out runs/st_obsnet
# Optional: enable map-conditioned Fourier spatial features
uv run auto-observer train-nn data/dataset --out runs/st_obsnet_spatial --use-map-spatial

# 7. Evaluate all models in closed-loop rollout mode + render timeline & radar plots
uv run auto-observer evaluate data/dataset \
  --lgbm-run runs/lgbm --nn-run runs/st_obsnet --out runs/eval
```

### Per-Map vs. Multi-Map Benchmark

Once multiple maps are extracted and aligned, compare Per-Map Specialists, Multi-Map Shared (map-agnostic), Multi-Map `+map_spatial`, LightGBM, Heuristic, and Valve `hltv_chase` under both **Protocol A (3-fold within-map OOF CV)** and **Protocol B (Leave-One-Map-Out zero-shot transfer)**:

```bash
uv run python scripts/compare_maps.py \
  --matches <match_1> <match_2> <match_3> \
  --out-dir runs/map_comparison
```

---

## Option C — Export Model & Run the Native Rust Client

1. **Export a trained `ST-ObsNet` checkpoint to `.obsbin`:**
   ```bash
   uv run python scripts/export_rust_model.py runs/st_obsnet/st_obsnet.pt \
     --norm-stats data/dataset/norm_stats.npz \
     --out runs/st_obsnet/st_obsnet.obsbin
   ```

2. **Build & run `rust-client`:**
   - **Windows (standalone `.exe`):** run [rust-client/build_rust.bat](rust-client/build_rust.bat) (or `cd rust-client && cargo build --release`).
   - **Linux / cross-check / tests:**
     ```bash
     cd rust-client
     cargo test
     cargo run --release
     ```
   - The client auto-discovers `.obsbin` bundles under `runs/`, `models/`, `auto_observer_work/`, or alongside the executable, listens for CS2 GSI payloads on `127.0.0.1:8765`, and can write the CS2 `gamestate_integration_*.cfg` and spectator keybind configs directly.

---

## Repository Structure

```text
.
├── 01_dataset_creation_colab.ipynb   # Standalone CPU notebook: download, align, build & inspect dataset
├── 02_training_colab.ipynb           # Standalone GPU notebook: train & evaluate ST-ObsNet
├── configs/
│   ├── example_manifest.yaml         # Single-match CLI manifest template
│   ├── train_default.yaml            # Default ST-ObsNet, decoding & LightGBM hyperparameters
│   └── huds/
│       ├── esl_2026.yaml             # Calibrated ESL 2026 broadcast HUD profile
│       └── template_hud.yaml         # Starter template for other tournament organizers
├── rust-client/                      # Native Rust/egui CS2 Live Observer GUI & pure-Rust ST-ObsNet engine
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── build_rust.bat                # Windows release build script
│   └── src/                          # GSI listener, online features, pure-Rust model, backends & GUI
├── scripts/
│   ├── compare_maps.py               # Controlled Per-Map vs. Multi-Map benchmark (Protocol A + B)
│   ├── export_rust_model.py          # Export st_obsnet.pt + norm_stats.npz -> single .obsbin bundle
│   └── generate_matches_json.py      # Auto-detect YouTube map chapters into matches.json
├── src/auto_observer/
│   ├── cli.py                        # Typer CLI entrypoint (`auto-observer`)
│   ├── collect.py                    # Event -> broadcasts + replays -> queue -> dataset
│   ├── discover.py                   # Strict broadcast-to-replay matching
│   ├── pipeline.py                   # Per-map download, caching, alignment and dataset checks
│   ├── demo/                         # .dem parser, awpy 3.x map assets, smoke-occluded LOS & NavMesh
│   ├── features/                     # Feature schema (63/13/17/9 dims) & causal 4 Hz builder
│   ├── vod/                          # yt-dlp ingest, FFmpeg streaming, HUD profiles, RapidOCR & template cache
│   ├── align/                        # Coarse anchoring, Timer RANSAC + death-step sync, QA gating
│   ├── dataset/                      # Tick-interval rasterizer, match-split builder, PyTorch Dataset
│   ├── models/                       # Baselines, Factorized LightGBM, ST-ObsNet, closed-loop decoder
│   ├── train/                        # Dual loss, scheduled sampling, AMP trainer
│   └── eval/                         # Closed-loop metrics (Acc, Top-3, KCR, cadence) & plots
└── tests/                            # Python unit & synthetic end-to-end test suite
```

---

## Testing

```bash
# Python test suite (VOD alignment, HUD fusion, demo causality, models & closed-loop rollout)
uv run pytest -v

# Rust client test suite (GSI parser, online features, pure-Rust ST-ObsNet & config/binds)
cd rust-client && cargo test
```

---

## Data, Cache & Privacy Notes

- Raw demos (`*.dem`), archives (`*.rar`, `*.zip`, `*.7z`), downloaded VODs (`*.mp4`, `*.mkv`, `*.webm`), compiled binaries (`target/`, `*.exe`), exported weights (`*.pt`, `*.pkl`, `*.obsbin`), derived datasets (`data/`, `runs/`, `auto_observer_work/`), and credential/cookie files (`*cookies*.txt`, `.env`) are gitignored—never commit them.
- `awpy 3.x` map meshes and navmeshes are cached locally under `data/awpy_cache/` (or `WORK_DIR/awpy_cache/`) to avoid collisions with legacy `~/.awpy` directories.
- Treat downloaded `.dem` files and external archives as untrusted inputs.
