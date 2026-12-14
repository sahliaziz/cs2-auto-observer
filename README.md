# auto-observer

Learn how human Counter-Strike 2 observers choose what to show by aligning broadcast VODs to HLTV/GOTV demos, extracting map-agnostic 4 Hz spatio-temporal features, and training factorized observer models (LightGBM + `ST-ObsNet`).

**Scope:** dataset creation, model training, and offline closed-loop evaluation/visualization only. No live observing, no client automation, no demo playback integration.

## Architecture Overview

1. **VOD Processing & Per-Round Alignment (`vod/`, `align/`):**
   - Declarative, resolution-independent YAML HUD profiles ([configs/huds/esl_2026.yaml](configs/huds/esl_2026.yaml), [configs/huds/template_hud.yaml](configs/huds/template_hud.yaml)).
   - Half-level Hungarian bipartite roster lock + dual-cue observed-player fusion (sidebar active-slot highlight + change-gated RapidOCR bottom nameplate).
   - Independent per-round sync (1 fps coarse score/timer anchoring + 8 fps Timer RANSAC & 10-player death-step cross-correlation) with automated QA gating (`alive_consistency`, `timer_rmse_ms`, `timer_vs_death_lag_ms`).
   - Labels stored as resolution-independent demo-tick intervals (`labels.parquet`) preserving `in_eye`, `free_cam`, and `non_live`.
2. **Demo Feature Engine (`demo/`, `features/`):**
   - Canonical **4 Hz grid (`every=16` ticks = 250 ms)** with **full 64-tick causal event aggregations** (`kills`, `damages`, `shots`, `blinds`, `bomb`, `grenades`).
   - Map-agnostic spatial/tactical signals via `awpy 3.1.1` `VisibilityChecker` (raycast + active-smoke sphere occlusion + 0.5s/1.0s velocity-extrapolated imminent peek LOS) and cached `NavMesh` shortest-path distances.
3. **Models & Closed-Loop Decoding (`models/`, `train/`, `eval/`):**
   - **Formulation:** Factorized state-conditioned 10-player scoring $s_t(i) = u_t(i) + \lambda_{\text{stay}} b_{\text{stay}}(i) + b_{\text{trans}}(y_{t-1} \to i)$ trained with dual loss + switch upweighting + scheduled sampling to prevent `y_{t-1}` copy collapse.
   - **Tier 1:** Valve `hltv_chase` auto-director baseline + CS2 domain heuristic.
   - **Tier 2:** Two-stage Factorized LightGBM ranker (`LGBMRanker`) with gain feature importances.
   - **Tier 3:** `ST-ObsNet` (permutation-equivariant Edge-Biased Spatial Attention + strictly causal per-player GRU, with optional `lookahead_steps` ablation flag).

## Quick Start

Requires [uv](https://docs.astral.sh/uv/), `ffmpeg`, and Python 3.14.

```bash
uv sync

# 1. Calibrate / verify HUD ROIs on a live VOD frame
uv run auto-observer calibrate-hud data/raw/vods/match.mp4 configs/huds/esl_2026.yaml --time-sec 120 --out data/calibration/esl

# 2. Extract map-agnostic 4 Hz features from a .dem file
uv run auto-observer extract-features iem-cologne-major-2026-furia-vs-falcons-bo5/furia-vs-falcons-m1-mirage.dem --out data/features/furia_vs_falcons_m1_mirage

# 3. Align a broadcast VOD to its demo (see configs/example_manifest.yaml)
uv run auto-observer align-match data/manifests/furia_vs_falcons_m1_mirage.yaml --out data/aligned/furia_vs_falcons_m1_mirage

# 4. Build a match-split dataset and train LightGBM / ST-ObsNet
uv run auto-observer build-dataset data/pairs.json --out data/dataset
uv run auto-observer train-lgbm data/dataset --out runs/lgbm
uv run auto-observer train-nn data/dataset --out runs/st_obsnet

# 5. Evaluate all models in closed-loop mode + render timeline & radar plots
uv run auto-observer evaluate data/dataset --lgbm-run runs/lgbm --nn-run runs/st_obsnet --out runs/eval

# Run automated test suite
uv run pytest
```

## Notes

- Standard HLTV/GOTV demos only record Valve's server auto-director (`hltv_chase`/`hltv_fixed`), not the human broadcast observer—which is why labels are extracted from aligned broadcast VODs.
- Raw demos, downloaded VODs, and derived datasets live under `data/` (gitignored). Treat downloaded demos as untrusted data and pass paths explicitly as arguments.
- `awpy 3.x` map meshes/navs are cached locally under `data/awpy_cache/` to avoid collisions with legacy `~/.awpy/maps` folders.
