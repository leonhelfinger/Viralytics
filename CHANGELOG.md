# Changelog

All notable changes to Viralytics, newest first. The project moved from the
original `social-media-optimizer` repository to this one during the production
hardening phase.

## Unreleased — Open-source readiness

- Replaced the notebook-embedded Gemini API key with environment lookups, cleared
  all saved notebook outputs, removed personal absolute paths and empty
  notebooks, and renamed remaining exploratory notebooks descriptively.
- Required `MINIONS_API_KEY` for the inference API; added constant-time key
  checks, request-size and field validation, CORS allowlisting, exception
  sanitisation, bounded video inputs, and path/bucket allowlists.
- Removed project ID, bucket, region, and service-account defaults from config
  and operational scripts; required configuration is now environment-driven and
  documented in `.env.example`.
- Hardened Git, Cloud Build, and Docker ignore rules, made the serving image run
  non-root, and replaced `eval`-based Cloud Run deployment commands.
- Added a fail-closed typed config module, input limits for published-at and
  duration, pinned CLIP revision, safe PyTorch state loading, and a non-security
  MD5 hash declaration.
- Added Ruff configuration, a pinned CI dependency set, pytest markers, an API
  security test suite, GitHub Actions CI, README, MIT licence, contributing
  guide, and security policy.
- Removed obsolete dashboards, one-off analysis/training scripts, unused modules
  and helpers, and the internal `.jules` agent prompt; trimmed dependencies that
  only those files used.

## 2026-08-31 — Production deployment

- Deployed the inference API to Cloud Run (`minions-api`, asia-southeast2) with
  `X-API-Key` authentication; verified `/health`, `/api/v1/predict` and
  `/api/v1/drift` live (401 without key).
- Created this private repository and moved all project code, scripts, tests
  and documentation here.
- Rewrote all documentation: no emojis, English, current state; added
  `docs/MODELING.md`, `docs/BENCHMARK.md`, `docs/WALK_FORWARD.md`,
  `docs/DEPLOYMENT.md`.
- Deprecated and removed `scripts/train_full_scale_multimodal.py`: its role
  (matrix assembly + 4-configuration retrain) is fully covered by
  `scripts/merge_audio_upgrade.py` + `scripts/retrain_real_features.py`, which
  are the maintained production path.

## 2026-08-30 — Whisper-base audio upgrade and honest metrics

- Cloud Run job `m8hnv` re-transcribed all 12,718 videos with whisper-base
  (8 tasks x 2 vCPU, ~5h 41m, 0 failures).
- `scripts/merge_audio_upgrade.py` rebuilds the feature matrix from whisper-base
  audio shards, real text features and content categories (13,142 x 1,751).
- Fixed the media-id match between cloud shards and matrix rows (100% match).
- `scripts/backfill_published_at.py` backfills real publish timestamps from GCS
  manifests (41.7% coverage, 24h-of-day spread).
- Leakage-free normalisation: z-scores/percentiles fitted on train only across
  trainer, backtest, walk-forward and all retrain scripts.
- Added content-category features (108 one-hots) + `has_published_at` flag;
  removed the constant `post_age_days` column.
- Fixed: platform models were evaluated but never saved by the retrain script —
  stale artifacts ignored new features. The retrain now saves the winning model
  per platform.
- Fixed: `has_published_at` flag used truthiness on NaN (NaN is truthy in
  Python); robust missing-check added.
- Drift monitoring wired into serving: `/api/v1/drift` with PSI baseline,
  `scripts/build_drift_baseline.py`.
- 78 tests green; final honest numbers: pooled Spearman 0.447, walk-forward
  pooled 0.312 (2026: 0.416).

## 2026-08-29 — Real-feature benchmark

- Full CLIP extraction of 12,718 videos in GCS (race-fix re-run, all shards
  consolidated); feature matrix rebuilt from real shards.
- Exposed and fixed the zero-padded CLIP bug: the first "full-scale" report
  had only 5/13,142 real CLIP rows; configs 1-3 were byte-identical.
- Rewrote `full_scale_benchmark.md` with real numbers; added 5 tests
  (`tests/ml/test_real_features.py`).

## 2026-08-28 — Label integrity

- Fixed label fabrication: 2020-2022 rows were zero-filled to constant targets.
  Unlabelled rows now keep NaN targets with an `is_labeled` flag.
- Honest baselines published (pooled 0.16-0.20, FB ~0.05) replacing the
  inflated 0.244/0.395 claims.

## Earlier phases (original repository)

- Video pipeline: multi-platform scraping, 480p transcoding, GCS upload,
  manifests and index shards.
- Multimodal extraction (CLIP + Whisper tiny) and the 4-configuration
  benchmark; XGBRanker crash-safe sidecar persistence and the macOS OpenMP
  single-thread fix.
