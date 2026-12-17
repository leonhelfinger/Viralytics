# Local data

Datasets, videos, feature matrices, and trained model artifacts are deliberately
excluded from version control. They may contain private or licensed material
and can be very large.

The pipeline expects the following layout by default:

```text
data/
├── raw/                 # source CSVs; never commit these
├── processed/           # cleaned posts, e.g. posts_clean.parquet
├── videos/              # downloaded source videos
├── ml/features/         # feature matrices and shards
├── ml/models/           # trained model artifacts
├── ml/evaluation/       # reports and drift baselines
└── ml/feedback/         # prediction/performance logs
```

Configure alternative paths with `RAW_DATA_PATH`, `CLEAN_DATA_PATH`, and the
other variables in `.env.example`. Do not publish model artifacts or data unless
you have confirmed that their contents, provenance, and licence permit it.
