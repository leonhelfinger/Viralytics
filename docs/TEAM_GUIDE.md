# Team guide — Viralytics

A plain-English introduction for the content team: what this system does, what
it is good at, what it is not, how to use it, and which numbers are defensible.

## The 30-second version

Viralytics scores a short-form video **before you publish it** and estimates how
well it is likely to rank in engagement compared with the account's own
baseline. It reads the video (visuals and audio), the caption, the platform,
the planned publish time, and the content category, then returns a 0–100
percentile plus concrete hook and caption suggestions.

The reference evaluation used 13,142 historical posts across Facebook,
Instagram, TikTok, and YouTube. That dataset is private and is not distributed
with the repository.

## What it is good at

- **Prioritising** — "We have 10 candidate videos; which three should go out
  first?"
- **Comparing** — two captions or two format ideas; choose the stronger one.
- **Timing** — try different publish times and observe how the score moves.
- **Category** — compare content categories such as live and highlights.
- **Catching weak candidates** — avoid spending production time on videos that
  score poorly.

It is a **ranking and prioritisation tool**, not a crystal ball.

## What it is not

- It does **not** predict exact view counts or guarantee that a post will go
  viral.
- It explains roughly **17% of engagement variance** in the reference
  evaluation; timing, feed algorithms, distribution, and audience noise remain.
  A high-scoring video can underperform and a low-scoring one can surprise.
- It is tuned for short-form sports content in this dataset. Treat scores on
  unrelated content as rough guidance only.
- The synthetic fallback used when model artifacts are absent is for smoke
  tests only. Do not use its scores.

## The numbers (honest)

| Metric | Value | Meaning |
|---|---:|---|
| Pooled Spearman | 0.45 | Ranks candidate videos better than random (0 = random, 1 = perfect) |
| Facebook model | 0.52 | Strongest single platform |
| Instagram / YouTube | 0.37 / 0.54 | Platform-specific ranking quality |
| TikTok | 0.16 | Small test set (127 posts); treat with caution |
| R² | ~0.17 | Roughly 17% of engagement is explainable |

These numbers come from a private reference evaluation with chronological
holdouts and train-only normalisation. They are not reproduced by a fresh
clone because the dataset and trained artifacts are not public.

## How to use it (workflow)

1. **Prepare the candidate** (video or caption-only idea).
2. **Call the authenticated API** with the caption, platform, content
   categories, planned publish time, and optionally an allowed video URI.
3. **Read the result**: percentile, signals (speech rate, hook motion, scene
   cuts, hashtags), and hook/caption recommendations.
4. **Use the score to prioritise**, not as a pass/fail gate.

### API cheat-sheet

The service URL and API key belong to your deployment environment. Never put a
real key in a document or repository.

```bash
export SERVICE_URL="https://your-service-url.example"
export MINIONS_API_KEY="your-secret-from-your-secret-store"

curl -sS -X POST "${SERVICE_URL}/api/v1/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MINIONS_API_KEY}" \
  -d '{
    "caption": "Epic try! #rugby",
    "platform": "FB",
    "category_l0": "Live & Highlights",
    "published_at": "2025-05-24T19:00:00Z",
    "video_path": "gs://your-processed-bucket/videos/facebook/<id>.mp4"
  }'
```

`video_path` is optional. Local file paths are disabled by default; a
`gs://` path must use an allowed bucket and the configured `videos/` prefix.
`published_at` is optional and must be ISO-8601.

Response highlights:

```json
{
  "predicted_virality_percentile": 71.0,
  "predicted_engagement_zscore": 0.53,
  "top_performer_probability": 0.25,
  "signals": { "speech_wpm": 175, "scene_cuts": 12, "hashtag_count": 2 },
  "recommendations": {
    "hook_analysis": { "rating_1_to_10": 5, "alternative_hooks": ["..."] }
  }
}
```

The examples are illustrative response shapes, not predictions for a real
post.

## What the model looks at

| Input | Example feature |
|---|---|
| Video visuals | CLIP embedding of frames; hook motion; scene cuts; brightness and contrast |
| Audio and speech | Words per minute, speech fraction, transcript (Whisper) |
| Caption | Hashtags, sentiment, readability, call-to-action flag |
| Time | Hour, day of week, weekend (when a real publish time is known) |
| Category | Content-hierarchy one-hot features |

## Glossary

- **Percentile (0–100)** — where this post ranks against the account's own
  history. A score of 80 means better than 80% of reference posts.
- **Spearman** — rank correlation: how well the model orders videos. 0 is
  random and 1 is perfect.
- **z-score** — engagement relative to the account baseline, in standard
  deviations.
- **Drift monitoring** — the API watches whether new inputs are moving away
  from the training distribution and flags when a retrain may be warranted.
- **CLIP / Whisper** — pretrained models that read visual frames and audio.

## Where the code lives

- Model and evaluation details: `docs/MODELING.md`, `docs/BENCHMARK.md`,
  `docs/WALK_FORWARD.md`
- Deployment and operations: `docs/DEPLOYMENT.md`
- API and serving code: `src/ml/inference/`
- Contributing and security: `CONTRIBUTING.md`, `SECURITY.md`

## If something looks wrong

- Check `GET /health` for a minimal liveness response. It does not load the
  model, so it is not a model-readiness probe.
- Check `GET /api/v1/drift` with your API key; if it recommends a retrain, the
  model may be stale relative to recent content.
- Verify that the deployed artifacts match the retraining run and that the
  configured bucket and region are correct.
- Ask the maintainers before quoting a metric publicly or acting on a
  surprisingly confident score.
