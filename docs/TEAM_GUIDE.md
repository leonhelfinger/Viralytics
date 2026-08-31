# Team guide — MinionsOS

A plain-English introduction for the content team: what this system does, what
it is good at, what it is not, how to use it, and the numbers you should quote.

## The 30-second version

MinionsOS scores a short-form video **before you publish it** and tells you how
well it is likely to rank in engagement compared with the account's own
baseline. It reads the video (visual + audio), the caption, the platform, the
planned publish time and the content category, and returns a 0-100 percentile
plus concrete hook and caption suggestions.

It was trained on 13,142 historical All Blacks posts across Facebook,
Instagram, TikTok and YouTube.

## What it is good at

- **Prioritising** — "we have 10 candidate videos, which 3 go out first?"
- **Comparing** — two captions or two format ideas, pick the stronger one.
- **Timing** — try different publish times and see how the score moves.
- **Category** — does "Live & Highlights" beat "Social" for this clip?
- **Catching weak candidates** — avoid spending time on videos that score low.

It is a **ranking / prioritisation tool**, not a crystal ball.

## What it is NOT

- It does **not** predict exact view counts or "viral or not" with certainty.
- It explains about **17% of engagement variance**; the rest is timing, feed
  algorithm and audience noise. Even a high-scoring video can underperform, and
  a low-scoring one can surprise.
- It is tuned for **short-form** All Blacks content. Treat scores on other
  content types as rough guidance only.

## The numbers (honest)

| Metric | Value | Meaning |
|---|---|---|
| Pooled Spearman | 0.45 | Ranks candidate videos clearly better than random (0 = random, 1 = perfect) |
| Facebook model | 0.52 | Strongest single platform |
| Instagram / YouTube | 0.37 / 0.54 | Solid |
| TikTok | 0.16 | Small test set (127 posts) — treat with caution |
| R2 | ~0.17 | Roughly 17% of engagement is explainable |

These numbers are produced by scripts from real artifacts — there are no
fabricated labels and no hidden lookahead in the evaluation.

## How to use it (workflow)

1. **Prepare the video** (or a caption-only idea).
2. **Call the API** with the video URI (or caption) plus: platform, content
   category, planned publish time.
3. **Read the result**: percentile + signals (speech rate, hook motion, scene
   cuts, hashtags) + hook/caption recommendations.
4. **Use the score to prioritise**, not as a pass/fail gate.

### API cheat-sheet

```bash
KEY=$(cat deploy/api_key.txt)
curl -X POST https://minions-api-j3vyuza2cq-et.a.run.app/api/v1/predict \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{
    "caption": "Epic try! #rugby",
    "platform": "FB",
    "category_l0": "Live & Highlights",
    "published_at": "2025-05-24T19:00:00Z",
    "video_path": "gs://sm-optimizer-processed/videos/facebook/<id>.mp4"
  }'
```

Response highlights:

```json
{
  "predicted_virality_percentile": 71.0,
  "predicted_engagement_zscore": 0.53,
  "top_performer_probability": 0.25,
  "signals": { "speech_wpm": 175, "scene_cuts": 12, "hashtag_count": 2 },
  "recommendations": { "hook_analysis": { "rating_1_to_10": 5, "alternative_hooks": ["..."] } }
}
```

Cost: caption-only predictions are effectively free; predictions that also
transcribe a video cost roughly $0.002-0.005 each (thousands per month sit
inside the Google Cloud free tier).

## What the model looks at

| Input | Example feature |
|---|---|
| Video visuals | CLIP embedding of frames; hook motion in the first ~3 s; scene cuts; brightness/contrast |
| Audio / speech | words per minute, speech fraction, transcript (whisper-base) |
| Caption | hashtags, sentiment, readability, call-to-action flag |
| Time | hour / day-of-week / weekend (when a real publish time is known) |
| Category | content hierarchy one-hots (live, social, sponsored, ...) |

## Glossar (quick terms)

- **Percentile (0-100)** — where this post ranks vs. the account's own history.
  80 = better than 80% of the account's posts.
- **Spearman** — rank correlation: how well the model orders videos. 0 = random,
  1 = perfect.
- **z-score** — engagement relative to the account baseline, in standard
  deviations.
- **Drift monitoring** — the API watches whether the videos you now feed it are
  drifting away from the training distribution; it flags when a retrain is wise.
- **CLIP / Whisper** — the pretrained models that read the visuals (CLIP) and
  the audio (Whisper) of each video.

## Where the code lives

- Model & evaluation details: `docs/MODELING.md`, `docs/BENCHMARK.md`,
  `docs/WALK_FORWARD.md`
- Deployment & operations: `docs/DEPLOYMENT.md`
- Live service: `minions-api` on Google Cloud Run (URL in `docs/DEPLOYMENT.md`)

## If something looks wrong

- Check `GET /health` (model ready?).
- Check `GET /api/v1/drift` — if it recommends a retrain, the live model may be
  stale relative to what you are now posting.
- Reach out to the team maintaining the repo before quoting a number as truth.
