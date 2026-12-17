"""Text and metadata feature extraction for social media posts.

Feature contract
----------------
This module is the single producer of the textual/linguistic/temporal feature
vocabulary. Two key families are emitted for every feature:

* ``text_*`` / ``has_*`` / ``post_*`` / ``platform_XX`` (uppercase) — the
  human-readable legacy names asserted by tests and consumed by
  ``inference.predictor``.
* ``char_count``, ``word_count``, ``hashtag_count``, ``hour_sin``,
  ``platform_xx`` (lowercase), ... — the canonical flat-vector names consumed
  by ``MultimodalFeatureExtractor.to_flat_feature_vector``.

Both families must stay in sync: the flat vector reads the canonical names and
silently zero-fills anything it does not find, so a missing canonical key means
a permanently constant feature column in every trained model.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Any

import numpy as np

from src.ml.config import EMBEDDING_DIM_TEXT, PLATFORMS

HASHTAG_REGEX = re.compile(r"#\w+")
MENTION_REGEX = re.compile(r"@\w+")
URL_REGEX = re.compile(r"https?://\S+")
EMOJI_REGEX = re.compile(
    r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\ud83c-\ud83e][\udc00-\udfff]",
    flags=re.UNICODE,
)
SENTENCE_SPLIT_REGEX = re.compile(r"[.!?]+")

# Tiny lexicon used for the rule-based sentiment heuristic (no external model).
_POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "best",
    "brilliant",
    "epic",
    "excellent",
    "fantastic",
    "great",
    "incredible",
    "legend",
    "love",
    "loved",
    "perfect",
    "stunning",
    "unreal",
    "win",
    "winner",
    "wow",
}
_NEGATIVE_WORDS = {
    "bad",
    "broken",
    "disappointing",
    "fail",
    "failed",
    "hate",
    "lost",
    "mistake",
    "poor",
    "sad",
    "terrible",
    "worst",
}


def _stable_hash(token: str) -> int:
    """Deterministic, process-independent integer hash."""
    # Non-cryptographic, deterministic feature hashing: MD5 is intentional here.
    return int(
        hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest()[:8],
        16,
    )


def _category_slug(value: Any) -> str:
    """Deterministic column-safe slug for a category value (shared by build & inference)."""
    s = str(value).strip()
    return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower() if s else ""


def _is_missing(value: Any) -> bool:
    """Robust missing check for NaN / pd.NA / NaT / None / empty (NaN is TRUTHY in Python!)."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # float NaN
        return True
    return str(value).strip() in ("", "nan", "NaT", "<NA>")


def extract_content_meta_features(
    category_l0: Any = None,
    category_l1: Any = None,
    category_l2: Any = None,
    published_at: Any = None,
) -> dict[str, float]:
    """Content-metadata features: category one-hots + a known-publish-time flag.

    Keys follow the ``category_l<level>_<slug>`` convention so both the matrix
    build and online inference expand to the same vocabulary via
    ``MultimodalFeatureExtractor.to_flat_feature_vector`` (sorted, deterministic).
    ``has_published_at`` lets tree models treat "unknown publish time" rows
    explicitly instead of confusing them with hour-0.
    """
    feats: dict[str, float] = {"has_published_at": 0.0 if _is_missing(published_at) else 1.0}
    for level, val in [("l0", category_l0), ("l1", category_l1), ("l2", category_l2)]:
        slug = _category_slug(val) if not _is_missing(val) else ""
        if slug and slug != "nan":
            feats[f"category_{level}_{slug}"] = 1.0
    return feats


def _compute_text_embedding(text: str, dim: int = EMBEDDING_DIM_TEXT) -> np.ndarray:
    """Deterministic, collision-resistant text semantic hash embedding."""
    if not text or not text.strip():
        return np.zeros(dim, dtype=np.float32)

    cleaned = text.lower().strip()
    words = re.findall(r"\b\w+\b", cleaned)
    chars = list(cleaned)

    vector = np.zeros(dim, dtype=np.float32)

    # 1. Word n-gram hashed projections (stable across processes)
    for i, w in enumerate(words):
        h = _stable_hash(w) % dim
        vector[h] += 1.0 / (1.0 + math.log(1 + i))

    # 2. Char tri-gram hashed projections (stable across processes)
    for i in range(len(chars) - 2):
        trigram = "".join(chars[i : i + 3])
        h = _stable_hash(trigram) % dim
        vector[h] += 0.5

    norm = np.linalg.norm(vector)
    return (vector / max(1e-6, norm)).astype(np.float32)


def _flesch_fog(words: list[str], sentence_count: int, long_word_count: int) -> float:
    """Approximate Gunning-Fog readability score (0 when not computable)."""
    if sentence_count < 1 or not words:
        return 0.0
    # 0.4 * (words/sentences + 100 * long_words/words); clamp to a sane [0, 20] band.
    return min(20.0, 0.4 * (len(words) / sentence_count + 100.0 * long_word_count / len(words)))


def _sentiment_score(text_lower: str, words: list[str]) -> float:
    """Rule-based sentiment in [-1, 1]; 0 when neutral or no lexicon hits."""
    pos = sum(1 for w in words if w in _POSITIVE_WORDS)
    neg = sum(1 for w in words if w in _NEGATIVE_WORDS)
    total = pos + neg
    return (pos - neg) / total if total else 0.0


def extract_text_meta_features(
    content: str | None,
    platform: str,
    duration_s: float | None = None,
    published_at: str | None = None,
    year: int | None = None,
    embedding_dim: int = EMBEDDING_DIM_TEXT,
) -> dict[str, Any]:
    """Extract structured linguistic, categorical, and temporal metadata features."""
    text = str(content or "").strip()
    text_lower = text.lower()

    # Linguistic / Stylistic metrics
    hashtags = HASHTAG_REGEX.findall(text)
    mentions = MENTION_REGEX.findall(text)
    urls = URL_REGEX.findall(text)
    emojis = EMOJI_REGEX.findall(text)
    words = text.split()
    sentences = [s for s in SENTENCE_SPLIT_REGEX.split(text) if s.strip()]

    char_len = len(text)
    word_count = len(words)
    sentence_count = len(sentences)
    hashtag_count = len(hashtags)
    emoji_count = len(emojis)
    mention_count = len(mentions)
    url_count = len(urls)
    question_mark_count = text.count("?")
    exclamation_count = text.count("!")

    has_question = 1.0 if question_mark_count else 0.0
    has_exclamation = 1.0 if exclamation_count else 0.0
    has_call_to_action = (
        1.0
        if any(
            kw in text_lower
            for kw in ["follow", "link in bio", "comment", "share", "subscribe", "watch till end"]
        )
        else 0.0
    )

    # Action & viral keywords
    rugby_keywords = [
        "try",
        "haka",
        "black",
        "epic",
        "match",
        "win",
        "rugby",
        "cup",
        "tackle",
        "legend",
        "highlight",
        "unreal",
        "champion",
        "clash",
    ]
    action_matches = sum(1 for kw in rugby_keywords if kw in text_lower)
    rugby_action_score = float(action_matches)

    avg_word_len = (float(char_len) / max(1.0, float(word_count))) if word_count > 0 else 0.0
    punct_count = sum(1 for c in text if c in "!?,.:;\"'-()")
    punctuation_density = (float(punct_count) / max(1.0, float(char_len))) if char_len > 0 else 0.0

    uppercase_ratio = (
        sum(1 for c in text if c.isupper()) / max(1, sum(1 for c in text if c.isalpha()))
        if any(c.isalpha() for c in text)
        else 0.0
    )

    long_word_count = sum(1 for w in words if len(w) >= 7)
    readability_fog = _flesch_fog(words, sentence_count, long_word_count)
    sentiment_score = _sentiment_score(text_lower, [w.lower() for w in words])

    # Text embedding vector
    text_embedding = _compute_text_embedding(text, dim=embedding_dim)

    # Platform One-Hot encoding (canonical lowercase names for the flat vector).
    plat_norm = str(platform).strip().upper()
    plat_onehot = {f"platform_{p}": 1.0 if plat_norm == p else 0.0 for p in PLATFORMS}
    plat_onehot_lower = {f"platform_{p.lower()}": 1.0 if plat_norm == p else 0.0 for p in PLATFORMS}

    # Temporal feature extraction (cyclical encodings)
    hour_sin = 0.0
    hour_cos = 1.0
    dow_sin = 0.0
    dow_cos = 1.0
    is_weekend = 0.0
    post_age_days = 0.0

    if not _is_missing(published_at):
        try:
            # Handle ISO formats
            dt = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
            hour = dt.hour + dt.minute / 60.0
            dow = dt.weekday()  # 0=Monday, 6=Sunday

            hour_sin = math.sin(2 * math.pi * hour / 24.0)
            hour_cos = math.cos(2 * math.pi * hour / 24.0)
            dow_sin = math.sin(2 * math.pi * dow / 7.0)
            dow_cos = math.cos(2 * math.pi * dow / 7.0)
            is_weekend = 1.0 if dow in (5, 6) else 0.0
        except Exception:
            pass

    # Guard against pandas nullable scalars (pd.NA) reaching the model.
    year_val = year
    if year_val is None:
        year_val = 2025
    try:
        if year_val != year_val:  # NaN guard
            year_val = 2025
    except TypeError:
        year_val = 2025
    try:
        year_float = float(year_val)
    except (TypeError, ValueError):
        year_float = 2025.0

    return {
        # --- Canonical flat-vector names (consumed by to_flat_feature_vector) ---
        "char_count": float(char_len),
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "emoji_count": float(emoji_count),
        "hashtag_count": float(hashtag_count),
        "mention_count": float(mention_count),
        "url_count": float(url_count),
        "question_mark_count": float(question_mark_count),
        "exclamation_count": float(exclamation_count),
        "has_cta_flag": has_call_to_action,
        "uppercase_ratio": float(uppercase_ratio),
        "readability_fog": readability_fog,
        "sentiment_score": sentiment_score,
        "is_weekend": is_weekend,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_of_week_sin": dow_sin,
        "day_of_week_cos": dow_cos,
        **plat_onehot_lower,
        "post_age_days": float(post_age_days),
        "text_embedding": text_embedding,
        "duration_s": float(duration_s or 0.0),
        "year": year_float,
        # --- Legacy human-readable names (tests + predictor.py) ---
        "text_char_len": float(char_len),
        "text_word_count": float(word_count),
        "text_hashtag_count": float(hashtag_count),
        "text_emoji_count": float(emoji_count),
        "rugby_action_score": rugby_action_score,
        "avg_word_len": avg_word_len,
        "punctuation_density": punctuation_density,
        "has_question": has_question,
        "has_exclamation": has_exclamation,
        "has_call_to_action": has_call_to_action,
        "post_hour_sin": hour_sin,
        "post_hour_cos": hour_cos,
        "post_dow_sin": dow_sin,
        "post_dow_cos": dow_cos,
        **plat_onehot,
    }
