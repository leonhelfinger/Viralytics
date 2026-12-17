"""Generative Content Optimizer using Gemini LLM/VLM for actionable video improvements."""

from __future__ import annotations

import json
import logging
from typing import Any

from utils.config import gemini_api_key, gemini_model

logger = logging.getLogger("minions.models.generative")


class GenerativeContentOptimizer:
    """Generates structured, high-impact creative recommendations for short-form videos."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = api_key or gemini_api_key()
        self.model_name = model_name or gemini_model()

    def optimize_content(
        self,
        platform: str,
        caption: str,
        transcript: str = "",
        duration_s: float = 30.0,
        predicted_percentile: float = 50.0,
        hook_motion_score: float = 0.0,
        wpm: float = 0.0,
        has_speech_hook: bool = False,
    ) -> dict[str, Any]:
        """Generate structured creative recommendations for the video."""
        # Check if Gemini client can be initialized
        if self.api_key:
            try:
                from google import genai

                client = genai.Client(api_key=self.api_key)

                prompt = f"""You are an elite short-form video viral strategist for {platform} (TikTok/Reels/Shorts).
Analyze this short-form post and provide concrete, highly actionable optimization advice.

POST METADATA & SIGNALS:
- Platform: {platform}
- Duration: {duration_s:.1f}s
- Caption: {caption}
- Spoken Transcript (Whisper): {transcript or "No speech detected"}
- Speech Pacing (WPM): {wpm:.1f} (Ideal: 140-170 WPM)
- Hook Speech in First 1.5s: {"Yes" if has_speech_hook else "No"}
- Hook Visual Motion Energy: {hook_motion_score:.3f}
- Predicted Virality Percentile: {predicted_percentile:.1f}%

Respond strictly with valid JSON with the following structure:
{{
  "hook_analysis": {{
    "assessment": "Detailed evaluation of the first 2-3 seconds visual and audio hook.",
    "rating_1_to_10": 7,
    "alternative_hooks": [
      "Alternative Hook 1 (Curiosity gap / High visual shock)",
      "Alternative Hook 2 (Pattern interrupt / Direct question)",
      "Alternative Hook 3 (Controversial or bold statement)"
    ]
  }},
  "caption_optimization": {{
    "optimized_caption": "Engaging revised caption with strong hook and clear CTA.",
    "suggested_hashtags": ["#tag1", "#tag2", "#tag3"]
  }},
  "audio_pacing_advice": {{
    "pacing_feedback": "Specific feedback on speech rate and audio loudness dynamics.",
    "suggested_audio_style": "Background music / trending audio vibe recommendation."
  }},
  "verdict": "Executive 1-sentence summary of the top change to maximize retention."
}}
"""
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                text = response.text.strip()
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0].strip()
                elif "```" in text:
                    text = text.split("```")[1].split("```")[0].strip()
                return json.loads(text)
            except Exception as exc:
                logger.warning(
                    "Gemini optimization unavailable (%s); using heuristic fallback",
                    type(exc).__name__,
                )

        # Robust built-in heuristic fallback
        return self._generate_heuristic_recommendations(
            platform=platform,
            caption=caption,
            transcript=transcript,
            duration_s=duration_s,
            predicted_percentile=predicted_percentile,
            hook_motion_score=hook_motion_score,
            wpm=wpm,
            has_speech_hook=has_speech_hook,
        )

    def _generate_heuristic_recommendations(
        self,
        platform: str,
        caption: str,
        transcript: str,
        duration_s: float,
        predicted_percentile: float,
        hook_motion_score: float,
        wpm: float,
        has_speech_hook: bool,
    ) -> dict[str, Any]:
        """Rule-based viral optimization recommendations."""
        clean_cap = caption.strip() if caption else "Check this out!"
        plat_lower = platform.lower()

        # Hook rating heuristic
        hook_rating = 5
        if has_speech_hook:
            hook_rating += 2
        if hook_motion_score > 0.3:
            hook_rating += 2
        hook_rating = min(10, max(1, hook_rating))

        # Pacing advice
        if wpm > 185:
            pacing_fb = "Speech rate is too rapid (>185 WPM); slow down key punchlines to increase comprehension."
        elif 0 < wpm < 120:
            pacing_fb = "Speech pacing is sluggish (<120 WPM); eliminate dead pauses in the first 3 seconds."
        elif not transcript:
            pacing_fb = "No voiceover detected; consider adding an energetic voiceover or on-screen kinetic captions."
        else:
            pacing_fb = f"Speech pacing is optimal at {wpm:.0f} WPM. Ensure volume dynamics pop in the first second."

        return {
            "hook_analysis": {
                "assessment": (
                    f"First 2 seconds motion intensity is {hook_motion_score:.2f}. "
                    + (
                        "Speech starts immediately, capturing attention."
                        if has_speech_hook
                        else "Speech is delayed; add a rapid vocal hook in the first 0.5s."
                    )
                ),
                "rating_1_to_10": hook_rating,
                "alternative_hooks": [
                    f"You won't believe what happened in this {platform} clip...",
                    "Stop scrolling! This 3-second trick changed everything:",
                    "Nobody is talking about this yet, but you need to see this:",
                ],
            },
            "caption_optimization": {
                "optimized_caption": f"{clean_cap} 👇 Which moment was your favorite? Let us know in the comments!",
                "suggested_hashtags": [
                    f"#{plat_lower}viral",
                    "#shortform",
                    "#trending",
                    "#contentoptimization",
                ],
            },
            "audio_pacing_advice": {
                "pacing_feedback": pacing_fb,
                "suggested_audio_style": "High-energy rhythmic beat with bass drop timed at the 2.5s hook.",
            },
            "verdict": f"Video scores at {predicted_percentile:.1f}% percentile. Tighten the 0-2s opening visual and vocal hook to boost retention into the top tier.",
        }
