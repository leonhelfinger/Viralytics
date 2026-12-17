"""CLI entry point for Viralytics Video Scoring & Viral Optimization."""

from __future__ import annotations

import argparse
import json

from src.ml.inference.predictor import ViralyticsPredictor


def main() -> None:
    """Parse arguments, score a caption/video, and print a report or raw JSON."""
    parser = argparse.ArgumentParser(
        description="Viralytics Pre-Publish Video Scoring & Optimization CLI"
    )
    parser.add_argument(
        "--video", "-v", type=str, default=None, help="Path to local video MP4 file"
    )
    parser.add_argument(
        "--caption", "-c", type=str, default="", help="Proposed caption text or title"
    )
    parser.add_argument(
        "--platform",
        "-p",
        type=str,
        default="IG",
        choices=["YT", "TT", "IG", "FB", "youtube", "tiktok", "instagram", "facebook"],
        help="Target social media platform",
    )
    parser.add_argument(
        "--duration", "-d", type=float, default=None, help="Video duration in seconds"
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")

    args = parser.parse_args()

    # Normalize platform
    plat_map = {"youtube": "YT", "tiktok": "TT", "instagram": "IG", "facebook": "FB"}
    plat = plat_map.get(args.platform.lower(), args.platform.upper())

    predictor = ViralyticsPredictor()
    result = predictor.predict_video(
        video_path=args.video,
        caption=args.caption,
        platform=plat,
        duration_s=args.duration,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("\n" + "=" * 60)
    print(f"🍌 Viralytics Pre-Publish Video Optimization Report ({plat})")
    print("=" * 60)
    print(f"🎯 Predicted Virality Percentile: {result['predicted_virality_percentile']:.1f}%")
    print(f"📈 Engagement Z-Score:           {result['predicted_engagement_zscore']:+.2f} σ")
    print(f"🔥 Top-Performer Probability:     {result['top_performer_probability'] * 100:.1f}%")
    print("-" * 60)

    recs = result.get("recommendations", {})
    hook = recs.get("hook_analysis", {})
    print(f"🎬 First 2-Second Hook Score:     {hook.get('rating_1_to_10', 5)}/10")
    print(f"💡 Hook Assessment:              {hook.get('assessment', '')}")
    print("\n🚀 Alternative High-Retention Hooks:")
    for i, alt in enumerate(hook.get("alternative_hooks", []), 1):
        print(f"   {i}. {alt}")

    cap_opt = recs.get("caption_optimization", {})
    print(f"\n✍️  Optimized Caption:            {cap_opt.get('optimized_caption', '')}")
    print(f"🏷️  Suggested Hashtags:           {' '.join(cap_opt.get('suggested_hashtags', []))}")

    audio_opt = recs.get("audio_pacing_advice", {})
    print(f"\n🎙️  Audio & Pacing:               {audio_opt.get('pacing_feedback', '')}")
    print(f"🎵 Audio Vibe:                   {audio_opt.get('suggested_audio_style', '')}")

    print("\n⚖️  Executive Verdict:             " + recs.get("verdict", ""))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
