from __future__ import annotations

from src.video.extractors.base import BaseExtractor


class FacebookExtractor(BaseExtractor):
    """Extractor for Facebook Reels & Videos."""

    platform_name = "facebook"

    def extract_id(self, url: str) -> str:
        """Return the final path segment as the Facebook media identifier."""
        clean = str(url).split("?")[0].split("#")[0].rstrip("/")
        segs = [s for s in clean.split("/") if s]
        return segs[-1] if segs else clean
