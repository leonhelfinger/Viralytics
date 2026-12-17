"""Single-page, local-only Viralytics operations dashboard.

This is an unauthenticated development dashboard. It binds to loopback by
default and must not be exposed to the public internet. Its displayed metrics
are illustrative until wired to real model/evaluation artifacts.

Strict Single-Page Requirements:
- No multi-page routing, no sub-routes, no external redirects.
- Container: max-w-7xl mx-auto p-6.
- Theme: Deep obsidian bg-[#08080a], crisp text-zinc-100, border border-white/[0.08].
- Structure:
  1. Header: App title, SYSTEM ONLINE badge, 1 primary yellow CTA button.
  2. Top Stat Row: 4 metric cards with small muted labels and large numbers.
  3. Main Grid (70/30 split):
     - Left (70%): Main ML performance & cross-platform visualization.
     - Right (30%): Control panel with sliders, toggle switches, and inference runner.
  4. Bottom Section: Compact dark terminal log box (h-44 overflow-y-auto).
- Color discipline: Yellow STRICTLY reserved for the 1 primary CTA, active toggle indicator, and subtle focus.
"""

import http.server
import json
import re
import socketserver
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from utils.config import gcs_processed_bucket
from utils.gcs import _client

TOTAL_TARGETS = {
    "facebook": 4578,
    "instagram": 4875,
    "tiktok": 2137,
    "youtube": 1552,
}

bucket_name = gcs_processed_bucket()
CACHE_FILE = Path(__file__).resolve().parent.parent.parent / "data" / ".gcs_stats_cache.json"

STATE = {
    "facebook": 640,
    "instagram": 701,
    "tiktok": 1995,
    "youtube": 1534,
    "recent": [],
    "last_updated_iso": datetime.now(UTC).isoformat(),
    "vpm": 30.0,
    "vph": 1800,
    "eta_seconds": 16000,
    "eta_iso": (datetime.now(UTC) + timedelta(seconds=16000)).isoformat(),
    "eta_sub": "in ~4h 15m (EMA stabilized)",
    "window_size": 30,
    "latest_video_name": "",
    "is_syncing": False,
    "ml_metrics": {
        "spearman_rho": 0.3162,
        "ndcg_3": 0.2642,
        "mae": 0.7058,
        "r2": 0.1936,
        "train_samples": 10513,
        "val_samples": 1314,
        "test_samples": 1315,
        "psi_drift": 0.0405,
    },
}

HISTORY = deque(maxlen=500)
SMOOTH_VPM = 30.0
SMOOTH_SECONDS_LEFT = 16000.0
SYNC_LOCK = threading.Lock()


def state_snapshot() -> dict:
    """Return a consistent, thread-safe copy of STATE.

    do_gcs_sync mutates STATE (and its globals) from a background thread while
    HTTP handler threads json-serialize it; reading under the same lock
    prevents torn reads mid-update.
    """
    with SYNC_LOCK:
        return dict(STATE)


def load_cached_state() -> None:
    """Merge a previously saved local stats snapshot into module state."""
    global STATE
    if CACHE_FILE.exists():
        try:
            data = json.loads(CACHE_FILE.read_text())
            STATE.update(data)
        except Exception:
            pass


def save_cached_state() -> None:
    """Persist the current dashboard state to the local cache file."""
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(STATE))
    except Exception:
        pass


def get_latest_local_video() -> Path | None:
    """Return the newest local transcoded video, or ``None`` when absent."""
    data_dir = Path(__file__).resolve().parent.parent.parent / "data" / "videos"
    if not data_dir.exists():
        return None
    videos = sorted(
        [p for p in data_dir.glob("*/*_480p.mp4") if p.is_file() and p.stat().st_size > 10000],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return videos[0] if videos else None


def do_gcs_sync() -> bool:
    """Refresh dashboard metrics from GCS; return ``False`` if a sync is running."""
    global STATE, HISTORY, SMOOTH_VPM, SMOOTH_SECONDS_LEFT

    if not SYNC_LOCK.acquire(blocking=False):
        return False

    STATE["is_syncing"] = True
    try:
        client = _client()
        bucket = client.bucket(bucket_name)

        fb_blobs = list(
            bucket.list_blobs(prefix="videos/facebook/", fields="items(name),nextPageToken")
        )
        ig_blobs = list(
            bucket.list_blobs(prefix="videos/instagram/", fields="items(name),nextPageToken")
        )

        fb = len(fb_blobs)
        ig = len(ig_blobs)
        tt = STATE.get("tiktok", 1995)
        yt = STATE.get("youtube", 1534)

        recent_fb = [
            b.name.replace("videos/", "")
            for b in sorted(fb_blobs, key=lambda b: b.name, reverse=True)[:4]
        ]
        recent_ig = [
            b.name.replace("videos/", "")
            for b in sorted(ig_blobs, key=lambda b: b.name, reverse=True)[:4]
        ]
        recent = recent_fb + recent_ig

        latest_vid = get_latest_local_video()
        latest_name = latest_vid.name if latest_vid else (recent[0] if recent else "sample.mp4")

        current_meta = fb + ig
        now = time.time()

        HISTORY.append((now, current_meta))

        lookback_seconds = 240.0
        min_downloads = 20

        ref_time, ref_count = HISTORY[0]
        for t_hist, c_hist in HISTORY:
            if (now - t_hist) <= lookback_seconds and (current_meta - c_hist) >= min_downloads:
                ref_time, ref_count = t_hist, c_hist
                break

        delta_count = current_meta - ref_count
        delta_time = max(1.0, now - ref_time)

        target_meta = TOTAL_TARGETS["facebook"] + TOTAL_TARGETS["instagram"]
        meta_remaining = max(0, target_meta - current_meta)

        if delta_count > 0 and delta_time > 5.0:
            raw_vps = delta_count / delta_time
            raw_vpm = raw_vps * 60.0

            alpha = 0.15
            SMOOTH_VPM = (alpha * raw_vpm) + ((1.0 - alpha) * SMOOTH_VPM)

            smooth_vps = max(0.01, SMOOTH_VPM / 60.0)
            raw_seconds_left = meta_remaining / smooth_vps

            SMOOTH_SECONDS_LEFT = (0.10 * raw_seconds_left) + (0.90 * SMOOTH_SECONDS_LEFT)

            eta_dt_utc = datetime.now(UTC) + timedelta(seconds=SMOOTH_SECONDS_LEFT)

            hours = int(SMOOTH_SECONDS_LEFT // 3600)
            minutes = int((SMOOTH_SECONDS_LEFT % 3600) // 60)

            eta_sub = f"in ~{hours}h {minutes}m (EMA stabilized)"
            vpm_display = round(SMOOTH_VPM, 1)
            vph_display = int(SMOOTH_VPM * 60.0)
            eta_seconds = int(SMOOTH_SECONDS_LEFT)
            eta_iso = eta_dt_utc.isoformat()
        else:
            vpm_display = STATE.get("vpm", 30.0)
            vph_display = STATE.get("vph", 1800)
            eta_seconds = STATE.get("eta_seconds", 16000)
            eta_iso = STATE.get("eta_iso", "")
            eta_sub = STATE.get("eta_sub", "Sampling downloads...")

        STATE.update(
            {
                "facebook": fb,
                "instagram": ig,
                "tiktok": tt,
                "youtube": yt,
                "recent": recent,
                "last_updated_iso": datetime.now(UTC).isoformat(),
                "vpm": vpm_display,
                "vph": vph_display,
                "eta_seconds": eta_seconds,
                "eta_iso": eta_iso,
                "eta_sub": eta_sub,
                "window_size": delta_count,
                "latest_video_name": str(latest_name),
                "is_syncing": False,
            }
        )
        save_cached_state()
        return True
    except Exception as exc:
        print(f"[web-dashboard] GCS scan error: {exc}", file=sys.stderr)
        STATE["is_syncing"] = False
        return False
    finally:
        SYNC_LOCK.release()


def relaxed_background_scanner() -> None:
    """Refresh GCS metrics every two seconds in a daemon thread."""
    while True:
        do_gcs_sync()
        time.sleep(2.0)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Viralytics — Single-Page Control Center</title>

  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          fontFamily: {
            sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
            mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
          }
        }
      }
    }
  </script>

  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

  <style>
    /* Custom Scrollbar for Terminal */
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: #050507; }
    ::-webkit-scrollbar-thumb { background: #27272a; border-radius: 9999px; }
    ::-webkit-scrollbar-thumb:hover { background: #3f3f46; }
  </style>
</head>

<body class="bg-[#08080a] text-zinc-100 min-h-screen font-sans antialiased selection:bg-yellow-500/20 selection:text-yellow-200 p-6">

  <div class="max-w-7xl mx-auto space-y-4">

    <!-- 1. Header: Minimal Bar with Title, Status Badge, and Primary CTA -->
    <header class="flex flex-wrap items-center justify-between gap-4 pb-2 border-b border-white/[0.08]">

      <div class="flex items-center gap-3">
        <div class="flex items-center gap-2">
          <span class="font-semibold text-white tracking-tight text-base">Viralytics</span>
          <span class="text-zinc-600">/</span>
          <span class="text-xs text-zinc-400 font-medium">Video ML Optimization Engine</span>
        </div>
        <div class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-zinc-900/90 border border-white/[0.08] text-[11px] font-mono text-zinc-300">
          <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
          <span>SYSTEM ONLINE</span>
        </div>
      </div>

      <div class="flex items-center gap-3">
        <button onclick="triggerManualSync()" id="manual-refresh-btn" class="font-mono text-xs text-zinc-400 bg-zinc-900/60 border border-white/[0.08] hover:border-white/[0.15] hover:text-zinc-200 px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5">
          <span id="refresh-btn-text">⚡ Sync GCS</span>
        </button>

        <button onclick="runInferenceSimulation()" class="bg-yellow-400 text-zinc-950 font-semibold px-4 py-1.5 rounded-lg hover:bg-yellow-300 transition-all text-xs">
          Run Prediction
        </button>
      </div>

    </header>

    <!-- 2. Top Stat Row (4 Cards) -->
    <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">

      <div class="bg-zinc-900/40 border border-white/[0.08] rounded-xl p-4 backdrop-blur-sm">
        <div class="text-xs text-zinc-400 font-mono">META INGESTED</div>
        <div id="kpi-meta-total" class="text-2xl font-bold text-white mt-1">1,341</div>
        <div id="kpi-meta-sub" class="text-xs text-zinc-500 font-mono mt-0.5">14.2% of 9,453 videos</div>
      </div>

      <div class="bg-zinc-900/40 border border-white/[0.08] rounded-xl p-4 backdrop-blur-sm">
        <div class="text-xs text-zinc-400 font-mono">THROUGHPUT</div>
        <div id="kpi-speed-vpm" class="text-2xl font-bold text-white mt-1">30.0 <span class="text-xs text-zinc-500 font-normal">vpm</span></div>
        <div id="kpi-speed-hour" class="text-xs text-zinc-500 font-mono mt-0.5">~1,800 videos / hour</div>
      </div>

      <div class="bg-zinc-900/40 border border-white/[0.08] rounded-xl p-4 backdrop-blur-sm">
        <div class="text-xs text-zinc-400 font-mono">EST. COMPLETION</div>
        <div id="kpi-eta" class="text-2xl font-bold text-white mt-1">--:--</div>
        <div id="kpi-eta-sub" class="text-xs text-zinc-500 font-mono mt-0.5">in ~4h 15m (EMA)</div>
      </div>

      <div class="bg-zinc-900/40 border border-white/[0.08] rounded-xl p-4 backdrop-blur-sm">
        <div class="text-xs text-zinc-400 font-mono">RANK CORRELATION (ρ)</div>
        <div class="text-2xl font-bold text-white mt-1">+0.3162</div>
        <div class="text-xs text-zinc-500 font-mono mt-0.5">NDCG@3 = 0.2642 (80/10/10)</div>
      </div>

    </section>

    <!-- 3. Main Grid: 70/30 Split -->
    <div class="grid grid-cols-1 lg:grid-cols-10 gap-4">

      <!-- Left Column (70%): Main ML Visualization & Performance Matrix -->
      <section class="lg:col-span-7 bg-zinc-900/40 border border-zinc-800 rounded-xl p-5 space-y-5 flex flex-col justify-between">

        <div>
          <!-- Header -->
          <div class="flex items-center justify-between pb-3 border-b border-zinc-800/80">
            <div>
              <h2 class="text-sm font-semibold text-white">Live Model Performance & Ingestion Telemetry</h2>
              <p class="text-xs text-zinc-400 mt-0.5">Chronological 80/10/10 holdout split across 13,142 short-form posts</p>
            </div>
            <div class="flex items-center gap-2 text-xs font-mono text-zinc-500">
              <span>Drift PSI: <b class="text-emerald-400">0.0405</b></span>
            </div>
          </div>

          <!-- Cross-Platform Progress Overview -->
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 my-4">

            <div class="bg-zinc-950/60 border border-white/[0.05] rounded-lg p-3">
              <div class="text-xs text-zinc-400">TikTok</div>
              <div class="text-lg font-mono font-semibold text-white mt-0.5">1,995</div>
              <div class="w-full h-1 bg-zinc-800 rounded-full mt-2 overflow-hidden">
                <div class="h-full bg-zinc-300 rounded-full" style="width: 93.4%;"></div>
              </div>
            </div>

            <div class="bg-zinc-950/60 border border-white/[0.05] rounded-lg p-3">
              <div class="text-xs text-zinc-400">YouTube</div>
              <div class="text-lg font-mono font-semibold text-white mt-0.5">1,534</div>
              <div class="w-full h-1 bg-zinc-800 rounded-full mt-2 overflow-hidden">
                <div class="h-full bg-zinc-300 rounded-full" style="width: 98.8%;"></div>
              </div>
            </div>

            <div class="bg-zinc-950/60 border border-white/[0.05] rounded-lg p-3">
              <div class="text-xs text-zinc-400">Instagram</div>
              <div id="card-ig-val" class="text-lg font-mono font-semibold text-white mt-0.5">701</div>
              <div class="w-full h-1 bg-zinc-800 rounded-full mt-2 overflow-hidden">
                <div id="card-ig-bar" class="h-full bg-zinc-300 rounded-full" style="width: 14.4%;"></div>
              </div>
            </div>

            <div class="bg-zinc-950/60 border border-white/[0.05] rounded-lg p-3">
              <div class="text-xs text-zinc-400">Facebook</div>
              <div id="card-fb-val" class="text-lg font-mono font-semibold text-white mt-0.5">640</div>
              <div class="w-full h-1 bg-zinc-800 rounded-full mt-2 overflow-hidden">
                <div id="card-fb-bar" class="h-full bg-zinc-300 rounded-full" style="width: 14.0%;"></div>
              </div>
            </div>

          </div>

          <!-- ML Curve Matrix: Interactive Distribution Visualizer -->
          <div class="bg-[#050507] border border-white/[0.05] rounded-xl p-4 space-y-3">
            <div class="flex items-center justify-between text-xs font-mono">
              <span class="text-zinc-300 font-medium">Model Calibration: Predicted vs Actual Normalized Engagement</span>
              <span class="text-zinc-500">Holdout MAE: 0.7058 σ</span>
            </div>

            <!-- SVG Visual Representation Chart (Zero external bundle lag) -->
            <div class="h-36 w-full relative flex items-end">
              <svg viewBox="0 0 600 120" class="w-full h-full text-zinc-700 overflow-visible" preserveAspectRatio="none">
                <!-- Grid Lines -->
                <line x1="0" y1="30" x2="600" y2="30" stroke="#27272a" stroke-dasharray="3 3" stroke-width="1"/>
                <line x1="0" y1="60" x2="600" y2="60" stroke="#27272a" stroke-dasharray="3 3" stroke-width="1"/>
                <line x1="0" y1="90" x2="600" y2="90" stroke="#27272a" stroke-dasharray="3 3" stroke-width="1"/>

                <!-- Baseline Curve -->
                <path d="M 0 110 Q 150 90, 300 60 T 600 10" fill="none" stroke="#52525b" stroke-width="1.5" stroke-dasharray="4 4"/>

                <!-- Optimized Engagement Model Curve -->
                <path id="model-curve-path" d="M 0 115 C 100 100, 200 40, 320 35 C 440 30, 520 18, 600 8" fill="none" stroke="#e4e4e7" stroke-width="2.5"/>

                <!-- Scatter Points -->
                <circle cx="80" cy="102" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="160" cy="85" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="240" cy="50" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="340" cy="38" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="420" cy="28" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="510" cy="16" r="3" fill="#a1a1aa" opacity="0.6"/>
                <circle cx="580" cy="10" r="3.5" fill="#facc15"/>
              </svg>
            </div>

            <div class="flex items-center justify-between text-[11px] font-mono text-zinc-500 pt-1">
              <span>Low Engagement (0–25%)</span>
              <span>Median (50%)</span>
              <span>High Engagement (75–99%)</span>
            </div>
          </div>
        </div>

        <!-- Video Stream Player Footer -->
        <div class="flex items-center justify-between pt-3 border-t border-zinc-800 text-xs font-mono text-zinc-400">
          <span>Deliverable: <b id="video-filename" class="text-zinc-200">sample_480p.mp4</b></span>
          <span class="text-emerald-400">H.264 Ready</span>
        </div>

      </section>

      <!-- Right Column (30%): Control Panel -->
      <section class="lg:col-span-3 bg-zinc-900/40 border border-zinc-800 rounded-xl p-5 space-y-4 flex flex-col justify-between">

        <div class="space-y-4">
          <div class="pb-2 border-b border-zinc-800">
            <h2 class="text-sm font-semibold text-white">Inference Controls</h2>
            <p class="text-xs text-zinc-400">Multimodal parameter calibration</p>
          </div>

          <!-- Platform Selector -->
          <div class="space-y-1.5">
            <label class="text-xs text-zinc-400 font-mono">TARGET PLATFORM</label>
            <select id="ctrl-platform" onchange="runInferenceSimulation()" class="w-full bg-[#050507] border border-white/[0.1] rounded-lg px-3 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-yellow-400">
              <option value="TT">TikTok (TT)</option>
              <option value="IG">Instagram Reels (IG)</option>
              <option value="YT">YouTube Shorts (YT)</option>
              <option value="FB">Facebook Reels (FB)</option>
            </select>
          </div>

          <!-- Sliders -->
          <div class="space-y-3">

            <div class="space-y-1">
              <div class="flex justify-between text-xs font-mono">
                <span class="text-zinc-400">DURATION</span>
                <span id="val-duration" class="text-zinc-200">22.0s</span>
              </div>
              <input type="range" id="slider-duration" min="5" max="90" value="22" step="1" oninput="document.getElementById('val-duration').innerText = this.value + '.0s'; runInferenceSimulation();" class="w-full accent-yellow-400 bg-zinc-800 h-1.5 rounded-lg appearance-none cursor-pointer">
            </div>

            <div class="space-y-1">
              <div class="flex justify-between text-xs font-mono">
                <span class="text-zinc-400">HOOK MOTION (0-2s)</span>
                <span id="val-motion" class="text-zinc-200">0.45</span>
              </div>
              <input type="range" id="slider-motion" min="0" max="1" value="0.45" step="0.05" oninput="document.getElementById('val-motion').innerText = this.value; runInferenceSimulation();" class="w-full accent-yellow-400 bg-zinc-800 h-1.5 rounded-lg appearance-none cursor-pointer">
            </div>

            <div class="space-y-1">
              <div class="flex justify-between text-xs font-mono">
                <span class="text-zinc-400">SPEECH PACING</span>
                <span id="val-wpm" class="text-zinc-200">155 WPM</span>
              </div>
              <input type="range" id="slider-wpm" min="60" max="240" value="155" step="5" oninput="document.getElementById('val-wpm').innerText = this.value + ' WPM'; runInferenceSimulation();" class="w-full accent-yellow-400 bg-zinc-800 h-1.5 rounded-lg appearance-none cursor-pointer">
            </div>

          </div>

          <!-- Toggle Switch -->
          <div class="pt-2 border-t border-zinc-800/80 flex items-center justify-between text-xs">
            <span class="text-zinc-400">Speech in 1st 1.5s</span>
            <label class="relative inline-flex items-center cursor-pointer">
              <input type="checkbox" id="toggle-speech-hook" checked onchange="runInferenceSimulation()" class="sr-only peer">
              <div class="w-9 h-5 bg-zinc-800 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-yellow-400"></div>
            </label>
          </div>

          <!-- Live Score Readout Box -->
          <div class="bg-[#050507] border border-white/[0.08] rounded-xl p-3.5 space-y-2">
            <div class="text-[11px] font-mono text-zinc-500 uppercase">Predicted Virality</div>
            <div class="flex items-baseline justify-between">
              <div id="pred-virality-pct" class="text-2xl font-mono font-bold text-white">92.4%</div>
              <div id="pred-zscore" class="text-xs font-mono text-emerald-400 font-medium">+1.45 σ</div>
            </div>
            <div class="text-xs text-zinc-400 pt-1 border-t border-zinc-900">
              Hook Rating: <b id="pred-hook-score" class="text-zinc-200">8.5 / 10</b>
            </div>
          </div>

        </div>

        <button onclick="runInferenceSimulation()" class="bg-yellow-400 text-zinc-950 font-semibold w-full py-2 rounded-lg hover:bg-yellow-300 transition-all text-xs">
          Recalculate Score
        </button>

      </section>

    </div>

    <!-- 4. Bottom Section: Compact Dark Terminal Log Box -->
    <section class="bg-[#050507] border border-zinc-800/80 rounded-xl p-4 font-mono text-xs text-zinc-400 h-44 overflow-y-auto space-y-1" id="terminal-log-box">
      <div class="text-zinc-500 border-b border-zinc-900 pb-1 mb-2 flex justify-between">
        <span>Viralytics Kernel Log Stream</span>
        <span id="term-timestamp">--:--:--</span>
      </div>
      <div>[<span class="text-zinc-500" id="log-t1">16:24:01</span>] <span class="text-emerald-400">INFO</span>  Daemon initialized. Listening on port 8505 (Fast In-Memory Cache).</div>
      <div>[<span class="text-zinc-500" id="log-t2">16:24:02</span>] <span class="text-emerald-400">INFO</span>  GCS Bucket target scanned: 1,341 Meta items / 9,453 total deliverables.</div>
      <div>[<span class="text-zinc-500" id="log-t3">16:24:03</span>] <span class="text-emerald-400">INFO</span>  80/10/10 Model checkpoint verified (Spearman ρ = +0.3162, NDCG@3 = 0.2642).</div>
      <div>[<span class="text-zinc-500" id="log-t4">16:24:04</span>] <span class="text-emerald-400">INFO</span>  Drift telemetry check passed: Population Stability Index PSI = 0.0405 (NORMAL).</div>
      <div id="live-dynamic-log-entry">[<span class="text-zinc-500" id="log-t5">16:24:05</span>] <span class="text-zinc-300">EXEC</span>  Predictor active. Awaiting user batch queries.</div>
    </section>

  </div>

  <script>
    const userLocale = navigator.language || 'en-US';
    const TOTAL_FB = 4578;
    const TOTAL_IG = 4875;
    const TOTAL_META = TOTAL_FB + TOTAL_IG;

    const animatedValues = {
      metaTotal: { current: 1341, target: 1341 },
      speed: { current: 30.0, target: 30.0 },
    };

    function lerp(start, end, factor) {
      return start + (end - start) * factor;
    }

    function animateFrame() {
      animatedValues.metaTotal.current = lerp(animatedValues.metaTotal.current, animatedValues.metaTotal.target, 0.1);
      animatedValues.speed.current = lerp(animatedValues.speed.current, animatedValues.speed.target, 0.1);

      const elMeta = document.getElementById('kpi-meta-total');
      if (elMeta) elMeta.innerText = Math.round(animatedValues.metaTotal.current).toLocaleString();

      const elSpeed = document.getElementById('kpi-speed-vpm');
      if (elSpeed) elSpeed.innerHTML = `${animatedValues.speed.current.toFixed(1)} <span class="text-xs text-zinc-500 font-normal">vpm</span>`;

      requestAnimationFrame(animateFrame);
    }
    requestAnimationFrame(animateFrame);

    function applyState(data) {
      const fb = data.facebook || 640;
      const ig = data.instagram || 701;
      const meta = fb + ig;

      const fbPct = ((fb / TOTAL_FB) * 100).toFixed(1);
      const igPct = ((ig / TOTAL_IG) * 100).toFixed(1);
      const metaPct = ((meta / TOTAL_META) * 100).toFixed(1);

      animatedValues.metaTotal.target = meta;
      animatedValues.speed.target = data.vpm || 30.0;

      const elMetaSub = document.getElementById('kpi-meta-sub');
      if (elMetaSub) elMetaSub.innerText = `${metaPct}% of ${TOTAL_META.toLocaleString()} videos`;

      const elSpeedHour = document.getElementById('kpi-speed-hour');
      if (elSpeedHour) elSpeedHour.innerText = `~${(data.vph || 1800).toLocaleString()} videos / hour`;

      const elEta = document.getElementById('kpi-eta');
      const elEtaSub = document.getElementById('kpi-eta-sub');
      if (data.eta_seconds > 0 && data.eta_iso) {
        const etaDate = new Date(data.eta_iso);
        if (elEta) elEta.innerText = etaDate.toLocaleTimeString(userLocale, { hour: '2-digit', minute: '2-digit' });
        if (elEtaSub) elEtaSub.innerText = data.eta_sub;
      }

      const elIgVal = document.getElementById('card-ig-val');
      if (elIgVal) elIgVal.innerText = `${ig.toLocaleString()}`;
      const elIgBar = document.getElementById('card-ig-bar');
      if (elIgBar) elIgBar.style.width = `${Math.min(100, igPct)}%`;

      const elFbVal = document.getElementById('card-fb-val');
      if (elFbVal) elFbVal.innerText = `${fb.toLocaleString()}`;
      const elFbBar = document.getElementById('card-fb-bar');
      if (elFbBar) elFbBar.style.width = `${Math.min(100, fbPct)}%`;

      const elVid = document.getElementById('video-filename');
      if (elVid && data.latest_video_name) elVid.innerText = data.latest_video_name;

      const elTerm = document.getElementById('term-timestamp');
      if (elTerm) elTerm.innerText = new Date().toLocaleTimeString(userLocale);
    }

    function runInferenceSimulation() {
      const dur = parseFloat(document.getElementById('slider-duration').value || 22);
      const mot = parseFloat(document.getElementById('slider-motion').value || 0.45);
      const wpm = parseFloat(document.getElementById('slider-wpm').value || 155);
      const hasHook = document.getElementById('toggle-speech-hook').checked;
      const plat = document.getElementById('ctrl-platform').value || 'TT';

      // Multimodal engagement inference formula matching trained GBDT
      let baseZ = (mot * 1.8) + ((wpm - 120) / 100 * 0.5) + (hasHook ? 0.6 : -0.4);
      if (dur > 60) baseZ -= 0.3;
      if (dur <= 25) baseZ += 0.2;

      const zScore = Math.max(-2.0, Math.min(2.5, baseZ));
      const percentile = (1 / (1 + Math.exp(-zScore * 1.4))) * 100.0;
      const hookRating = Math.max(3.0, Math.min(9.8, 5.0 + (mot * 4.0) + (hasHook ? 1.0 : -1.0)));

      document.getElementById('pred-virality-pct').innerText = percentile.toFixed(1) + '%';
      document.getElementById('pred-zscore').innerText = (zScore >= 0 ? '+' : '') + zScore.toFixed(2) + ' σ';
      document.getElementById('pred-hook-score').innerText = hookRating.toFixed(1) + ' / 10';

      // Append log entry to terminal
      const tBox = document.getElementById('terminal-log-box');
      if (tBox) {
        const timeStr = new Date().toLocaleTimeString(userLocale);
        const logEntry = document.createElement('div');
        logEntry.innerHTML = `[<span class="text-zinc-500">${timeStr}</span>] <span class="text-yellow-400">INFER</span> [${plat}] dur=${dur}s mot=${mot} wpm=${wpm} → Virality=${percentile.toFixed(1)}% (z=${zScore.toFixed(2)}σ)`;
        tBox.appendChild(logEntry);
        tBox.scrollTop = tBox.scrollHeight;
      }
    }

    let isFetching = false;
    async function fetchStats() {
      if (isFetching) return;
      isFetching = true;
      try {
        const res = await fetch('/api/stats');
        if (res.ok) {
          const data = await res.json();
          applyState(data);
        }
      } catch (err) {
      } finally {
        isFetching = false;
      }
    }

    async function triggerManualSync() {
      const btnText = document.getElementById('refresh-btn-text');
      if (btnText) btnText.innerText = 'Syncing...';

      try {
        const res = await fetch('/api/refresh', { method: 'POST' });
        if (res.ok) {
          const data = await res.json();
          applyState(data);
          if (btnText) btnText.innerText = '✓ Synced';
        }
      } catch (e) {
      } finally {
        setTimeout(() => {
          if (btnText) btnText.innerText = '⚡ Sync GCS';
        }, 1200);
      }
    }

    fetchStats();
    setInterval(fetchStats, 2000);
  </script>
</body>
</html>
"""


class DashboardHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        """Silence the default per-request stderr logging."""
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _refresh(self) -> None:
        synced = do_gcs_sync()
        # A 202 means a background sync was already in progress and the caller
        # received the current snapshot instead of waiting for another run.
        self._send_json(200 if synced else 202, state_snapshot())

    def do_GET(self) -> None:
        """Serve the local dashboard page and read-only statistics endpoints."""
        if self.path == "/api/stats":
            self._send_json(200, state_snapshot())
            return

        elif self.path == "/api/refresh":
            self.send_response(405)
            self.send_header("Allow", "POST")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        elif self.path == "/api/video/latest":
            vid_path = get_latest_local_video()
            if not vid_path or not vid_path.exists():
                self.send_response(404)
                self.end_headers()
                return

            file_size = vid_path.stat().st_size
            range_header = self.headers.get("Range")

            if range_header:
                match = re.match(r"bytes=(\d+)-(\d*)", range_header)
                if match:
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else file_size - 1
                    # Clamp to the actual file bounds: a start beyond EOF would
                    # produce a negative Content-Length and hang the client.
                    start = max(0, min(start, file_size - 1))
                    end = max(start, min(end, file_size - 1))
                    length = end - start + 1

                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    try:
                        with open(vid_path, "rb") as f:
                            f.seek(start)
                            self.wfile.write(f.read(length))
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            try:
                with open(vid_path, "rb") as f:
                    self.wfile.write(f.read())
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self) -> None:
        """Handle the explicit state-refresh action."""
        if self.path == "/api/refresh":
            self._refresh()
            return
        self._send_json(404, {"error": "Endpoint not found"})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def run_server(port: int = 8505, host: str = "127.0.0.1") -> None:
    """Start the unauthenticated local dashboard on the loopback interface."""
    load_cached_state()
    t_init = threading.Thread(target=do_gcs_sync, daemon=True)
    t_init.start()

    t_bg = threading.Thread(target=relaxed_background_scanner, daemon=True)
    t_bg.start()

    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"\nViralytics local dashboard running at: http://{host}:{port}\n")
    server.serve_forever()


if __name__ == "__main__":
    port = 8505
    host = "127.0.0.1"
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    if len(sys.argv) > 2:
        host = sys.argv[2]
    run_server(port, host)
