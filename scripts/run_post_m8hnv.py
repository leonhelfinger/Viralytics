#!/usr/bin/env python
"""Wait for m8hnv completion, then run the post-upgrade chain.

Flow:
  1. Poll the Cloud Run execution until all 8 tasks are terminal.
  2. Abort if any task failed.
  3. Back up the current production models (safety net).
  4. scripts/merge_audio_upgrade.py   (whisper-base audio + real text -> matrix)
  5. scripts/retrain_real_features.py (honest leak-free retrain, tiny vs base)
  6. scripts/build_drift_baseline.py  (drift baseline from the new train split)

Run in the background: it prints stage markers and exits non-zero on any failure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.config import get_env, get_int_env, service_account_credentials  # noqa: E402

PYTHON = sys.executable
EXEC = get_env("CLOUD_RUN_EXECUTION")
REGION = get_env("GCP_REGION")
TASK_COUNT = get_int_env("CLOUD_RUN_TASK_COUNT", 8)


def log(msg: str) -> None:
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}Z] {msg}", flush=True)


def execution_status() -> dict:
    env = dict(os.environ)
    out = subprocess.run(
        [
            "gcloud",
            "beta",
            "run",
            "jobs",
            "executions",
            "describe",
            EXEC,
            "--region",
            REGION,
            "--format=json",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if out.returncode != 0:
        raise RuntimeError(f"gcloud execution lookup failed: {out.stderr.strip()}")
    return json.loads(out.stdout).get("status", {})


def run_step(name: str, cmd: list[str]) -> None:
    log(f"RUN {name}: {' '.join(cmd)}")
    env = dict(os.environ)
    credentials = service_account_credentials()
    if credentials is not None:
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(credentials)
    env["OMP_NUM_THREADS"] = "1"
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode != 0:
        log(f"FAILED at step '{name}' (exit {r.returncode})")
        sys.exit(3)
    log(f"OK   {name}")


def main() -> None:
    log(f"Waiting for {EXEC} ({TASK_COUNT} tasks) …")
    while True:
        s = execution_status()
        succ = int(s.get("succeededCount") or 0)
        fail = int(s.get("failedCount") or 0)
        running = s.get("runningCount") or 0
        log(f"  succeeded={succ}/{TASK_COUNT} failed={fail} running={running}")
        if fail:
            log(f"ABORT: {fail} task(s) failed — not merging.")
            sys.exit(2)
        if succ >= TASK_COUNT:
            log("All tasks succeeded.")
            break
        time.sleep(60)

    # Safety net: back up current production models before retrain overwrites them.
    models = ROOT / "data" / "ml" / "models"
    backup = (
        ROOT
        / "data"
        / "ml"
        / f"models_backup_v1_tiny_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    )
    if models.is_dir() and not backup.is_dir():
        shutil.copytree(models, backup)
        log(f"Backed up models -> {backup.name}")

    run_step("merge", [PYTHON, "scripts/merge_audio_upgrade.py"])
    run_step("retrain", [PYTHON, "scripts/retrain_real_features.py"])
    run_step("drift-baseline", [PYTHON, "scripts/build_drift_baseline.py"])
    log("DONE: merge + retrain + drift-baseline complete.")


if __name__ == "__main__":
    main()
