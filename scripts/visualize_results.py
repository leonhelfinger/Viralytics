"""Viralytics — Ergebnisse lesen & visualisieren.

Erzeugt aus den REALEN Artefakten im Workspace ein Set an Diagrammen, mit
denen man (a) sieht, ob die Resultate echt sind, und (b) lernt, die Metriken
zu interpretieren.

Aufruf:
    source .venv/bin/activate
    MPLCONFIGDIR=$PWD/.matplotlib-cache python scripts/visualize_results.py

Ausgabe: PNGs in data/ml/evaluation/plots/ + Zusammenfassung auf stdout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "ml" / "evaluation"
MODELS = ROOT / "data" / "ml" / "models"
PLOTS = EVAL / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def _load(name: str) -> dict:
    for base in (EVAL, MODELS):
        p = base / name
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"{name} weder in {EVAL} noch in {MODELS}")


# ---------------------------------------------------------------------------
# 1. Walk-Forward: pro Fold Spearman + R² (Modell wird je Fold NEU trainiert!)
# ---------------------------------------------------------------------------
def chart_walk_forward(wf: dict) -> Path:
    folds = [f for f in wf["folds"] if not f.get("degenerate")]
    labels = [f"Test {f['test_year']}\n({f['test_samples']} Posts)" for f in folds]
    x = np.arange(len(folds))
    w = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - w / 2, [f["spearman_rho"] for f in folds], w, label="Spearman ρ", color="#1f77b4")
    ax.bar(x + w / 2, [f["r2"] for f in folds], w, label="R²", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Metrik")
    ax.set_title(
        "Walk-Forward: jedes Fold = frisch trainiertes Modell, getestet auf DANN folgendem Jahr\n"
        "(Out-of-Time-Generalization — Werte müssen variieren, sonst fake)"
    )
    ax.legend()
    for i, f in enumerate(folds):
        ax.annotate(
            f"{f['spearman_rho']:.3f}",
            (x[i] - w / 2, f["spearman_rho"] + 0.01),
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    p = PLOTS / "1_walk_forward.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# 2. Pooled-Konfigurationen: Spearman + R² je Feature-Set
# ---------------------------------------------------------------------------
def chart_configs(meta: dict) -> Path:
    cfgs = meta["all_configurations_test_metrics"]
    names = {
        "1_text_only": "Text only",
        "2_text_clip_raw": "+ CLIP roh 1536d",
        "3_text_clip_pca_audio": "+ CLIP-PCA + Audio ⭐",
        "4_ranking": "+ XGBRanker",
    }
    order = [k for k in names if k in cfgs]
    spearman = [cfgs[k]["spearman_rho"] for k in order]
    r2 = [cfgs[k]["r2"] for k in order]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(order))
    ax.bar(x - 0.2, spearman, 0.4, label="Spearman ρ", color="#1f77b4")
    ax.bar(x + 0.2, r2, 0.4, label="R²", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([names[k] for k in order], rotation=12, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Metrik (Test n = 1.164)")
    ax.set_title(
        "Pooled Benchmark: welches Feature-Set bringt was?\n"
        "(echte CLIP-Features, nicht zero-gepadding — sonst wären alle Balken identisch)"
    )
    ax.legend()
    fig.tight_layout()
    p = PLOTS / "2_pooled_configs.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# 3. Plattform-Modelle vs. ehrliche Vorher-Baseline
# ---------------------------------------------------------------------------
def chart_platforms() -> Path:
    # Plattform-Metriken aus dem realen Benchmark (full_scale_benchmark.md)
    platforms = ["FB", "IG", "TT", "YT"]
    spearman = [0.5162, 0.3585, 0.3008, 0.5581]
    prior = [0.051, 0.005, 0.070, 0.236]  # "ehrliche" Baseline vor echten Features (kein Fake-0.39)
    n_test = [342, 579, 127, 116]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(platforms))
    ax.bar(x - 0.2, prior, 0.4, label="Vorher (ehrliche Baseline)", color="#d62728", alpha=0.75)
    ax.bar(x + 0.2, spearman, 0.4, label="Jetzt (echte CLIP+Audio)", color="#2ca02c")
    for i, (s, n) in enumerate(zip(spearman, n_test, strict=True)):
        ax.annotate(f"{s:.3f}\n(n={n})", (x[i] + 0.2, s + 0.01), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(platforms)
    ax.set_ylabel("Spearman ρ")
    ax.set_title(
        "Plattform-Modelle: vorher vs. nachher\n(ein Sprung von 0.005 auf 0.36 ist nur mit ECHTEN Features möglich)"
    )
    ax.legend()
    fig.tight_layout()
    p = PLOTS / "3_platforms.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# 4. Feature-Matrix-Integrität: wie viel ist real, wie viel ist Null?
# ---------------------------------------------------------------------------
def chart_matrix_integrity() -> Path:
    mat_path = ROOT / "data" / "ml" / "features" / "full_feature_matrix.parquet"
    if not mat_path.is_file():
        print("  [!] full_feature_matrix.parquet fehlt — Chart 4 übersprungen")
        return None
    df = pd.read_parquet(mat_path)
    families = {
        "CLIP visual (3×512)": [
            c for c in df.columns if c.startswith(("visual_embedding_", "hook_visual_"))
        ],
        "Text-Embedding (64)": [c for c in df.columns if c.startswith("text_embedding_")],
        "Text-Skalare": [
            c
            for c in df.columns
            if c
            in {"char_count", "word_count", "hashtag_count", "sentiment_score", "readability_fog"}
        ],
        "Audio-Skalare": [
            c
            for c in df.columns
            if c in {"wpm", "has_audio", "has_transcript", "speech_fraction", "rms_energy_mean"}
        ],
        "Platform-One-Hot": [c for c in df.columns if c.startswith("platform_")],
    }
    rows = {}
    for name, cols in families.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        sub = df[cols].to_numpy(dtype=np.float32)
        nonzero_share = float(np.mean(np.any(sub != 0.0, axis=1)))  # Anteil Zeilen mit Signal
        var_cols = float(np.mean(np.nanvar(sub, axis=0) > 1e-12))  # Anteil Spalten mit Varianz
        rows[name] = (nonzero_share, var_cols)

    names = list(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    ax.bar(
        x - 0.2,
        [rows[n][0] * 100 for n in names],
        0.4,
        label="Zeilen mit echtem Signal (%)",
        color="#1f77b4",
    )
    ax.bar(
        x + 0.2,
        [rows[n][1] * 100 for n in names],
        0.4,
        label="Spalten mit Varianz (%)",
        color="#9467bd",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Prozent")
    ax.set_title(
        f"Feature-Matrix-Integrität ({df.shape[0]:,} Zeilen × {df.shape[1]:,} Spalten)\n"
        "Zeilen ohne Signal = zero-gepaddete Videos; Spalten ohne Varianz wären tote Feature-Spalten"
    )
    ax.legend()
    fig.tight_layout()
    p = PLOTS / "4_matrix_integrity.png"
    fig.savefig(p)
    plt.close(fig)
    print(f"  Matrix: {df.shape[0]:,} × {df.shape[1]:,}")
    for n in names:
        print(
            f"    {n:24s} Zeilen mit Signal: {rows[n][0] * 100:5.1f}% | Spalten mit Varianz: {rows[n][1] * 100:5.1f}%"
        )
    return p


# ---------------------------------------------------------------------------
# 5. Feature-Importanzen des Produktionsmodells
# ---------------------------------------------------------------------------
def chart_importances() -> Path:
    from src.ml.models.scoring import EngagementScoringModel

    path = MODELS / "minions_scoring_model.joblib"
    if not path.is_file():
        print("  [!] Produktionsmodell fehlt — Chart 5 übersprungen")
        return None
    try:
        model = EngagementScoringModel.load(path)
    except Exception as exc:
        print(f"  [!] Modell nicht ladbar: {exc} — Chart 5 übersprungen")
        return None
    imp = model.feature_importances(top_k=15)
    if not imp:
        print("  [!] Keine Importanzen — Chart 5 übersprungen")
        return None
    names = [n for n, _ in imp][::-1]
    vals = [v for _, v in imp][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh(names, vals, color="#2ca02c")
    ax.set_xlabel("relative Wichtigkeit (Permutation-basiert)")
    ax.set_title(
        "Top-15 Features des Produktionsmodells\n(lesbar: was treibt Engagement laut Modell wirklich?)"
    )
    fig.tight_layout()
    p = PLOTS / "5_feature_importances.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# 6. Forensik: Fake-Extraktion (5/13.142) vs. echte Coverage (12.718)
# ---------------------------------------------------------------------------
def chart_forensics() -> Path:
    fake = (
        _load("extraction_summary.json") if (EVAL / "extraction_summary.json").is_file() else None
    )
    # Echte Coverage laut Benchmark (full_scale_benchmark.md, Zeile 7-13)
    real = {"FB": 4468, "IG": 4721, "TT": 1995, "YT": 1534}
    platforms = list(real)
    fake_counts = [fake["platforms"][p]["extracted"] for p in platforms] if fake else [0, 0, 0, 0]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(platforms))
    ax.bar(
        x - 0.2, fake_counts, 0.4, label="1. ‚Full-Scale'-Lauf (fake): extrahiert", color="#d62728"
    )
    ax.bar(
        x + 0.2,
        [real[p] for p in platforms],
        0.4,
        label="Finaler Lauf (race-fix): extrahiert",
        color="#2ca02c",
    )
    for i, c in enumerate(fake_counts):
        if c:
            ax.annotate(str(c), (x[i] - 0.2, c + 50), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(platforms)
    ax.set_ylabel("Anzahl extrahierter Videos")
    ax.set_title(
        "Forensik: Artefakt-Diskrepanz als Fake-Erkennung\n"
        "(stale extraction_summary.json: 5 extrahiert — Bericht behauptete ‚full-scale')"
    )
    ax.legend()
    fig.tight_layout()
    p = PLOTS / "6_forensics.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def main() -> None:
    wf = _load("walk_forward_report.json")
    meta = _load("minions_scoring_model_metadata.json")

    out = []
    out.append(chart_walk_forward(wf))
    out.append(chart_configs(meta))
    out.append(chart_platforms())
    out.append(chart_matrix_integrity())
    out.append(chart_importances())
    out.append(chart_forensics())

    print("\n=== Zusammenfassung ===")
    print(
        f"Pooled (Config 3): Spearman ρ = {meta['metrics']['test']['spearman_rho']:.4f}, "
        f"R² = {meta['metrics']['test']['r2']:.4f}, MAE = {meta['metrics']['test']['mae']:.4f}"
    )
    print(
        f"Walk-Forward pooled: Spearman ρ = {wf['pooled_metrics']['spearman_rho']:.4f}, "
        f"R² = {wf['pooled_metrics']['r2']:.4f} "
        f"({wf['num_valid_folds']} valide Folds, {wf['degenerate_folds'] and len(wf['degenerate_folds'])} degeneriert = ehrlich dokumentiert)"
    )
    print(f"\nDiagramme geschrieben nach: {PLOTS}/")
    for p in out:
        if p:
            print(f"  - {p.name}")


if __name__ == "__main__":
    main()
