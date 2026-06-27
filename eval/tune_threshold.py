"""
Sweep similarity threshold 0.70 → 0.99 over labeled prompt pairs.
Outputs precision, recall, F1 per threshold and saves a PNG.
Run from project root: python eval/tune_threshold.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.core.embedder import load_model, embed

DATASET = Path(__file__).parent / "dataset.jsonl"
OUTPUT_PNG = Path(__file__).parent / "threshold_curve.png"
THRESHOLDS = np.arange(0.70, 1.00, 0.01)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))


def main():
    print("Loading embedder...")
    load_model()

    pairs = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(pairs)} pairs ({sum(p['label'] for p in pairs)} should-hit, "
          f"{sum(1-p['label'] for p in pairs)} should-not-hit)")

    # Embed all unique prompts once
    all_prompts = list({p["prompt_a"] for p in pairs} | {p["prompt_b"] for p in pairs})
    print(f"Embedding {len(all_prompts)} unique prompts...")
    cache = {t: embed(t) for t in all_prompts}

    # Compute similarity for every pair
    sims = [cosine_similarity(cache[p["prompt_a"]], cache[p["prompt_b"]]) for p in pairs]
    labels = [p["label"] for p in pairs]

    print("\nPer-pair similarities:")
    for p, s in zip(pairs, sims):
        marker = "HIT" if p["label"] == 1 else "---"
        print(f"  [{marker}] {s:.3f}  {p['prompt_a'][:40]!r} vs {p['prompt_b'][:40]!r}")

    precisions, recalls, f1s = [], [], []
    for t in THRESHOLDS:
        tp = sum(s >= t and l == 1 for s, l in zip(sims, labels))
        fp = sum(s >= t and l == 0 for s, l in zip(sims, labels))
        fn = sum(s < t and l == 1 for s, l in zip(sims, labels))
        p = tp / (tp + fp) if (tp + fp) else 1.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    best_idx = int(np.argmax(f1s))
    best_t = THRESHOLDS[best_idx]
    print(f"\nBest threshold: {best_t:.2f}  "
          f"(F1={f1s[best_idx]:.3f}, P={precisions[best_idx]:.3f}, R={recalls[best_idx]:.3f})")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(THRESHOLDS, precisions, label="Precision", color="#2563eb", linewidth=2)
    ax.plot(THRESHOLDS, recalls, label="Recall", color="#16a34a", linewidth=2)
    ax.plot(THRESHOLDS, f1s, label="F1", color="#dc2626", linewidth=2, linestyle="--")
    ax.axvline(best_t, color="#6b7280", linestyle=":", linewidth=1.5,
               label=f"Chosen threshold = {best_t:.2f}")
    ax.set_xlabel("Similarity threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Semantic cache: precision / recall vs similarity threshold", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xlim(0.70, 0.99)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=150)
    print(f"Saved plot -> {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
