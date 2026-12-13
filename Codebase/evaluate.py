"""
evaluate.py - Ranking quality against a human ground truth (python main.py ... --evaluate labels.csv).

labels.csv columns: file,relevance   where relevance is a human grade 0-3
(0 = not suitable, 1 = weak, 2 = good, 3 = excellent).

Metrics:
  * NDCG@k        - Normalised Discounted Cumulative Gain: rewards putting highly relevant CVs
                    near the top; 1.0 = the ideal order.  DCG = sum((2^rel - 1) / log2(rank + 1)).
  * Precision@k   - fraction of the top-k CVs that are relevant (relevance >= 2).
  * Spearman rho  - rank correlation between system order and human grades (-1..1).
Ablation: the same metrics for each scoring component on its own vs the full hybrid score,
showing what each part contributes.
"""

import csv
import math
import os

import scoring

ABLATIONS = {
    "hybrid (all components)": None,                     # None = use the run's weights
    "must-have skills only": {"must_have": 1.0},
    "semantic similarity only": {"semantic": 1.0},
    "LLM judge only": {"llm_judge": 1.0},
    "no LLM judge": {"must_have": 0.45, "nice_to_have": 0.15, "experience": 0.2, "semantic": 0.2},
}


def load_labels(path):
    """Read labels.csv into {file name: relevance}."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {os.path.basename(r["file"].strip()): float(r["relevance"]) for r in csv.DictReader(fh)}


def dcg(rels):
    """Discounted cumulative gain of relevance grades listed in ranked order."""
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked_rels, k):
    """NDCG@k = DCG of the system order / DCG of the ideal (sorted) order."""
    ideal = dcg(sorted(ranked_rels, reverse=True)[:k])
    return dcg(ranked_rels[:k]) / ideal if ideal else 0.0


def precision_at_k(ranked_rels, k, relevant=2):
    """Share of the top-k items whose grade is at least `relevant`."""
    top = ranked_rels[:k]
    return sum(r >= relevant for r in top) / len(top) if top else 0.0


def spearman(xs, ys):
    """Spearman rank correlation (Pearson correlation of average ranks; handles ties)."""
    def ranks(v):
        """Convert values to 1-based ranks; tied values share their average rank."""
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1      # average rank for ties
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else 0.0


def _metrics(ranked, labels, k):
    """Compute NDCG@k, P@k and Spearman for one ranked list of candidates."""
    rels = [labels.get(c["file"], 0.0) for c in ranked]
    scores = [c["score"] for c in ranked]
    return {"ndcg@k": ndcg_at_k(rels, k), "precision@k": precision_at_k(rels, k),
            "spearman": spearman(scores, rels)}


def run(candidates, requirements, embedder, weights, labels_path, k=3, out_path="./evaluation.csv"):
    """Evaluate the hybrid ranking and every ablation; print a table and save it as CSV."""
    labels = load_labels(labels_path)
    missing = [c["file"] for c in candidates if c["file"] not in labels]
    if missing:
        print(f"  [warning] no label for: {', '.join(missing)} (treated as relevance 0)")
    k = min(k, len(candidates))
    rows = []
    for name, w in ABLATIONS.items():
        ranked = scoring.rank(candidates, requirements, embedder, w or weights)
        m = _metrics(ranked, labels, k)
        rows.append((name, m))
    # restore the hybrid ranking for anything that runs afterwards
    scoring.rank(candidates, requirements, embedder, weights)

    print(f"\nEvaluation against {labels_path} (k={k}, relevant = grade >= 2)")
    print(f"{'Method':28} {'NDCG@k':>7} {'P@k':>6} {'Spearman':>9}")
    for name, m in rows:
        print(f"{name:28} {m['ndcg@k']:>7.3f} {m['precision@k']:>6.2f} {m['spearman']:>9.3f}")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", f"ndcg@{k}", f"precision@{k}", "spearman"])
        for name, m in rows:
            w.writerow([name, round(m["ndcg@k"], 4), round(m["precision@k"], 4), round(m["spearman"], 4)])
    print(f"Saved {out_path}")
    return rows
