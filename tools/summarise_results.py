"""
summarise_results.py - one table of ranking quality over every evaluated test set.

Reads real_tests/job_*/evaluation.csv (written by main.py --evaluate) and the matching labels.csv,
and prints, per job and on average:
  * NDCG@3, P@3 and Spearman for the hybrid ranking and each ablation,
  * the score random ordering would get on the same labels (expected value, by simulation),
  * a 95% confidence interval of the mean (bootstrap over jobs) and how many jobs beat random.
Writes the same numbers to real_tests/summary.csv for the report.

Helper only, NOT part of the course submission.
Usage:  python summarise_results.py [--dir real_tests]
"""
import argparse
import csv
import glob
import math
import os
import random
import statistics as st


def dcg(rels):
    """Discounted cumulative gain (same formula as Codebase/evaluate.py)."""
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg3(rels):
    """NDCG@3 of a list of relevance grades in ranked order."""
    ideal = dcg(sorted(rels, reverse=True)[:3])
    return dcg(rels[:3]) / ideal if ideal else 0.0


def random_baseline(rels, trials=5000, seed=0):
    """Expected NDCG@3 and P@3 of a random ordering of these grades."""
    rng = random.Random(seed)
    nd, pk = [], []
    for _ in range(trials):
        r = rels[:]
        rng.shuffle(r)
        nd.append(ndcg3(r))
        pk.append(sum(x >= 2 for x in r[:3]) / 3)
    return st.mean(nd), st.mean(pk)


def bootstrap_ci(values, trials=5000, seed=1):
    """95% confidence interval of the mean by resampling jobs."""
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(trials))
    return means[int(0.025 * trials)], means[int(0.975 * trials)]


def main():
    ap = argparse.ArgumentParser(description="Summarise evaluation results over all test jobs.")
    ap.add_argument("--dir", default="real_tests")
    args = ap.parse_args()

    jobs = sorted(glob.glob(os.path.join(args.dir, "job_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    per_method, rows = {}, []
    for job in jobs:
        ev, lab = os.path.join(job, "evaluation.csv"), os.path.join(job, "labels.csv")
        if not (os.path.isfile(ev) and os.path.isfile(lab)):
            continue
        with open(lab, newline="", encoding="utf-8") as fh:
            rels = [float(r["relevance"]) for r in csv.DictReader(fh)]
        rnd_ndcg, rnd_p = random_baseline(rels)
        per_method.setdefault("random ordering (expected)", []).append((rnd_ndcg, rnd_p, 0.0))
        with open(ev, newline="", encoding="utf-8") as fh:
            for r in csv.reader(fh):
                if r[0] == "method":
                    continue
                per_method.setdefault(r[0], []).append((float(r[1]), float(r[2]), float(r[3])))
        rows.append(os.path.basename(job))

    if not rows:
        raise SystemExit(f"No evaluated jobs found in {args.dir}/job_*/ (run main.py --evaluate first).")

    n = len(rows)
    print(f"\n{n} jobs evaluated: {', '.join(rows)}\n")
    print(f"{'Method':28} {'NDCG@3':>7} {'95% CI':>15} {'P@3':>6} {'Spearman':>9}")
    out = []
    for name, vals in per_method.items():
        nd = [v[0] for v in vals]
        lo, hi = bootstrap_ci(nd) if len(nd) > 1 else (nd[0], nd[0])
        line = (name, st.mean(nd), lo, hi, st.mean(v[1] for v in vals), st.mean(v[2] for v in vals))
        out.append(line)
        print(f"{name:28} {line[1]:7.3f}   [{lo:.3f}, {hi:.3f}] {line[4]:6.2f} {line[5]:9.3f}")

    hyb = [v[0] for v in per_method["hybrid (all components)"]]
    rnd = [v[0] for v in per_method["random ordering (expected)"]]
    wins = sum(h > r for h, r in zip(hyb, rnd))
    print(f"\nHybrid beats random ordering on {wins} of {n} jobs "
          f"(mean NDCG@3 {st.mean(hyb):.3f} vs {st.mean(rnd):.3f}, "
          f"+{100 * (st.mean(hyb) / st.mean(rnd) - 1):.0f}%).")

    with open(os.path.join(args.dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "ndcg@3_mean", "ci_low", "ci_high", "p@3_mean", "spearman_mean", "jobs"])
        for line in out:
            w.writerow([line[0]] + [round(x, 4) for x in line[1:]] + [n])
    print(f"Saved {os.path.join(args.dir, 'summary.csv')}")


if __name__ == "__main__":
    main()
