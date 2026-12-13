"""
make_real_testset.py - build a real, human-labelled test set for the CV sorter.

Source: Hugging Face dataset "cnamuangtoun/resume-job-description-fit"
(real resume texts paired with real job descriptions, each pair labelled
No Fit / Potential Fit / Good Fit).

It picks the job descriptions that have the most resumes with a mix of all three
labels, and writes for each one:
    real_tests/job_N/job_description.txt
    real_tests/job_N/cvs/cv_XX.txt
    real_tests/job_N/labels.csv          (file,relevance: Good Fit=3, Potential Fit=1, No Fit=0)

NOT part of the submission (the instructions say do not share input data).
Needs only the "requests" package, which the project already installs.

Usage:  python make_real_testset.py [--jobs 3] [--max-cvs 15] [--rows 3000]
"""
import argparse
import collections
import csv
import os

import requests

API = "https://datasets-server.huggingface.co/rows"
DATASET = "cnamuangtoun/resume-job-description-fit"
GRADE = {"Good Fit": 3, "Potential Fit": 1, "No Fit": 0}


def fetch_rows(split, limit):
    """Download up to `limit` rows of one split, 100 at a time (the API's page size)."""
    rows = []
    for offset in range(0, limit, 100):
        r = requests.get(API, params={"dataset": DATASET, "config": "default", "split": split,
                                      "offset": offset, "length": 100}, timeout=60)
        r.raise_for_status()
        page = [x["row"] for x in r.json().get("rows", [])]
        if not page:
            break
        rows.extend(page)
        print(f"  {split}: {len(rows)} rows", end="\r")
    print()
    return rows


def pick_jobs(rows, n_jobs):
    """Group rows by job description; keep jobs that have all three labels, most resumes first."""
    by_jd = collections.defaultdict(list)
    for row in rows:
        by_jd[row["job_description_text"].strip()].append(row)
    mixed = [(jd, rs) for jd, rs in by_jd.items() if {r["label"] for r in rs} == set(GRADE)]
    mixed.sort(key=lambda item: len(item[1]), reverse=True)
    return mixed[:n_jobs]


def balanced_sample(rows, max_cvs):
    """Take resumes round-robin across labels so each test set has a fair mix."""
    pools = {label: [r for r in rows if r["label"] == label] for label in GRADE}
    picked, seen = [], set()
    while len(picked) < max_cvs and any(pools.values()):
        for label in GRADE:
            if pools[label] and len(picked) < max_cvs:
                row = pools[label].pop(0)
                if row["resume_text"] not in seen:       # skip duplicate resumes
                    seen.add(row["resume_text"])
                    picked.append(row)
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--jobs", type=int, default=3, help="how many job descriptions to build")
    ap.add_argument("--max-cvs", type=int, default=15, help="resumes per job")
    ap.add_argument("--rows", type=int, default=3000, help="rows to download from the test split")
    ap.add_argument("--out", default="real_tests")
    args = ap.parse_args()

    rows = fetch_rows("test", args.rows)
    jobs = pick_jobs(rows, args.jobs)
    if not jobs:
        raise SystemExit("No job description with all three labels found - try a larger --rows.")

    for n, (jd, jd_rows) in enumerate(jobs, 1):
        folder = os.path.join(args.out, f"job_{n}")
        os.makedirs(os.path.join(folder, "cvs"), exist_ok=True)
        with open(os.path.join(folder, "job_description.txt"), "w", encoding="utf-8") as fh:
            fh.write(jd)
        sample = balanced_sample(jd_rows, args.max_cvs)
        with open(os.path.join(folder, "labels.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "relevance"])
            for i, row in enumerate(sample, 1):
                name = f"cv_{i:02d}.txt"
                with open(os.path.join(folder, "cvs", name), "w", encoding="utf-8") as cv:
                    cv.write(row["resume_text"])
                writer.writerow([name, GRADE[row["label"]]])
        counts = collections.Counter(r["label"] for r in sample)
        print(f"{folder}: {len(sample)} CVs  {dict(counts)}  |  JD starts: {jd[:70]!r}")


if __name__ == "__main__":
    main()
