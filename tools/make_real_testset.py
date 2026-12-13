"""
make_real_testset.py - build real, human-labelled test sets for the CV sorter.

Source: Hugging Face dataset "cnamuangtoun/resume-job-description-fit"
(real resume texts paired with real job descriptions, each pair labelled
No Fit / Potential Fit / Good Fit by the dataset authors - not by us).

For each selected job it writes:
    real_tests/job_N/job_description.txt
    real_tests/job_N/cvs/cv_XX.(txt|pdf|docx)   resumes, in a MIX of file formats (--formats mix)
    real_tests/job_N/labels.csv                 file,relevance  (Good Fit=3, Potential Fit=1, No Fit=0)

Jobs are chosen to cover BOTH technical and non-technical roles, and only jobs whose
resumes include all three labels are used (so the ranking task is not trivial).

NOT part of the course submission (the instructions say do not share input data).
Needs only "requests" and "python-docx", which the project already installs; PDFs are
written by a tiny built-in writer, so no extra package is needed.

Usage:  python make_real_testset.py [--jobs 3] [--max-cvs 8] [--formats mix|txt] [--rows 3000]
"""
import argparse
import collections
import csv
import os
import re

import requests

API = "https://datasets-server.huggingface.co/rows"
DATASET = "cnamuangtoun/resume-job-description-fit"
GRADE = {"Good Fit": 3, "Potential Fit": 1, "No Fit": 0}
TECH_WORDS = re.compile(r"(?i)\b(python|java|javascript|sql|aws|azure|cloud|developer|software|engineer(?:ing)?|"
                        r"data|devops|kubernetes|react|api|machine learning|backend|frontend|\.net|c\+\+)\b")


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


def is_technical(jd):
    """Rough split of job descriptions into technical / non-technical by counting tech words."""
    return len(TECH_WORDS.findall(jd)) >= 6


def pick_jobs(rows, n_jobs):
    """Jobs with all three labels, most resumes first, alternating technical and non-technical."""
    by_jd = collections.defaultdict(list)
    for row in rows:
        by_jd[row["job_description_text"].strip()].append(row)
    mixed = [(jd, rs) for jd, rs in by_jd.items() if {r["label"] for r in rs} == set(GRADE)]
    mixed.sort(key=lambda item: len(item[1]), reverse=True)
    tech = [m for m in mixed if is_technical(m[0])]
    non = [m for m in mixed if not is_technical(m[0])]
    picked = []
    while len(picked) < n_jobs and (tech or non):
        for pool in (tech, non):
            if pool and len(picked) < n_jobs:
                picked.append(pool.pop(0))
    return picked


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


def _wrap(text, width=95):
    """Split text into lines of at most `width` characters (for the PDF writer)."""
    lines = []
    for para in text.replace("\r", "").split("\n"):
        while len(para) > width:
            cut = para.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            lines.append(para[:cut])
            para = para[cut:].lstrip()
        lines.append(para)
    return lines


def write_pdf(text, path, lines_per_page=60):
    """Minimal multi-page text PDF (Helvetica 9pt), so no PDF library is needed."""
    def esc(s):
        s = s.encode("latin-1", "replace").decode("latin-1")
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    lines = _wrap(text)
    pages = [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)] or [[""]]
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for page in pages:
        body = "BT /F1 9 Tf 12 TL 40 800 Td " + " ".join(f"({esc(l)}) Tj T*" for l in page) + " ET"
        objs.append(f"<< /Length {len(body.encode('latin-1'))} >>\nstream\n{body}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as fh:
        fh.write(out)


def write_docx(text, path):
    """Word file: one paragraph per line."""
    import docx
    d = docx.Document()
    for line in text.replace("\r", "").split("\n"):
        d.add_paragraph(line)
    d.save(path)


def save_cv(text, folder, i, fmt):
    """Save resume i as .txt / .pdf / .docx; 'mix' cycles through the three formats."""
    ext = {"txt": "txt", "mix": ("txt", "pdf", "docx")[i % 3]}[fmt]
    name = f"cv_{i:02d}.{ext}"
    path = os.path.join(folder, name)
    if ext == "pdf":
        write_pdf(text, path)
    elif ext == "docx":
        write_docx(text, path)
    else:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return name


def main():
    ap = argparse.ArgumentParser(description="Build labelled test sets from real resumes.")
    ap.add_argument("--jobs", type=int, default=3, help="how many job descriptions to build")
    ap.add_argument("--max-cvs", type=int, default=8, help="resumes per job")
    ap.add_argument("--rows", type=int, default=3000, help="rows to download from the test split")
    ap.add_argument("--formats", choices=["mix", "txt"], default="mix", help="mix = txt/pdf/docx")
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
                writer.writerow([save_cv(row["resume_text"], os.path.join(folder, "cvs"), i, args.formats),
                                 GRADE[row["label"]]])
        counts = collections.Counter(r["label"] for r in sample)
        kind = "technical" if is_technical(jd) else "non-technical"
        print(f"{folder}: {kind:13} {len(sample)} CVs {dict(counts)}  |  JD: {jd[:60]!r}")


if __name__ == "__main__":
    main()
