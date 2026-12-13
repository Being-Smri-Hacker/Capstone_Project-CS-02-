"""
report.py - Stage 4: present the ranking (terminal table, CSV file, Markdown report, HTML dashboard).
"""

import csv
from datetime import datetime


def _pct(value):
    """Format a 0..1 component as a whole percentage, or '-' when it is not available."""
    return "-" if value is None else f"{round(100 * value)}%"


def print_table(ranked, job_title=""):
    """Print the ranked list as an aligned terminal table."""
    print(f"\nRanking for: {job_title or 'job description'}")
    head = f"{'#':>2}  {'Candidate':22} {'Score':>5}  {'Must':>4} {'Nice':>4} {'Exp':>4} {'Sem':>4} {'LLM':>4}  Notes"
    print(head)
    print("-" * len(head))
    for c in ranked:
        k = c["components"]
        notes = []
        if not c["meets_requirements"]:
            notes.append("does not meet must-haves")
        if c["filtered"]:
            notes.append("filtered: " + ", ".join(c["filtered"]))
        print(f"{c['rank']:>2}  {c['name'][:22]:22} {c['score']:>5}  {_pct(k['must_have']):>4} "
              f"{_pct(k['nice_to_have']):>4} {_pct(k['experience']):>4} {_pct(k['semantic']):>4} "
              f"{_pct(k['llm_judge']):>4}  {'; '.join(notes)}")


def explain(c):
    """Return a multi-line explanation of one candidate's score (used by /show and the report)."""
    j = c["judge"]
    lines = [f"#{c['rank']} {c['name']} ({c['file']}) - score {c['score']}/100",
             f"Experience: {c['years'] if c['years'] is not None else 'unknown'} years; "
             f"current title: {c['profile'].get('current_title') or '-'}",
             "Must-have skills:"]
    for m in c["must_matches"]:
        how = {"exact": "found", "semantic": f"matched via '{m['evidence']}' (sim {m['similarity']})",
               "judge": f"confirmed by judge {m['similarity']}/10: '{m['evidence']}'",
               "none": f"missing (closest sim {m['similarity']})"}[m["how"]]
        lines.append(f"  [{'x' if m['matched'] else ' '}] {m['skill']}: {how}")
    if c["nice_matches"]:
        got = [m["skill"] for m in c["nice_matches"] if m["matched"]]
        lines.append(f"Nice-to-have found: {', '.join(got) or 'none'}")
    lines.append(f"LLM judge: {j.get('overall_fit', '-')}/10 - {j.get('explanation', '')}")
    if j.get("strengths"):
        lines.append("Strengths: " + "; ".join(map(str, j["strengths"])))
    if j.get("gaps"):
        lines.append("Gaps: " + "; ".join(map(str, j["gaps"])))
    for item in j.get("requirement_scores") or []:
        if isinstance(item, dict):
            lines.append(f"  - {item.get('requirement')}: {item.get('score')}/10 ({item.get('evidence', '')})")
    return "\n".join(lines)


def save_csv(ranked, path):
    """Write one row per candidate with the score breakdown."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "candidate", "file", "score", "must_have", "nice_to_have", "experience",
                    "semantic", "llm_judge", "years", "missing_must_have", "meets_requirements", "filtered"])
        for c in ranked:
            k = c["components"]
            w.writerow([c["rank"], c["name"], c["file"], c["score"]]
                       + [None if k[x] is None else round(k[x], 3)
                          for x in ("must_have", "nice_to_have", "experience", "semantic", "llm_judge")]
                       + [c["years"], "; ".join(c["missing_must"]), c["meets_requirements"],
                          "; ".join(c["filtered"])])
    print(f"Saved {path}")


def save_markdown(ranked, requirements, weights, models, path):
    """Write a readable report: requirements, weights, ranking table and per-candidate explanations."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# CV ranking - {requirements.get('job_title') or 'job'}\n\n")
        fh.write(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Models: {models}\n\n")
        fh.write(f"Must-have: {', '.join(requirements.get('must_have_skills') or []) or '-'}  \n")
        fh.write(f"Nice-to-have: {', '.join(requirements.get('nice_to_have_skills') or []) or '-'}  \n")
        fh.write(f"Min experience: {requirements.get('min_years_experience') or '-'} years  \n")
        fh.write(f"Weights: {weights}\n\n| Rank | Candidate | Score | Meets must-haves |\n|---|---|---|---|\n")
        for c in ranked:
            fh.write(f"| {c['rank']} | {c['name']} | {c['score']} | {'yes' if c['meets_requirements'] else 'no'} |\n")
        for c in ranked:
            fh.write("\n```\n" + explain(c) + "\n```\n")
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# HTML dashboard (brief step 4: "intuitive dashboard"; opened in any browser, no extra packages)
# ---------------------------------------------------------------------------
_COMPONENTS = ("must_have", "nice_to_have", "experience", "semantic", "llm_judge")

_CSS = """body{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#1f2933;background:#f5f7fa}
h1{margin:0 0 4px}.meta{color:#52606d;font-size:13px;margin-bottom:16px}
.req{background:#fff;border:1px solid #d9e2ec;border-radius:6px;padding:10px 14px;margin-bottom:16px;font-size:14px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
th,td{border-bottom:1px solid #e4e7eb;padding:7px 8px;text-align:left;vertical-align:top}
th{background:#243b53;color:#fff;cursor:pointer;user-select:none}th:hover{background:#334e68}
.bar{background:#e4e7eb;border-radius:3px;height:10px;width:110px;display:inline-block;vertical-align:middle}
.bar i{display:block;height:10px;border-radius:3px;background:#2680c2}
.flag{color:#c63737;font-size:12px}.ok{color:#2f8132;font-size:12px}
details{margin:2px 0}summary{cursor:pointer;color:#2680c2}
pre{white-space:pre-wrap;font-size:12px;background:#f0f4f8;padding:8px;border-radius:4px}
input{padding:6px 8px;width:260px;margin-bottom:10px;border:1px solid #9aa5b1;border-radius:4px}"""

# Click a column header to sort by it; type in the box to filter rows by any text (e.g. a skill)
_JS = """function sortBy(col){const t=document.getElementById('rank'),b=t.tBodies[0],
rows=[...b.rows],asc=t.dataset.col==col&&t.dataset.dir!='asc';
rows.sort((x,y)=>{let a=x.cells[col].dataset.v??x.cells[col].innerText,c=y.cells[col].dataset.v??y.cells[col].innerText;
let n=parseFloat(a)-parseFloat(c);if(isNaN(n))n=a.localeCompare(c);return asc?n:-n});
rows.forEach(r=>b.appendChild(r));t.dataset.col=col;t.dataset.dir=asc?'asc':'desc'}
function filt(q){q=q.toLowerCase();for(const r of document.getElementById('rank').tBodies[0].rows)
r.style.display=r.innerText.toLowerCase().includes(q)?'':'none'}"""


def _bar(value):
    """A small horizontal bar for a 0..1 component, with the percentage as text."""
    if value is None:
        return '<td data-v="-1">-</td>'
    pct = round(100 * value)
    return f'<td data-v="{pct}"><span class="bar"><i style="width:{pct}%"></i></span> {pct}%</td>'


def save_html(ranked, requirements, weights, models, path):
    """
    Write a self-contained HTML dashboard: requirements, a sortable/filterable ranking table with
    score bars, and an expandable explanation (evidence, judge scores) for every candidate.
    """
    from html import escape
    req = requirements
    rows = []
    for c in ranked:
        k = c["components"]
        status = (f'<span class="flag">does not meet must-haves</span>' if not c["meets_requirements"]
                  else '<span class="ok">meets must-haves</span>')
        if c["filtered"]:
            status += f'<br><span class="flag">filtered: {escape(", ".join(c["filtered"]))}</span>'
        rows.append(
            f'<tr><td data-v="{c["rank"]}">{c["rank"]}</td>'
            f'<td><b>{escape(c["name"])}</b><br><small>{escape(c["file"])}</small></td>'
            f'<td data-v="{c["score"]}"><b>{c["score"]}</b></td>'
            + "".join(_bar(k[x]) for x in _COMPONENTS)
            + f'<td data-v="{c["years"] if c["years"] is not None else -1}">{c["years"] if c["years"] is not None else "?"}</td>'
            f'<td>{status}<details><summary>why?</summary><pre>{escape(explain(c))}</pre></details></td></tr>')
    heads = ["#", "Candidate", "Score", "Must-have", "Nice-to-have", "Experience", "Semantic",
             "LLM judge", "Years", "Explanation"]
    th = "".join(f'<th onclick="sortBy({i})">{h}</th>' for i, h in enumerate(heads))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>CV ranking</title>
<style>{_CSS}</style></head><body>
<h1>CV ranking - {escape(str(req.get('job_title') or 'job'))}</h1>
<div class="meta">Generated {datetime.now():%Y-%m-%d %H:%M} &middot; Models: {escape(models)} &middot; Weights: {escape(str(weights))}</div>
<div class="req"><b>Must-have:</b> {escape(', '.join(req.get('must_have_skills') or []) or '-')}<br>
<b>Nice-to-have:</b> {escape(', '.join(req.get('nice_to_have_skills') or []) or '-')}<br>
<b>Minimum experience:</b> {escape(str(req.get('min_years_experience') or '-'))} years</div>
<input placeholder="Filter rows, e.g. a skill or name" oninput="filt(this.value)">
<table id="rank"><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<p class="meta">Click a column header to sort. Re-rank with the refine&gt; commands in the terminal, then /export to refresh this page.</p>
<script>{_JS}</script></body></html>""")
    print(f"Saved {path}")


def save_json(ranked, requirements, path):
    """Write the full per-candidate data (components, extracted profile, judge output) for analysis."""
    import json
    keep = ("rank", "name", "file", "score", "components", "years", "missing_must", "meets_requirements",
            "filtered", "profile", "judge", "must_matches", "nice_matches")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"requirements": requirements, "candidates": [{k: c.get(k) for k in keep} for c in ranked]},
                  fh, indent=1, default=str)
    print(f"Saved {path}")
