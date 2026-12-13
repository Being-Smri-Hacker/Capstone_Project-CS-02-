"""
main.py - Entry point of the CV Sorting system (Capstone Project CS[02]).

Input : a folder of CVs (.pdf/.docx/.txt) and a job description file (.txt/.pdf/.docx)
Output: a ranked list of CVs - printed table, ranked_cvs.csv, ranking_report.md and ranking_dashboard.html
        (+ evaluation.csv when --evaluate is given)

Pipeline: parse -> anonymise -> LLM #1 extraction -> embeddings -> LLM #2 judge -> hybrid score -> rank
Run `python main.py --help` for all options; see execution.txt for examples.
"""

import argparse
import os
import sys

import config
import parsing
import report
import scoring
from llm_chains import Chains, ModelError, check_models, resolve_host

HELP = """Refinement commands (re-rank instantly, no new LLM calls):
  /show N                      explain candidate at rank N
  /addmust SKILL               add a must-have skill to the job criteria
  /removemust SKILL            remove a must-have skill
  /require SKILL               hard filter: candidates without SKILL drop below the rest
  /unrequire SKILL             remove that filter
  /minyears N                  hard filter on years of experience (0 = off)
  /weights must_have=0.4 llm_judge=0.3 ...   change component weights
  /export                      save CSV, Markdown report and HTML dashboard again
  /help   /exit"""


def parse_args(argv=None):
    """Define and parse the command-line arguments."""
    p = argparse.ArgumentParser(description="Rank CVs against a job description using two local LLMs.")
    p.add_argument("--cvs", required=True, help="folder containing CV files (.pdf/.docx/.txt)")
    p.add_argument("--jd", required=True, help="job description file (.txt/.pdf/.docx)")
    p.add_argument("--output-dir", default=".", help="where ranked_cvs.csv, ranking_report.md and ranking_dashboard.html are written")
    p.add_argument("--top", type=int, default=0, help="show only the top N candidates (0 = all)")
    p.add_argument("--must-have", default="", help="extra comma-separated must-have skills to add to the JD")
    p.add_argument("--min-years", type=float, default=0, help="hard filter: minimum years of experience")
    p.add_argument("--interactive", action="store_true", help="refine criteria and re-rank in a prompt loop")
    p.add_argument("--evaluate", metavar="LABELS_CSV", help="evaluate the ranking against human grades")
    p.add_argument("--extract-model", default=config.DEFAULT_EXTRACT_MODEL, help="LLM #1 (Ollama)")
    p.add_argument("--judge-model", default=config.DEFAULT_JUDGE_MODEL, help="LLM #2 (Ollama)")
    p.add_argument("--embed-model", default=config.DEFAULT_EMBED_MODEL,
                   help="Ollama embedding model ('none' = character-trigram fallback)")
    p.add_argument("--no-judge", action="store_true", help="skip LLM #2 (faster, deterministic scores only)")
    p.add_argument("--no-cache", action="store_true",
                   help="do not reuse LLM results saved by earlier runs (llm_cache.json in --output-dir)")
    p.add_argument("--ollama-host", default=None, help="Ollama URL (default: env OLLAMA_HOST or localhost)")
    return p.parse_args(argv)


def build_candidates(cv_paths, jd_text, requirements, chains, embedder, use_judge):
    """
    Run the per-CV pipeline once: read -> name -> anonymise -> extract (LLM #1) ->
    judge (LLM #2) -> semantic similarity. Returns a list of candidate dicts.
    """
    candidates = []
    for i, path in enumerate(cv_paths, 1):
        fname = os.path.basename(path)
        print(f"[{i}/{len(cv_paths)}] {fname}", flush=True)
        raw = parsing.read_document(path)
        if not raw.strip():
            print("  [warning] no text extracted (scanned PDF?); skipped")
            continue
        name = parsing.guess_name(raw, os.path.splitext(fname)[0])
        anon = parsing.anonymise(raw, name)
        print("  extracting profile (LLM #1) ...", flush=True)
        profile = chains.parse_cv(anon)
        judge = {"overall_fit": None, "explanation": "judge skipped"}
        if use_judge:
            print("  judging fit (LLM #2) ...", flush=True)
            judge = chains.judge(requirements, profile, anon)
        candidates.append({"file": fname, "name": name, "cv_text": anon, "profile": profile,
                           "judge": judge, "semantic": scoring.semantic_score(embedder, jd_text, anon)})
    return candidates


def refine_loop(state):
    """Interactive prompt: change criteria / filters / weights and re-rank using cached LLM results."""
    print(HELP)
    while True:
        try:
            line = input("\nrefine> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()
        req = state["requirements"]
        if cmd == "/exit":
            return
        elif cmd == "/help":
            print(HELP)
            continue
        elif cmd == "/show":
            idx = int(arg) if arg.isdigit() else 1
            match = [c for c in state["ranked"] if c["rank"] == idx]
            print(report.explain(match[0]) if match else "No such rank.")
            continue
        elif cmd == "/export":
            export(state)
            continue
        elif cmd == "/addmust" and arg:
            req.setdefault("must_have_skills", []).append(arg)
        elif cmd == "/removemust" and arg:
            req["must_have_skills"] = [s for s in req.get("must_have_skills") or [] if s.lower() != arg.lower()]
        elif cmd == "/require" and arg:
            state["required"].append(arg)
        elif cmd == "/unrequire" and arg:
            state["required"] = [s for s in state["required"] if s.lower() != arg.lower()]
        elif cmd == "/minyears":
            try:
                state["min_years"] = float(arg or 0)
            except ValueError:
                print("Usage: /minyears 5")
                continue
        elif cmd == "/weights":
            if not set_weights(state["weights"], arg):
                continue
        else:
            print("Unknown command. Type /help")
            continue
        rerank(state)


def set_weights(weights, arg):
    """Parse 'key=value ...' pairs into the weights dict, then re-normalise so they sum to 1."""
    try:
        for pair in arg.split():
            key, val = pair.split("=")
            if key not in weights:
                raise ValueError(f"unknown weight '{key}'")
            weights[key] = float(val)
    except ValueError as exc:
        print(f"Usage: /weights must_have=0.4 llm_judge=0.3  ({exc})")
        return False
    total = sum(weights.values()) or 1.0
    for k in weights:
        weights[k] = round(weights[k] / total, 3)
    print(f"Weights now: {weights}")
    return True


def rerank(state):
    """Re-score with the current criteria/filters/weights and print the table."""
    state["ranked"] = scoring.rank(state["candidates"], state["requirements"], state["embedder"],
                                   state["weights"], state["min_years"], state["required"])
    shown = state["ranked"][:state["top"]] if state["top"] else state["ranked"]
    report.print_table(shown, state["requirements"].get("job_title"))


def export(state):
    """Write ranked_cvs.csv, ranking_report.md and ranking_dashboard.html to the output folder."""
    os.makedirs(state["out"], exist_ok=True)
    report.save_csv(state["ranked"], os.path.join(state["out"], "ranked_cvs.csv"))
    report.save_markdown(state["ranked"], state["requirements"], state["weights"], state["models"],
                         os.path.join(state["out"], "ranking_report.md"))
    report.save_html(state["ranked"], state["requirements"], state["weights"], state["models"],
                     os.path.join(state["out"], "ranking_dashboard.html"))
    report.save_json(state["ranked"], state["requirements"], os.path.join(state["out"], "candidates.json"))


def main(argv=None):
    """Validate inputs, check models, process the JD and CVs, rank, export, then evaluate/refine."""
    args = parse_args(argv)
    if not os.path.isdir(args.cvs):
        sys.exit(f"CV folder not found: {args.cvs}")
    if not os.path.isfile(args.jd):
        sys.exit(f"Job description not found: {args.jd}")
    cv_paths = parsing.list_cvs(args.cvs)

    host = resolve_host(args.ollama_host)
    embed_model = None if args.embed_model.lower() == "none" else args.embed_model
    try:
        check_models(host, args.extract_model, None if args.no_judge else args.judge_model, embed_model)
    except ModelError as exc:
        sys.exit(str(exc))

    os.makedirs(args.output_dir, exist_ok=True)
    cache = None if args.no_cache else os.path.join(args.output_dir, "llm_cache.json")
    chains = Chains(args.extract_model, args.judge_model, host, cache_path=cache)
    embedder = scoring.Embedder(embed_model, host)

    print(f"Job description: {args.jd}")
    jd_text = parsing.read_document(args.jd)
    print("Parsing job description (LLM #1) ...", flush=True)
    requirements = chains.parse_jd(jd_text)
    extra = [s.strip() for s in args.must_have.split(",") if s.strip()]
    # tidy the LLM's lists (drop "5+ years ...", "Strong Python skills" -> "Python", split "X and Y")
    # and re-join alternatives the model split apart ("Django", "FastAPI" -> "Django or FastAPI")
    for key in ("must_have_skills", "nice_to_have_skills"):
        items = scoring.clean_requirements((requirements.get(key) or []) + (extra if key == "must_have_skills" else []))
        if key == "nice_to_have_skills" or not extra:
            items = scoring.ground_requirements(items, jd_text)     # drop skills not in the JD text
        else:   # user-added --must-have skills are kept even if the JD does not mention them
            items = scoring.ground_requirements(items, jd_text) + [s for s in extra if s not in items]
        requirements[key] = scoring.merge_alternatives(items, jd_text)
    print(f"  title: {requirements.get('job_title')}")
    print(f"  must-have: {requirements.get('must_have_skills')}")
    print(f"  nice-to-have: {requirements.get('nice_to_have_skills')}")
    print(f"  min years: {requirements.get('min_years_experience')}")

    print(f"\nProcessing {len(cv_paths)} CVs ...")
    candidates = build_candidates(cv_paths, jd_text, requirements, chains, embedder, not args.no_judge)
    if not candidates:
        sys.exit("No readable CVs.")

    state = {"candidates": candidates, "requirements": requirements, "embedder": embedder,
             "weights": dict(config.DEFAULT_WEIGHTS), "min_years": args.min_years, "required": [],
             "top": args.top, "out": args.output_dir,
             "models": f"extract={args.extract_model}, judge={'off' if args.no_judge else args.judge_model}, "
                       f"embeddings={embedder.backend}"}
    rerank(state)
    export(state)

    if args.evaluate:
        import evaluate
        evaluate.run(candidates, requirements, embedder, state["weights"], args.evaluate,
                     out_path=os.path.join(args.output_dir, "evaluation.csv"))
    if args.interactive:
        refine_loop(state)


if __name__ == "__main__":
    main()
