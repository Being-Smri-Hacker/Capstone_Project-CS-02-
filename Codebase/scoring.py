"""
scoring.py - Stage 3: turn extracted facts into numbers and rank the candidates.

Algorithm (hybrid scoring):
  1. Skill matching   - skills are first normalised (config.SKILL_ALIASES, e.g. k8s -> kubernetes);
                        each JD skill is then matched against the CV by (a) exact word match, else
                        (b) embedding cosine similarity >= threshold, so synonyms such as
                        "K8s"/"Kubernetes" or "Postgres"/"PostgreSQL" still count.
  2. Experience fit   - candidate years / required years, capped at 1.
  3. Semantic fit     - cosine similarity between the whole JD and the whole CV embeddings.
     (c) the LLM judge's evidence: a requirement the text matcher misses counts as met when the
         judge scored it >= JUDGE_MATCH_MIN with a quoted piece of evidence.
  4. LLM judge        - mean of LLM #2's overall_fit and its average per-requirement score, scaled to 0-1.
  5. Final score      - weighted sum of the components (weights in config.DEFAULT_WEIGHTS),
                        re-normalised over the components that are available.
Deterministic parts (1-3) keep the ranking stable and explainable; the LLM judge adds the
contextual judgement that keyword matching cannot (e.g. depth or recency of experience).
"""

import math
import re
from collections import Counter

import config

# nomic-embed-text expects task prefixes; these tell it to embed for retrieval-style comparison
_QUERY_PREFIX, _DOC_PREFIX = "search_query: ", "search_document: "
# Raw cosine similarities between related documents fall roughly in this band; it is rescaled to 0..1
SEMANTIC_LOW, SEMANTIC_HIGH = 0.40, 0.90


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def cosine(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| * |b|). 1 = same direction, 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _trigram_vector(text):
    """Fallback 'embedding': counts of character trigrams (handles spelling variants, not synonyms)."""
    t = f"  {text.lower()}  "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


class Embedder:
    """Embeds text with an Ollama embedding model through LangChain, with a cache and a fallback."""

    def __init__(self, model, host):
        """Try to create LangChain OllamaEmbeddings; on failure use character-trigram vectors."""
        self.cache = {}
        self.model = None
        self.backend = "character-trigram fallback"
        if model:
            try:
                from langchain_ollama import OllamaEmbeddings
                self.model = OllamaEmbeddings(model=model, base_url=host)
                self.model.embed_query("test")          # fail fast if the model is not pulled
                self.backend = f"{model} (Ollama)"
            except Exception as exc:
                print(f"  [warning] embedding model unavailable ({exc.__class__.__name__}); using fallback")
                self.model = None

    def embed(self, texts):
        """Return one vector per text, embedding only texts not already in the cache (one batch call)."""
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            if self.model is not None:
                for t, vec in zip(todo, self.model.embed_documents(todo)):
                    self.cache[t] = vec
            else:
                for t in todo:
                    self.cache[t] = _trigram_vector(t)
        return [self.cache[t] for t in texts]

    def similarity(self, a, b):
        """Cosine similarity of two texts (works for both real vectors and trigram Counters)."""
        va, vb = self.embed([a, b])
        if isinstance(va, Counter):
            dot = sum(va[k] * vb[k] for k in va)
            na = math.sqrt(sum(v * v for v in va.values()))
            nb = math.sqrt(sum(v * v for v in vb.values()))
            return dot / (na * nb) if na and nb else 0.0
        return cosine(va, vb)

    @property
    def threshold(self):
        """Skill-match threshold appropriate for the active backend."""
        return config.SKILL_MATCH_THRESHOLD if self.model is not None else config.FALLBACK_MATCH_THRESHOLD


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def _norm(s):
    """Lower-case and collapse whitespace for exact comparisons."""
    return re.sub(r"\s+", " ", str(s).lower()).strip()


# Reverse lookup built once: every variant (and the canonical name itself) -> canonical name
_CANONICAL = {v: canon for canon, variants in config.SKILL_ALIASES.items() for v in variants + [canon]}


def canonical(skill):
    """Normalise a skill name: lower-case, trim, then map known variants to one canonical form."""
    s = _norm(skill).strip(" .,;:")
    return _CANONICAL.get(s, s)


def _alternatives(req):
    """
    Split a compound requirement into acceptable alternatives:
    "CI/CD pipelines (GitHub Actions or Jenkins)" -> [whole, "CI/CD pipelines", "GitHub Actions", "Jenkins"].
    Meeting any one alternative satisfies the requirement.
    """
    parts = re.split(r"\s+or\s+|,|\(|\)|\s+and/or\s+", str(req), flags=re.I)
    return [req] + [p.strip() for p in parts if p.strip() and p.strip() != str(req).strip()]


# Filler words the LLM sometimes wraps around a skill ("Strong Python skills" -> "Python")
_LEAD = re.compile(r"(?i)^(?:strong|solid|good|excellent|deep|hands-on|proven|working|practical|"
                   r"(?:professional\s+)?experience\s+(?:in|with)|knowledge\s+of|proficiency\s+(?:in|with)|"
                   r"familiarity\s+with|expertise\s+in|understanding\s+of)\s+")
_TRAIL = re.compile(r"(?i)\s+(?:skills?|experience|knowledge|expertise|proficiency)$")


def clean_requirements(items):
    """
    Normalise the LLM's skill list so it can be matched against CVs:
      * drop years-of-experience statements (handled separately by min_years_experience),
      * strip filler words: "Strong Python skills" -> "Python",
      * split "X and Y" into two requirements (both are needed),
      * keep "X or Y" together (either one satisfies it - see _alternatives).
    """
    out = []
    for item in items or []:
        s = str(item).strip()
        if not s or re.search(r"(?i)\d+\s*\+?\s*(?:years?|yrs)", s):
            continue
        parts = [s] if re.search(r"(?i)\bor\b", s) else re.split(r"(?i)\s+and\s+", s)
        for part in parts:
            prev = None
            while prev != part:                          # strip repeatedly: "strong hands-on X skills"
                prev, part = part, _TRAIL.sub("", _LEAD.sub("", part.strip())).strip()
            if part and part.lower() not in {o.lower() for o in out}:
                out.append(part)
    return out


def ground_requirements(items, jd_text):
    """
    Grounding check against hallucination: keep only skills that actually appear in the job description.
    A skill is kept if at least half of its significant words occur in the JD text ("DBT framework":
    "dbt" found -> kept; "SQL query optimisation" in a JD that only says "SQL" -> dropped).
    Small models sometimes copy prompt examples into the output; this removes them.
    """
    text = _norm(jd_text)
    stop = {"a", "an", "and", "or", "the", "of", "in", "on", "with", "for", "to", "experience", "skills",
            "knowledge", "strong", "good"}
    kept = []
    for item in items or []:
        words = [w for w in re.findall(r"[a-z0-9+#./-]+", str(item).lower())
                 if w not in stop and (len(w) > 1 or w in {"c", "r"})]
        found = sum(bool(re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text)) for w in words)
        if words and found >= len(words) / 2:          # at least half of the skill's words are in the JD
            kept.append(item)
    return kept


def merge_alternatives(items, jd_text):
    """
    Re-join skills the LLM split apart although the job description offers them as alternatives.
    Works on free text: for every "or" in the JD, the skill written right before it and the skill
    written right after it become ONE requirement ("Django or FastAPI"). Only neighbours are joined,
    so in "We need Python and Docker; Redis or Kafka is a plus" just Redis and Kafka are merged.
    Deterministic safety net: small models do not always follow the prompt's "keep X or Y together".
    """
    items = list(items or [])
    if any(re.search(r"(?i)\bor\b", s) for s in items):
        done = [s for s in items if re.search(r"(?i)\bor\b", s)]     # already joined by the LLM
    else:
        done = []
    parent = {s: s for s in items}

    def root(s):
        """Union-find: the group an item currently belongs to."""
        while parent[s] != s:
            s = parent[s]
        return s

    for line in re.split(r"[\n.;]", str(jd_text)):
        low = line.lower()
        spans = []                                   # (start, end, item) of each skill found in this line
        for s in items:
            if s in done:
                continue
            m = re.search(r"(?<![a-z0-9])" + re.escape(re.sub(r"\s*\(.*?\)", "", s).strip().lower())
                          + r"(?![a-z0-9])", low)
            if m:
                spans.append((m.start(), m.end(), s))
        for om in re.finditer(r"\bor\b", low):
            # nearest skill ending before "or" and nearest starting after it, with only spaces/brackets between
            left = [x for x in spans if x[1] <= om.start() and not low[x[1]:om.start()].strip(" ()")]
            right = [x for x in spans if x[0] >= om.end() and not low[om.end():x[0]].strip(" ()")]
            if left and right:
                cur = max(left)
                a, b = root(cur[2]), root(min(right)[2])
                if a != b:
                    parent[b] = a
                # a comma list before "or" belongs to the same choice: "Snowflake, BigQuery or Redshift"
                while True:
                    prev = [x for x in spans if x[1] <= cur[0] and low[x[1]:cur[0]].strip() == ","]
                    if not prev:
                        break
                    cur = max(prev)
                    if root(cur[2]) != root(a):
                        parent[root(cur[2])] = root(a)
    groups = {}
    for s in items:
        groups.setdefault(root(s), []).append(s)
    out, seen = [], set()
    for s in items:                                  # keep the original order
        r = root(s)
        if r not in seen:
            seen.add(r)
            out.append(" or ".join(groups[r]))
    return out


def _variants(canon):
    """All spellings that mean the same canonical skill (used to search the raw CV text)."""
    return [canon] + config.SKILL_ALIASES.get(canon, [])


def match_skills(required, cv_skills, cv_text, embedder):
    """
    Match every required skill against the CV.
    Returns a list of dicts: {skill, matched, how ('exact'|'semantic'|'none'), evidence, similarity}.
    """
    cv_skills = [s for s in (cv_skills or []) if str(s).strip()]
    cv_canon = {canonical(s) for s in cv_skills}
    text = _norm(cv_text)
    results = []
    for req in required or []:
        alts = [canonical(a) for a in _alternatives(req) if canonical(a)]
        if not alts:
            continue
        # (a) exact after normalisation: any alternative is a CV skill, or any known spelling is in the text
        in_text = any(re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", text)
                      for a in alts for v in _variants(a))
        if any(a in cv_canon for a in alts) or in_text:
            results.append({"skill": req, "matched": True, "how": "exact", "evidence": req, "similarity": 1.0})
            continue
        # (b) semantic: closest extracted CV skill by embedding cosine similarity
        best, best_sim = None, 0.0
        for s in cv_skills:
            sim = embedder.similarity(req, str(s))
            if sim > best_sim:
                best, best_sim = s, sim
        ok = best_sim >= embedder.threshold
        results.append({"skill": req, "matched": ok, "how": "semantic" if ok else "none",
                        "evidence": best if ok else "", "similarity": round(best_sim, 3)})
    return results


def _judge_lookup(judge):
    """{normalised requirement text: (score, evidence)} from the judge's per-requirement scores."""
    out = {}
    for item in (judge or {}).get("requirement_scores") or []:
        if isinstance(item, dict) and item.get("requirement"):
            out[_norm(item["requirement"])] = (_to_number(item.get("score")), str(item.get("evidence") or ""))
    return out


def _judge_score_for(req, lookup):
    """Find the judge's (score, evidence) for one requirement: exact text, containment, or word overlap."""
    key = _norm(req)
    if key in lookup:
        return lookup[key]
    words = set(re.findall(r"[a-z0-9+#]+", key))
    best, best_overlap = None, 0.0
    for k, v in lookup.items():
        if key in k or k in key:
            return v
        kw = set(re.findall(r"[a-z0-9+#]+", k))
        overlap = len(words & kw) / len(words | kw) if words | kw else 0.0
        if overlap > best_overlap:
            best, best_overlap = v, overlap
    return best if best_overlap >= 0.6 else None


def apply_judge_evidence(matches, judge):
    """
    Second chance for requirements the text matcher missed: mark them met when the judge scored them
    >= config.JUDGE_MATCH_MIN and quoted real evidence (not "no evidence"). Updates `matches` in place.
    """
    lookup = _judge_lookup(judge)
    if not lookup:
        return matches
    for m in matches:
        if m["matched"]:
            continue
        found = _judge_score_for(m["skill"], lookup)
        if found and found[0] is not None and found[0] >= config.JUDGE_MATCH_MIN \
                and found[1] and "no evidence" not in found[1].lower():
            m.update({"matched": True, "how": "judge", "evidence": found[1][:120], "similarity": found[0]})
    return matches


def judge_component(judge):
    """
    LLM judge component in 0..1. With config.JUDGE_BLEND: mean of overall_fit and the average
    per-requirement score (finer-grained than overall_fit alone); otherwise overall_fit / 10.
    """
    fit = _to_number((judge or {}).get("overall_fit"))
    if fit is None:
        return None
    scores = [v[0] for v in _judge_lookup(judge).values() if v[0] is not None]
    value = (fit + sum(scores) / len(scores)) / 2 if (config.JUDGE_BLEND and scores) else fit
    return max(0.0, min(1.0, value / 10))


def experience_score(years, min_years):
    """1.0 if no minimum is asked; 0.5 if the CV's years are unknown; else years/min_years capped at 1."""
    if not min_years:
        return 1.0
    if years is None:
        return 0.5
    return max(0.0, min(1.0, float(years) / float(min_years)))


def semantic_score(embedder, jd_text, cv_text):
    """Whole-document similarity, rescaled from the typical cosine band to 0..1."""
    raw = embedder.similarity(_QUERY_PREFIX + jd_text[:config.MAX_DOC_CHARS],
                              _DOC_PREFIX + cv_text[:config.MAX_DOC_CHARS])
    if embedder.model is None:      # trigram cosine is already a 0..1 overlap measure
        return raw
    return max(0.0, min(1.0, (raw - SEMANTIC_LOW) / (SEMANTIC_HIGH - SEMANTIC_LOW)))


def _to_number(value):
    """Convert '7', '7.5 years', 7 -> float; anything else -> None."""
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"\d+(?:\.\d+)?", str(value or ""))
    return float(m.group()) if m else None


# ---------------------------------------------------------------------------
# Final score and ranking
# ---------------------------------------------------------------------------
def score_candidate(cand, requirements, embedder, weights):
    """
    Compute every component and the weighted final score for one candidate dict (in place).
    Expects cand to hold: profile, judge, cv_text, semantic. Returns the candidate.
    """
    must = match_skills(requirements.get("must_have_skills"), cand["profile"].get("skills"),
                        cand["cv_text"], embedder)
    nice = match_skills(requirements.get("nice_to_have_skills"), cand["profile"].get("skills"),
                        cand["cv_text"], embedder)
    apply_judge_evidence(must, cand["judge"])        # judge-confirmed requirements count as met
    apply_judge_evidence(nice, cand["judge"])
    years = _to_number(cand["profile"].get("total_years_experience"))

    comp = {
        "must_have": sum(m["matched"] for m in must) / len(must) if must else None,
        "nice_to_have": sum(m["matched"] for m in nice) / len(nice) if nice else None,
        "experience": experience_score(years, _to_number(requirements.get("min_years_experience"))),
        "semantic": cand["semantic"],
        "llm_judge": judge_component(cand["judge"]),
    }
    # Weighted average over available components (a missing component's weight is redistributed)
    used = {k: w for k, w in weights.items() if comp.get(k) is not None and w > 0}
    total_w = sum(used.values())
    final = sum(comp[k] * w for k, w in used.items()) / total_w if total_w else 0.0

    missing_must = [m["skill"] for m in must if not m["matched"]]
    cand.update({
        "must_matches": must, "nice_matches": nice, "years": years, "components": comp,
        "score": round(100 * final, 1),
        "missing_must": missing_must,
        "meets_requirements": not must or len(missing_must) / len(must) <= config.MUST_HAVE_FLAG_RATIO,
    })
    return cand


def rank(candidates, requirements, embedder, weights, min_years=None, required_skills=()):
    """
    Score all candidates and return them sorted best-first.
    Optional hard filters (from refinement commands): min_years and required_skills - candidates
    failing a filter are kept but moved below everyone who passes, and marked 'filtered'.
    """
    for c in candidates:
        score_candidate(c, requirements, embedder, weights)
        reasons = []
        if min_years and (c["years"] or 0) < min_years:
            reasons.append(f"< {min_years} yrs")
        for skill in required_skills:
            if not match_skills([skill], c["profile"].get("skills"), c["cv_text"], embedder)[0]["matched"]:
                reasons.append(f"no {skill}")
        c["filtered"] = reasons
    # Sort key: passes filters first, then meets must-haves, then score (all descending)
    ordered = sorted(candidates, key=lambda c: (not c["filtered"], c["meets_requirements"], c["score"]),
                     reverse=True)
    for i, c in enumerate(ordered, 1):
        c["rank"] = i
    return ordered
