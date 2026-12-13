"""
llm_chains.py - LangChain pipelines around the local Ollama models.

Concepts:
  * Ollama serves models over HTTP; LangChain's ChatOllama / OllamaEmbeddings wrap that server.
  * LangChain Expression Language (LCEL): prompt | model | parser are "Runnables" joined with |.
    Calling chain.invoke({...}) fills the template, calls the model and parses the reply.
  * format="json" makes Ollama constrain generation to valid JSON, and JsonOutputParser turns the
    reply into a Python dict.
"""

import hashlib
import json
import os
import re

import requests
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

import config
import prompts


def _fit(judge):
    """The judge's overall_fit as a number in 0-10, or None ('8', 8, '8/10' -> 8.0)."""
    value = (judge or {}).get("overall_fit")
    if isinstance(value, (int, float)):
        return float(value) if 0 <= value <= 10 else None
    m = re.search(r"\d+(?:\.\d+)?", str(value or ""))
    return float(m.group()) if m and 0 <= float(m.group()) <= 10 else None


class ModelError(RuntimeError):
    """Raised when Ollama is unreachable or a required model has not been pulled."""


def resolve_host(host=None):
    """Ollama URL: command-line flag > OLLAMA_HOST environment variable > default localhost."""
    host = host or os.environ.get("OLLAMA_HOST") or config.DEFAULT_OLLAMA_HOST
    return (host if host.startswith("http") else "http://" + host).rstrip("/")


def check_models(host, *models):
    """Confirm Ollama is running and each model is pulled; otherwise raise with the pull commands."""
    try:
        resp = requests.get(f"{host}/api/tags", timeout=10)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise ModelError(f"Cannot reach Ollama at {host}. Start the Ollama app or run 'ollama serve'.") from exc
    installed = {m["name"] for m in resp.json().get("models", [])}
    missing = [m for m in models if m and m not in installed and f"{m}:latest" not in installed]
    if missing:
        raise ModelError("Model(s) not installed. Run:\n" + "\n".join(f"  ollama pull {m}" for m in missing))


def _json_chain(model, host, system, user, temperature=None, schema=None):
    """
    Build: ChatPromptTemplate(system, user) | ChatOllama(JSON output) | JsonOutputParser.
    With `schema`, Ollama's structured outputs constrain the reply to that JSON schema (required
    fields are always produced); without it, plain JSON mode ("any valid JSON").
    """
    template = ChatPromptTemplate.from_messages([("system", system), ("human", user)])
    temp = config.TEMPERATURE if temperature is None else temperature
    llm = ChatOllama(model=model, base_url=host, temperature=temp, format=schema or "json", num_ctx=config.NUM_CTX,
                     client_kwargs={"timeout": config.LLM_TIMEOUT_SEC})
    return template | llm | JsonOutputParser()


class Chains:
    """Holds the three LLM chains used by the pipeline (two use LLM #1, one uses LLM #2)."""

    def __init__(self, extract_model, judge_model, host, cache_path=None):
        """
        Create the JD-parsing, CV-parsing (LLM #1) and judging (LLM #2) chains.
        cache_path: optional JSON file that stores successful LLM results, keyed by a hash of
        (model, prompt, input). Re-running on the same files then needs no LLM calls, and any
        change to a model, prompt or document automatically misses the cache.
        """
        self.models = {"extract": extract_model, "judge": judge_model}
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as fh:
                    self.cache = json.load(fh)
            except (OSError, ValueError):
                self.cache = {}
        self.jd_chain = _json_chain(extract_model, host, prompts.JD_SYSTEM, prompts.JD_USER)
        self.cv_chain = _json_chain(extract_model, host, prompts.CV_SYSTEM, prompts.CV_USER)
        self.judge_chain = _json_chain(judge_model, host, prompts.JUDGE_SYSTEM, prompts.JUDGE_USER,
                                       schema=prompts.JUDGE_SCHEMA)
        # Retry chain: at temperature 0 a retry would repeat the same reply, so allow a little variation
        self.judge_retry_chain = _json_chain(judge_model, host, prompts.JUDGE_SYSTEM, prompts.JUDGE_USER,
                                             temperature=config.RETRY_TEMPERATURE, schema=prompts.JUDGE_SCHEMA)

    def _key(self, kind, inputs):
        """Cache key: hash of the task, its model, its prompt text and its inputs."""
        prompt = {"jd": prompts.JD_USER, "cv": prompts.CV_USER, "judge": prompts.JUDGE_USER}[kind]
        model = self.models["judge" if kind == "judge" else "extract"]
        raw = json.dumps([kind, model, prompt, inputs], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cached(self, kind, inputs, compute):
        """Return the cached result for (kind, inputs), or compute it and store it if it is usable."""
        key = self._key(kind, inputs)
        if key in self.cache:
            return self.cache[key]
        out = compute()
        usable = out.get("overall_fit") is not None if kind == "judge" else bool(out.get("skills") or
                                                                              out.get("must_have_skills"))
        if self.cache_path and usable:
            self.cache[key] = out
            try:
                with open(self.cache_path, "w", encoding="utf-8") as fh:
                    json.dump(self.cache, fh)
            except OSError:
                pass
        return out

    @staticmethod
    def _safe_invoke(chain, inputs, fallback):
        """Run a chain; if the model returns something that is not valid JSON, return `fallback`."""
        try:
            out = chain.invoke(inputs)
            return out if isinstance(out, dict) else fallback
        except Exception as exc:   # OutputParserException, HTTP errors on a single call, etc.
            print(f"  [warning] LLM call failed ({exc.__class__.__name__}); using fallback values")
            return fallback

    def parse_jd(self, text):
        """LLM #1: job description text -> requirements dict."""
        inputs = {"text": text[:config.MAX_DOC_CHARS]}
        return self._cached("jd", inputs, lambda: self._safe_invoke(
            self.jd_chain, inputs, {"must_have_skills": [], "nice_to_have_skills": []}))

    def parse_cv(self, text):
        """LLM #1: anonymised CV text -> profile dict."""
        inputs = {"text": text[:config.MAX_DOC_CHARS]}
        return self._cached("cv", inputs, lambda: self._safe_invoke(self.cv_chain, inputs, {"skills": []}))

    def judge(self, requirements, profile, cv_text):
        """
        LLM #2: score one candidate against the parsed job requirements.
        Inputs are the structured profile from LLM #1 plus the anonymised CV text (for evidence).
        Returns the judge dict (per-requirement scores, overall fit, explanation).
        """
        req_view = {k: requirements.get(k) for k in
                    ("job_title", "must_have_skills", "nice_to_have_skills", "min_years_experience",
                     "education", "responsibilities")}
        inputs = {"requirements": json.dumps(req_view, indent=1),
                  "profile": json.dumps(profile, indent=1),
                  "cv_text": cv_text[:config.MAX_DOC_CHARS]}
        return self._cached("judge", inputs, lambda: self._judge_uncached(inputs))

    def _judge_uncached(self, inputs):
        """Call LLM #2, with one retry and a derived overall_fit as the last resort."""
        fallback = {"overall_fit": None, "explanation": "judge unavailable"}
        out = self._safe_invoke(self.judge_chain, inputs, fallback)
        if _fit(out) is None:
            # Small models sometimes stop early or skip a field: retry once
            print(f"  [warning] judge reply had no overall_fit (keys: {sorted(out)}); retrying once")
            out = self._safe_invoke(self.judge_retry_chain, inputs, fallback)
        if _fit(out) is None:
            # Last resort: derive it from the judge's own per-requirement scores (marked as derived)
            scores = [_fit({"overall_fit": r.get("score")}) for r in out.get("requirement_scores") or []
                      if isinstance(r, dict)]
            scores = [x for x in scores if x is not None]
            if scores:
                out["overall_fit"] = round(sum(scores) / len(scores), 1)
                out["explanation"] = ("(overall fit derived from the per-requirement scores) "
                                      + str(out.get("explanation") or ""))
                print(f"  [warning] overall_fit derived from {len(scores)} requirement scores")
            else:
                print("  [warning] judge gave no usable scores; LLM component skipped for this CV")
        return out
