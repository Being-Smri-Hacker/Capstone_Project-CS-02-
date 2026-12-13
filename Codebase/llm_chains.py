"""
llm_chains.py - LangChain pipelines around the local Ollama models.

Concepts:
  * Ollama serves models over HTTP; LangChain's ChatOllama / OllamaEmbeddings wrap that server.
  * LangChain Expression Language (LCEL): prompt | model | parser are "Runnables" joined with |.
    Calling chain.invoke({...}) fills the template, calls the model and parses the reply.
  * format="json" makes Ollama constrain generation to valid JSON, and JsonOutputParser turns the
    reply into a Python dict.
"""

import json
import os

import requests
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

import config
import prompts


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


def _json_chain(model, host, system, user):
    """Build: ChatPromptTemplate(system, user) | ChatOllama(JSON mode) | JsonOutputParser."""
    template = ChatPromptTemplate.from_messages([("system", system), ("human", user)])
    llm = ChatOllama(model=model, base_url=host, temperature=config.TEMPERATURE, format="json", num_ctx=config.NUM_CTX,
                     client_kwargs={"timeout": config.LLM_TIMEOUT_SEC})
    return template | llm | JsonOutputParser()


class Chains:
    """Holds the three LLM chains used by the pipeline (two use LLM #1, one uses LLM #2)."""

    def __init__(self, extract_model, judge_model, host):
        """Create the JD-parsing, CV-parsing (LLM #1) and judging (LLM #2) chains."""
        self.jd_chain = _json_chain(extract_model, host, prompts.JD_SYSTEM, prompts.JD_USER)
        self.cv_chain = _json_chain(extract_model, host, prompts.CV_SYSTEM, prompts.CV_USER)
        self.judge_chain = _json_chain(judge_model, host, prompts.JUDGE_SYSTEM, prompts.JUDGE_USER)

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
        return self._safe_invoke(self.jd_chain, {"text": text[:config.MAX_DOC_CHARS]},
                                 {"must_have_skills": [], "nice_to_have_skills": []})

    def parse_cv(self, text):
        """LLM #1: anonymised CV text -> profile dict."""
        return self._safe_invoke(self.cv_chain, {"text": text[:config.MAX_DOC_CHARS]}, {"skills": []})

    def judge(self, requirements, profile, cv_text):
        """
        LLM #2: score one candidate against the parsed job requirements.
        Inputs are the structured profile from LLM #1 plus the anonymised CV text (for evidence).
        Returns the judge dict (per-requirement scores, overall fit, explanation).
        """
        req_view = {k: requirements.get(k) for k in
                    ("job_title", "must_have_skills", "nice_to_have_skills", "min_years_experience",
                     "education", "responsibilities")}
        return self._safe_invoke(self.judge_chain,
                                 {"requirements": json.dumps(req_view, indent=1),
                                  "profile": json.dumps(profile, indent=1),
                                  "cv_text": cv_text[:config.MAX_DOC_CHARS]},
                                 {"overall_fit": None, "explanation": "judge unavailable"})
