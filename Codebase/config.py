"""
config.py - Central settings for the CV Sorting system.

Every tunable value lives here so the other modules contain no "magic numbers".
Most values can also be overridden from the command line (see main.py).
"""

# ---------------------------------------------------------------------------
# Models (all served locally by Ollama)
# ---------------------------------------------------------------------------
# LLM #1 - extraction. Llama 3.2 3B: small (~2 GB), fast, reliable at JSON-constrained output.
DEFAULT_EXTRACT_MODEL = "llama3.2:3b"

# LLM #2 - judge. Gemma 3 4B: a different model family with stronger reasoning at a similar size.
# Using a second family for judging gives an independent opinion and reduces single-model bias.
DEFAULT_JUDGE_MODEL = "gemma3:4b"

# Embedding model. nomic-embed-text: 137M-parameter text embedder (~270 MB) served by Ollama,
# so no PyTorch install is needed. Turns text into vectors; similar meaning -> similar vectors.
DEFAULT_EMBED_MODEL = "nomic-embed-text"

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
LLM_TIMEOUT_SEC = 600
TEMPERATURE = 0.0              # deterministic output: the same CV should get the same score
RETRY_TEMPERATURE = 0.3        # used only to retry a judge reply that came back incomplete

# Context window. Ollama's default window per call is small (a few thousand tokens, depending on
# the version) and it silently drops the oldest text when a prompt is longer. We set it explicitly.
NUM_CTX = 8192                 # tokens the model can read per call (~4 characters per token)
# Each document is capped so the largest prompt (judge: instructions + requirements + profile + CV)
# stays well inside NUM_CTX: 8000 characters ~ 2000 tokens, enough for a normal 1-2 page CV.
MAX_DOC_CHARS = 8000

# ---------------------------------------------------------------------------
# Skill matching
# ---------------------------------------------------------------------------
# A JD skill counts as present in a CV if its embedding's cosine similarity with any CV skill
# (or the exact word appears in the CV text) is at least this value.
SKILL_MATCH_THRESHOLD = 0.80
# Same threshold for the bag-of-words fallback used when the embedding model is unavailable.
FALLBACK_MATCH_THRESHOLD = 0.60

# ---------------------------------------------------------------------------
# Hybrid score weights (must sum to 1.0; can be changed at run time with /weights)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS = {
    "must_have": 0.35,    # fraction of must-have skills found
    "nice_to_have": 0.10, # fraction of nice-to-have skills found
    "experience": 0.15,   # years of experience vs the minimum asked
    "semantic": 0.15,     # embedding similarity of the whole CV to the whole JD
    "llm_judge": 0.25,    # LLM #2 overall fit score (0-10 scaled to 0-1)
}

# A requirement the text matcher cannot find still counts as met when the LLM judge scored it at least
# this high (with a quoted piece of evidence): the judge reads the CV in context, so it recognises
# skills written in other words ("built Spark pipelines on EMR" -> "distributed data processing").
JUDGE_MATCH_MIN = 7
# The judge component blends the overall fit with the mean of the judge's per-requirement scores:
# overall_fit alone clusters at 7-8, the blend separates candidates more finely.
JUDGE_BLEND = True

# A candidate missing more than this fraction of must-have skills is flagged "does not meet".
MUST_HAVE_FLAG_RATIO = 0.5

# Supported input file types
CV_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# ---------------------------------------------------------------------------
# Skill normalisation: common variants -> one canonical name (checked before embeddings)
# ---------------------------------------------------------------------------
SKILL_ALIASES = {
    "kubernetes": ["k8s", "eks", "aks", "gke"],
    "postgresql": ["postgres", "psql"],
    "javascript": ["js", "ecmascript"],
    "typescript": ["ts"],
    "django": ["django rest framework", "drf"],
    "aws": ["amazon web services"],
    "gcp": ["google cloud", "google cloud platform"],
    "ci/cd": ["cicd", "ci cd", "continuous integration", "github actions", "gitlab ci", "jenkins"],
    "rest api": ["rest apis", "restful api", "restful apis", "rest api design"],   # not bare "rest" (English word)
    "machine learning": ["ml"],
    "sql query optimisation": ["sql query optimization", "query optimisation", "query optimization",
                               "query tuning", "tuned slow sql queries", "optimised sql queries",
                               "optimized sql queries"],
}
