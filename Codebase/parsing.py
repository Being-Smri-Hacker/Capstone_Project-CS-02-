"""
parsing.py - Stage 1: read CV / job-description files into plain text and anonymise CVs.

Concepts:
  * PDF and Word files store layout, not plain text, so each format needs its own reader:
    pdfplumber for PDF, python-docx for DOCX (paragraphs + tables).
  * Anonymisation removes details that should not influence a hiring score (name, contact
    details, age, gender, marital status, photo captions). The LLM judge only sees the
    anonymised text, which reduces bias. The name is kept separately for the final report.
"""

import os
import re

import config


def read_document(path):
    """Return the plain text of a .pdf, .docx, .txt or .md file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        import pdfplumber   # imported here so .txt-only users don't need it
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if ext == ".docx":
        import docx         # package name: python-docx
        d = docx.Document(path)
        lines = [p.text for p in d.paragraphs]
        for table in d.tables:                       # many CV templates put skills in tables
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(lines)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def list_cvs(folder):
    """Return the sorted paths of every supported CV file inside `folder` (not recursive)."""
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
             if os.path.splitext(f)[1].lower() in config.CV_EXTENSIONS and not f.startswith(".")]
    if not files:
        raise ValueError(f"No CV files ({', '.join(sorted(config.CV_EXTENSIONS))}) found in {folder}")
    return files


# Words that show a line is a heading or sentence, not a person's name
_NOT_NAME_WORDS = {"and", "of", "the", "for", "with", "within", "in", "on", "to", "at", "by", "skills",
                   "summary", "profile", "experience", "objective", "resume", "curriculum", "vitae", "cv",
                   "education", "contact", "professional", "career", "work", "history", "qualifications",
                   "highlights", "accomplishments", "knowledge", "quality", "results", "systems", "dashboards"}


def guess_name(text, fallback):
    """
    Heuristic candidate name for the report: the first short line made only of letters and spaces
    (CVs normally start with the name). Falls back to the file name.
    """
    for line in text.splitlines()[:6]:
        line = line.strip().lstrip("#*>- ").rstrip("*").strip()   # drop Markdown marks: "# Lata Menon", "**Name**"
        if line.lower().startswith("name"):
            line = re.sub(r"(?i)^name\s*[:\-]\s*", "", line)
        words = line.split()
        if (2 <= len(words) <= 4 and re.fullmatch(r"[A-Za-z .'-]+", line)
                and all(w[0].isupper() for w in words)                 # "Arjun Mehta" / "ARJUN MEHTA"
                and not {w.lower().strip(".") for w in words} & _NOT_NAME_WORDS):
            return line.title()
    return fallback


# (placeholder, pattern) pairs applied in order
_ANON_RULES = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("[URL]", re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+")),
    ("[PHONE]", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9}\d(?!\d)")),
    ("[DOB]", re.compile(r"(?im)\b(?:d\.?o\.?b\.?|date of birth|born)\b[^\n]*")),
    ("[AGE]", re.compile(r"(?im)\bage\s*[:\-]?\s*\d{2}\b")),
    ("[GENDER]", re.compile(r"(?im)\b(?:gender|sex)\s*[:\-]\s*\w+")),
    ("[MARITAL]", re.compile(r"(?im)\bmarital\s+status\s*[:\-]\s*\w+")),
    ("[ADDRESS]", re.compile(r"(?im)^\s*address\s*[:\-][^\n]*")),
]


def anonymise(text, name=None):
    """
    Remove personal identifiers from CV text before any scoring.
    The candidate's name (if known) is replaced everywhere it appears, first and last name included.
    Returns the anonymised text.
    """
    clean = text
    # Pattern rules first, so e-mails/URLs containing the name are removed as a whole
    for placeholder, pattern in _ANON_RULES:
        clean = pattern.sub(placeholder, clean)
    if name:
        # Full name first, then each part (longest first so "Mehta" doesn't break "Arjun Mehta")
        for part in sorted(set([name] + name.split()), key=len, reverse=True):
            if len(part) > 2:
                clean = re.sub(rf"\b{re.escape(part)}\b", "[CANDIDATE]", clean, flags=re.I)
    return clean
