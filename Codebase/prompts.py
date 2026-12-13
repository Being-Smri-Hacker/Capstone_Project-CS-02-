"""
prompts.py - All prompt templates, kept in one place.

Prompt-engineering techniques used:
  * a role + strict rules in the system message,
  * an explicit JSON schema so the output can be parsed by code,
  * "use only the text given / never invent" to reduce hallucination,
  * for the judge: an anchored rubric (what each score band means, for every requirement and for the
    overall fit), explicit rules for edge cases (alternatives, listed-only skills, experience), a fixed
    reasoning order (requirements first, then overall), evidence as direct quotes, and both the
    structured profile (from LLM #1) and the full text, so every score can be traced to the resume.
Note: literal braces in a LangChain template are written as {{ }}; single braces are variables.
"""

# ---------------------------------------------------------------------------
# LLM #1 - job description parsing
# ---------------------------------------------------------------------------
JD_SYSTEM = ("You are an expert technical recruiter. Extract hiring requirements from a job "
             "description and return ONLY a JSON object. Use [] or null when something is not stated.")

JD_USER = """Extract the requirements from this job description.

JSON schema:
{{
  "job_title": string,
  "must_have_skills": [string],        // explicitly required skills / tools / technologies
  "nice_to_have_skills": [string],     // "preferred", "plus", "good to have"
  "min_years_experience": number or null,
  "education": string or null,
  "responsibilities": [string],
  "keywords": [string]                 // other important domain terms
}}
Rules for the skill lists:
- Use ONLY skills written in THIS job description, copied from its wording. Never add anything else.
- Each item is a skill, tool, technology or competency name only (1-4 words), without adjectives or
  filler words such as "strong", "experience in" or "skills".
- Two skills joined by "and" are two separate items.
- Alternatives joined by "or" stay together as ONE item, written with "or" between them.
- Years of experience go ONLY in min_years_experience, never in a skill list.
- Include the field or domain the role requires (for example a technical area, industry or
  discipline named in the job description), as well as concrete competencies and tools.

Job description:
<<<
{text}
>>>"""

# ---------------------------------------------------------------------------
# LLM #1 - CV parsing
# ---------------------------------------------------------------------------
CV_SYSTEM = ("You are a resume parser. Extract facts from an anonymised resume and return ONLY a "
             "JSON object. Use only information present in the text; never invent.")

CV_USER = """Extract this candidate's profile.

JSON schema:
{{
  "current_title": string or null,
  "total_years_experience": number or null,   // sum of professional experience; estimate from dates if needed
  "skills": [string],                         // technical and domain skills, each 1-4 words
  "education": [string],
  "certifications": [string],
  "roles": [{{"title": string, "years": number or null}}],
  "summary": string                           // 2 sentences on the candidate's strengths
}}

Resume:
<<<
{text}
>>>"""

# ---------------------------------------------------------------------------
# LLM #2 - judge
# ---------------------------------------------------------------------------
# JSON schema for the judge's reply. Passed to Ollama as `format`, so generation is constrained to
# exactly this shape: every "required" field must be produced (plain JSON mode allows an empty {}).
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "requirement_scores": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"requirement": {"type": "string"},
                                     "score": {"type": "number"},
                                     "evidence": {"type": "string"}},
                      "required": ["requirement", "score", "evidence"]},
        },
        "overall_fit": {"type": "number"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "gaps": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
    },
    "required": ["requirement_scores", "overall_fit", "strengths", "gaps", "explanation"],
}

JUDGE_SYSTEM = ("You are a senior technical recruiter on a hiring panel. You assess ONE anonymised candidate "
                "against ONE job, strictly and consistently, using only evidence written in the resume. "
                "You never guess, never reward what is not shown, and ignore personal attributes, company "
                "names and college prestige. You return ONLY a JSON object.")

JUDGE_USER = """Assess how well this candidate fits the job.

JOB REQUIREMENTS (parsed from the job description):
{requirements}

CANDIDATE PROFILE (structured summary extracted from the resume - may be incomplete):
{profile}

CANDIDATE RESUME (anonymised full text - the source of truth for evidence):
<<<
{cv_text}
>>>

HOW TO ASSESS - work through these steps silently, then write only the JSON:
1. For EACH must-have skill, then the minimum-experience and the education requirements, find the strongest evidence in
   the RESUME TEXT and give a score using this rubric:
     0-2  no evidence at all
     3-4  weak or indirect: only listed in a skills section, mentioned in passing, "basic exposure",
          "learning", or only implied by related work
     5-6  partial: used in a job but briefly, long ago, in a small part of the work, or one part of a
          compound requirement only (e.g. S3 but not EC2/Lambda)
     7-8  good: used in real work in a recent role with concrete details
     9-10 strong: central to recent roles over several years, with ownership, scale or measurable results
   Rules:
   - "X or Y" requirements are fully met by either X or Y.
   - Judge every skill in the context of THIS job's field: evidence from unrelated work (e.g. a general
     skill used in a different profession) scores at most 5.
   - A skill only in a "Skills:" list, with no work evidence, scores at most 4.
   - For experience: compare total professional years with the minimum; below the minimum scores at
     most 5, far below at most 3.
   - "evidence" must be a short QUOTE copied from the resume text, or "no evidence" if there is none.
     Never quote the job description.
2. Then judge the overall fit (0-10), consistent with step 1 and the job's responsibilities and seniority:
     9-10 meets every must-have with good or strong evidence, right seniority
     7-8  meets nearly all must-haves; small gaps that could be learned quickly
     5-6  meets about half; important gaps or below the experience level
     3-4  few must-haves; a different specialisation
     0-2  unrelated profile
   A candidate missing several must-haves cannot score above 6, however strong elsewhere.
3. List up to 3 strengths and up to 3 gaps, each tied to a requirement.

Return ONLY this JSON:
{{
  "requirement_scores": [{{"requirement": string, "score": number, "evidence": string}}],
  "overall_fit": number,
  "strengths": [string],
  "gaps": [string],
  "explanation": string            // 2-3 sentences: why this overall_fit, naming the decisive evidence
}}"""
