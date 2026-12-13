"""
prompts.py - All prompt templates, kept in one place.

Prompt-engineering techniques used:
  * a role + strict rules in the system message,
  * an explicit JSON schema so the output can be parsed by code,
  * "use only the text given / never invent" to reduce hallucination,
  * for the judge: a scoring rubric, so scores mean the same thing for every candidate, and both
    the structured profile (from LLM #1) and the full text, so every score can cite evidence.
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
- Each item is a skill, tool or technology name only (1-4 words), e.g. "Python", "Kubernetes", "REST APIs".
- No adjectives or filler: "Strong Python skills" -> "Python"; "Experience in fintech" -> "Fintech".
- "X and Y" are two separate items: "PostgreSQL and SQL query optimisation" -> "PostgreSQL", "SQL query optimisation".
- "X or Y" (alternatives) stays ONE item: "Django or FastAPI", "Redis or Kafka".
- Years of experience go ONLY in min_years_experience, never in a skill list.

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
JUDGE_SYSTEM = ("You are a fair, strict hiring panel member. You score an anonymised candidate "
                "against job requirements using only evidence in the resume. Ignore personal "
                "attributes. Return ONLY a JSON object.")

JUDGE_USER = """Score the candidate for this job.

Rubric for every score (0-10): 0-2 no evidence, 3-4 weak/indirect, 5-6 partial, 7-8 good, 9-10 strong and recent.

JOB REQUIREMENTS:
{requirements}

CANDIDATE PROFILE (structured data extracted from the resume by LLM #1):
{profile}

CANDIDATE RESUME (anonymised full text, use it to verify the profile and find evidence):
<<<
{cv_text}
>>>

JSON schema:
{{
  "requirement_scores": [{{"requirement": string, "score": number, "evidence": string}}],
  "overall_fit": number,          // 0-10 overall suitability
  "strengths": [string],          // max 3
  "gaps": [string],               // max 3
  "explanation": string           // 2-3 sentences justifying overall_fit
}}
Score each must-have skill and the experience requirement as separate items."""
