# CV Sorting using LLMs (Capstone Project CS[02])

Ranks a folder of CVs (PDF, Word or text) against a job description, using two local LLMs
through Ollama and LangChain.

- **LLM #1, llama3.2:3b:** reads the job description and each CV into structured JSON.
- **LLM #2, gemma3:4b:** scores each candidate against every requirement and explains why.
- **Hybrid score:** must-have skills, nice-to-have skills, experience, semantic similarity and the LLM judge.
- **Outputs:** a terminal table, `ranked_cvs.csv`, `ranking_report.md` and `ranking_dashboard.html`.
- **`--interactive`:** re-rank instantly with `/addmust`, `/require`, `/minyears` and `/weights`.
- **`--evaluate labels.csv`:** NDCG, precision and Spearman scores, with an ablation.

See `Codebase/execution.txt` for setup and commands.

`tools/make_real_testset.py` builds a real, human-labelled test set from the Hugging Face dataset
`cnamuangtoun/resume-job-description-fit`. It is a helper, NOT part of the course submission.

```
Capstone_Project-CS[02]/
  Codebase/   main.py and modules, execution.txt
  Report/     report PDF (max 3 pages)
```
