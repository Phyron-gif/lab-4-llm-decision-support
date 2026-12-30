# LLM Loan Application Decision Support

A course project exploring how large language models can assist a microfinance loan officer in reviewing written loan applications. The workflow uses an OpenAI-compatible chat-completions API (configured for Groq by default) to summarise application letters, extract structured fields, and prepare a review brief.

The system is designed as **decision support, not automated credit scoring**. It does not approve or reject applicants; a human loan officer remains responsible for every decision.

## What the project explores

- **Prompt iteration:** compares a minimal summarisation prompt with a role-specific prompt that requires factual, neutral summaries.
- **Structured extraction:** asks the model to return a fixed JSON schema and use `null` rather than guess when information is missing.
- **Few-shot prompting:** includes a worked example that is separate from the six application letters used in the exercise.
- **Loan-officer briefs:** organises strengths, risks, missing information, and a suggested follow-up step without making a lending decision.
- **Evaluation and reliability:** compares extracted values against selected reference labels, repeats extraction at different temperatures, and probes for unsupported answers.
- **Responsible-use analysis:** considers language bias, personal-data handling, human review, and the limits of using letter text as evidence of creditworthiness.

## Repository contents

| File | Purpose |
|---|---|
| `llm.py` | Main experiment: API setup, sample applications, summarisation, extraction, brief generation, and evaluation |
| `prompts.py` | Reusable prompt templates for summarisation, extraction, and review briefs |
| `requirements.txt` | Python dependencies |
| `llm (2).ipynb` | Small Colab notebook retained from the original workflow |
| `AI Use Declaration Form (1).docx` | Course AI-use declaration document |

## Requirements

- Python 3.9 or newer
- A Groq API key, or credentials and a compatible endpoint for another OpenAI-compatible provider

Install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Configuration

Create a local `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_api_key_here
# Optional:
# OPENAI_BASE_URL=https://api.groq.com/openai/v1
# LLM_MODEL=llama-3.3-70b-versatile
```

Do not commit `.env` or paste API keys into source files. The script loads local environment values with `python-dotenv`. In hosted notebooks or deployment environments, set the same variables using the platform's secret manager.

For a different OpenAI-compatible provider, set `OPENAI_BASE_URL` and `LLM_MODEL` to values supported by that provider.

## Run

```bash
python llm.py
```

The script sends requests to the configured LLM provider. It is not an offline-only program, and usage may incur provider charges. The experiments print model outputs and evaluation results to the terminal.

## How the workflow is structured

1. **Connect to the model:** initialise an OpenAI-compatible client using environment-based configuration.
2. **Summarise applications:** compare a naive prompt with a constrained prompt that asks for concise, neutral, source-grounded summaries.
3. **Extract fields:** request applicant name, requested amount, purpose, monthly profit, collateral/guarantor status, and repayment period in a fixed JSON structure.
4. **Prepare a review brief:** present strengths, risks, missing information, and one follow-up action for a human officer.
5. **Evaluate behaviour:** compare selected extractions against reference labels, test output consistency, and probe for unsupported information.

The prompt templates are also kept in `prompts.py` so they can be reviewed independently of the experiment script.

## Important limitations

- The included application letters are illustrative course-project examples, not a representative credit dataset.
- The evaluation uses only a small subset of reference labels. Exact string matching can understate semantic correctness for free-text fields such as loan purpose.
- Repeated outputs at a particular temperature do not establish general reliability, fairness, or factual accuracy.
- A written application alone is not sufficient evidence of a person's ability or willingness to repay.
- The model's output can be incomplete, incorrect, or biased. It must not be used as an automated approval or rejection decision.
- Application letters may contain personal and financial information. A real deployment would require an appropriate legal basis, informed notice/consent where required, data minimisation, provider due diligence, retention controls, and compliance with applicable data-protection law.

## Academic context

This repository records a learning exercise in prompt engineering and LLM evaluation. It is not a production lending system, a validated credit-risk model, or a substitute for institutional underwriting procedures.
