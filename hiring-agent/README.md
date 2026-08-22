# Hiring Intelligence Agent

Reads raw active-job CSV files, enforces company scope, optionally enriches each job from its
posting URL, classifies roles, calculates evidence-linked hiring signals, and returns versioned
structured JSON for the Supervisor Agent.

The current raw files are active-job snapshots. The agent therefore reports `concentration`, not
historical growth or decline. Add historical snapshots before enabling 30/60/90-day change logic.

## Setup

Create one shared environment from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Set `OPENAI_API_KEY`. `OPENAI_MODEL` is optional and defaults to `gpt-5.4-mini`.

## Run a small live sample

```powershell
cd hiring-agent
python hiring_agent.py `
  --company BARCLAYS `
  --company-name "Barclays PLC" `
  --company-alias Barclays `
  --input ..\data\active_jobs_barclays_20260821T180132.csv `
  --max-jobs 10 `
  --output-level summary `
  --output output\barclays_hiring.json
```

Job pages are cached under `.cache/job_pages`. Failed or expired pages retain their CSV metadata and
produce warnings.

## Run without network or OpenAI

```powershell
python hiring_agent.py `
  --company BARCLAYS `
  --input ..\data\active_jobs_barclays_20260821T180132.csv `
  --skip-url-enrichment `
  --no-llm `
  --output output\barclays_hiring.json
```

This mode uses conservative title-based classification and is useful for testing the pipeline.

## Integration interface

The stable integration entry point is:

```python
from hiring_agent import HiringAgentRequest, run_hiring_agent_request

result = run_hiring_agent_request(request)
```

`HiringAgentRequest` carries an immutable company context, input files, enrichment settings, model
settings, and output level. The OpenAI client and job-page fetcher can be injected for backend
integration and offline tests.

Use `output_level="summary"` when sending results to the Supervisor. It contains signals, evidence,
diagnostics, and warnings but omits complete enriched job records. Use `full` for detailed job
inspection or persistence.

## Historical snapshots

Supply optional historical CSV snapshots with `--historical-input`. Growth, decline, and stable
directions are produced only when historical data is present. With one current snapshot, signals
remain labeled `concentration`.

```powershell
python hiring_agent.py `
  --company BARCLAYS `
  --input data\current.csv `
  --historical-input data\previous.csv `
  --output output\barclays_hiring.json
```

## Output

The JSON contains:

- Versioned schema and canonical company identity
- Enriched structured jobs in `full` mode
- Evidence records with job IDs and URLs
- Hiring signals grouped by business unit and capability
- Separate signal strength and confidence breakdowns
- Input diagnostics, rejected rows, warnings, and enrichment counts
- Classification provenance (`llm`, `heuristic`, or `existing_data`)

The Hiring Agent does not generate consulting opportunities. It sends its output to the Supervisor,
which combines it with Strategy Agent output.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests use fake page fetchers and do not require external job sites or OpenAI API calls.
