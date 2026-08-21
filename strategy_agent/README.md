# Strategy Intelligence Agent

A minimal LangGraph agent that researches a company's current direction, extracts atomic facts,
infers evidence-backed strategic hypotheses, and returns structured JSON. It deliberately does
not recommend consulting offerings, contacts, or commercial opportunities.

## Setup

```bash
cd strategy_agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. `OPENAI_MODEL` is optional and defaults to `gpt-5.4-mini`; the
selected model must support Responses API web search and structured outputs.

## Run

```bash
python app.py \
  --company "Barclays" \
  --question "Where is Barclays likely to focus over the next 6-12 months?" \
  --time-horizon "6-12 months"
```

The command prints JSON shaped like:

```json
{
  "company": "Barclays",
  "question": "Where is Barclays likely to focus over the next 6-12 months?",
  "time_horizon": "6-12 months",
  "strategic_signals": []
}
```

Signals include their hypothesis, deterministic confidence score, supporting evidence IDs, and
evidence with source URLs. Each score includes a `confidence_breakdown` showing the exact
official-source, leadership/earnings, multiple-source, independent-confirmation, and recency
contributions. Incomplete or unverified publication dates are returned as `null`. If reliable
evidence is unavailable, the list is empty and a message explains why.

## Workflow

`research_planner → source_retriever → evidence_extractor → strategy_inference → strategy_quality → confidence_scorer → final_output`

OpenAI generates focused queries, performs real web search, and produces schema-validated facts
and hypotheses. The strategy-quality review removes KPI-only or routine-corporate-action signals
and keeps financial metrics as supporting evidence for action-oriented strategic themes. A final
deterministic gate requires two evidence items from two sources, or explicit forward-looking
guidance from one Tier-1 official source. Python validates source links, IDs, and complete dates,
deduplicates sources, and calculates confidence deterministically.
