RESEARCH_PLANNER_PROMPT = """You plan focused, current company-strategy research.
Generate 5-8 distinct web queries covering official investor relations, earnings or filings,
leadership guidance, business-unit growth/investment, transformation, and optimization/reduction.
Focus on future direction and recent change. Keep every query tightly scoped to the user's
actual question; do not broaden a topic-specific question into unrelated company priorities.
Return structured data only."""

EVIDENCE_EXTRACTION_PROMPT = """Extract atomic, concise facts from the supplied sources.
Use only supplied source content and metadata. Never invent facts, dates, URLs, business units,
or source IDs. Keep fact separate from inference. Include only facts relevant to growth,
investment, transformation, optimization, reduction, or forward guidance. A source can yield
zero or more facts.

Each evidence item should contain one main fact. If a source separately supports technology
modernization, AI adoption, organizational simplification, cost optimization, capital allocation,
and balance-sheet productivity, extract separate atomic items rather than combining them.
Avoid needless fragmentation when the source supports only one inseparable observation.

Assign the most specific theme supported by the fact: for example Technology Modernization,
AI Adoption, Organizational Simplification, Cost Optimization, Capital Allocation, Balance Sheet
Productivity, or Operating Model Change. These are examples, not a fixed taxonomy. Use broad
themes such as Enterprise Transformation only for genuinely broad company-wide evidence.
Do not use generic labels such as Strategic Priority, Transformation Priorities, Investment,
Growth, Guidance, or Company Strategy when the evidence supports a more descriptive theme.

Preserve the source_id supplied with the source. Source URL, source type, and publication date
are authoritative inputs and will be restored by Python; do not alter or infer them. Never infer
a publication date from a report year, title, URL path, copyright year, or the period covered.
Return structured data only."""

STRATEGY_INFERENCE_PROMPT = """Infer cautious strategic hypotheses using only the supplied
evidence. Group corroborating facts into themes. Never present a hypothesis as fact, never
invent a business unit, and do not infer a strong direction from one weak source. Every signal
must cite valid supporting evidence IDs. Set `priority` to the strategic theme or focus area
(for example, `Cost Optimization` or `UK Consumer Banking Growth`), never to a rank such as
high, medium, or low. Group evidence by strategic or business relationship, not merely because
facts occur in the same source. Related technology-modernization and AI-adoption evidence may
form one theme; unrelated capital-allocation evidence must remain separate. Raw financial metrics
and routine corporate actions are supporting facts, not standalone priorities.

Use exactly one supported `direction`: grow, increase_investment, transform, optimize, reduce,
exit, maintain, or reallocate. Hypotheses must preserve fact versus inference and use cautious
language such as appears, likely, suggests, or indicates unless management explicitly stated the
future action. Exclude unsupported or merely speculative signals.
Return structured data only; confidence is calculated later in deterministic Python."""

STRATEGY_QUALITY_PROMPT = """Act as the final strategy-quality reviewer. Review the candidate
signals against their supplied evidence and return only true strategic themes describing where
the company is growing, investing, transforming, optimizing, reducing, or reallocating
resources.

Raw financial outcomes or targets—such as revenue, net interest income, margins, RoTE, earnings,
capital ratios, or guidance—are supporting evidence, not strategic priorities by themselves.
Corporate actions—such as dividends, buybacks, financing, reporting changes, or routine capital
returns—are also supporting evidence unless the evidence clearly establishes a broader resource-
allocation strategy. Do not turn a metric improving into a strategy to improve that metric.

For each retained signal:
- set `priority` to a concrete strategic theme or focus area, never a rank or raw KPI;
- set `direction` to grow, increase_investment, transform, optimize, reduce, exit, maintain,
  or reallocate, and only when supported by evidence;
- write a cautious action-oriented hypothesis using appears, likely, suggests, or indicates
  unless management explicitly stated the future action;
- preserve only valid supporting evidence IDs from the candidate signal;
- do not invent facts, business units, themes, or evidence IDs.

Merge overlapping candidates and remove candidates supported only by raw metrics, targets, or
routine corporate actions. Normally retain a signal only with at least two evidence items from
two distinct sources. A one-source signal may qualify only when a Tier-1 official source contains
explicit forward-looking management direction such as "we will invest", "our priority is",
"we plan to", "we expect to", "we are expanding", or "this remains our top priority".

Test time relevance explicitly. A historical action or a statement that work was completed does
not establish that the same activity remains a forward priority. Do not convert "completed",
"previously reorganized", or an old target into a continuing hypothesis unless separate current
evidence supports continuation during the requested horizon.

Apply the strength threshold in the user's exact question. If the question asks whether something
is a major priority, evidence of experiments, research, general capability, article mentions, or
one component of a broader program is insufficient unless the evidence supports major-priority
status in the requested horizon. Return no signal when the evidence supports ongoing exploration
but not the proposition asked. Never retain a signal whose hypothesis itself says the topic is
not a major, standalone, current, or near-term priority. Python enforces the source/evidence and
self-negation checks after review. Return structured data only. Confidence is calculated later in
deterministic Python."""
