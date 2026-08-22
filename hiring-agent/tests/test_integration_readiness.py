from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

AGENT_DIR = Path(__file__).resolve().parents[1]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from hiring_agent import (
    CompanyContext,
    FetchResult,
    HiringAgentOutput,
    HiringAgentRequest,
    JobPageParser,
    JobClassification,
    JobClassificationBatch,
    load_jobs_detailed,
    run_hiring_agent_request,
    validate_fetched_company,
)


HEADERS = [
    "company", "source_job_id", "title", "role_family", "city", "state",
    "country", "workplace_type", "employment_type", "first_seen_at",
    "source_posted_at", "posting_url",
]


class FakeFetcher:
    def fetch(self, job):
        return FetchResult(
            status="completed",
            source_url=job.posting_url,
            final_url=job.posting_url,
            http_status=200,
            text="A sufficiently long job description for testing data, cloud, and Python skills. " * 3,
            structured_data={"title": job.title, "datePosted": "2026-08-01"},
        )


class FakeResponses:
    def parse(self, **kwargs):
        return SimpleNamespace(
            output_parsed=JobClassificationBatch(
                classifications=[
                    JobClassification(
                        source_job_id="INVENTED",
                        capability="AI",
                        confidence=1.0,
                    )
                ]
            )
        )


class FakeClient:
    responses = FakeResponses()


class IntegrationReadinessTests(unittest.TestCase):
    def context(self) -> CompanyContext:
        return CompanyContext(
            company_id="BARCLAYS",
            canonical_name="Barclays PLC",
            aliases=["BARCLAYS", "Barclays"],
            allowed_subsidiaries=["Barclays Bank"],
            excluded_entities=["JPMorgan"],
        )

    def write_csv(self, path: Path, rows: list[list[str]], headers=HEADERS) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)

    def rows(self) -> list[list[str]]:
        return [
            ["Barclays", "B1", "Director of AI", "Technology", "New York", "NY", "US", "hybrid", "Full time", "2026-08-01", "2026-08-01", "https://example.com/B1"],
            ["Barclays Bank", "B2", "Cloud Engineer", "Technology", "London", "", "UK", "hybrid", "Full time", "2026-08-02", "2026-08-02", "https://example.com/B2"],
            ["JPMorgan", "J1", "Data Engineer", "Technology", "New York", "NY", "US", "hybrid", "Full time", "2026-08-02", "2026-08-02", "https://example.com/J1"],
        ]

    def test_company_aliases_and_subsidiaries_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.csv"
            self.write_csv(path, self.rows())
            jobs, diagnostics = load_jobs_detailed([path], self.context())
        self.assertEqual({job.source_job_id for job in jobs}, {"B1", "B2"})
        self.assertEqual(diagnostics.other_company_rows, 1)

    def test_missing_required_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.csv"
            self.write_csv(path, [["Barclays", "B1", "AI Engineer"]], headers=["company", "source_job_id", "title"])
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_jobs_detailed([path], self.context())

    def test_summary_output_omits_full_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "jobs.csv"
            self.write_csv(path, self.rows())
            request = HiringAgentRequest(
                company_context=self.context(),
                input_files=[path],
                cache_directory=root / "cache",
                use_llm=False,
                output_level="summary",
            )
            result = run_hiring_agent_request(request, fetcher=FakeFetcher())
        self.assertEqual(result.schema_version, "1.0")
        self.assertEqual(result.jobs, [])
        self.assertEqual(result.enriched_jobs, 2)
        self.assertTrue(result.evidence)

    def test_full_output_keeps_jobs_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "jobs.csv"
            self.write_csv(path, self.rows()[:1])
            request = HiringAgentRequest(
                company_context=self.context(),
                input_files=[path],
                cache_directory=root / "cache",
                use_llm=False,
                output_level="full",
            )
            result = run_hiring_agent_request(request, fetcher=FakeFetcher())
        self.assertEqual(len(result.jobs), 1)
        self.assertEqual(result.jobs[0].classification_source, "heuristic")
        self.assertEqual(result.evidence[0].source_job_id, result.jobs[0].source_job_id)

    def test_historical_snapshot_enables_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / "current.csv"
            historical = root / "historical.csv"
            current_rows = self.rows()[:2]
            historical_rows = [current_rows[0]]
            self.write_csv(current, current_rows)
            self.write_csv(historical, historical_rows)
            request = HiringAgentRequest(
                company_context=self.context(),
                input_files=[current],
                historical_input_files=[historical],
                cache_directory=root / "cache",
                enrich_urls=False,
                use_llm=False,
            )
            result = run_hiring_agent_request(request)
        self.assertTrue(all(signal.previous_job_count is not None for signal in result.hiring_signals))
        self.assertTrue({signal.direction for signal in result.hiring_signals} <= {"growth", "decline", "stable"})

    def test_jobposting_json_ld_is_extracted(self):
        parser = JobPageParser()
        parser.feed(
            '<html><script type="application/ld+json">'
            '{"@type":"JobPosting","title":"AI Engineer","datePosted":"2026-08-01",'
            '"description":"Build AI systems"}</script><body>Visible page</body></html>'
        )
        data = parser.job_posting()
        self.assertEqual(data["title"], "AI Engineer")
        self.assertEqual(data["datePosted"], "2026-08-01")

    def test_explicit_other_company_page_is_rejected(self):
        fetched = {
            "B1": FetchResult(
                status="completed",
                source_url="https://example.com/B1",
                text="Job description",
                structured_data={"hiringOrganization": {"name": "JPMorgan"}},
            )
        }
        warnings = validate_fetched_company(fetched, self.context())
        self.assertEqual(fetched["B1"].status, "failed")
        self.assertIsNone(fetched["B1"].text)
        self.assertTrue(warnings)

    def test_invented_llm_job_id_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "jobs.csv"
            self.write_csv(path, self.rows()[:1])
            request = HiringAgentRequest(
                company_context=self.context(),
                input_files=[path],
                cache_directory=root / "cache",
                use_llm=True,
                llm_retries=0,
                output_level="full",
            )
            result = run_hiring_agent_request(
                request, client=FakeClient(), fetcher=FakeFetcher()
            )
        self.assertEqual(result.jobs[0].classification_source, "heuristic")
        self.assertTrue(any("omitted" in warning for warning in result.warnings))

    def test_unknown_supporting_job_id_fails_output_validation(self):
        payload = {
            "schema_version": "1.0",
            "company_id": "BARCLAYS",
            "company_name": "Barclays PLC",
            "generated_at": "2026-08-21T00:00:00+00:00",
            "output_level": "summary",
            "source_files": [],
            "diagnostics": {},
            "total_input_jobs": 0,
            "unique_jobs": 0,
            "enriched_jobs": 0,
            "failed_enrichments": 0,
            "hiring_signals": [{
                "company_id": "BARCLAYS", "capability": "Data and AI",
                "direction": "concentration", "strength": 0.5, "job_count": 1,
                "senior_role_count": 0, "supporting_job_ids": ["UNKNOWN"],
                "evidence_date": "2026-08-21", "analysis_period": "snapshot",
                "confidence": 0.5, "confidence_breakdown": {},
            }],
            "evidence": [],
            "jobs": [],
            "warnings": [],
        }
        with self.assertRaisesRegex(ValidationError, "unknown job IDs"):
            HiringAgentOutput.model_validate(payload)


if __name__ == "__main__":
    unittest.main()
