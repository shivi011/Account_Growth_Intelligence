from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from hiring_agent import load_jobs, repair_text, run_hiring_agent


HEADERS = [
    "company", "source_job_id", "title", "role_family", "city", "state",
    "country", "workplace_type", "employment_type", "first_seen_at",
    "source_posted_at", "posting_url",
]


class HiringAgentTests(unittest.TestCase):
    def write_csv(self, path: Path) -> None:
        rows = [
            ["BARCLAYS", "B1", "Director of AI Platform", "Technology", "New York", "NY", "US", "hybrid", "Full time", "2026-08-01", "2026-07-30", "https://example.com/B1"],
            ["BARCLAYS", "B2", "Senior Data Engineer", "Technology", "New York", "NY", "US", "hybrid", "Full time", "2026-08-02", "2026-08-01", "https://example.com/B2"],
            ["OTHER", "O1", "Risk Analyst", "Risk", "Boston", "MA", "US", "onsite", "Full time", "2026-08-02", "2026-08-01", "https://example.com/O1"],
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            writer.writerows(rows)

    def test_filters_company_and_builds_offline_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "jobs.csv"
            self.write_csv(path)
            result = run_hiring_agent(
                company="Barclays",
                input_paths=[path],
                cache_dir=root / "cache",
                skip_url_enrichment=True,
                use_llm=False,
            )
        self.assertEqual(result.total_input_jobs, 2)
        self.assertEqual(result.unique_jobs, 2)
        self.assertTrue(result.hiring_signals)
        self.assertTrue(all(item.company_id == "BARCLAYS" for item in result.evidence))
        self.assertTrue(all(signal.direction == "concentration" for signal in result.hiring_signals))

    def test_deduplicates_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.csv"
            self.write_csv(path)
            jobs, _ = load_jobs([path, path], "BARCLAYS")
        self.assertEqual(len(jobs), 2)

    def test_does_not_claim_growth_from_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "jobs.csv"
            self.write_csv(path)
            result = run_hiring_agent(
                company="BARCLAYS",
                input_paths=[path],
                cache_dir=root / "cache",
                skip_url_enrichment=True,
                use_llm=False,
            )
        self.assertNotIn("growth", {signal.direction for signal in result.hiring_signals})
        self.assertTrue(any("active-job snapshot" in warning for warning in result.warnings))

    def test_repairs_common_mojibake(self):
        self.assertEqual(repair_text("Director â€“ Compliance"), "Director – Compliance")


if __name__ == "__main__":
    unittest.main()
