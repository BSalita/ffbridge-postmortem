"""Audit 2026-12-03 F2: by club with no date, the latest session that has a built postmortem."""

import datetime
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

import ffbridge_session_predictions as sp


class ClubSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "results.parquet"
        pl.DataFrame({
            "tournament_id": [300, 200, 100],
            "date": [datetime.date(2026, 12, 2), datetime.date(2026, 11, 25), datetime.date(2026, 11, 18)],
            "club_code": ["5801085"] * 3,
            "club_name": ["Club Exemple"] * 3,
            "tournament_name": ["Mardi"] * 3,
        }).write_parquet(path)
        self.patch = patch.object(sp, "_elo_results_path", return_value=path)
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()
        self.tmp.cleanup()

    def test_latest_session_with_a_postmortem(self) -> None:
        found = sp.resolve_club_session("5801085", available={"200", "100"})
        self.assertEqual(found["session_id"], "200")
        self.assertTrue(found["latest_with_postmortem"])
        self.assertEqual(found["newer_sessions_without_postmortem"], 1)

    def test_none_built_says_what_to_do(self) -> None:
        with self.assertRaises(FileNotFoundError) as caught:
            sp.resolve_club_session("5801085", available={"999"})
        self.assertIn("ffbridge_postmortem_generate", str(caught.exception))

    def test_without_available_the_latest_as_before(self) -> None:
        self.assertEqual(sp.resolve_club_session("5801085")["session_id"], "300")
        self.assertEqual(sp.resolve_club_session("5801085", "2026-11-18")["session_id"], "100")


if __name__ == "__main__":
    unittest.main()
