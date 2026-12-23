"""Opening a game must never hide the clubs that its archived copy already has."""
import os
import pathlib
import tempfile
import time
import unittest
from datetime import date
from unittest.mock import patch

import polars as pl

import ffbridge_postmortem_archive as archive
import ffbridge_postmortem_create as create
import ffbridge_postmortem_group_job as group_job
import ffbridge_postmortem_normalized as normalized
import ffbridge_postmortem_service as service

ENTRY = {"session_id": "100", "date": "2026-08-28", "series_id": "5"}


def _club(first: int, boards: int = 2, pct: float = 0.6, contract: str = "3NT") -> pl.DataFrame:
    """One club: pairs (first, first+1) and (first+2, first+3) meet on every board."""
    return pl.DataFrame(
        {
            "Date": [date(2026, 8, 28)] * boards,
            "Pair_Direction": ["NS"] * boards,
            "Section_Name": ["A"] * boards,
            "Board": list(range(1, boards + 1)),
            "Contract": [contract] * boards,
            "Declarer_Direction": ["N"] * boards,
            "Tricks": [9] * boards,
            "DD_Tricks": [9] * boards,
            "Pct_NS": [pct] * boards,
            "Pct_EW": [1 - pct] * boards,
            "MP_NS": [2 * pct] * boards,
            "Declarer_Pct": [pct] * boards,
            "DD_Lead_Cost": pl.Series([0] * boards, dtype=pl.UInt8),
            "SD_Lead_Cost": pl.Series([0.0] * boards, dtype=pl.Float32),
            "SC_Guess_Declarer": pl.Series([0.0] * boards, dtype=pl.Float32),
            **{f"Player_ID_{seat}": [str(first + i)] * boards for i, seat in enumerate("NSEW")},
            **{f"Player_Name_{seat}": [f"Player {first + i}"] * boards for i, seat in enumerate("NSEW")},
        }
    )


class ArchiveKeepsClubsTests(unittest.TestCase):
    """Club 10 (players 10 to 13) has two boards, club 20 (players 20 to 23) three."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.cache, self.flat, self.production = root / "cache", root / "flat", root / "hierarchical"
        self.cache.mkdir()
        both = pl.concat([_club(10), _club(20, boards=3)])
        archive.archive_session(both, "099", archive_dir=root / "seed-archive")
        normalized.build_normalized_subset(root / "seed-archive", root / "seed")
        normalized.initialize_hierarchical_layout(self.production, root / "seed" / "metadata.json")
        for patcher in (
            patch.object(service, "HIERARCHICAL_DIR", self.production),
            patch.object(service, "CACHE_DIR", self.cache),
            patch.object(archive, "DEFAULT_ARCHIVE_DIR", self.flat),
            patch.object(create.postmortem_normalized, "resolve_hierarchical_dir", return_value=self.production),
            patch.object(create, "initialize_generate_jobs"),
            patch.object(create, "_active_job_for_player", return_value=None),
            patch.object(create, "ensure_lancelot_auth", side_effect=AssertionError("no sign-in needed")),
            patch.object(
                create, "resolve_player",
                side_effect=lambda player, **_: create.ResolvedPlayer(str(player), None, str(player)),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _archive(self, frame: pl.DataFrame, *, age: float = 0.0) -> None:
        written = normalized.write_hierarchical_session(
            frame, session_id="100", revision=f"r{time.time_ns()}", output_dir=self.production
        )
        path = self.production / "manifest.parquet"
        stamp = pl.lit(create.datetime.fromtimestamp(time.time() - age, create.timezone.utc).isoformat(timespec="seconds"))
        pl.read_parquet(path).with_columns(
            pl.when(pl.col("revision") == written["revision"]).then(stamp).otherwise("archived_at").alias("archived_at")
        ).write_parquet(path)

    def _open(self, player: str, frame: pl.DataFrame, *, age: float = 0.0) -> tuple[pl.DataFrame, dict]:
        """Build ``frame`` for the player (unless his file exists) and open the game, as the page does."""
        path = create.cache_parquet_path("100", player, self.cache)
        if not path.is_file():
            frame.write_parquet(path)
            os.utime(path, (time.time() - age,) * 2)
        create.generate_postmortems(player, session_id="100", cache_dir=self.cache, session_entry=ENTRY)
        return service.load_postmortem(player, "100")

    def _newest_rows(self) -> int:
        return normalized.latest_hierarchical_manifest(self.production)["result_rows"][0]

    def test_opening_a_game_of_many_clubs_keeps_every_club(self):
        self._archive(pl.concat([_club(10), _club(20, boards=3)]), age=3600)
        frame, meta = self._open("10", _club(10, pct=0.7))
        self.assertEqual((meta["data_source"], frame["Pct_NS"].to_list()), ("cache", [0.7, 0.7]))
        self.assertEqual(self._newest_rows(), 5)
        for player, boards in (("20", 3), ("13", 2)):
            frame, meta = service.load_postmortem(player, "100")
            self.assertEqual((meta["data_source"], int(frame["Boards_I_Played"].sum())), ("hierarchical_archive", boards))
        self.assertEqual(service.load_postmortem("20")[1]["session_id"], "100")
        self.assertEqual(service.load_session_for_predictions("100")[0].height, 5)

    def test_another_club_with_more_boards_does_not_replace_the_first(self):
        self._archive(_club(10), age=3600)
        frame, meta = self._open("20", _club(20, boards=3))
        self.assertEqual((meta["data_source"], int(frame["Boards_I_Played"].sum())), ("cache", 3))
        self.assertEqual(int(service.load_postmortem("10", "100")[0]["Boards_I_Played"].sum()), 2)

    def test_a_player_whose_club_is_missing_opens_his_own_older_file(self):
        """A game that was cut before this rule existed."""
        self._archive(_club(20, boards=3), age=600)
        for _ in range(2):
            frame, meta = self._open("10", _club(10), age=7200)
            self.assertEqual((meta["data_source"], int(frame["Boards_I_Played"].sum())), ("cache", 2))
            self.assertEqual(int(service.load_postmortem("20", "100")[0]["Boards_I_Played"].sum()), 3)
        with patch.object(service, "_newest_hierarchical_session", return_value=("099", "2026-08-01")):
            self.assertEqual(service._newer_unarchived_game("10", "2026-08-01"), "100")

    def test_an_old_file_does_not_cover_newer_results(self):
        self._archive(_club(10, contract="4S", pct=0.4), age=600)
        frame, meta = self._open("10", _club(10), age=7200)
        self.assertEqual((meta["data_source"], frame["Contract"].to_list()), ("hierarchical_archive", ["4S", "4S"]))

    def test_a_new_build_of_the_whole_game_replaces_the_archived_copy(self):
        self._archive(_club(10), age=600)
        self._open("10", _club(10, contract="4S"))
        frame, _ = service.load_postmortem("12", "100")
        self.assertEqual(frame["Contract"].to_list(), ["4S", "4S"])

    def _report(self, limit: int = 10) -> tuple[bool, list]:
        statements = [{"id": "a", "title": "a", "sql": "SELECT Pct_NS FROM self WHERE Boards_I_Played"}]
        job = group_job.start_run_group("10", "100", "Summarize", statements, limit=limit, cache_dir=self.cache)
        deadline = time.time() + 20
        while group_job.run_group_status(job["job_id"])["status"] != "done":
            self.assertLess(time.time(), deadline)
            time.sleep(0.02)
        rows = group_job.run_group_result(job["job_id"])["sections"][0]["rows"]
        return job["cached"], [row["Pct_NS"] for row in rows]

    def test_a_finished_report_is_not_reused_for_newer_results(self):
        self._archive(_club(10, pct=0.5), age=3600)
        self.assertEqual(self._report(), (False, [0.5, 0.5]))
        self.assertEqual(self._report(), (True, [0.5, 0.5]))
        self.assertEqual(self._report(limit=1), (False, [0.5]))
        self._archive(_club(10, pct=0.6), age=600)
        self.assertEqual(self._report(), (False, [0.6, 0.6]))
        _club(10, pct=0.7).write_parquet(create.cache_parquet_path("100", "10", self.cache))
        self.assertEqual(self._report(), (False, [0.7, 0.7]))

    def test_the_flat_archive_keeps_the_fuller_copy_too(self):
        with (
            patch.object(create.postmortem_normalized, "resolve_hierarchical_dir", return_value=None),
            patch.object(service, "HIERARCHICAL_DIR", None),
        ):
            archive.archive_session(pl.concat([_club(10), _club(20, boards=3)]), "100", archive_dir=self.flat)
            self._open("10", _club(10))
            self.assertEqual(archive.latest_manifest(self.flat)["row_count"].to_list(), [5])


if __name__ == "__main__":
    unittest.main()
