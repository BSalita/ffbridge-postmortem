"""Tests for ffbridge_deal_check: flags clubs whose results don't fit the deals."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import polars as pl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import ffbridge_deal_check as deal_check  # noqa: E402


def _club(prefix: str, tables: int, boards: int, off_by: dict[int, int] | None = None,
          every_board_off: int = 0) -> list[dict]:
    """A Mitchell club: NS pair i meets EW pair (i + board) % tables.

    Results sit 0-1 tricks from DD, plus ``every_board_off`` everywhere and
    ``off_by[board]`` on chosen boards.
    """
    rows = []
    for board in range(1, boards + 1):
        for table in range(tables):
            ew = (table + board) % tables
            off = every_board_off + (off_by or {}).get(board, 0) + (table + board) % 2
            rows.append(
                {
                    "Board": board,
                    "Section_Name": "A",
                    "Player_ID_N": f"{prefix}n{table}",
                    "Player_ID_S": f"{prefix}s{table}",
                    "Player_ID_E": f"{prefix}e{ew}",
                    "Player_ID_W": f"{prefix}w{ew}",
                    "DD_Tricks": 7,
                    "Tricks": min(13, 7 + off),
                }
            )
    return rows


class DealMismatchTests(unittest.TestCase):
    def test_flags_whole_club_and_single_board(self) -> None:
        frame = pl.DataFrame(
            _club("good", 5, 8)
            + _club("bad", 5, 8, every_board_off=4)
            + _club("shift", 5, 8, off_by={3: 5})
        )
        flagged = deal_check.add_deal_mismatch(frame)
        by_club = flagged.with_columns(
            pl.col("Player_ID_N").str.extract(r"^([a-z]+?)[nsew]\d+$").alias("club")
        )
        good = by_club.filter(pl.col("club") == "good")
        bad = by_club.filter(pl.col("club") == "bad")
        shift = by_club.filter(pl.col("club") == "shift")
        self.assertFalse(good["Deal_Mismatch"].any())
        self.assertTrue(bad["Deal_Mismatch"].all())
        self.assertEqual(
            sorted(shift.filter(pl.col("Deal_Mismatch"))["Board"].unique().to_list()), [3]
        )
        self.assertEqual(flagged.height, frame.height)
        self.assertEqual(flagged["Deal_Mismatch"].dtype, pl.Boolean)
        self.assertEqual(flagged["Deal_Mismatch"].null_count(), 0)

    def test_clubs_are_separate_groups(self) -> None:
        frame = pl.DataFrame(_club("one", 4, 4) + _club("two", 4, 4))
        groups = frame.with_columns(deal_check.club_ids(frame))
        self.assertEqual(groups["_club"].n_unique(), 2)
        per_prefix = groups.group_by(pl.col("Player_ID_N").str.slice(0, 3)).agg(
            pl.col("_club").n_unique()
        )
        self.assertTrue((per_prefix["_club"] == 1).all())

    def test_rows_without_player_ids_are_never_flagged(self) -> None:
        rows = _club("bad", 4, 6, every_board_off=5)
        for row in rows:
            row["Player_ID_N"] = None
            row["Player_ID_E"] = None
        flagged = deal_check.add_deal_mismatch(pl.DataFrame(rows))
        self.assertFalse(flagged["Deal_Mismatch"].any())

    def test_passed_out_rows_take_their_club_flag(self) -> None:
        rows = _club("bad", 4, 6, every_board_off=5)
        rows[0]["Tricks"] = None
        flagged = deal_check.add_deal_mismatch(pl.DataFrame(rows))
        self.assertTrue(flagged["Deal_Mismatch"].all())

    def test_missing_columns_fail(self) -> None:
        frame = pl.DataFrame(_club("good", 3, 2)).drop("DD_Tricks")
        with self.assertRaises(ValueError):
            deal_check.add_deal_mismatch(frame)

    def test_ensure_keeps_an_existing_column(self) -> None:
        frame = pl.DataFrame(_club("bad", 4, 6, every_board_off=5)).with_columns(
            pl.lit(False).alias("Deal_Mismatch")
        )
        self.assertFalse(deal_check.ensure_deal_mismatch(frame)["Deal_Mismatch"].any())
        self.assertTrue(deal_check.add_deal_mismatch(frame)["Deal_Mismatch"].all())

    def test_notice_counts_only_the_players_boards(self) -> None:
        frame = deal_check.add_deal_mismatch(
            pl.DataFrame(_club("good", 4, 6) + _club("shift", 4, 6, off_by={2: 5}))
        )
        mine = frame.with_columns(
            (pl.col("Player_ID_N") == "goodn0").alias("Boards_I_Played")
        )
        self.assertIsNone(deal_check.deal_mismatch_notice(mine))
        theirs = frame.with_columns(
            (pl.col("Player_ID_N") == "shiftn0").alias("Boards_I_Played")
        )
        self.assertIn("1 of your 6 boards", deal_check.deal_mismatch_notice(theirs))


def _session(rows: list[dict]) -> pl.DataFrame:
    from datetime import date

    return pl.DataFrame(rows).with_columns(
        pl.lit(date(2026, 10, 13)).alias("Date"),
        pl.lit("NS").alias("Pair_Direction"),
        pl.lit("3N").alias("Contract"),
        pl.lit("N").alias("Declarer_Direction"),
        pl.lit(0.5).alias("Pct_NS"),
    )


class ArchiveMigrationTests(unittest.TestCase):
    def _production(self, tmp: str) -> pathlib.Path:
        import ffbridge_postmortem_archive as archive
        import ffbridge_postmortem_normalized as normalized

        root = pathlib.Path(tmp) / "archive"
        seed = pathlib.Path(tmp) / "seed"
        production = pathlib.Path(tmp) / "hierarchical"
        sessions = {
            "100": _session(_club("good", 4, 4) + _club("bad", 4, 4, every_board_off=5)),
            "200": _session(_club("good", 4, 4)),
        }
        records = {
            sid: archive.archive_session(frame, sid, archive_dir=root)
            for sid, frame in sessions.items()
        }
        normalized.build_normalized_subset(root, seed)
        normalized.initialize_hierarchical_layout(production, seed / "metadata.json")
        for sid, frame in sessions.items():
            normalized.write_hierarchical_session(
                frame, session_id=sid, revision=records[sid]["revision"], output_dir=production
            )
        return production

    def test_migration_adds_the_flag_then_does_nothing(self) -> None:
        import ffbridge_postmortem_normalized as normalized

        with tempfile.TemporaryDirectory() as tmp:
            production = self._production(tmp)
            before = normalized.latest_hierarchical_manifest(production)
            self.assertNotIn(
                "Deal_Mismatch",
                pl.read_parquet_schema(production / before["results_path"][0]),
            )
            summary = normalized.add_deal_mismatch_to_archive(production)
            self.assertEqual(summary["new_revisions"], 2)
            self.assertEqual(summary["flagged_results"], 16)
            self.assertTrue(summary["mapping_added"])
            report = normalized.normalized_player_report(
                production,
                session_id="100",
                player_ids=[],
                columns=["Board", "Player_ID_N", "Deal_Mismatch"],
                only_player_rows=False,
            )
            flagged = report.filter(pl.col("Deal_Mismatch"))["Player_ID_N"]
            self.assertEqual(flagged.len(), 16)
            self.assertTrue(flagged.str.starts_with("bad").all())
            again = normalized.add_deal_mismatch_to_archive(production)
            self.assertEqual(again["new_revisions"], 0)
            self.assertFalse(again["mapping_added"])

    def test_writes_after_migration_store_the_flag(self) -> None:
        import ffbridge_postmortem_normalized as normalized

        with tempfile.TemporaryDirectory() as tmp:
            production = self._production(tmp)
            normalized.add_deal_mismatch_to_archive(production)
            written = normalized.write_hierarchical_session(
                _session(_club("bad", 4, 4, every_board_off=5)),
                session_id="300",
                revision="r300",
                output_dir=production,
            )
            stored = pl.read_parquet(written["results_path"])
            self.assertEqual(stored.schema["Deal_Mismatch"], pl.Boolean)
            self.assertTrue(stored["Deal_Mismatch"].all())


class CachedFrameTests(unittest.TestCase):
    def test_old_cache_gains_the_flag_once(self) -> None:
        import ffbridge_postmortem_create as create

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "df-1-2.parquet"
            pl.DataFrame(_club("bad", 4, 6, every_board_off=5)).write_parquet(path)
            frame = create.read_cached_frame(path)
            self.assertTrue(frame["Deal_Mismatch"].all())
            self.assertIn("Deal_Mismatch", pl.read_parquet_schema(path))


if __name__ == "__main__":
    unittest.main()
