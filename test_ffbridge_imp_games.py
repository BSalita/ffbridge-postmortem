"""FFBridge sends IMPs in the field of the percentages: a game scored in IMPs has none."""
import json
import pathlib
import unittest
from unittest.mock import patch

import duckdb
import polars as pl

import ffbridge_player_game_service as games
import ffbridge_postmortem_create as create
import ffbridge_postmortem_service as service
import ffbridge_streamlit
import test_ffbridge_archive_keeps_clubs as archive_tests


def _scored(first: int, ns: list, ew: list) -> pl.DataFrame:
    return archive_tests._club(first, boards=len(ns)).with_columns(
        Pct_NS=pl.Series(ns), Pct_EW=pl.Series(ew), MP_NS=pl.Series(ns) * 2, Declarer_Pct=pl.Series(ns)
    )


class ImpGameTests(unittest.TestCase):
    setUp = archive_tests.ArchiveKeepsClubsTests.setUp
    _archive = archive_tests.ArchiveKeepsClubsTests._archive

    def test_a_report_of_an_imp_game_has_no_percentages(self):
        self._archive(_scored(10, [0.07, -0.02, 0.0], [-0.07, 0.02, 0.0]))
        frame, meta = service.load_postmortem("10", "100")
        for column in ("Pct_NS", "Pct_EW", "MP_NS", "Declarer_Pct"):
            self.assertEqual(frame[column].to_list(), [None] * 3, column)
        self.assertEqual(frame["Tricks"].to_list(), [9, 9, 9])
        answer = service.run_sql(frame, "SELECT AVG(Pct_NS) AS average, COUNT(*) AS boards FROM self", meta)
        self.assertEqual(answer["rows"], [{"average": None, "boards": 3}])
        self.assertIn("scored in IMPs", answer["score_warning"])
        rows = service.board_results(frame, meta, columns=["Board", "Pct_NS"])["rows"]
        self.assertEqual([row["Pct_NS"] for row in rows], [None] * 3)

    def test_percentages_stay(self):
        self._archive(_scored(10, [0.55, 0.0], [0.45, 1.0]))
        frame, meta = service.load_postmortem("10", "100")
        self.assertEqual((frame["Pct_NS"].to_list(), frame["Pct_EW"].to_list()), ([0.55, 0.0], [0.45, 1.0]))
        self.assertIsNone(meta["imp_notice"])
        self.assertNotIn("score_warning", service.run_sql(frame, "SELECT 1 AS one FROM self", meta))

    def test_results_that_are_not_published_are_no_imps(self):
        frame = _scored(10, [0.0, 0.0], [0.0, 0.0])
        self.assertTrue(create.without_imp_percentages(frame).equals(frame))

    def test_each_game_of_a_table_is_judged_by_itself(self):
        both = pl.concat([
            _scored(10, [0.07, -0.02], [-0.07, 0.02]).with_columns(session_id=pl.lit("1")),
            _scored(20, [0.6, 0.3], [0.4, 0.7]).with_columns(session_id=pl.lit("2")),
        ])
        self.assertEqual(create.without_imp_percentages(both)["Pct_NS"].to_list(), [None, None, 0.6, 0.3])

    def test_the_page_says_it_in_both_languages(self):
        frame = create.without_imp_percentages(_scored(10, [0.07, -0.02], [-0.07, 0.02]))
        key, text = ffbridge_streamlit._percentages_notice(frame)
        self.assertEqual(key, "imp_scored")
        favorites = json.loads(pathlib.Path("default.favorites.json").read_text(encoding="utf-8"))
        texts = [value for value in _values(favorites, key)]
        self.assertEqual(len(texts), 2)
        self.assertIn(text, texts)

    def test_no_place_is_named_without_percentages(self):
        favorites = json.loads(pathlib.Path("default.favorites.json").read_text(encoding="utf-8"))
        sql = next(text for text in _values(favorites, "sql") if "Worst board scored 50%" in text)
        frame = pl.DataFrame({
            "Board": [1, 2, 1, 2], "section_name": ["A"] * 4, "Pair_Number_NS": ["1", "1", "2", "2"],
            "Pair_Names_NS": ["We", "We", "They", "They"], "Boards_We_Played": [True, True, False, False],
            "Pct_NS": [0.07, -0.02, -0.07, 0.02], "Pct_EW": [-0.07, 0.02, 0.07, -0.02],
        })
        for boards, rows in ((frame.with_columns(pl.col("Pct_NS", "Pct_EW") + 0.5), 4), (create.without_imp_percentages(frame), 0)):
            with duckdb.connect() as con:
                con.register("self", boards.to_arrow())
                self.assertEqual(len(con.execute(sql.replace("{Pair_Direction}", "NS")).fetchall()), rows)

    def test_the_game_summary_names_imps(self):
        def person(number):
            return {"id": number, "migrationId": number + 100, "ffbId": number + 200,
                    "firstName": f"Player{number}", "lastName": "TEST"}

        ranking = {
            "rank": 2, "theoreticalRank": 3, "sessionScore": -20.0, "simultaneousId": 5800001,
            "orientation": "NS", "section": "A", "tableNumber": 1,
            "team": {"id": 7, "player1": person(1), "player2": person(2)},
        }
        candidate = {"session_id": "100", "date": "2026-08-28", "club_code": "5800001"}
        for scoring, end, percentage, imps in (("imp", "-20,00 IMP", None, -20.0), ("percent", "-20,00 %", -20.0, None)):
            session = {"rankingScoringType": scoring, "groupSessions": []}
            with (
                patch.object(games.create.mlBridgeFFLib, "get_session_ranking", return_value=[ranking]),
                patch.object(games.create.mlBridgeFFLib, "lancelot_get", return_value=session),
            ):
                game = games._game(candidate, ranking, create.ResolvedPlayer("1", "201", "Player1 TEST", "101"))
            self.assertTrue(game["summary"].endswith(end), game["summary"])
            self.assertEqual((game["percentage"], game["imps"]), (percentage, imps))


def _values(node, key):
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                yield value
            yield from _values(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _values(value, key)


if __name__ == "__main__":
    unittest.main()
