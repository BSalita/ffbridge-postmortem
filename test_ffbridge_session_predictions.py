import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import polars as pl

import ffbridge_session_predictions as predictions


class ProvenanceTests(unittest.TestCase):
    def test_reports_newest_checkpoint_and_history_build_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            stamps = {
                "ffbridge_club_predicted_declarer_direction_torch_model.pth": 1_760_900_000,
                "ffbridge_club_predicted_contract_torch_model.pth": 1_760_920_000,
                predictions.PLAYER_HISTORY_NAME: 1_760_890_000,
            }
            for name, stamp in stamps.items():
                (directory / name).write_bytes(b"x")
                os.utime(directory / name, (stamp, stamp))
            with patch.object(predictions, "_elo_results_path", return_value=None):
                provenance = predictions.prediction_provenance(directory)
        self.assertEqual(provenance["model_version"], "2025-10-20T00:26:40+00:00")
        self.assertEqual(
            provenance["models_built_at"],
            {
                "Declarer_Direction": "2025-10-19T18:53:20+00:00",
                "Contract": "2025-10-20T00:26:40+00:00",
                "Pct_NS": None,
            },
        )
        self.assertEqual(provenance["player_history_built_at"], "2025-10-19T16:06:40+00:00")
        self.assertIsNone(provenance["pair_history_built_at"])
        self.assertIsNone(provenance["elo_results_built_at"])
        self.assertEqual(provenance["contract_selection"], "bucket_then_contract")
        self.assertEqual(provenance["declarer_weight"], 1.0)


class SpreadAndConfidenceTests(unittest.TestCase):
    def test_spread_shrinks_with_boards_and_stays_inside_0_100(self):
        spread = predictions._prediction_spread(58.04, 24, 281)
        self.assertEqual(spread["Pct_Pred_SD"], 5.8)
        self.assertEqual(spread["Pct_Pred_Low"], 46.67)
        self.assertEqual(spread["Pct_Pred_High"], 69.41)
        self.assertFalse(spread["Low_Confidence"])
        edge = predictions._prediction_spread(99.0, 8, 19)
        self.assertEqual(edge["Pct_Pred_High"], 100.0)
        self.assertTrue(edge["Low_Confidence"])
        empty = predictions._prediction_spread(0.0, None, None)
        self.assertIsNone(empty["Pct_Pred_SD"])
        self.assertIsNone(empty["Low_Confidence"])

    def test_prior_sessions_count_earlier_elo_sessions_per_lancelot_id(self):
        results = pl.DataFrame(
            {
                "tournament_id": ["1", "2", "2", "3", "9"],
                "date": ["2026-10-01", "2026-10-05", "2026-10-05", "2026-10-16", "2026-10-20"],
                "player1_lancelot_id": ["246273", "246273", "77119", "246273", "246273"],
                "player2_lancelot_id": ["77119", "500", "246273", "77119", "77119"],
            }
        )
        boards = pl.DataFrame(
            {
                "Player_ID_N": ["246273"],
                "Player_ID_S": ["77119"],
                "Player_ID_E": ["500"],
                "Player_ID_W": ["999"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.results.parquet"
            results.write_parquet(path)
            with patch.object(predictions, "_elo_results_path", return_value=path):
                out = predictions._attach_prior_sessions(boards, "3")
        self.assertEqual(
            out.select(f"Prior_Sessions_{seat}" for seat in "NESW").row(0),
            (2, 1, 2, 0),
        )
        self.assertEqual(out.select("Pair_Prior_Sessions_NS", "Pair_Prior_Sessions_EW").row(0), (2, 0))

    def test_session_missing_from_elo_takes_its_day_from_the_boards(self):
        results = pl.DataFrame(
            {
                "tournament_id": ["1", "2"],
                "date": ["2026-10-01", "2026-10-25"],
                "player1_lancelot_id": ["246273", "246273"],
                "player2_lancelot_id": ["77119", "77119"],
            }
        )
        boards = pl.DataFrame(
            {
                "Date": ["2026-10-20"],
                "Player_ID_N": ["246273"],
                "Player_ID_S": ["77119"],
                "Player_ID_E": ["500"],
                "Player_ID_W": ["999"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.results.parquet"
            results.write_parquet(path)
            with patch.object(predictions, "_elo_results_path", return_value=path):
                out = predictions._attach_prior_sessions(boards, "282863")
        self.assertEqual(out["Prior_Sessions_N"][0], 1)
        self.assertEqual(out["Pair_Prior_Sessions_NS"][0], 1)

    def test_new_partnership_or_stale_ratings_are_low_confidence(self):
        self.assertTrue(predictions._prediction_spread(55.0, 24, 214, 0)["Low_Confidence"])
        self.assertFalse(predictions._prediction_spread(55.0, 24, 214, 5)["Low_Confidence"])
        self.assertTrue(predictions._prediction_spread(55.0, 24, 214, 50, 31)["Low_Confidence"])
        self.assertFalse(predictions._prediction_spread(55.0, 24, 214, 50, 30)["Low_Confidence"])

    def test_pair_takes_the_smaller_prior_count(self):
        boards = pl.DataFrame(
            {
                "Pair_Number_NS": [1, 1],
                "Player_ID_N": ["246273"] * 2,
                "Player_ID_S": ["77119"] * 2,
                "Player_Name_N": ["Robert SALITA"] * 2,
                "Player_Name_S": ["Ramendra DAS"] * 2,
                "Pct_NS_Pred": [0.6, 0.5],
                "Prior_Sessions_N": [281, 281],
                "Prior_Sessions_S": [12, 12],
            }
        )
        pair = predictions._predicted_pair_scores(boards).row(0, named=True)
        self.assertEqual(pair["Min_Prior_Sessions"], 12)
        self.assertEqual(pair["Boards"], 2)


def _ranking(*rows: tuple, club: str | None = None, table: int | None = None) -> pl.DataFrame:
    """FFBridge's ranking: (score, place, direction, section) of each pair. Its players are numbered 1 and 2, 3 and 4, ..."""
    return pl.DataFrame(
        {
            "sessionScore": [row[0] for row in rows],
            "rank": [row[1] for row in rows],
            "simultaneousId": [club] * len(rows),
            "orientation": [row[2] for row in rows],
            "section": [row[3] for row in rows],
            "tableNumber": [table] * len(rows),
            "team_player1_id": range(1, 2 * len(rows), 2),
            "team_player2_id": range(2, 2 * len(rows) + 1, 2),
        },
        schema_overrides={"simultaneousId": pl.Utf8, "tableNumber": pl.Int64},
    )


def _tables(*tables: tuple) -> pl.DataFrame:
    """One board: the North player, the East player and the predicted North-South score at each table."""
    return pl.DataFrame(
        [
            {
                "Board": 1, "section_name": "A", "Pair_Number_NS": number, "Pair_Number_EW": number, "Player_ID_N": north,
                "Player_ID_S": north + 1, "Player_ID_E": east, "Player_ID_W": east + 1, "Pct_NS_Pred": predicted,
            }
            for number, (north, east, predicted) in enumerate(tables, 1)
        ]
    )


class PlacesTests(unittest.TestCase):
    def test_a_list_for_each_direction(self):
        """The prediction is placed in the list that FFBridge's place comes from. The club place counts both directions."""
        ranking = _ranking((60.0, 1, "NS", "A"), (40.0, 2, "NS", "A"), (62.0, 1, "EW", "A"), (38.0, 2, "EW", "A"), table=1)
        ranked = predictions.ranking_rows(_tables((1, 5, 0.55), (3, 7, 0.39)), ranking)
        columns = ["Orientation", "Direction_Rank", "Direction_Pairs", "Club_Rank", "Global_Scratch_Rank", "Global_Scratch_Rank_Pred", "Rank_Diff"]
        self.assertEqual(
            ranked.select(columns).rows(),
            [("EW", 1, 2, 1, 1, 1, 0), ("NS", 1, 2, 2, 1, 1, 0), ("NS", 2, 2, 3, 2, 2, 0), ("EW", 2, 2, 4, 2, 2, 0)],
        )
        attached = predictions._broadcast_ranks(_tables((1, 5, 0.55), (3, 7, 0.39)), ranked)
        self.assertEqual(attached.select("Direction_Rank_NS", "Direction_Rank_EW", "Direction_Pairs_NS").rows(), [(1, 1, 2), (2, 2, 2)])

    def test_every_pair_of_the_club_is_counted(self):
        """FFBridge names no tables for many clubs, and two sections have the same table numbers."""
        rows = [(60.0, 1, "NS", "A"), (55.0, 2, "NS", "B"), (45.0, 3, "NS", "A"), (52.0, 4, "EW", "A"), (48.0, 5, "EW", "B")]
        rows = [(score, 1 + sum(other[0] > score for other in rows), direction, section) for score, _, direction, section in rows]
        for table in (None, 1):
            with self.subTest(table=table):
                ranked = predictions.ranking_rows(_tables((1, 7, 0.5), (3, 9, 0.5), (5, 9, 0.5)), _ranking(*rows, club="home", table=table))
                self.assertEqual(ranked["Club_Rank"].to_list(), [1, 2, 3, 4, 5])
                # 50 among the percentages of the four other pairs
                self.assertEqual(ranked["Global_Scratch_Rank_Pred"].to_list(), [3, 3, 3, 4, 4])
                self.assertEqual(ranked["Direction_Rank"].null_count(), 5)

    def test_a_club_with_more_than_a_hundred_pairs(self):
        """Only the last pair has a predicted score."""
        rows = [(70 - place / 10, place, "NS", "A") for place in range(1, 121)]
        ranked = predictions.ranking_rows(_tables((239, 1001, 0.56)), _ranking(*rows))
        self.assertEqual(ranked["Club_Rank"].to_list(), list(range(1, 121)))
        self.assertEqual(ranked["Global_Scratch_Pct_Pred"].to_list(), [None] * 119 + [56.0])

    def test_a_tie_in_the_club_is_one_that_ffbridge_counts(self):
        """Its place in the whole game tells which of two equal percentages is better."""
        ranking = _ranking((52.97, 23, "NS", "A"), (52.97, 24, "EW", "A"), (52.96, 24, "NS", "A"), club="home")
        ranked = predictions.ranking_rows(_tables((1, 3, 0.5)), ranking)
        self.assertEqual(ranked.sort("Left_Id")["Club_Rank"].to_list(), [1, 2, 2])

    def test_a_pair_that_is_listed_twice_adds_no_boards(self):
        ranking = _ranking((60.0, 1, "NS", "A"), (50.0, 2, "NS", "A"), (40.0, 3, "EW", "A"), club="home")
        ranking = ranking.with_columns(team_player1_id=pl.Series([1, 1, 5]), team_player2_id=pl.Series([2, 2, 6]))
        boards = _tables((1, 5, 0.5))
        attached = predictions._broadcast_ranks(boards, predictions.ranking_rows(boards, ranking))
        self.assertEqual((attached.height, attached["Club_Rank_NS"][0], attached["Club_Rank_EW"][0]), (1, None, 3))


def _national(*clubs: tuple) -> pl.DataFrame:
    """A national game: (club, scores of its pairs, North-South and East-West in turn). FFBridge has one list for all pairs."""
    rows = [(club, score, "NS" if place % 2 == 0 else "EW") for club, scores in clubs for place, score in enumerate(scores)]
    ordered = sorted((score for _, score, _ in rows), reverse=True)
    ranking = _ranking(*((score, 1 + ordered.index(score), direction, "A") for _, score, direction in rows), table=1)
    return ranking.with_columns(simultaneousId=pl.Series([club for club, *_ in rows]))


class OwnClubTests(unittest.TestCase):
    """A national game: two tables in the large club 11 (players 1 to 8), one in the small club 22 (9 to 12)."""

    RANKING = _national(("11", (60.0, 40.0, 55.0, 45.0)), ("22", (52.0, 48.0)))
    BOARDS = _tables((1, 3, 0.55), (5, 7, 0.50), (9, 11, 0.45))

    def _report(self, player: int | None = None, club: str | None = None, ranking: pl.DataFrame | None = RANKING) -> tuple:
        boards = self.BOARDS
        if player is not None:
            boards = boards.with_columns(Boards_I_Played=pl.any_horizontal(pl.col("^Player_ID_.$") == player))
        with (
            patch.object(predictions, "_predict_targets", side_effect=lambda frame, _: (frame, None)),
            patch.object(predictions, "_attach_prior_sessions", side_effect=lambda frame, _: frame),
            patch("mlBridge.ffbridge_prediction_features.attach_room_counts", side_effect=lambda frame, _: frame),
            patch.object(predictions, "load_ranking", return_value=(ranking, None)),
            patch.object(predictions, "_published_session_actuals", return_value=None),
        ):
            return predictions.apply_session_predictions(boards, "282793", Path("c"), club)

    def test_the_places_are_those_of_the_players_club(self):
        for player, club, places_there in ((1, "11", [1, 2, 3, 4]), (12, "22", [1, 2])):
            with self.subTest(player):
                boards, info = self._report(player)
                self.assertEqual((info["ranks"]["Club"].unique().to_list(), info["club_code"], info["warning"]), ([club], club, None))
                self.assertEqual(info["ranks"]["Club_Rank"].to_list(), places_there)
                own = boards.filter(pl.col("In_Ranked_Club"))
                self.assertEqual(own.filter(pl.col("Boards_I_Played")).height, 1)
                self.assertEqual(own.height, len(places_there) // 2)
                self.assertEqual(boards.filter(~pl.col("In_Ranked_Club"))["Club_Rank_NS"].drop_nulls().len(), 0)

    def test_the_place_in_the_whole_game_counts_all_clubs(self):
        ranks = self._report(9)[1]["ranks"]
        self.assertEqual(ranks.select("Orientation", "Club_Rank", "Global_Scratch_Rank").rows(), [("NS", 1, 3), ("EW", 2, 4)])
        # Predicted 45 and 55: behind and ahead of the other pairs' 60, 55, 52, 48, 45, 40.
        self.assertEqual(ranks["Global_Scratch_Rank_Pred"].to_list(), [4, 2])

    def test_boards_without_a_player(self):
        """The club that was asked for, or else the one with the most pairs."""
        self.assertEqual(self._report()[1]["club_code"], "11")
        self.assertEqual(self._report(club="22")[1]["club_code"], "22")
        self.assertIsNone(self._report()[1]["warning"])

    def test_a_club_that_the_ranking_does_not_name(self):
        """The table says that it is not the club asked for, or not the player's."""
        for player, club in ((None, "33"), (99, None)):
            with self.subTest(player=player, club=club):
                info = self._report(player, club)[1]
                self.assertEqual(info["club_code"], "11")
                self.assertIn("does not name the club", info["warning"])

    def test_a_player_who_is_listed_at_two_clubs(self):
        """Listed for a second time at the large club, without a table there: the opponents tell where the pair sat."""
        twice = self.RANKING.with_columns(
            team_player1_id=pl.Series([1, 3, 9, 7, 9, 11]), team_player2_id=pl.Series([2, 4, 10, 8, 10, 12]))
        self.assertEqual(self._report(9, ranking=twice)[1]["club_code"], "22")

    def test_a_game_of_one_club(self):
        """FFBridge's ranking names no club there: every table is listed, whatever club was asked for."""
        ranking = self.RANKING.with_columns(simultaneousId=pl.lit(None, dtype=pl.Utf8))
        for club in (None, "11"):
            boards, info = self._report(9, club, ranking)
            self.assertEqual((info["ranks"].height, info["club_code"], info["warning"]), (6, None, None))
            self.assertTrue(boards["In_Ranked_Club"].all())
        boards, info = self._report(9, ranking=None)  # not published
        self.assertEqual((info["ranks"].height, info["club_code"]), (6, None))
        self.assertTrue(boards["In_Ranked_Club"].all())

    def test_the_answer_is_about_the_club_asked_for(self):
        """The rankings and the boards of one club in a national game. Without a club: the boards of all clubs."""
        for ranking, club, expected, tables in (
            (self.RANKING, "22", ("22", "22"), 1), (self.RANKING, None, ("11", None), 3), (self.RANKING, "33", ("11", None), 3), (None, "22", (None, None), 3),
        ):
            with self.subTest(club=club, published=ranking is not None):
                predictions._PREDICTION_CACHE.clear()
                result = self._report(club=club, ranking=ranking)
                with patch.object(predictions, "apply_session_predictions", return_value=result):
                    answers = [predictions.prediction_payload(self.BOARDS, "282793", Path("c"), view=view, limit=10, club=club) for view in ("rankings", "boards")]
                self.assertEqual(tuple(answer.get("club_code") for answer in answers), expected)
                self.assertEqual(answers[1]["row_count"], tables)

    def test_the_table_of_the_report(self):
        """The favorite's query lists the pairs of the player's club, and all pairs of a game of one club."""
        import duckdb

        favorites = json.loads(Path(predictions.__file__).with_name("default.favorites.json").read_text(encoding="utf-8"))
        sql = favorites["SelectBoxes"]["Vetted_Prompts"]["Overall_Rankings_Predictions"]["prompts"][0]["sql"]
        self.assertTrue(predictions.sql_needs_predictions("SELECT * FROM self WHERE In_Ranked_Club"))
        for ranking, pairs in ((self.RANKING, ["A3-NS - n9 - s10", "A3-EW - e11 - w12"]), (None, None)):
            boards, _ = self._report(12, ranking=ranking)
            names = [pl.format("{}{}", pl.lit(seat.lower()), f"Player_ID_{seat}").alias(f"Player_Name_{seat}") for seat in "NESW"]
            with duckdb.connect() as con:
                con.register("self", boards.with_columns(*names, Section_Name=pl.col("section_name")))
                table = con.sql(sql).pl()
            self.assertEqual(table["Pair"].to_list(), pairs) if pairs else self.assertEqual(table.height, 6)


class RankingTests(unittest.TestCase):
    def test_club_ranks_then_global_ranks_and_actual_minus_pred_diffs(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [60.0, 40.0, 55.0, 45.0],
                "rank": [1, 4, 2, 3],
                "simultaneousId": ["club", "club", "other", "other"],
                "orientation": ["NS", "EW", "NS", "EW"],
                "section": ["A", "A", "A", "A"],
                "tableNumber": [1, 1, 2, 2],
                "team_player1_firstName": ["Ann", "Ed", "North", "East"],
                "team_player1_lastName": ["North", "East", "Two", "Two"],
                "team_player2_firstName": ["Sue", "Wes", "South", "West"],
                "team_player2_lastName": ["South", "West", "Two", "Two"],
            }
        )
        boards = pl.DataFrame(
            {
                "section_name": ["A"],
                "Pair_Number_NS": [1],
                "Pair_Number_EW": [1],
                "Player_Name_N": ["Ann North"],
                "Player_Name_S": ["Sue South"],
                "Player_Name_E": ["Ed East"],
                "Player_Name_W": ["Wes West"],
                "Pct_NS": [0.60],
                "Pct_NS_Pred": [0.50],
                "Board": [1],
                "Contract": ["3NN"],
                "Declarer": ["N"],
            }
        )
        ranked = predictions.ranking_rows(boards, ranking)
        north = ranked.filter(pl.col("Orientation") == "NS").row(0, named=True)
        east = ranked.filter(pl.col("Global_Scratch_Rank") == 4).row(0, named=True)
        self.assertEqual(north["Club_Rank"], 1)
        self.assertEqual(north["Global_Scratch_Rank"], 1)
        # Predicted 50 sits behind the other club's 55, so the predicted global rank is 2.
        self.assertEqual(north["Global_Scratch_Rank_Pred"], 2)
        self.assertEqual(north["Rank_Diff"], -1)
        self.assertAlmostEqual(north["Pct_Diff"], 10.0)
        columns = list(ranked.columns)
        self.assertEqual(columns.index("Global_Scratch_Rank") + 1, columns.index("Global_Scratch_Rank_Pred"))
        self.assertEqual(columns.index("Global_Scratch_Rank_Pred") + 1, columns.index("Rank_Diff"))
        self.assertEqual(east["Club_Rank"], 2)
        self.assertAlmostEqual(east["Global_Scratch_Pct_Pred"], 50.0)

    def test_board_rows_include_prediction_diff(self):
        boards = pl.DataFrame(
            {
                "Board": [1],
                "section_name": ["A"],
                "Pair_Number_NS": [1],
                "Pair_Number_EW": [1],
                "Player_Name_N": ["Ann"],
                "Player_Name_S": ["Sue"],
                "Player_Name_E": ["Ed"],
                "Player_Name_W": ["Wes"],
                "Contract": ["3NN"],
                "Contract_Pred": ["4SN"],
                "Declarer": ["N"],
                "Declarer_Direction_Pred": ["S"],
                "Pct_NS": [0.6],
                "Pct_NS_Pred": [0.5],
                "Pct_Diff": [0.1],
            }
        )
        rows = predictions.board_prediction_rows(boards)
        self.assertEqual(rows["Pair_NS"][0], "A1-NS - Ann - Sue")
        self.assertEqual(rows["Pair_EW"][0], "A1-EW - Ed - Wes")
        self.assertEqual(rows["Contract_Pred"][0], "4SN")
        self.assertEqual(rows["Declarer_Direction"][0], "N")
        self.assertAlmostEqual(rows["Pct_Diff"][0], 0.1)

    def test_board_rows_count_the_room_beside_each_prediction(self):
        boards = pl.DataFrame(
            {
                "Board": [14, 14, 14],
                "section_name": ["A", "A", "A"],
                "Pair_Number_NS": [1, 2, 3],
                "Pair_Number_EW": [1, 2, 3],
                "Contract": ["4SW", "4SW", "3NE"],
                "Declarer_Direction": ["W", "W", "E"],
                "Pct_NS": [0.4, 0.4, 0.7],
            }
        )
        with (
            patch.object(predictions, "models_dir", return_value=Path("missing-models")),
            patch.object(predictions, "_fetch_ranking", return_value=[]),
            tempfile.TemporaryDirectory() as cache,
        ):
            predicted, _ = predictions.apply_session_predictions(boards, "1", Path(cache))
        self.assertEqual(predicted["Board_Tables"].to_list(), [3, 3, 3])
        # No checkpoints, so no prediction to count against.
        self.assertEqual(predicted["Contract_Pred_Tables"].null_count(), 3)
        columns = list(predictions.board_prediction_rows(predicted).columns)
        self.assertEqual(columns[:2], ["Board", "Board_Tables"])
        self.assertEqual(columns.index("Contract_Pred") + 1, columns.index("Contract_Pred_Tables"))
        self.assertEqual(
            columns.index("Contract_Pred_Tables") + 1, columns.index("Pred_Not_Played_In_Room")
        )
        self.assertEqual(predicted["Pred_Not_Played_In_Room"].null_count(), 3)
        self.assertEqual(
            columns.index("Declarer_Direction_Pred") + 1, columns.index("Declarer_Direction_Pred_Tables")
        )

    def test_missing_models_still_return_published_ranks(self):
        boards = pl.DataFrame(
            {
                "Board": [1],
                "section_name": ["A"],
                "Pair_Number_NS": [1],
                "Pair_Number_EW": [1],
                "Contract": ["3NN"],
                "Declarer_Direction": ["N"],
                "Pct_NS": [0.6],
                "Player_Name_N": ["Ann"],
                "Player_Name_S": ["Sue"],
                "Player_Name_E": ["Ed"],
                "Player_Name_W": ["Wes"],
            }
        )
        ranking = pl.DataFrame(
            {
                "sessionScore": [60.0, 40.0],
                "rank": [3, 8],
                "simultaneousId": ["club", "club"],
                "orientation": ["NS", "EW"],
                "section": ["A", "A"],
                "tableNumber": [1, 1],
                "team_player1_firstName": ["Ann", "Ed"],
                "team_player1_lastName": ["", ""],
                "team_player2_firstName": ["Sue", "Wes"],
                "team_player2_lastName": ["", ""],
            }
        )
        ranked = predictions.ranking_rows(boards, ranking)
        north = ranked.filter(pl.col("Orientation") == "NS").row(0, named=True)
        self.assertEqual(north["Club_Rank"], 1)
        self.assertEqual(north["Global_Scratch_Rank"], 3)
        self.assertIsNone(north["Global_Scratch_Rank_Pred"])
        self.assertIsNone(north["Rank_Diff"])
        with (
            patch.object(predictions, "models_dir", return_value=Path("missing-models")),
            patch.object(predictions, "_fetch_ranking", return_value=ranking.to_dicts()),
            tempfile.TemporaryDirectory() as cache,
        ):
            payload = predictions.prediction_payload(
                boards,
                "1",
                Path(cache),
                view="rankings",
                limit=20,
            )
        self.assertFalse(payload["predictions_available"])
        self.assertRegex(payload["provenance"]["predicted_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")
        self.assertGreaterEqual(payload["row_count"], 1)
        self.assertEqual(payload["rows"][0]["Global_Scratch_Rank"], 3)

    def test_provenance_names_where_the_actuals_came_from_and_when(self):
        boards = pl.DataFrame(
            {
                "Board": [1],
                "section_name": ["A"],
                "Pair_Number_NS": [1],
                "Pair_Number_EW": [1],
                "Contract": ["3NN"],
                "Declarer_Direction": ["N"],
                "Pct_NS": [0.6],
            }
        )
        ranking = [
            {"sessionScore": 60.0, "rank": 3, "orientation": "NS", "tableNumber": 1},
            {"sessionScore": 40.0, "rank": 8, "orientation": "EW", "tableNumber": 1},
        ]
        published = pl.DataFrame({"tournament_id": ["1"], "National_Scratch_Pct": [60.0]})
        with tempfile.TemporaryDirectory() as cache:
            elo_path = Path(cache) / "elo_results.parquet"
            elo_path.write_bytes(b"")
            os.utime(elo_path, (1760900000, 1760900000))
            with (
                patch.object(predictions, "models_dir", return_value=Path("missing-models")),
                patch.object(predictions, "_fetch_ranking", return_value=ranking),
                patch.object(predictions, "_elo_results_path", return_value=elo_path),
                patch.object(predictions, "_published_session_actuals", return_value=published),
            ):
                _, from_elo = predictions.apply_session_predictions(boards, "1", Path(cache))
            with (
                patch.object(predictions, "models_dir", return_value=Path("missing-models")),
                patch.object(predictions, "_fetch_ranking", return_value=ranking),
                patch.object(predictions, "_published_session_actuals", return_value=None),
            ):
                _, from_lancelot = predictions.apply_session_predictions(boards, "1", Path(cache))
        self.assertEqual(from_elo["provenance"]["actuals_source"], "elo_results")
        self.assertEqual(from_elo["provenance"]["actuals_built_at"], "2025-10-19T18:53:20+00:00")
        self.assertEqual(from_lancelot["provenance"]["actuals_source"], "lancelot_ranking")
        self.assertRegex(
            from_lancelot["provenance"]["actuals_built_at"],
            r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$",
        )

    def test_a_ranking_cached_before_publication_is_downloaded_again(self):
        placeholder = [
            {"sessionScore": 0.0, "rank": 1, "orientation": "NS", "tableNumber": 1},
            {"sessionScore": 0.0, "rank": 1, "orientation": "EW", "tableNumber": 1},
        ]
        published = [
            {"sessionScore": 53.82, "rank": 61, "orientation": "NS", "tableNumber": 1},
            {"sessionScore": 46.18, "rank": 150, "orientation": "EW", "tableNumber": 1},
        ]
        with tempfile.TemporaryDirectory() as cache:
            path = Path(cache) / "rankings" / "288737.json"
            path.parent.mkdir()
            path.write_text(json.dumps(placeholder), encoding="utf-8")
            with patch.object(predictions, "_fetch_ranking", return_value=published) as fetch:
                ranking, warning = predictions.load_ranking("288737", Path(cache))
                again, _ = predictions.load_ranking("288737", Path(cache))
            self.assertIsNone(warning)
            self.assertEqual(ranking["sessionScore"].to_list(), [53.82, 46.18])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), published)
            self.assertEqual(again["rank"].to_list(), [61, 150])
            self.assertEqual(fetch.call_count, 1)

    def test_organizer_sessions_never_ask_ffbridge_for_a_ranking(self):
        # Bridge+ (900_000_000+) and BridgeInterNet (920_000_000+) ids are ours, not FFBridge's.
        with tempfile.TemporaryDirectory() as cache:
            with patch.object(predictions, "_fetch_ranking") as fetch:
                for session_id in ("900012345", "922610260"):
                    ranking, warning = predictions.load_ranking(session_id, Path(cache))
                    self.assertIsNone(ranking)
                    self.assertIn("organizer", warning)
            fetch.assert_not_called()

    def test_unpublished_results_warn_instead_of_ranking_everyone_first(self):
        boards = pl.DataFrame(
            {
                "Board": [1, 1],
                "section_name": ["A", "A"],
                "Pair_Number_NS": [1, 2],
                "Pair_Number_EW": [1, 2],
                "Contract": ["3NN", "4SE"],
                "Declarer_Direction": ["N", "E"],
                "Pct_NS": [0.6, 0.4],
            }
        )
        placeholder = [
            {"sessionScore": 0.0, "rank": 1, "orientation": orientation, "tableNumber": table}
            for orientation in ("NS", "EW")
            for table in (1, 2)
        ]
        with (
            patch.object(predictions, "models_dir", return_value=Path("missing-models")),
            patch.object(predictions, "_fetch_ranking", return_value=placeholder),
            tempfile.TemporaryDirectory() as cache,
        ):
            _, info = predictions.apply_session_predictions(boards, "288737", Path(cache))
            self.assertFalse((Path(cache) / "rankings" / "288737.json").exists())
        self.assertIn("has not published results for session 288737", info["warning"])
        self.assertFalse(info["results_published"])
        ranks = info["ranks"]
        self.assertEqual(ranks.height, 4)
        self.assertEqual(ranks["Global_Scratch_Pct"].null_count(), 4)
        self.assertEqual(ranks["Club_Rank"].null_count(), 4)
        self.assertEqual(ranks["Global_Scratch_Rank"].null_count(), 4)
        self.assertIsNone(info["provenance"]["actuals_source"])

    def test_unpublished_field_gives_no_predicted_global_rank(self):
        # Nothing published: a prediction cannot be placed in the national
        # field, so every pair gets null rather than first place.
        boards = pl.DataFrame(
            {
                "Board": [1, 1],
                "section_name": ["A", "A"],
                "Pair_Number_NS": [1, 2],
                "Pair_Number_EW": [1, 2],
                "Contract": ["3NN", "4SE"],
                "Declarer_Direction": ["N", "E"],
                "Pct_NS": [0.6, 0.4],
                "Pct_NS_Pred": [0.55, 0.45],
            }
        )
        with patch.object(predictions, "_published_session_actuals", return_value=None):
            ranked = predictions.ranking_rows(boards, None, "288737")
        predicted = ranked.filter(pl.col("Global_Scratch_Pct_Pred").is_not_null())
        self.assertGreater(predicted.height, 0)
        self.assertEqual(predicted["Global_Scratch_Rank_Pred"].null_count(), predicted.height)
        self.assertEqual(predicted["Rank_Diff"].null_count(), predicted.height)

    def test_same_table_number_at_two_clubs_keeps_this_clubs_rank(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [60.0, 50.0, 90.0, 40.0, 40.0, 10.0],
                "rank": [2, 3, 1, 4, 5, 6],
                "simultaneousId": ["A", "A", "B", "B", "A", "B"],
                "orientation": ["NS", "NS", "NS", "NS", "EW", "EW"],
                "section": ["A", "A", "A", "A", "A", "A"],
                "tableNumber": [1, 2, 1, 2, 1, 1],
                "team_player1_id": [1, 3, 5, 7, 11, 13],
                "team_player2_id": [2, 4, 6, 8, 12, 14],
                "team_player1_firstName": ["Ann", "Cara", "Other", "Other", "Ed", "Other"],
                "team_player1_lastName": ["N", "N", "N", "N", "E", "E"],
                "team_player2_firstName": ["Sue", "Dee", "Other", "Other", "Wes", "Other"],
                "team_player2_lastName": ["S", "S", "S", "S", "W", "W"],
            }
        )
        boards = pl.DataFrame(
            {
                "section_name": ["A", "A"],
                "Section_Name": ["A", "A"],
                "Pair_Number_NS": [1, 2],
                "Pair_Number_EW": [1, 1],
                "Player_ID_N": [1, 3],
                "Player_ID_S": [2, 4],
                "Player_ID_E": [11, 11],
                "Player_ID_W": [12, 12],
                "Player_Name_N": ["Ann N", "Cara N"],
                "Player_Name_S": ["Sue S", "Dee S"],
                "Player_Name_E": ["Ed E", "Ed E"],
                "Player_Name_W": ["Wes W", "Wes W"],
                "Pct_NS": [0.60, 0.50],
                "Pct_NS_Pred": [0.55, 0.45],
                "Board": [1, 2],
            }
        )
        attached = predictions._broadcast_ranks(boards, predictions.ranking_rows(boards, ranking))
        ranked = predictions.ranking_rows(boards, ranking)
        self.assertEqual(ranked["Club"].unique().to_list(), ["A"])
        self.assertEqual(ranked.height, 3)
        self.assertEqual(attached.height, boards.height)
        first = attached.filter(pl.col("Player_ID_N") == 1).row(0, named=True)
        second = attached.filter(pl.col("Player_ID_N") == 3).row(0, named=True)
        self.assertEqual(first["Club_Rank_NS"], 1)
        self.assertEqual(second["Club_Rank_NS"], 2)
        self.assertEqual(first["Global_Scratch_Rank_NS"], 2)
        self.assertIsNotNone(first["Club_Rank_Pred_NS"])
        self.assertIsNotNone(first["Global_Scratch_Rank_Pred_NS"])
        self.assertIsNotNone(first["Rank_Diff_NS"])
        self.assertNotEqual(first["Global_Scratch_Rank_NS"], 1)

    def test_another_clubs_row_without_ids_gets_no_prediction_by_table_number(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [56.4, 53.24, 50.0],
                "rank": [244, 430, 500],
                "simultaneousId": ["home", "away", "home"],
                "orientation": ["EW", "EW", "NS"],
                "section": ["A", "A", "A"],
                "tableNumber": [4, 4, 4],
                "team_player1_id": [21, None, 1],
                "team_player2_id": [31, None, 11],
                "team_player1_firstName": ["Cat", "Away", "Nor"],
                "team_player1_lastName": ["E", "E", "N"],
                "team_player2_firstName": ["Fran", "Away", "Sou"],
                "team_player2_lastName": ["W", "W", "S"],
            }
        )
        boards = pl.DataFrame(
            {
                "Board": [1],
                "section_name": ["A"],
                "Pair_Number_NS": [4],
                "Pair_Number_EW": [4],
                "Player_ID_N": [1],
                "Player_ID_S": [11],
                "Player_ID_E": [21],
                "Player_ID_W": [31],
                "Player_Name_N": ["Nor N"],
                "Player_Name_S": ["Sou S"],
                "Player_Name_E": ["Cat E"],
                "Player_Name_W": ["Fran W"],
                "Pct_NS_Pred": [0.52],
            }
        )
        ranked = predictions.ranking_rows(boards, ranking)
        self.assertEqual(ranked["Club"].to_list(), ["home", "home"])
        home = ranked.filter(pl.col("Orientation") == "EW").row(0, named=True)
        north = ranked.filter(pl.col("Orientation") == "NS").row(0, named=True)
        self.assertEqual(home["Pair"], "A4-EW - Cat E - Fran W")
        self.assertEqual(north["Pair"], "A4-NS - Nor N - Sou S")
        self.assertAlmostEqual(home["Global_Scratch_Pct_Pred"], 48.0)
        # 48 sits behind the away pair's published 53.24 in the national field.
        self.assertEqual(home["Global_Scratch_Rank_Pred"], 3)

    def test_handicapped_session_compares_scratch_and_shows_handicap_beside_it(self):
        # 288737: sessionScore and rank include the IV bonus (totalBonus).
        ranking = pl.DataFrame(
            {
                "sessionScore": [64.32, 60.0, 58.0, 45.0],
                "totalBonus": [10.5, 0.0, 2.0, 3.0],
                "rank": [1, 2, 3, 4],
                "simultaneousId": ["home", "away", "home", "home"],
                "orientation": ["NS", "NS", "NS", "EW"],
                "section": ["A", "A", "A", "A"],
                "tableNumber": [1, 1, 2, 1],
                "team_player1_id": [1, 5, 3, 11],
                "team_player2_id": [2, 6, 4, 12],
            }
        )
        boards = pl.DataFrame(
            {
                "Board": [1, 1],
                "section_name": ["A", "A"],
                "Pair_Number_NS": [1, 2],
                "Pair_Number_EW": [1, 1],
                "Player_ID_N": [1, 3],
                "Player_ID_S": [2, 4],
                "Player_ID_E": [11, 11],
                "Player_ID_W": [12, 12],
                "Pct_NS_Pred": [0.54, 0.50],
            }
        )
        ranked = predictions.ranking_rows(boards, ranking)
        bob = ranked.filter((pl.col("Orientation") == "NS") & (pl.col("Table") == "1")).row(0, named=True)
        self.assertAlmostEqual(bob["Global_Scratch_Pct"], 53.82)
        self.assertEqual(bob["Global_Scratch_Rank"], 3)
        self.assertEqual(bob["Club_Rank"], 2)
        self.assertAlmostEqual(bob["Pct_Diff"], -0.18)
        self.assertAlmostEqual(bob["Handicap_Pct"], 64.32)
        self.assertEqual(bob["Handicap_Global_Rank"], 1)
        self.assertEqual(bob["Handicap_Club_Rank"], 1)
        second = ranked.filter((pl.col("Orientation") == "NS") & (pl.col("Table") == "2")).row(0, named=True)
        self.assertAlmostEqual(second["Global_Scratch_Pct"], 56.0)
        self.assertEqual(second["Club_Rank"], 1)
        self.assertEqual(second["Handicap_Club_Rank"], 2)
        columns = list(ranked.columns)
        self.assertEqual(columns.index("Pct_Diff") + 1, columns.index("Handicap_Pct"))

    def test_scratch_session_has_no_handicap_columns_filled(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [58.78, 41.22],
                "totalBonus": [0.0, 0.0],
                "rank": [148, 900],
                "simultaneousId": ["home", "home"],
                "orientation": ["EW", "NS"],
                "section": ["A", "A"],
                "tableNumber": [12, 12],
                "team_player1_id": [21, 1],
                "team_player2_id": [31, 11],
            }
        )
        boards = pl.DataFrame(
            {
                "Board": [1],
                "section_name": ["A"],
                "Pair_Number_NS": [12],
                "Pair_Number_EW": [12],
                "Player_ID_N": [1],
                "Player_ID_S": [11],
                "Player_ID_E": [21],
                "Player_ID_W": [31],
                "Pct_NS_Pred": [0.45],
            }
        )
        ranked = predictions.ranking_rows(boards, ranking)
        east = ranked.filter(pl.col("Orientation") == "EW").row(0, named=True)
        self.assertAlmostEqual(east["Global_Scratch_Pct"], 58.78)
        self.assertEqual(east["Global_Scratch_Rank"], 148)
        self.assertIsNone(east["Handicap_Pct"])
        self.assertIsNone(east["Handicap_Global_Rank"])
        self.assertIsNone(east["Handicap_Club_Rank"])

    def test_same_prediction_at_every_table_shares_a_place(self):
        # The deal score is the same at every table. East-West receive the
        # complement, so they share one place and North-South share the next.
        # Neither direction is numbered by table, and the field is not all 1s.
        rows = []
        for board, pct in ((1, 0.42), (2, 0.40)):
            for table in (1, 2):
                rows.append({
                    "Board": board,
                    "section_name": "A",
                    "Pair_Number_NS": table,
                    "Pair_Number_EW": table,
                    "Player_ID_N": table,
                    "Player_ID_S": table + 10,
                    "Player_ID_E": table + 20,
                    "Player_ID_W": table + 30,
                    "Pct_NS_Pred": pct,
                })
        ranked = predictions.ranking_rows(pl.DataFrame(rows), None)
        east = ranked.filter(pl.col("Orientation") == "EW").sort("Table")
        north = ranked.filter(pl.col("Orientation") == "NS").sort("Table")
        self.assertEqual(east["Global_Scratch_Pct_Pred"].to_list(), [59.0, 59.0])
        self.assertEqual(north["Global_Scratch_Pct_Pred"].to_list(), [41.0, 41.0])
        self.assertEqual(east["Club_Rank_Pred"].to_list(), [1, 1])
        self.assertEqual(north["Club_Rank_Pred"].to_list(), [3, 3])

    def test_a_stronger_ns_line_is_not_centered_away(self):
        # Every NS pair is predicted above 50%. Centering would force the NS
        # and EW lines to the same average; the raw model output is kept.
        frame = pl.DataFrame({
            "Board": [1, 1, 2, 2],
            "Pct_NS": [0.70, 0.40, 0.55, 0.65],
            "Pct_NS_Pred": [0.62, 0.58, 1.07, 0.56],
        })
        assigned = predictions._assign_ns_prediction(frame)
        self.assertEqual(assigned["Pct_NS_Pred"].to_list(), [0.62, 0.58, 1.0, 0.56])
        diffs = [round(value, 6) for value in assigned["Pct_Diff"].to_list()]
        self.assertEqual(diffs, [0.08, -0.18, -0.45, 0.09])

    def test_elo_gap_uses_the_filled_pair_ratings(self):
        frame = predictions._add_elo_missing_flags(
            pl.DataFrame({"Elo_NS": [1600.0, None], "Elo_EW": [1500.0, 1450.0]})
        )
        aligned = predictions._align_features(
            frame,
            {name: "Float32" for name in ("Elo_NS", "Elo_EW", "Elo_Gap", "Elo_NS_Missing")},
            ["Elo_NS", "Elo_EW", "Elo_Gap", "Elo_NS_Missing"],
            {
                "Elo_NS": {"mean": 1550.0},
                "Elo_EW": {"mean": 1520.0},
                "Elo_Gap": {"mean": 30.0},
                "Elo_NS_Missing": {"mean": 0.05},
            },
        )
        self.assertEqual(aligned["Elo_Gap"].to_list(), [100.0, 100.0])
        self.assertEqual(aligned["Elo_NS_Missing"].to_list(), [0.0, 1.0])

    def test_a_higher_table_prediction_ranks_ahead_of_the_other_tables(self):
        boards = pl.DataFrame({
            "Board": [1, 1],
            "section_name": ["A", "A"],
            "Pair_Number_NS": [1, 2],
            "Pair_Number_EW": [1, 2],
            "Player_ID_N": [1, 2],
            "Player_ID_S": [11, 12],
            "Player_ID_E": [21, 22],
            "Player_ID_W": [31, 32],
            "Pct_NS_Pred": [0.70, 0.30],
        })
        ranked = predictions.ranking_rows(boards, None)
        def place(orientation: str, table: str) -> int:
            return ranked.filter(
                (pl.col("Orientation") == orientation) & (pl.col("Table") == table)
            )["Club_Rank_Pred"][0]

        self.assertEqual(place("NS", "1"), 1)
        self.assertEqual(place("EW", "2"), 1)
        self.assertEqual(place("NS", "2"), 3)
        self.assertEqual(place("EW", "1"), 3)

    def test_contract_type_words_become_the_trained_codes(self):
        frame = pl.DataFrame(
            {
                "CT_N_S": ["Pass", "Partial", "Game", "SSlam", "GSlam"],
                "HCP_N": [10, 11, 12, 13, 14],
                "Dealer": ["N", "E", "S", "W", "N"],
            }
        )
        aligned = predictions._align_features(
            frame,
            {"CT_N_S": "Float32", "HCP_N": "Float32", "Dealer": "Utf8"},
            ["CT_N_S", "HCP_N", "Dealer"],
        )
        self.assertEqual(aligned["CT_N_S"].to_list(), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(aligned["HCP_N"].to_list(), [10, 11, 12, 13, 14])
        self.assertEqual(aligned.schema["HCP_N"], pl.Float32)
        self.assertEqual(aligned["Dealer"].to_list(), ["N", "E", "S", "W", "N"])

    def test_a_missing_model_input_is_an_error_not_a_null_column(self):
        with self.assertRaisesRegex(ValueError, "SL_N_Longest"):
            predictions._align_features(
                pl.DataFrame({"HCP_N": [10]}),
                {"HCP_N": "Float32", "SL_N_Longest": "Float32"},
                ["HCP_N", "SL_N_Longest"],
            )

    def test_norths_longest_suit_comes_from_the_deal_not_the_shape_string(self):
        session = pl.DataFrame(
            {
                "PBN": ["N:J2.KQ7.K87.KT864 AKQ74.AJ52.94.92 98.T6.Q532.AQJ73 T653.9843.AJT6.5"],
                "SL_N_ML_SJ": ["5-3-3-2"],
            }
        )
        model_input = predictions._add_model_inputs(session, {"SL_N_Longest"}, Path("."))
        self.assertEqual(model_input["SL_N_Longest"].to_list(), [5.0])
        self.assertEqual(model_input.schema["SL_N_Longest"], pl.Float32)

    def test_missing_elo_uses_the_models_neutral_training_value(self):
        aligned = predictions._align_features(
            pl.DataFrame({"Elo_NS": [1500.0, None]}),
            {"Elo_NS": "Float32"},
            ["Elo_NS"],
            {"Elo_NS": {"mean": 1425.0}},
        )
        self.assertEqual(aligned["Elo_NS"].to_list(), [1500.0, 1425.0])

    def test_models_dir_skips_a_configured_path_without_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            found = root / "found"
            empty.mkdir()
            found.mkdir()
            (
                found / "ffbridge_club_predicted_contract_torch_model_schema.json"
            ).write_text("{}", encoding="utf-8")
            with (
                patch.dict(os.environ, {"FFBRIDGE_SAVED_MODELS": str(empty)}),
                patch.object(predictions, "_PUBLISHED_MODELS_DIR", found),
                patch.object(predictions, "_HOST_MODELS_DIR", root / "also-absent"),
            ):
                self.assertEqual(predictions.models_dir(), found)

    def test_attach_elo_features_uses_pre_session_player_and_pair_ratings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.results.parquet"
            pl.DataFrame(
                {
                    "tournament_id": ["123", "123"],
                    "player1_id": ["1", "3"],
                    "player2_id": ["2", "4"],
                    "player1_scratch_elo_before": [1500.0, 1300.0],
                    "player2_scratch_elo_before": [1400.0, 1200.0],
                    "scratch_pair_elo": [1475.0, 1275.0],
                }
            ).write_parquet(path)
            boards = pl.DataFrame(
                {
                    "Player_ID_N": ["1"],
                    "Player_ID_S": ["2"],
                    "Player_ID_E": ["3"],
                    "Player_ID_W": ["4"],
                }
            )
            with patch.object(predictions, "_elo_results_path", return_value=path):
                attached = predictions._attach_elo_features(boards, "123")

            self.assertEqual(attached["Elo_N"][0], 1500.0)
            self.assertEqual(attached["Elo_S"][0], 1400.0)
            self.assertEqual(attached["Elo_E"][0], 1300.0)
            self.assertEqual(attached["Elo_W"][0], 1200.0)
            # The before ratings, not scratch_pair_elo (an after-session mean).
            self.assertEqual(attached["Elo_NS"][0], 1450.0)
            self.assertEqual(attached["Elo_EW"][0], 1250.0)

    def test_attach_elo_features_matches_lancelot_ids_not_the_other_person_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.results.parquet"
            pl.DataFrame(
                {
                    "tournament_id": ["394099"],
                    "player1_id": ["999"],
                    "player2_id": ["998"],
                    "player1_lancelot_id": ["246273"],
                    "player2_lancelot_id": ["77119"],
                    "player1_scratch_elo_before": [1800.0],
                    "player2_scratch_elo_before": [1600.0],
                    "scratch_pair_elo": [1720.0],
                }
            ).write_parquet(path)
            boards = pl.DataFrame(
                {
                    "Player_ID_N": ["246273"],
                    "Player_ID_S": ["77119"],
                    "Player_ID_E": ["136662"],
                    "Player_ID_W": ["1692"],
                }
            )
            with patch.object(predictions, "_elo_results_path", return_value=path):
                attached = predictions._attach_elo_features(boards, "394099")

            self.assertEqual(attached["Elo_N"][0], 1800.0)
            self.assertEqual(attached["Elo_S"][0], 1600.0)
            self.assertIsNone(attached["Elo_E"][0])
            self.assertEqual(attached["Elo_NS"][0], 1700.0)

            with patch.object(predictions, "_elo_results_path", return_value=path):
                with self.assertRaises(predictions.SessionNotInElo):
                    predictions._attach_elo_features(boards, "282863")

    def test_fallback_uses_each_players_latest_rating_before_the_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.results.parquet"
            pl.DataFrame(
                {
                    "tournament_id": ["1", "2", "3", "9"],
                    "date": [
                        "2026-08-01T00:00:00+02:00",
                        "2026-10-14T00:00:00+02:00",
                        "2026-10-16T00:00:00+02:00",
                        "2026-10-25T00:00:00+02:00",
                    ],
                    "player1_lancelot_id": ["136662", "246273", "77119", "246273"],
                    "player2_lancelot_id": ["1692", "500", "246273", "77119"],
                    "player1_scratch_elo_after": [1500.0, 1700.0, 1650.0, 9999.0],
                    "player2_scratch_elo_after": [1450.0, 1400.0, 1820.0, 9999.0],
                }
            ).write_parquet(path)
            boards = pl.DataFrame(
                {
                    "Date": ["2026-10-20"],
                    "Player_ID_N": ["246273"],
                    "Player_ID_S": ["77119"],
                    "Player_ID_E": ["136662"],
                    "Player_ID_W": ["777"],
                }
            )
            with patch.object(predictions, "_elo_results_path", return_value=path):
                attached, ratings_as_of = predictions._attach_latest_elo_features(boards, "282863")

        row = attached.row(0, named=True)
        # 246273's latest is session 3 (as player2), not 2 or the later session 9.
        self.assertEqual(row["Elo_N"], 1820.0)
        self.assertEqual(row["Elo_S"], 1650.0)
        self.assertEqual(row["Elo_E"], 1500.0)
        self.assertIsNone(row["Elo_W"])
        self.assertEqual(row["Elo_NS"], 1735.0)
        self.assertIsNone(row["Elo_EW"])
        self.assertEqual(row["Ratings_Age_Days_N"], 4)
        self.assertEqual(row["Ratings_Age_Days_E"], 80)
        self.assertIsNone(row["Ratings_Age_Days_W"])
        self.assertEqual(ratings_as_of, "2026-10-16")

    def test_model_inputs_look_up_history_by_classic_id_before_the_session(self):
        from mlBridge.ffbridge_prediction_features import build_history_tables

        earlier = pl.DataFrame(
            {
                "Date": [date(2026, 1, 5)] * 2 + [date(2026, 2, 1)],
                "session_id": ["1", "1", "2"],
                "Declarer_Direction": ["N", "E", "N"],
                "Declarer_Pct": [1.0, 0.25, 0.0],
                "Player_ID_N": ["10"] * 3,
                "Player_ID_S": ["20"] * 3,
                "Player_ID_E": ["30"] * 3,
                "Player_ID_W": ["40"] * 3,
            }
        )
        players, pairs = build_history_tables(earlier.lazy())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            players.write_parquet(root / predictions.PLAYER_HISTORY_NAME)
            pairs.write_parquet(root / predictions.PAIR_HISTORY_NAME)
            elo = root / "elo.results.parquet"
            pl.DataFrame(
                {
                    "player1_id": ["10", "30"],
                    "player2_id": ["20", "40"],
                    "player1_lancelot_id": ["1010", "3030"],
                    "player2_lancelot_id": ["2020", "4040"],
                }
            ).write_parquet(elo)
            # The session on 2026-02-01 must not see that day's board.
            session = pl.DataFrame(
                {
                    "Date": ["2026-02-01"],
                    "PBN": ["N:AKQJ.T98.765.43 T98.765.43.AKQJ 765.43.AKQJ.T98 432.AKQJ.T98.765"],
                    "Player_ID_N": ["1010"],
                    "Player_ID_S": ["2020"],
                    "Player_ID_E": ["3030"],
                    "Player_ID_W": ["4040"],
                    "SL_N_S": [4],
                }
            )
            with patch.object(predictions, "_elo_results_path", return_value=elo):
                model_input = predictions._add_model_inputs(
                    session, {"Hist_Pct_N", "SL_E_C", "Fit_NS_S"}, root
                )
        row = model_input.row(0, named=True)
        # NS scored 1.0 and 0.75 on 2026-01-05: (1.75 + 30) / (2 + 60).
        self.assertAlmostEqual(row["Hist_Pct_N"], 31.75 / 62.0, places=5)
        self.assertAlmostEqual(row["Hist_Decl_Pct_N"], 8.5 / 16.0, places=5)
        self.assertGreater(row["Hist_Partner_Sessions_NS"], 0.0)
        self.assertEqual(row["SL_E_C"], 4.0)
        self.assertEqual(row["Fit_NS_S"], 7.0)
        self.assertEqual(session.schema["SL_N_S"], pl.Int64)


class PublishedActualTests(unittest.TestCase):
    def test_elo_actuals_replace_the_lancelot_ranking_and_can_reorder_the_club(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [57.03, 57.00],
                "rank": [103, 104],
                "simultaneousId": ["5802079", "5802079"],
                "orientation": ["EW", "NS"],
                "section": ["A", "A"],
                "tableNumber": [3, 8],
                "team_player1_id": ["41778", "78143"],
                "team_player2_id": ["116035", "175668"],
                "team_player1_firstName": ["Gerard", "Pierre"],
                "team_player1_lastName": ["LE CLERRE", "FOURQUET"],
                "team_player2_firstName": ["Kazuko", "Brigitte"],
                "team_player2_lastName": ["OWADA", "HATCHIKIAN"],
            }
        )
        boards = pl.DataFrame(
            {
                "section_name": ["A", "A"],
                "Pair_Number_NS": [1, 8],
                "Pair_Number_EW": [3, 1],
                "Player_ID_N": ["1", "78143"],
                "Player_ID_S": ["2", "175668"],
                "Player_ID_E": ["41778", "3"],
                "Player_ID_W": ["116035", "4"],
                "Player_Name_N": ["X", "Pierre FOURQUET"],
                "Player_Name_S": ["Y", "Brigitte HATCHIKIAN"],
                "Player_Name_E": ["Gerard LE CLERRE", "E"],
                "Player_Name_W": ["Kazuko OWADA", "W"],
                "Pct_NS_Pred": [0.40, 0.55],
                "Board": [1, 1],
            }
        )
        published = pl.DataFrame(
            {
                "player1_id": ["119367", "196446"],
                "player2_id": ["263258", "520154"],
                "player1_lancelot_id": ["41778", "78143"],
                "player2_lancelot_id": ["116035", "175668"],
                "National_Scratch_Pct": [56.70, 57.25],
                "National_Scratch_Rank": [54, 48],
                "National_Handicap_Pct": [None, None],
                "National_Handicap_Rank": [None, None],
                "club_code": ["5802079", "5802079"],
            }
        )
        with patch.object(predictions, "_published_session_actuals", return_value=published):
            ranked = predictions.ranking_rows(boards, ranking, "282864")
        first = ranked.filter(pl.col("Club_Rank") == 1).row(0, named=True)
        second = ranked.filter(pl.col("Club_Rank") == 2).row(0, named=True)
        self.assertAlmostEqual(first["Global_Scratch_Pct"], 57.25)
        self.assertEqual(first["Global_Scratch_Rank"], 48)
        self.assertIn("FOURQUET", first["Pair"])
        self.assertAlmostEqual(second["Global_Scratch_Pct"], 56.70)
        self.assertEqual(second["Global_Scratch_Rank"], 54)
        self.assertIn("LE CLERRE", second["Pair"])

    def test_a_handicap_figure_after_the_hundredth_pair(self):
        """In some sessions only a few pairs have a bonus: the Elo results give a handicap percentage for them alone."""
        official = pl.DataFrame(
            {
                "Left_Id": [str(2 * pair + 1) for pair in range(150)],
                "Right_Id": [str(2 * pair + 2) for pair in range(150)],
                "Global_Scratch_Pct": [70 - pair / 10 for pair in range(150)],
                "Global_Scratch_Rank": range(1, 151),
                "Handicap_Pct": [70 - pair / 10 for pair in range(150)],
                "Handicap_Global_Rank": range(1, 151),
            }
        )
        published = pl.DataFrame(
            {
                "player1_lancelot_id": official["Left_Id"],
                "player2_lancelot_id": official["Right_Id"],
                "National_Scratch_Pct": official["Global_Scratch_Pct"],
                "National_Scratch_Rank": official["Global_Scratch_Rank"],
                "National_Handicap_Pct": [None] * 149 + [56.5],
                "National_Handicap_Rank": [None] * 149 + [140],
            }
        )
        with patch.object(predictions, "_published_session_actuals", return_value=published):
            overlaid = predictions._overlay_published_actuals(official, "304731")
        self.assertEqual(overlaid["Handicap_Pct"].drop_nulls().to_list(), [56.5])
        self.assertEqual(overlaid["Handicap_Global_Rank"][-1], 140)

    def test_missing_elo_session_keeps_the_lancelot_score(self):
        ranking = pl.DataFrame(
            {
                "sessionScore": [63.41],
                "rank": [15],
                "simultaneousId": ["5802079"],
                "orientation": ["NS"],
                "section": ["A"],
                "tableNumber": [13],
                "team_player1_id": ["213857"],
                "team_player2_id": ["231528"],
            }
        )
        boards = pl.DataFrame(
            {
                "section_name": ["A"],
                "Pair_Number_NS": [13],
                "Pair_Number_EW": [1],
                "Player_ID_N": ["213857"],
                "Player_ID_S": ["231528"],
                "Pct_NS_Pred": [0.46],
                "Board": [1],
            }
        )
        with patch.object(predictions, "_published_session_actuals", return_value=None):
            ranked = predictions.ranking_rows(boards, ranking, "282864")
        self.assertAlmostEqual(ranked["Global_Scratch_Pct"][0], 63.41)
        self.assertEqual(ranked["Global_Scratch_Rank"][0], 15)


class ClubSessionTests(unittest.TestCase):
    def _results(self, path: Path) -> None:
        pl.DataFrame(
            {
                "tournament_id": ["100", "282864", "282900", "282864"],
                "date": ["2026-10-14", "2026-10-21", "2026-10-21", "2026-10-21"],
                "tournament_name": ["Earlier", "Rondes", "Other", "Rondes"],
                "club_code": ["5802079", "5802079", "5802079", "111"],
                "club_name": ["Levallois", "Levallois", "Levallois", "Elsewhere"],
                "player1_lancelot_id": ["1", "1", "1", "9"],
                "player2_lancelot_id": ["2", "2", "2", "8"],
            }
        ).write_parquet(path)

    def test_date_selects_that_day_and_no_date_selects_the_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elo.parquet"
            self._results(path)
            with patch.object(predictions, "_elo_results_path", return_value=path):
                on_day = predictions.resolve_club_session("5802079", "2026-10-14")
                latest = predictions.resolve_club_session("Levallois")
                with self.assertRaisesRegex(ValueError, "282864, 282900|282900, 282864"):
                    predictions.resolve_club_session("5802079", "2026-10-21")
                with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                    predictions.resolve_club_session("5802079", "21 Oct 2026")
        self.assertEqual(on_day["session_id"], "100")
        self.assertEqual(on_day["date"], "2026-10-14")
        self.assertEqual(latest["session_id"], "282900")
        self.assertEqual(latest["club_code"], "5802079")

    def test_archive_club_follows_the_players_in_the_boards(self):
        frame = pl.DataFrame({"Player_ID_N": ["213857"], "Player_ID_S": ["231528"]})
        published = pl.DataFrame(
            {
                "player1_lancelot_id": ["213857", "1"],
                "player2_lancelot_id": ["231528", "2"],
                "club_code": ["05802079", "111"],
                "National_Scratch_Pct": [63.36, 50.0],
            }
        )
        with patch.object(predictions, "_published_session_actuals", return_value=published):
            self.assertEqual(predictions.archive_club_codes(frame, "282864"), ["5802079"])
            both = pl.DataFrame({"Player_ID_N": ["213857", "1"], "Player_ID_S": ["231528", "2"], "Player_ID_E": ["3", "3"], "Player_ID_W": ["4", "4"]})
            more = pl.DataFrame({"player1_lancelot_id": ["3"], "player2_lancelot_id": ["4"], "club_code": ["111"], "National_Scratch_Pct": [45.0]})
        with patch.object(predictions, "_published_session_actuals", return_value=pl.concat([published, more])):
            self.assertEqual(predictions.archive_club_codes(both, "282864"), ["111", "5802079"])  # the larger club first



class PredictionCacheTests(unittest.TestCase):
    def setUp(self):
        predictions._PREDICTION_CACHE.clear()

    def _boards(self, pct=0.5):
        return pl.DataFrame({"Board": [1, 2], "Pct_NS": [pct, 1 - pct]})

    def test_same_frame_reuses_predictions(self):
        with patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})) as apply:
            predictions.cached_session_predictions(self._boards(), "1", Path("c"))
            predictions.cached_session_predictions(self._boards(), "1", Path("c"))
        self.assertEqual(apply.call_count, 1)

    def test_changed_scores_or_session_recompute(self):
        with patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})) as apply:
            predictions.cached_session_predictions(self._boards(), "1", Path("c"))
            predictions.cached_session_predictions(self._boards(0.6), "1", Path("c"))
            predictions.cached_session_predictions(self._boards(), "2", Path("c"))
        self.assertEqual(apply.call_count, 3)

    def test_another_club_recomputes(self):
        with patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})) as apply:
            for club in (None, "11", "22", "11"):
                predictions.cached_session_predictions(self._boards(), "1", Path("c"), club)
        self.assertEqual(apply.call_count, 3)

    def test_expired_entry_recomputes(self):
        with patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})) as apply:
            predictions.cached_session_predictions(self._boards(), "1", Path("c"))
            key = next(iter(predictions._PREDICTION_CACHE))
            stamp, frame, info = predictions._PREDICTION_CACHE[key]
            predictions._PREDICTION_CACHE[key] = (stamp - predictions.PREDICTION_CACHE_TTL_S - 1, frame, info)
            predictions.cached_session_predictions(self._boards(), "1", Path("c"))
        self.assertEqual(apply.call_count, 2)

    def test_boards_and_rankings_are_calculated_once(self):
        info = {
            "ranks": pl.DataFrame({name: [None] for name in predictions.RANKING_COLUMNS}),
            "club_code": None,
            **dict.fromkeys(("predictions_available", "prediction_source", "ratings_as_of", "warning", "models_dir", "provenance")),
        }
        with patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), info)) as apply:
            boards, rankings = (
                predictions.prediction_payload(self._boards(), "1", Path("c"), view=view, limit=5)
                for view in ("boards", "rankings")
            )
        self.assertEqual(apply.call_count, 1)
        self.assertEqual((boards["row_count"], rankings["row_count"]), (2, 1))
        self.assertEqual(rankings["columns"], list(predictions.RANKING_COLUMNS))

    def test_the_cache_is_limited_by_size(self):
        size = self._boards().estimated_size()
        with (
            patch.object(predictions, "_PREDICTION_CACHE_MAX_BYTES", 2 * size),
            patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})) as apply,
        ):
            for session_id in ("1", "2", "3", "3", "2", "1"):
                predictions.cached_session_predictions(self._boards(), session_id, Path("c"))
            self.assertEqual(apply.call_count, 4)  # "1" made room for "3"
            self.assertEqual(len(predictions._PREDICTION_CACHE), 2)
        with (
            patch.object(predictions, "_PREDICTION_CACHE_MAX_BYTES", size - 1),
            patch.object(predictions, "apply_session_predictions", return_value=(self._boards(), {"warning": None})),
        ):
            self.assertEqual(predictions.cached_session_predictions(self._boards(), "4", Path("c"))[0].height, 2)
            self.assertEqual(len(predictions._PREDICTION_CACHE), 0)


class PairLabelTests(unittest.TestCase):
    def test_board_rows_name_the_section_of_an_archived_game(self):
        boards = pl.DataFrame({
            "Board": [1, 1], "Section_Name": ["A", "B"], "Pair_Number_NS": ["9", "9"], "Pair_Number_EW": ["3", "3"],
            "Player_Name_N": ["North 1", "North 2"], "Player_Name_S": ["South 1", "South 2"],
            "Player_Name_E": ["East 1", "East 2"], "Player_Name_W": ["West 1", "West 2"],
        })
        rows = predictions.board_prediction_rows(boards)
        self.assertEqual(rows["Pair_NS"].to_list(), ["A9-NS - North 1 - South 1", "B9-NS - North 2 - South 2"])
        self.assertEqual(rows["Pair_EW"].to_list(), ["A3-EW - East 1 - West 1", "B3-EW - East 2 - West 2"])


class FieldForecastTests(unittest.TestCase):
    def test_forecast_centres_each_direction_and_ranks_the_club(self):
        from ffbridge_entries_forecast import PCT_PER_ELO

        rows = [
            {"Orientation": "NS", "Elo_A": 2000.0, "Elo_B": 1800.0},
            {"Orientation": "NS", "Elo_A": 1400.0, "Elo_B": 1600.0},
            {"Orientation": "EW", "Elo_A": 1700.0, "Elo_B": None},
            {"Orientation": "EW", "Elo_A": 1500.0, "Elo_B": 1500.0},
        ]
        predictions._attach_field_forecast(rows)
        # NS pairs 1900 and 1500 average 1700: +/- 200 points.
        self.assertEqual(rows[0]["Global_Scratch_Pct_Forecast"], round(50 + PCT_PER_ELO * 200, 2))
        self.assertEqual(rows[1]["Global_Scratch_Pct_Forecast"], round(50 - PCT_PER_ELO * 200, 2))
        # The unrated player counts at the median of the seven rated players (1600).
        ew_first = (1700.0 + 1600.0) / 2
        ew_mean = (ew_first + 1500.0) / 2
        self.assertEqual(rows[2]["Global_Scratch_Pct_Forecast"], round(50 + PCT_PER_ELO * (ew_first - ew_mean), 2))
        self.assertEqual([row["Club_Rank_Forecast"] for row in rows], [1, 4, 2, 3])

    def test_no_rated_player_leaves_the_forecast_blank(self):
        rows = [{"Orientation": "NS", "Elo_A": None, "Elo_B": None}]
        predictions._attach_field_forecast(rows)
        self.assertIsNone(rows[0]["Global_Scratch_Pct_Forecast"])
        self.assertIsNone(rows[0]["Club_Rank_Forecast"])


if __name__ == "__main__":
    unittest.main()
