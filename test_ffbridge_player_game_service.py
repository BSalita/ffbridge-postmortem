import unittest
from datetime import date, timedelta
from unittest.mock import Mock, patch

import requests

import ffbridge_player_game_service as games
import ffbridge_postmortem_create as create


def _national_ranking(scores: dict, elsewhere: list) -> list:
    """A national game: these pairs ({team: score}) of club 5802079, and pairs of another club."""
    rows = [
        {"sessionScore": score, "simultaneousId": club, "orientation": "EW" if team % 2 else "NS", "team": {"id": team}}
        for club, pairs in ((5802079, scores), (5000002, dict(enumerate(elsewhere, 1000)))) for team, score in pairs.items()
    ]
    return [{**row, "rank": 1 + sum(other["sessionScore"] > row["sessionScore"] for other in rows)} for row in rows]


def _http_error(status_code: int) -> requests.HTTPError:
    response = Mock(status_code=status_code)
    return requests.HTTPError(f"{status_code} upstream error", response=response)


class PlayerGameSummaryTests(unittest.TestCase):
    def test_club_code_resolves_only_latest_season_groups(self):
        common = {
            "club_id": "1599",
            "club_migration_id": "1634",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        catalog = [
            {**common, "group_id": "8199"},
            {**common, "group_id": "14025"},
            {**common, "group_id": "21333"},
        ]
        details = {
            row["group_id"]: {
                **row,
                "season_id": season_id,
                "season_label": season_label,
            }
            for row, season_id, season_label in (
                (catalog[0], 36, "2024/2025"),
                (catalog[1], 37, "2025/2026"),
                (catalog[2], 38, "2026/2027"),
            )
        }

        # The club code is first tried as the number of a group, which it is not.
        with (
            patch.object(games, "_club_catalog", return_value=catalog),
            patch.object(games, "_direct_group", side_effect=details.get),
        ):
            result = games.resolve_clubs(["5802079"])

        self.assertEqual([row["group_id"] for row in result], ["21333"])
        self.assertEqual(result[0]["season_label"], "2026/2027")

    def test_formats_requested_rich_summary(self):
        candidate = {
            "session_id": "300900",
            "date": "2026-08-29",
            "raw_date": "2026-08-29T14:00:00+02:00",
            "session_label": "Atout Simultané",
            "moment": "A",
            "group_id": "21333",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
            "scope": "specified_club",
        }
        ranking = {
            "rank": 16,
            "theoreticalRank": 90,
            "sessionScore": 57.8,
            "simultaneousId": 5802079,
            "orientation": "EW",
            "section": "A",
            "tableNumber": 8,
            "team": {
                "id": 99,
                "player1": {
                    "id": 101,
                    "migrationId": 201,
                    "ffbId": 301,
                    "firstName": "Christian",
                    "lastName": "JACOUPY",
                },
                "player2": {
                    "id": 246273,
                    "migrationId": 597539,
                    "ffbId": 9500754,
                    "firstName": "Robert",
                    "lastName": "SALITA",
                },
            },
        }
        full_ranking = _national_ranking(
            {1: 65, 2: 62, 3: 60, 99: 57.8, **{team_id: 57 - team_id / 100 for team_id in range(4, 20)}},
            elsewhere=[75 - number for number in range(12)],
        )
        resolved = create.ResolvedPlayer(
            "246273",
            "9500754",
            "Robert Salita",
            "597539",
        )

        with patch.object(
            games.create.mlBridgeFFLib,
            "get_session_ranking",
            return_value=full_ranking,
        ), patch.object(
            games,
            "_session_club_context",
            return_value={},
        ):
            result = games._game(candidate, ranking, resolved)

        self.assertEqual(result["local_rank"], 4)
        self.assertEqual(result["team_count"], 20)
        self.assertEqual((result["general_rank"], result["general_team_count"]), (16, 32))
        self.assertIsNone(result["direction_rank"])
        self.assertEqual(result["player_seat"], "West")
        self.assertEqual(result["partner_seat"], "East")
        self.assertEqual(
            result["summary"],
            "Atout Simultané — 29/08/2026 — Après-midi · 20 équipes · "
            "SALITA Robert finished 4th of 20 (G. 16, TH. 90) · "
            "Série A, table 8 · SALITA Robert West, JACOUPY Christian East · "
            "57,80 %",
        )

    def test_visitor_name_string_keeps_published_seats(self):
        candidate = {
            "session_id": "304735",
            "date": "2026-09-07",
            "raw_date": "2026-09-07T14:00:00+02:00",
            "session_label": "FESTIVAL DES SIMULTANÉS",
            "moment": "A",
            "group_id": "23165",
            "club_code": "5803081",
            "club_name": "Bridge Club De Bois Colombes",
            "scope": "simultaneous",
        }
        ranking = {
            "rank": 745,
            "theoreticalRank": 756,
            "sessionScore": 54.21,
            "simultaneousId": 5803081,
            "orientation": "NS",
            "section": "A",
            "tableNumber": 7,
            "team": {
                "id": 15223755,
                "player1": "MADAR .",
                "player2": {
                    "id": 100544,
                    "migrationId": 240070,
                    "ffbId": 2583335,
                    "firstName": "Juliette",
                    "lastName": "SYMCHOWICZ",
                },
            },
        }
        resolved = create.ResolvedPlayer(
            "100544",
            "2583335",
            "100544",
            "240070",
        )
        with patch.object(
            games.create.mlBridgeFFLib,
            "get_session_ranking",
            return_value=[ranking],
        ), patch.object(
            games,
            "_session_club_context",
            return_value={},
        ):
            result = games._game(candidate, ranking, resolved)

        self.assertEqual(result["player_seat"], "South")
        self.assertEqual(result["partner_seat"], "North")
        self.assertEqual(result["partner_name"], "MADAR .")
        self.assertIn("SYMCHOWICZ Juliette South, MADAR . North", result["summary"])

    def test_player_is_mandatory(self):
        with self.assertRaisesRegex(ValueError, "player is required"):
            games.last_game("")

    def test_last_game_uses_today_index_without_lancelot(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "SALITA", "597539"
        )
        baseline = {
            "session_id": "304735",
            "date": date.today().isoformat(),
            "session_label": "Festival",
            "club": "Bridge Club Levallois Perret",
        }
        with (
            patch.object(
                games.create,
                "resolve_player_from_index_query",
                return_value=(resolved, "SALITA Robert"),
            ),
            patch.object(games, "_indexed_baseline", return_value=baseline),
            patch.object(games, "_lookup") as lookup,
        ):
            result = games.last_game("SALITA")

        lookup.assert_not_called()
        self.assertEqual(result["player_id"], "246273")
        self.assertEqual(result["game"]["session_id"], "304735")
        self.assertEqual(result["game"]["scope"], "simultaneous_index")
        self.assertEqual(result["coverage"], "indexed simultaneous sessions")

    def test_last_game_stale_index_uses_live_resolved_player(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "SALITA", "597539"
        )
        baseline = {"session_id": "1", "date": "2026-09-01"}
        live = {"player_id": "246273", "found": True, "game": {"session_id": "9"}}
        with (
            patch.object(
                games.create,
                "resolve_player_from_index_query",
                return_value=(resolved, "SALITA Robert"),
            ),
            patch.object(games, "_indexed_baseline", return_value=baseline),
            patch.object(games, "_lookup", return_value=live) as lookup,
        ):
            result = games.last_game("SALITA")

        lookup.assert_called_once()
        self.assertEqual(lookup.call_args.kwargs["resolved"], resolved)
        self.assertEqual(result["game"]["session_id"], "9")

    def test_last_game_with_clubs_skips_index_short_circuit(self):
        with (
            patch.object(games.create, "resolve_player_from_index_query") as index_resolve,
            patch.object(games, "_lookup", return_value={"found": False}) as lookup,
        ):
            games.last_game("SALITA", clubs=["5802079"])

        index_resolve.assert_not_called()
        lookup.assert_called_once()

    def test_simultaneous_sessions_cache_avoids_repeat_fetches(self):
        games._clear_simultaneous_page_cache()
        response = {
            "items": [{"id": 1, "date": "2026-09-09T14:00:00+02:00", "label": "X"}],
            "pagination": {"has_next_page": False},
        }
        series_count = len(games.create.mlBridgeFFLib.LANCELOT_TO_MIGRATION)
        with patch.object(
            games.create.mlBridgeFFLib,
            "get_simultaneous_sessions_page",
            return_value=response,
        ) as fetch:
            first = games._simultaneous_sessions("2026-09-09", "2026-09-09")
            second = games._simultaneous_sessions("2026-09-09", "2026-09-09")
        self.assertEqual(fetch.call_count, series_count)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)

    def test_played_today_returns_boolean_and_rich_game(self):
        auth = create.LancelotAuth("token", "246273", "9500754", "597539")
        resolved = create.ResolvedPlayer(
            "246273",
            "9500754",
            "Robert Salita",
            "597539",
        )
        candidate = {"session_id": "300900", "date": "2026-08-29"}
        game = {"summary": "summary", "player_name": "SALITA Robert"}
        with (
            patch.object(games.create, "ensure_lancelot_auth", return_value=auth),
            patch.object(
                games.create,
                "resolve_player_query",
                return_value=(resolved, "Robert Salita"),
            ),
            patch.object(games, "_candidate_sessions", return_value=[candidate]),
            patch.object(games, "_personal_ranking", return_value={"rank": 1}),
            patch.object(games, "_game", return_value=game),
        ):
            result = games.played_today("Robert Salita")

        self.assertTrue(result["played"])
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(result["club_errors"], [])
        self.assertEqual(result["summary"], "summary")
        self.assertEqual(result["games"], [game])

    def test_group_sessions_retries_without_result_status_context(self):
        club = {
            "group_id": "14025",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        rows = [
            {
                "date": "2026-08-29T14:00:00+02:00",
                "session": {"id": 300900, "label": "Club game"},
            }
        ]
        with patch.object(
            games.create.mlBridgeFFLib,
            "lancelot_get",
            side_effect=[_http_error(500), rows],
        ) as lancelot_get:
            result = games._club_sessions([club], errors=[])

        self.assertEqual([row["session_id"] for row in result], ["300900"])
        self.assertEqual(lancelot_get.call_count, 2)
        self.assertNotIn("params", lancelot_get.call_args.kwargs)

    def test_one_failed_club_does_not_poison_other_clubs(self):
        bad = {
            "group_id": "14025",
            "club_code": "5802079",
            "club_name": "Bridge Club Levallois Perret",
        }
        good = {
            "group_id": "21333",
            "club_code": "5000001",
            "club_name": "Other Club",
        }
        good_rows = [
            {
                "date": "2026-08-29T14:00:00+02:00",
                "session": {
                    "id": 300901,
                    "label": "Other game",
                    "hasResult": True,
                },
            }
        ]

        def fetch(path, params=None):
            if "14025" in path:
                raise _http_error(500)
            return good_rows

        errors = []
        with patch.object(
            games.create.mlBridgeFFLib, "lancelot_get", side_effect=fetch
        ):
            result = games._club_sessions([bad, good], errors=errors)

        self.assertEqual([row["session_id"] for row in result], ["300901"])
        self.assertEqual(errors[0]["error"], "upstream_group_sessions_error")
        self.assertEqual(errors[0]["club_code"], "5802079")
        self.assertEqual(errors[0]["group_id"], "14025")
        self.assertEqual(errors[0]["http_status"], 500)

    def test_played_today_reports_incomplete_club_coverage(self):
        auth = create.LancelotAuth("token", "246273", "9500754", "597539")
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "Robert Salita", "597539"
        )

        def candidates(*args, **kwargs):
            kwargs["club_errors"].append(
                {
                    "error": "upstream_group_sessions_error",
                    "club_code": "5802079",
                    "group_id": "14025",
                    "http_status": 500,
                }
            )
            return []

        with (
            patch.object(games.create, "ensure_lancelot_auth", return_value=auth),
            patch.object(
                games.create,
                "resolve_player_query",
                return_value=(resolved, "Robert Salita"),
            ),
            patch.object(games, "_candidate_sessions", side_effect=candidates),
        ):
            result = games.played_today("597539", ["5802079"])

        self.assertFalse(result["played"])
        self.assertFalse(result["coverage_complete"])
        self.assertEqual(result["club_errors"][0]["group_id"], "14025")


ANN = create.ResolvedPlayer("500", "9000001", "9000001", "700")


def _person(number: int, first: str, last: str) -> dict:
    return {"id": number, "ffbId": 9000000 + number - 499, "migrationId": number + 200, "firstName": first, "lastName": last}


def _pair(team_id: int, score: float, rank: int, *names: tuple, club: int | None = None, direction: str = "NS") -> dict:
    """A row of a ranking; a game of one club has no simultaneousId."""
    players = names or ((team_id * 10, "Zoe", "INVENTED"), (team_id * 10 + 1, "Yan", "INVENTED"))
    return {
        "sessionScore": score, "simultaneousId": club, "rank": rank, "theoreticalRank": 7, "orientation": direction,
        "section": "A", "tableNumber": 3,
        "team": {"id": team_id, "orientation": direction, **{f"player{i}": _person(*name) for i, name in enumerate(players, 1)}},
    }


class OneBadGameTests(unittest.TestCase):
    """Ann's club held games 101 to 104. FFBridge names no club in the rows of such a game."""

    def setUp(self):
        self.ann = _pair(1, 55.5, 2, (500, "Ann", "INVENTED"), (501, "Ben", "INVENTED"))
        self.rows = {
            number: [_pair(2, 60.0, 1), self.ann, _pair(3, 40.0, 3, direction="EW")] for number in ("101", "102", "103", "104")
        }
        self.personal = dict.fromkeys(self.rows, self.ann)
        candidates = [
            {
                "session_id": number, "date": f"2026-12-{number[1:]}", "session_label": "Tournoi", "competition_label": "Club",
                "club_code": "5000001", "club_name": "Club Invented", "group_id": "77", "scope": "specified_club",
            }
            for number in sorted(self.rows, reverse=True)
        ]

        def personal(session_id, _license):
            answer = self.personal[session_id]
            if isinstance(answer, Exception):
                raise answer
            return answer

        create._live_since_index_cache.clear()
        self.addCleanup(create._live_since_index_cache.clear)
        for patcher in (
            patch.object(games, "_candidate_sessions", side_effect=lambda *_, **__: candidates),
            patch.object(games, "_personal_ranking", side_effect=personal),
            patch.object(games, "_session_club_context", return_value={}),
            patch.object(create.mlBridgeFFLib, "get_session_ranking", side_effect=lambda number: self.rows[str(number)]),
            patch.object(create, "ensure_lancelot_auth", return_value=create.LancelotAuth("t", "1", "9999999")),
            patch.object(create, "resolve_player_query", return_value=(ANN, "INVENTED Ann")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _lookup(self):
        return games._lookup("9000001", target_date=None, clubs=["5000001"], first_only=False, resolved=ANN)

    def test_a_game_of_one_club_has_a_place(self):
        game = self._lookup()["games"][0]
        self.assertEqual((game["local_rank"], game["team_count"], game["club_code"]), (2, 3, "5000001"))
        self.assertEqual((game["general_rank"], game["general_team_count"], game["direction_rank"]), (2, 3, None))
        self.assertIn("3 équipes · INVENTED Ann finished 2nd of 3 (TH. 7) · Série A, table 3", game["summary"])

    def _play(self, *rows: tuple) -> dict:
        """Game 104 with this ranking of (score, FFBridge's place, direction); the first pair is Ann's."""
        ann, *others = rows
        names = (500, "Ann", "INVENTED"), (501, "Ben", "INVENTED")
        self.personal["104"] = _pair(1, ann[0], ann[1], *names, direction=ann[2])
        self.rows["104"] = [
            _pair(1, ann[0], ann[1], *names, direction=ann[2]),
            *(_pair(team, score, rank, direction=direction) for team, (score, rank, direction) in enumerate(others, 2)),
        ]
        return self._lookup()["games"][0]

    def test_a_game_with_a_list_for_each_direction_has_two_places(self):
        """FFBridge's place among the 11 pairs of the direction comes first, then the place among all 21."""
        north_south = [(55.57 - 2 * place, place + 1, "NS") for place in range(1, 11)]
        east_west = [(66.0 - 2.5 * place, place, "EW") for place in range(1, 11)]
        game = self._play((55.57, 1, "NS"), *north_south, *east_west)
        self.assertEqual((game["direction"], game["direction_rank"], game["direction_team_count"]), ("NS", 1, 11))
        self.assertEqual((game["local_rank"], game["team_count"]), (5, 21))
        self.assertEqual((game["general_rank"], game["general_team_count"]), (1, 11))
        self.assertIn(
            "21 équipes · INVENTED Ann finished 1st of 11 North-South, 5th of 21 overall (TH. 7) · Série A, table 3 · "
            "INVENTED Ann North, INVENTED Ben South · 55,57 %",
            game["summary"],
        )

    def test_ties_stand_as_ffbridge_counts_them(self):
        """Ann shares the second place East-West, and her score is that of a North-South pair as well."""
        game = self._play(
            (54.0, 2, "EW"), (54.01, 2, "EW"), (60.0, 1, "EW"), (40.0, 4, "EW"), (61.0, 1, "NS"), (54.0, 2, "NS"), (45.0, 3, "NS"),
        )
        self.assertIn("finished 2nd of 4 East-West, 3rd of 7 overall (TH. 7)", game["summary"])

    def test_one_list_gives_one_place_and_no_seats_that_ffbridge_does_not_name(self):
        for direction in ("", "NS"):
            with self.subTest(direction):
                game = self._play((52.0, 2, direction), (60.0, 1, direction), (52.0, 2, direction), (40.0, 4, direction))
                self.assertEqual((game["player_seat"], game["partner_seat"], game["direction_rank"]), (None, None, None))
                self.assertIn("finished 2nd of 4 (TH. 7) · Série A, table 3 · partner INVENTED Ben · 52,00 %", game["summary"])

    def test_places_in_imps_go_by_the_result_of_ffbridge(self):
        with patch.object(games, "_session_club_context", return_value={"scoring": "imp"}):
            game = self._play((-3.0, 2, "NS"), (12.0, 1, "NS"), (3.0, 1, "EW"), (-12.0, 2, "EW"))
        self.assertEqual((game["percentage"], game["imps"]), (None, -3.0))
        self.assertIn("finished 2nd of 2 North-South, 3rd of 4 overall (TH. 7)", game["summary"])
        self.assertTrue(game["summary"].endswith("-3,00 IMP"), game["summary"])

    def test_nobody_has_a_place_before_the_results(self):
        game = self._play((0.0, 1, "NS"), (0.0, 1, "NS"), (0.0, 1, "EW"))
        for name in ("local_rank", "direction_rank", "direction_team_count", "general_rank", "general_team_count"):
            self.assertIsNone(game[name], name)
        self.assertNotIn("finished", game["summary"])

    def test_the_club_of_a_national_game_is_the_pair_s_own(self):
        """Also when the player's own answer doesn't name it."""
        self.rows["104"] = [
            _pair(2, 60.0, 1, club=5000002), {**self.ann, "simultaneousId": 5000001}, _pair(3, 40.0, 3, club=5000001),
        ]
        game = self._lookup()["games"][0]
        self.assertEqual((game["local_rank"], game["team_count"], game["club_code"]), (1, 2, "5000001"))

    def test_what_is_not_known_is_left_out(self):
        self.rows["104"] = []
        self.personal["104"] = {"simultaneousId": None, "team": self.ann["team"], "orientation": "NS"}
        game = self._lookup()["games"][0]
        self.assertIsNone(game["local_rank"])
        self.assertTrue(game["summary"].endswith(" · INVENTED Ann North, INVENTED Ben South"), game["summary"])
        for word in ("None", "finished", "équipes", "Série", "%"):
            self.assertNotIn(word, game["summary"])

    def _break_two_games(self):
        """The newest game has no rows that can be read; FFBridge answers 102 with an error."""
        self.rows["104"] = [{"team": "?"}]
        self.personal["102"] = _http_error(500)

    def test_a_bad_game_does_not_hide_the_others(self):
        self._break_two_games()
        found = self._lookup()
        self.assertEqual([game["session_id"] for game in found["games"]], ["104", "103", "101"])
        self.assertEqual([game["local_rank"] for game in found["games"]], [None, 2, 2])
        self.assertEqual([(row["session_id"], row["error"]) for row in found["game_errors"]], [("104", "game_details_error"), ("102", "upstream_ranking_error")])
        self.assertFalse(found["coverage_complete"])
        bad = found["games"][0]
        self.assertEqual((bad["player_name"], bad["club_code"], bad["group_id"], bad["team_id"]), ("INVENTED Ann", "5000001", "77", 1))

    def test_an_answer_that_is_not_json_does_not_hide_the_others(self):
        self.personal["102"] = requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)
        listed, unread = create.live_sessions_since_index(ANN, [])
        self.assertEqual(([row["session_id"] for row in listed], unread), (["104", "103", "101"], ["game of 2026-12-02"]))

    def test_a_bad_game_does_not_hide_the_others_in_the_list_of_games(self):
        self._break_two_games()
        listed, unread = create.live_sessions_since_index(ANN, [])
        self.assertEqual([row["session_id"] for row in listed], ["104", "103", "101"])
        self.assertEqual(unread, ["game of 2026-12-02"])
        self.assertEqual({row["club"] for row in listed}, {"Club Invented"})

    def test_the_latest_game_and_today_s_games(self):
        self._break_two_games()
        latest = games.last_game("9000001", ["5000001"])
        self.assertEqual((latest["game"]["session_id"], latest["coverage_complete"]), ("104", False))
        self.personal["104"] = _http_error(500)
        latest = games.last_game("9000001", ["5000001"])
        self.assertEqual((latest["game"]["session_id"], latest["coverage_complete"]), ("103", False))
        self.assertEqual([row["session_id"] for row in latest["game_errors"]], ["104"])
        today = games.played_today("9000001", ["5000001"])
        self.assertTrue(today["played"])
        self.assertEqual([game["session_id"] for game in today["games"]], ["103", "101"])

    def test_errors_for_every_game_are_an_error(self):
        self.personal = dict.fromkeys(self.rows, _http_error(500))
        with self.assertRaises(requests.HTTPError):
            self._lookup()
        self.personal = {**dict.fromkeys(self.rows, self.ann), "102": requests.ConnectionError("no connection")}
        with self.assertRaises(requests.ConnectionError):
            self._lookup()

    def test_no_connection_for_the_details_is_not_tried_for_every_game(self):
        with patch.object(create.mlBridgeFFLib, "get_session_ranking", side_effect=requests.ReadTimeout("30 s")) as ranking:
            with self.assertRaises(requests.Timeout):
                self._lookup()
        self.assertEqual(ranking.call_count, 1)


class RepeatedQuestionTests(unittest.TestCase):
    """Ann played in game 104, today, and not in the three others."""

    def setUp(self):
        ann = _pair(1, 55.5, 1, (500, "Ann", "INVENTED"), (501, "Ben", "INVENTED"))
        self.answers = {"104": ann}
        days = {"104": 0, "103": 1, "102": 2, "101": 20}
        candidates = [
            {"session_id": number, "date": (date.today() - timedelta(days=back)).isoformat(), "session_label": "Tournoi"}
            for number, back in days.items()
        ]

        def personal(session_id, _license):
            answer = self.answers.get(session_id)
            if isinstance(answer, Exception):
                raise answer
            return answer

        self.personal = Mock(side_effect=personal)
        create._live_since_index_cache.clear()
        self.addCleanup(create._live_since_index_cache.clear)
        for patcher in (
            patch.dict(games._absent, clear=True),
            patch.object(games, "_candidate_sessions", return_value=candidates),
            patch.object(games, "_personal_ranking", self.personal),
            patch.object(games, "_session_club_context", return_value={}),
            patch.object(create.mlBridgeFFLib, "get_session_ranking", return_value=[ann]),
            patch.object(create, "ensure_lancelot_auth", return_value=create.LancelotAuth("t", "1", "9999999")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _asked(self, question) -> list[str]:
        self.personal.reset_mock()
        question()
        return [call.args[0] for call in self.personal.call_args_list]

    def _all_games(self, player=ANN):
        return games._lookup(player.license_number, target_date=None, clubs=None, first_only=False, resolved=player)

    def test_ffbridge_is_asked_once_about_an_older_game(self):
        """Today's and yesterday's games can still be published at any time."""
        self.assertEqual(self._asked(self._all_games), ["104", "103", "102", "101"])
        self.assertEqual(self._asked(self._all_games), ["104", "103"])
        self.assertEqual([game["session_id"] for game in self._all_games()["games"]], ["104"])
        ben = create.ResolvedPlayer("501", "9000002", "9000002", "701")
        del self.answers["104"]
        self.assertEqual(self._asked(lambda: self._all_games(ben)), ["104", "103", "102", "101"])
        later = games.time.monotonic() + 601
        with patch.object(games.time, "monotonic", return_value=later):
            self.assertEqual(self._asked(self._all_games), ["104", "103", "102", "101"])

    def test_the_list_does_not_ask_about_the_games_that_it_has(self):
        self.answers["101"] = _http_error(500)
        index = [{"session_id": number, "date": "2026-12-01"} for number in ("104", "102")]
        found = []
        self.assertEqual(self._asked(lambda: found.append(create.live_sessions_since_index(ANN, index))), ["103", "101"])
        listed, unread = found[0]
        self.assertEqual((listed, len(unread)), ([], 1))


class SilentClubTests(unittest.TestCase):
    """The lists of games of clubs that don't answer."""

    CLUBS = [{"group_id": str(number), "club_code": f"500000{number}", "club_name": f"Club {number}"} for number in (1, 2, 3)]

    def _sessions(self, *silent):
        def answer(path, params=None):
            number = path.split("/")[2]
            if number in silent:
                raise silent_errors[number]
            return [{"date": "2026-12-02T14:00:00+01:00", "session": {"id": 100 + int(number)}}]

        silent_errors = {"1": requests.ReadTimeout("slow"), "2": requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)}
        errors = []
        with patch.object(create.mlBridgeFFLib, "lancelot_get", side_effect=answer) as asked:
            try:
                rows = games._club_sessions(self.CLUBS, errors)
            finally:
                self.asked = asked.call_count
        return [row["session_id"] for row in rows], [row["club_code"] for row in errors]

    def test_one_silent_club_does_not_hide_the_games_of_the_others(self):
        self.assertEqual(self._sessions("1"), (["102", "103"], ["5000001"]))
        self.assertEqual(self._sessions("2"), (["101", "103"], ["5000002"]))

    def test_a_second_silent_club_ends_the_search(self):
        with self.assertRaises(requests.RequestException):
            self._sessions("1", "2")
        self.assertEqual(self.asked, 2)


class UnknownClubTests(unittest.TestCase):
    """Ann played at two clubs; FFBridge has no group of 5000009 in its current season."""

    def setUp(self):
        self.groups = {"77": {"group_id": "77", "season_id": 9, "club_id": "1", "club_migration_id": "2", "club_code": "5000001", "club_name": "Club Invented"}}
        session = {"session_id": "104", "date": create.datetime.now().date().isoformat(), "session_label": "Tournoi", **self.groups["77"]}
        ann = _pair(1, 55.5, 1, (500, "Ann", "INVENTED"), (501, "Ben", "INVENTED"))
        self.index = [
            {"session_id": str(number), "date": session["date"], "organization_id": club, "club": f"Club {club}"}
            for number, club in ((90, "5000009"), (91, "5000001"))
        ]
        create._live_since_index_cache.clear()
        self.addCleanup(create._live_since_index_cache.clear)
        for patcher in (
            patch.object(games, "_club_catalog", return_value=list(self.groups.values())),
            patch.object(games, "_direct_group", side_effect=lambda token: self.groups.get(token)),
            patch.object(games, "_club_sessions", side_effect=lambda clubs, errors: [session] if clubs else []),
            patch.object(games, "_indexed_baseline", return_value=self.index[0]),
            patch.object(games, "_simultaneous_sessions", return_value=[]),
            patch.object(games, "_personal_ranking", side_effect=lambda number, _: ann if number == "104" else None),
            patch.object(games, "_session_club_context", return_value={}),
            patch.object(create.mlBridgeFFLib, "get_session_ranking", return_value=[ann]),
            patch.object(create, "ensure_lancelot_auth", return_value=create.LancelotAuth("t", "1", "9999999")),
            patch.object(create, "resolve_player_query", return_value=(ANN, "INVENTED Ann")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_an_unknown_club_does_not_hide_the_games_of_the_others(self):
        listed, unread = create.live_sessions_since_index(ANN, self.index)
        self.assertEqual(([row["session_id"] for row in listed], unread), (["104"], ["games of club 5000009"]))
        with patch.object(create, "resolve_player", return_value=ANN), patch.object(
            create, "fetch_other_player_source_sessions", return_value=self.index
        ), patch.object(create.bridgeplus, "gap_session_entries", return_value=[]), patch.object(
            create.bridgeinter, "gap_session_entries", return_value=[]
        ), patch.object(create, "_person_name_parts", return_value=("INVENTED", "Ann")), patch.object(create, "cached_frame_usable", return_value=False):
            answer = create.list_source_sessions("500")
        self.assertEqual({row["session_id"] for row in answer["sessions"]}, {"104", "91", "90"})
        self.assertEqual(answer["incomplete"], "FFBridge's games of club 5000009 could not be read just now. A newer game may be missing.")

    def test_a_club_that_answers_with_an_error_does_not_hide_the_others_either(self):
        real = games.resolve_clubs
        with patch.object(games, "resolve_clubs", side_effect=lambda clubs: real(clubs) if clubs == ["5000001"] else (_ for _ in ()).throw(_http_error(500))):
            listed, unread = create.live_sessions_since_index(ANN, self.index)
        self.assertEqual(([row["session_id"] for row in listed], unread), (["104"], ["games of club 5000009"]))

    def test_a_club_that_the_visitor_names_must_exist(self):
        with self.assertRaisesRegex(ValueError, "Unknown current-season FFBridge club '5000009'"):
            games.last_game("9000001", ["5000001", "5000009"])


if __name__ == "__main__":
    unittest.main()
