"""A player who sat North-South on some boards and East-West on others gets a sentence with FFBridge's official result, not half a report."""
import json
import os
import pathlib
import unittest
from datetime import date
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import ffbridge_postmortem_api_client as client
import ffbridge_postmortem_api_server as api
import ffbridge_postmortem_create as create
import ffbridge_postmortem_group_job as group_job
import ffbridge_postmortem_service as service
import test_ffbridge_archive_keeps_clubs as clubs

ENGLISH = (
    "There is no report for this game because Player 10 sat both North-South and East-West, and a report covers "
    "only one direction; "
)
FRENCH = (
    "Il n'y a pas de rapport pour cette partie, car Player 10 a joué en Nord-Sud et en Est-Ouest et un rapport ne "
    "couvre qu'une seule orientation ; "
)
OFFICIAL = "FFBridge's official result over all the boards is 64.50%, 2nd of 3 pairs."
OFFICIAL_FR = "le résultat officiel de la FFBridge sur l'ensemble des donnes est de 64,50 %, 2e sur 3 paires."


def _game(**club) -> pl.DataFrame:
    """Players 10 and 11 sit North-South on boards 1 and 2, East-West on boards 3 and 4. All others keep their direction."""
    names = {f"Player_{kind}_{seat}": prefix + number for kind, prefix in (("ID", ""), ("Name", "Player "))
             for seat, number in (("E", "10"), ("W", "11"))}
    second = clubs._club(14, **club).with_columns(pl.col("Board") + 2, **{name: pl.lit(value) for name, value in names.items()})
    return pl.concat([clubs._club(10, **club), second])


def _pair(team: int, first: int, score: float, rank: int, direction: str = "NS", **more) -> dict:
    players = {f"player{number}": {"id": first + number - 1, "firstName": "", "lastName": f"Player {first + number - 1}"}
               for number in (1, 2)}
    return {"sessionScore": score, "rank": rank, "orientation": direction, "section": "A", "tableNumber": 1,
            "team": {"id": team, **players}, **more}


RANKING = [_pair(903, 14, 70.0, 1), _pair(901, 10, 64.5, 2), _pair(902, 12, 40.0, 3, "EW")]


class BothWaysTests(unittest.TestCase):
    """Game 100 is archived; FFBridge's own ranking of it is in the cache folder."""

    _archive = clubs.ArchiveKeepsClubsTests._archive

    def setUp(self):
        clubs.ArchiveKeepsClubsTests.setUp(self)
        self.addCleanup(service._player_sessions_cache.clear)
        self._archive(_game(), age=3600)
        self._save_ranking(RANKING)
        self.http = TestClient(api.app)

    def _save_ranking(self, rows: list) -> None:
        path = self.cache / "rankings" / "100.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")

    def _get(self, path: str, **params) -> dict:
        response = self.http.get(path, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_every_answer_about_the_game_says_why_and_gives_the_official_result(self):
        for path, params in (
            ("meta", {}),
            ("boards", {}),
            ("schema", {}),
            ("sql", {"sql": "SELECT Board FROM self"}),
            ("score-source", {}),
            ("predictions/boards", {}),
            ("predictions/rankings", {}),
        ):
            for session in ({"session_id": "100"}, {}):  # named, or as the latest game
                with self.subTest(path=path, session=session):
                    answer = self._get(f"/postmortems/10/{path}", **params, **session)
                    self.assertEqual(answer["no_report"], ENGLISH + OFFICIAL)
                    self.assertEqual(answer["no_report_fr"], FRENCH + OFFICIAL_FR)
                    self.assertEqual(answer["official_result"], {"percentage": 64.5, "imps": None, "place": 2, "pairs": 3})
                    self.assertEqual(answer["rows"], [])
                    meta = answer["meta"]
                    self.assertEqual((meta["session_id"], meta["game_date"], meta["partner_name"]), ("100", "2026-08-28", "Player 11"))
        for language, sentence in (("en", ENGLISH + OFFICIAL), ("fr", FRENCH + OFFICIAL_FR)):
            answer = self._get("/postmortems/10/score-source", session_id="100", language=language)
            self.assertEqual((answer["why"], answer["message"], answer["boards"]), ("both_directions", sentence, []))
        refused = self.http.get("/postmortems/10/parquet", params={"session_id": "100"})
        self.assertEqual((refused.status_code, refused.json()["no_report"]), (409, ENGLISH + OFFICIAL))

    def test_the_other_players_of_the_game_keep_their_report(self):
        for player, boards in (("12", [1, 2]), ("14", [3, 4])):
            frame, meta = service.load_postmortem(player, "100")
            self.assertEqual(frame.filter("Boards_I_Played")["Board"].to_list(), boards)
            self.assertEqual((frame.height, meta["data_source"]), (4, "hierarchical_archive"))
            self.assertNotIn("no_report", self._get(f"/postmortems/{player}/meta", session_id="100"))
            self.assertEqual(self._get(f"/postmortems/{player}/boards", session_id="100")["row_count"], 2)

    def test_reasons_for_no_official_result(self):
        twice = [*RANKING, _pair(904, 10, 41.0, 3, "EW")]
        for rows, english, french in (
            (twice, "FFBridge lists Player 10 in several pairs of this game, each with a result of its own.",
             "la FFBridge inscrit Player 10 dans plusieurs paires de cette partie, chacune avec son propre résultat."),
            ([], "FFBridge has not published the official result yet.", "la FFBridge n'a pas encore publié le résultat officiel."),
            ([RANKING[0], {**RANKING[1], "sessionScore": None}], "FFBridge has not published the official result yet.",
             "la FFBridge n'a pas encore publié le résultat officiel."),
            (RANKING[:1], "FFBridge's official result over all the boards can't be read just now.",
             "le résultat officiel de la FFBridge sur l'ensemble des donnes n'a pas pu être lu."),
        ):
            with self.subTest(english), patch.object(service, "_missing_results", {}):
                self._save_ranking(rows)
                with patch("ffbridge_session_predictions._fetch_ranking", return_value=rows) as fetch:
                    answers = [self._get("/postmortems/10/meta", session_id="100") for _ in range(2)]
                self.assertLessEqual(fetch.call_count, 1)
                for answer in answers:
                    self.assertEqual((answer["no_report"], answer["no_report_fr"]), (ENGLISH + english, FRENCH + french))
                    self.assertIsNone(answer["official_result"])

    def test_the_place_is_the_one_in_ffbridge_s_own_list(self):
        for rows, place in (
            ([_pair(903, 14, 70.0, 1), _pair(901, 10, 64.5, 2), _pair(902, 12, 80.0, 1, "EW")], ", 2nd of 2 pairs"),  # by direction
            ([_pair(903, 14, 70.0, 1), _pair(901, 10, 64.5, 1), _pair(902, 12, 40.0, 2)], ""),  # lists that have no name
        ):
            self._save_ranking(rows)
            told = self._get("/postmortems/10/meta", session_id="100")["no_report"]
            self.assertEqual(told, ENGLISH + f"FFBridge's official result over all the boards is 64.50%{place}.")

    def test_a_game_in_imps(self):
        self._archive(_game(pct=8.0).with_columns(Pct_EW=-pl.col("Pct_NS")), age=60)
        self._save_ranking([_pair(901, 10, 12.5, 1), _pair(902, 12, -12.5, 2, "EW")])
        answer = self._get("/postmortems/10/meta", session_id="100")
        self.assertEqual(answer["no_report"], ENGLISH + "FFBridge's official result over all the boards is +12.5 IMPs, 1st of 2 pairs.")
        self.assertEqual(
            answer["no_report_fr"],
            FRENCH + "le résultat officiel de la FFBridge sur l'ensemble des donnes est de +12,5 IMP, 1re sur 2 paires.",
        )

    def test_lists_of_games_mark_the_game(self):
        listed = {"player_id": "10", "sessions": [{"session_id": "100"}, {"session_id": "099"}]}
        with patch.object(create, "list_source_sessions", return_value=listed):
            marks = [row.get("no_report", "") for row in self._get("/source-sessions", player_id="10")["sessions"]]
            self.assertEqual((marks[0][:27], marks[1]), ("No report for this game: th", ""))
        with patch.object(create, "list_source_sessions", return_value={**listed, "player_id": "12"}):
            self.assertNotIn("no_report", json.dumps(self._get("/source-sessions", player_id="12")))
        for player, number in (("10", 1), ("14", 0)):
            _game().write_parquet(create.cache_parquet_path("100", player, self.cache))
            text = json.dumps(self._get("/sessions", player_id=player))
            self.assertEqual((text.count("No report for this game"), text.count("Pas de rapport pour cette partie")), (number, number))

    def test_nothing_is_built_for_an_archived_game_without_a_report(self):
        with patch.object(create, "generate_postmortems", side_effect=AssertionError("builds a report")):
            answer = self.http.post("/generate", params={"player_id": "10", "session_id": "100"}).json()
        self.assertEqual((answer["status"], answer["sessions"][0]["status"]), ("cached", "cached"))
        self.assertIn("No report for this game", answer["sessions"][0]["no_report"])

    def test_a_game_that_only_the_players_own_file_has(self):
        """Built for the player before the archive has a copy, as on the evening of the game."""
        entry = {"session_id": "200", "date": "2026-08-29", "series_id": "5"}
        _game(pct=0.0).with_columns(Pct_EW=pl.lit(0.0)).write_parquet(create.cache_parquet_path("200", "10", self.cache))
        with patch("ffbridge_session_predictions._fetch_ranking", return_value=[]), patch.object(service, "_missing_results", {}):
            answer = self._get("/postmortems/10/meta", session_id="200")
        self.assertEqual(answer["no_report"], ENGLISH + "FFBridge has not published the official result yet.")
        with patch.object(create, "generate_status", return_value={"player_id": "10", "status": "done", "results": [entry]}):
            self.assertIn("No report", self._get("/generate/1")["results"][0]["no_report"])

    def _finished(self, group: str = "Summarize") -> dict:
        statements = [{"id": "a", "title": "a", "sql": "SELECT Board FROM self"}]
        job = self.http.post("/postmortems/10/run-group", json={"session_id": "100", "group": group, "statements": statements}).json()
        for _ in range(500):
            status = self._get(f"/run-group/{job['job_id']}")
            if status["status"] in ("done", "failed"):
                return status
            clubs.time.sleep(0.02)
        raise AssertionError(status)

    def test_report_jobs_end_with_the_sentence(self):
        for group in ("Summarize_Briefly", "Summarize", "AI_Predictions"):
            with self.subTest(group):
                status = self._finished(group)
                result = self._get(f"/run-group/{status['job_id']}/result")
                for answer in (status, result):
                    self.assertEqual((answer["status"], answer["total"]), ("done", 0))
                    self.assertEqual((answer["no_report"], answer["no_report_fr"]), (ENGLISH + OFFICIAL, FRENCH + OFFICIAL_FR))
                self.assertEqual((result["sections"], result["meta"]["session_id"]), ([], "100"))

    def test_a_report_made_before_is_not_shown_again(self):
        with patch.object(service.both_ways, "REPORTS_FOR_BOTH_DIRECTIONS", True):
            job_id = self._finished()["job_id"]
        path = self.cache / "group_runs" / f"{job_id}.json"
        self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))["sections"]), 1)
        with patch.object(group_job, "_JOBS", {}):  # the next start of the service
            result = self._get(f"/run-group/{job_id}/result")
        self.assertEqual((result["sections"], result["no_report"]), ([], ENGLISH + OFFICIAL))

    def test_one_switch_brings_the_reports_back(self):
        with patch.object(service.both_ways, "REPORTS_FOR_BOTH_DIRECTIONS", True):
            self.assertEqual(self._get("/postmortems/10/boards", session_id="100")["row_count"], 2)
            self.assertNotIn("no_report", self._get("/postmortems/10/meta", session_id="100"))
            self.assertEqual(service.mark_left_out([{"session_id": "100"}], "10"), [{"session_id": "100"}])


class LatestGameTests(unittest.TestCase):
    """What FFBridge answers about a game that no copy is there of yet (300), and about archived game 100."""

    setUp = BothWaysTests.setUp
    _archive, _save_ranking, _get = BothWaysTests._archive, BothWaysTests._save_ranking, BothWaysTests._get

    def _latest(self, session_id: str, seats: list, route: str = "last") -> tuple[dict, int]:
        """The answer, and how many times the boards of the pair were asked for."""
        self.addCleanup(service._live_games.clear)
        boards = [{"lineup": {f"{seat}Player": {"id": player} for seat, player in zip(("north", "east", "south", "west"), players)}}
                  for players in seats]
        today = date.today().isoformat()
        candidate = {"session_id": session_id, "date": today, "session_label": "Club game", "club_code": "7", "group_id": "8"}
        with (
            patch.object(create, "resolve_player_from_index_query", return_value=None),
            patch.object(create, "ensure_lancelot_auth"),
            patch.object(create, "resolve_player_query", return_value=(create.ResolvedPlayer("10", "555", "555"), "Player 10")),
            patch.object(service.player_games, "_candidate_sessions", return_value=[candidate]),
            patch.object(service.player_games, "_personal_ranking", return_value=RANKING[1]),
            patch.object(service.player_games, "_session_club_context", return_value={}),
            patch.object(create.mlBridgeFFLib, "get_session_ranking", return_value=RANKING),
            patch.object(create.mlBridgeFFLib, "get_team_session_scores", return_value=boards) as asked,
        ):
            return self._get(f"/player-games/{route}", player="555"), asked.call_count

    def test_the_latest_game_comes_with_its_official_result_and_the_reason(self):
        for session_id, seats in (("100", []), ("300", [(10, 12, 11, 13), (14, 10, 15, 11)])):
            for route in ("last", "played-today"):
                with self.subTest(session_id, route=route):
                    answer, asked = self._latest(session_id, seats, route)
                    game = answer["games"][0]
                    self.assertLessEqual(asked, len(seats[:1]))
                    self.assertEqual((game["percentage"], game["general_rank"], game["general_team_count"]), (64.5, 2, 3))
                    self.assertIn("No report for this game: the player sat both", game["no_report"])
                    self.assertIn("Pas de rapport pour cette partie", game["no_report_fr"])
                    self.assertIn("64,50 % · No report for this game", answer["summary"])
                    self.assertNotIn("North,", answer["summary"].split(" · No report")[0])

    def test_a_live_game_without_a_report_is_not_built(self):
        self._latest("300", [(10, 12, 11, 13), (14, 10, 15, 11)])
        with patch.object(create, "generate_postmortems", side_effect=AssertionError("builds a report")):
            answer = self.http.post("/generate", params={"player_id": "10", "session_id": "300"}).json()
        self.assertIn("No report", answer["sessions"][0]["no_report"])
        told = self._get("/postmortems/10/meta", session_id="300")["no_report"]
        self.assertEqual(told, (ENGLISH + OFFICIAL).replace("Player 10", "PLAYER 10"))
        with patch.object(create, "list_source_sessions", return_value={"player_id": "10", "sessions": [{"session_id": "300"}]}):
            self.assertIn("No report", self._get("/source-sessions", player_id="10")["sessions"][0]["no_report"])

    def test_a_player_who_kept_one_direction_is_asked_about_once(self):
        for asked_before in (1, 0):
            answer, asked = self._latest("300", [(10, 12, 11, 13), (11, 14, 10, 15)])
            self.assertEqual(asked, asked_before)
            self.assertNotIn("no_report", answer["game"])
            self.assertIn("Player 10 North, ", answer["summary"].replace("PLAYER", "Player"))


class PageTests(unittest.TestCase):
    """The page itself, with invented answers of the service."""

    ANSWER = {
        "no_report": ENGLISH + OFFICIAL, "no_report_fr": FRENCH + OFFICIAL_FR,
        "meta": {"player_id": "555", "matched_player_id": "10", "player_name": "Player 10", "partner_id": "11",
                 "partner_name": "Player 11", "game_date": "2026-08-28", "session_id": "100"},
    }
    MARK = service.both_ways.LISTED
    GAME = {"session_id": "100", "date": "2026-08-28", "description": "2026-08-28 Club game", "group_id": "7", "team_id": "901", **MARK}

    def _open(self, sessions: list, *, listing: dict | None = None, latest: dict | None = None, **params) -> AppTest:
        ids = {"player_id": "10", "player_license_number": "555"}
        answer = {**self.ANSWER, "meta": {**self.ANSWER["meta"], "session_id": params.get("session_id", "100")}}
        refused = client.FfbridgeApiClientError(answer["no_report"], status_code=409, answer=answer)
        for name, given in (
            ("resolve_player", {"return_value": ids}),
            ("list_source_sessions", {"return_value": {**ids, "sessions": sessions, **(listing or {})}}),
            ("last_game", latest or {"return_value": {**ids, "found": False, "game": None}}),
            ("generate_and_wait", {"side_effect": lambda player, session_id: {
                "player_id": "10", "status": "cached", "sessions": [{"session_id": session_id, "status": "cached", **self.MARK}]}}),
            ("postmortem_dataframe", {"side_effect": refused}),
        ):
            patcher = patch.object(client, name, **given)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        for target, value in (("ffbridge_entry_list.entries_with_forecast", []), ("ffbridge_postmortem_create._person_name_parts", ("10", "Player"))):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        page = AppTest.from_file(str(pathlib.Path(service.__file__).with_name("ffbridge_streamlit.py")), default_timeout=120)
        for name, value in {"player_id": "555", **params}.items():
            page.query_params[name] = value
        return page.run()

    def _shown(self, page: AppTest) -> str:
        self.assertEqual([[item.value for item in kind] for kind in (page.exception, page.error)], [[], []])
        self.assertEqual((len(page.chat_input), page.session_state.df), (0, None))
        return "\n".join(item.value for item in (*page.info, *page.main.markdown))

    def test_a_bookmark_shows_the_sentence_and_marks_the_game(self):
        games = [self.GAME, {"session_id": "99", "date": "2026-08-20", "description": "2026-08-20 Another game"}]
        for language, sentence, mark, more in (
            ("en", ENGLISH + OFFICIAL, "(no report: both directions)", "Choose another game in the sidebar"),
            ("fr", FRENCH + OFFICIAL_FR, "(pas de rapport : deux orientations)", "choisissez une autre partie"),
        ):
            for bookmark in ({"session_id": "100"}, {}):  # a game, or the latest one
                with self.subTest(language, bookmark=bookmark):
                    page = self._open(games, lang=language, **bookmark)
                    shown = self._shown(page)
                    for text in (sentence, more, "### 2026-08-28 Club game", "/groups/7/sessions/100/pairs/901", 'data-no-report="both_directions"'):
                        self.assertIn(text, shown)
                    choice = page.sidebar.selectbox(key="club_session_ids_selectbox")
                    self.assertEqual(choice.options, [f"Latest, 2026-08-28 Club game {mark}", "99, 2026-08-20 Another game"])
                    self.assertEqual(choice.value, choice.options[0])
                    self.assertEqual(self.generate_and_wait.call_count, 1)

    def test_the_page_says_that_a_newer_game_may_be_missing(self):
        """Above the newest game and in the sidebar. An older game that was asked for is the right one."""
        games = [self.GAME, {**self.GAME, "session_id": "99", "date": "2026-08-20"}]
        partly = {"listing": {"incomplete": "FFBridge's games of club X could not be read just now."}}
        no_answer = {"latest": {"side_effect": client.FfbridgeApiClientError("read timeout")}}
        for language, notice in (("en", "so a newer game may be missing."), ("fr", "il manque peut-être une partie plus récente.")):
            for cause in (partly, no_answer, {}):
                for bookmark in ({}, {"session_id": "99"}):
                    with self.subTest(language, cause=cause, bookmark=bookmark):
                        page = self._open(games, lang=language, **cause, **bookmark)
                        self._shown(page)
                        self.assertEqual([notice in item.value for item in page.main.warning], [True] if cause and not bookmark else [])
                        self.assertEqual([notice in item.value for item in page.sidebar.warning], [True] if cause else [])

    def test_a_player_whose_games_all_have_no_report(self):
        shown = self._shown(self._open([self.GAME], lang="en"))
        self.assertIn(ENGLISH + OFFICIAL, shown)
        self.assertIn("None of the games in the list has a report", shown)
        self.assertIn("https://ffbridge-elo.7nt.info", shown)


if __name__ == "__main__":
    unittest.main()
