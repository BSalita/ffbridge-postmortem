"""A click ends the run that is loading a game. The next run opens the game that was chosen, not the one before."""
import itertools
import pathlib
import unittest
from unittest.mock import patch

import duckdb
import polars as pl
import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException
from streamlit.runtime.state.safe_session_state import SafeSessionState
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ElementTree

import ffbridge_postmortem_api_client as client
import ffbridge_postmortem_create as create
import ffbridge_postmortem_service as service
import ffbridge_session_predictions as predictions
import ffbridge_streamlit
import test_ffbridge_archive_keeps_clubs as clubs

# License: Lancelot id, name, games (newest first). A game has as many boards as its last digit says.
PLAYERS = {"555": (10, "Paul ONE", ("103", "102", "109")), "777": (20, "Anna TWO", ("204", "205")), "888": (30, "Anna THREE", ("306",))}
BROKEN = "109"
LIST, BUILD, BOARDS, META = "list_source_sessions", "generate_and_wait", "postmortem_dataframe", "postmortem_meta"  # asked in this order


def _license(player) -> str:
    number = str(player).split(":")[-1]
    return number if number in PLAYERS else next(license for license, (person, *_) in PLAYERS.items() if str(person) == number)


def _ids(player) -> dict:
    return {"player_id": str(PLAYERS[_license(player)][0]), "player_license_number": _license(player), "classic_person_id": None}


def _report(page) -> None:
    """In place of the report's tables: its game, and the number of boards that its queries find."""
    boards = page.get_session_duckdb_connection().execute("SELECT COUNT(*) FROM self").fetchone()[0]
    st.text(f"{st.session_state.button_title} of game {st.session_state.session_id}, {boards} boards")


def _show_sql(page: AppTest) -> None:
    page.sidebar.checkbox(key="show_sql_query_checkbox").check()


def _choose(game: str, key: str = "club_session_ids_selectbox"):
    def act(page: AppTest) -> None:
        box = page.sidebar.selectbox(key=key)
        box.select(next(option for option in box.options if game in option))
    return act


def _address(page: AppTest) -> dict:
    values = {name: page.query_params[name] for name in ("player_id", "session_id", "lang")}
    return {name: value if isinstance(value, str) else value[0] for name, value in values.items()}  # older Streamlit versions give lists


def _type(text: str):
    return lambda page: page.sidebar.text_input(key="player_search_input").input(text)


class EarlyClickTests(unittest.TestCase):
    def setUp(self):
        self.asked = []  # the questions to the service, and the games to build
        self.click_during = None  # the question during which the visitor clicks
        self.incomplete = {}
        self.without_report = ()
        st.cache_data.clear()  # the page keeps the entered games of a player for ten minutes
        self.addCleanup(st.cache_data.clear)
        for module, name in ((client, "resolve_player"), *((client, name) for name in (LIST, "last_game", BUILD, BOARDS, META))):
            self._answer(module, name, getattr(self, f"_{name}"))
        self._answer(create, "ensure_lancelot_auth", lambda **_: create.LancelotAuth("token", "1", "2"))
        self._answer(create, "_resolve_player_from_index", lambda player: None)
        self._answer(create, "_person_name_parts", lambda license: PLAYERS[license][1].split()[::-1])
        self._answer("mlBridge.mlBridgeFFLib", "search_persons", self._search_persons)
        self._answer("mlBridge.mlBridgeFFIndexLib", "load_persons", pl.DataFrame)
        self._answer("ffbridge_entry_list", "entries_with_forecast", lambda *_, **__: [
            {"date": "2026-12-27T14:00:00", "label": "Entered game", "group_session_id": "7001", "pairs": 20}])
        self._answer("ffbridge_entry_list", "forecast_group_session", lambda *_, **__: {"session": {"label": "Entered game"}, "pairs": 20})
        self._answer("ffbridge_session_predictions", "cached_session_predictions", lambda df, *_: (
            df.with_columns(Pct_NS_Pred=0.5), {"predictions_available": True}))
        self._answer("mlBridge.mlBridgePostmortemLib", "attach_hand_expectations", lambda con, df: None)
        self._answer("mlBridge.mlBridgePostmortemLib.PostmortemBase", "write_standard_report", _report)

    def _answer(self, target, name, answer) -> None:
        def asked(*args, **kwargs):
            self.asked.append(name)
            if name == self.click_during:
                self.click_during = None
                raise StopException()  # what Streamlit does with a run when the visitor clicks
            return answer(*args, **kwargs)

        patcher = patch(f"{target}.{name}", asked) if isinstance(target, str) else patch.object(target, name, asked)
        patcher.start()
        self.addCleanup(patcher.stop)

    # The service's answers.

    def _resolve_player(self, player) -> dict:
        return _ids(player)

    def _list_source_sessions(self, player) -> dict:
        games = [{"session_id": game, "date": f"2026-08-{28 - i}", "description": f"Game {game}", "team_id": "1", "group_id": "7"}
                 for i, game in enumerate(PLAYERS[_license(player)][2])]
        return {**_ids(player), "sessions": games, **self.incomplete}

    def _last_game(self, player) -> dict:
        return {**_ids(player), "found": False, "game": None}

    def _generate_and_wait(self, player, session_id) -> dict:
        self.asked.append(session_id)
        if session_id == BROKEN:
            raise client.FfbridgeApiClientError("This game can't be read.")
        return {**_ids(player), "status": "cached", "sessions": [{"session_id": session_id, "status": "cached"}]}

    def _postmortem_dataframe(self, player, session_id) -> pl.DataFrame:
        if session_id in self.without_report:
            answer = {"no_report": "No report: both directions.", "no_report_fr": "Pas de rapport.", "meta": self._postmortem_meta(player, session_id)}
            raise client.FfbridgeApiClientError(answer["no_report"], status_code=409, answer=answer)
        return clubs._club(PLAYERS[_license(player)][0], boards=int(session_id[-1]))

    def _postmortem_meta(self, player, session_id) -> dict:
        person, name, _ = PLAYERS[_license(player)]
        return {"session_id": session_id, "player_id": _license(player), "matched_player_id": str(person), "partner_id": str(person + 1),
                "player_direction": "N", "partner_direction": "S", "pair_direction": "NS", "opponent_pair_direction": "EW",
                "player_name": name, "partner_name": "Partner", "game_date": "2026-08-28"}

    def _search_persons(self, name, token) -> list:
        return [{"id": str(person), "ffbId": license, "firstName": full.split()[0], "lastName": full.split()[1]}
                for license, (person, full, _) in PLAYERS.items() if name.lower() in full.lower()]

    # The visitor.

    def _open(self, click_during: str | None = None, **address: str) -> AppTest:
        page = AppTest.from_file(str(pathlib.Path(service.__file__).with_name("ffbridge_streamlit.py")), default_timeout=120)
        page.query_params.update({"player_id": "555", "session_id": "103", **address})
        self.click_during = click_during
        return page.run()

    def _act(self, page: AppTest, act, click_during: str | None = None, click=_show_sql) -> AppTest:
        """The visitor does something, and does the next thing already while the page asks the service a question."""
        shown, self.click_during = page._tree, click_during
        act(page)
        for box in (*page.sidebar.selectbox, *page.sidebar.text_input):
            box.set_value(box.value)
        page.run()
        self.assertIsNone(self.click_during, "the page did not ask this question")
        if click_during:
            if not page.sidebar.checkbox:  # the new sidebar was not drawn yet: the browser shows the old one and sends its values
                page._tree = shown
                for button in page.sidebar.button:
                    button.set_value(False)
            click(page)
            page.run()
        return page

    def _shows(self, page: AppTest, game: str, player: str = "555", report: str = "Summarize", language: str = "en") -> None:
        """The report, its tables, the boxes and the address are all of this game, also after one more click."""
        for _ in range(2):
            self.assertEqual([[item.value for item in kind] for kind in (page.exception, page.error)], [[], []])
            self.assertEqual([text.value for text in page.main.text], [f"{report} of game {game}, {game[-1]} boards"])
            box = page.sidebar.selectbox(key="club_session_ids_selectbox")
            self.assertIn(f"Game {game}", box.value)
            self.assertEqual(len(box.options), len(PLAYERS[player][2]))
            self.assertEqual(_address(page), {"player_id": player, "session_id": "latest" if game == PLAYERS[player][2][0] else game, "lang": language})
            page.run()

    def test_a_game_chosen_in_the_box(self):
        for language, question in (("en", BUILD), ("en", BOARDS), ("en", META), ("fr", BUILD)):
            with self.subTest(language, question=question):
                page = self._open(lang=language)
                self._shows(page, "103", language=language)
                self._shows(self._act(page, _choose("102"), question), "102", language=language)
                self.assertTrue(page.session_state.show_sql_query)

    def test_a_typed_license_or_name(self):
        for typed, questions in (("777", ("resolve_player", LIST, BUILD, META)), ("Two", ("search_persons", LIST, BUILD, META))):
            for question in questions:
                with self.subTest(typed, question=question):
                    self._shows(self._act(self._open(), _type(typed), question), "204", "777")

    def test_a_report_that_fails_at_its_end_leaves_nothing_of_the_player_before(self):
        """The tables are still those of the game before. The next click must not show them under the new name."""
        for text in ("777", "Two"):
            with self.subTest(text):
                page = self._open()
                with patch("ffbridge_deal_check.deal_mismatch_notice", side_effect=ValueError("broken")):
                    page = self._act(page, _type(text)).run()
                self.assertEqual([shown.value for shown in page.main.text], [])
                self.assertIn("broken", page.error[0].value)

    def test_a_click_just_before_a_typed_players_game_is_noted(self):
        """Streamlit ends a run before it keeps a value. The next run must still know that a game is wanted."""
        keep = SafeSessionState.__setitem__

        def click(state, key, value):
            if key == self.click_during and value:
                self.click_during = None
                raise StopException()
            keep(state, key, value)

        with patch.object(SafeSessionState, "__setitem__", click):
            self._shows(self._act(self._open(), _type("777"), "game_to_open"), "204", "777")

    def test_one_of_several_matching_players(self):
        for question in (LIST, BUILD):
            with self.subTest(question):
                page = self._act(self._open(), _type("Anna"))
                self._shows(self._act(page, _choose("THREE", "player_search_match_selection"), question), "306", "888")

    def test_a_link(self):
        for question in (LIST, BUILD, META):
            with self.subTest(question):
                self._shows(self._open(question, session_id="102").run(), "102")

    def test_the_next_click_can_be_any_other_one(self):
        for name, click, shown in (
            ("report", lambda page: page.sidebar.button(key="Summarize_Briefly").click(), {"report": "Summarize_Briefly"}),
            ("language", lambda page: page.sidebar.selectbox(key="report_language").select("fr"), {"language": "fr"}),
            ("sample count", lambda page: page.sidebar.number_input(key="single_dummy_sample_count_number_input").set_value(12), {}),
        ):
            with self.subTest(name):
                self._shows(self._act(self._open(), _choose("102"), BUILD, click), "102", **shown)

    def test_the_later_of_two_choices_counts(self):
        for first, question, second, shown in (
            (_choose("102"), BUILD, _choose("103"), ("103",)),
            (_choose("102"), BUILD, _type("777"), ("204", "777")),
            (_type("777"), "resolve_player", _choose("102"), ("102",)),
            (_type("777"), LIST, _choose("102"), ("204", "777")),  # the box of the player before is no longer known
        ):
            with self.subTest(shown, question=question):
                self._shows(self._act(self._open(), first, question, second), *shown)

    def test_a_game_and_a_text_during_one_wait(self):
        """Streamlit hands over both at once, and which came first is unknown. The typed player counts; a text that leads to nobody does not lose the game."""
        text_first = ElementTree.get_widget_states

        def game_first(tree):  # the callbacks run in the order in which the browser sends the widgets
            states = text_first(tree)
            widgets = list(states.widgets)
            del states.widgets[:]
            states.widgets.extend(reversed(widgets))
            return states

        for typed, shown in (("777", ("204", "777")), ("Two", ("204", "777")), ("Jo", ("102",)), ("999", ("102",))):
            for order in (text_first, game_first):
                with self.subTest(typed, order=order.__name__), patch.object(ElementTree, "get_widget_states", order):
                    page = self._act(self._open(), lambda page: (_choose("102")(page), _type(typed)(page)))
                    if typed == "999":
                        self.assertIn("Error looking up license 999", page.error[0].value)
                        page.run()
                    self._shows(page, *shown)
                    self._shows(self._act(page, _choose("205" if shown[-1] == "777" else "103")), *(("205", "777") if shown[-1] == "777" else ("103",)))

    def test_a_question_goes_to_the_chosen_game(self):
        page = self._act(self._open(), _show_sql)
        self._act(page, _choose("102"), BUILD, lambda page: page.chat_input[0].set_value("SELECT DISTINCT Board FROM self"))
        self.assertEqual((page.session_state.session_id, len(page.exception), len(page.error)), (102, 0, 0))
        self.assertIn("Result is a dataframe of 2 rows.", [text.value for text in page.main.text])

    def test_a_game_that_cannot_be_opened_is_not_tried_at_every_click(self):
        for name, choose in (
            ("box", lambda: self._act(self._open(), _choose(BROKEN))),
            ("box, early click", lambda: self._act(self._open(), _choose(BROKEN), BUILD)),
            ("link", lambda: self._open(session_id=BROKEN)),
            ("link, early click", lambda: self._open(BUILD, session_id=BROKEN).run()),
        ):
            with self.subTest(name):
                self.asked.clear()
                page = choose()
                for _ in range(3):
                    self.assertEqual({error.value for error in page.error}, {"This game can't be read."})
                    self.assertEqual((len(page.exception), len(page.main.text), self.asked.count(BROKEN)), (0, 0, 1))
                    page.run()
                self._shows(self._act(page, _choose("102"), BUILD), "102")

    def test_an_unknown_name(self):
        """The page says so, and shows neither an exception nor the report of the player before."""
        page = self._act(self._open(), _type("Nobody"))
        for _ in range(2):
            self.assertEqual([exception.value for exception in page.exception], [])
            self.assertEqual(["'Nobody'" in error.value for error in page.error], [True, True])  # in the sidebar and beside it
            self.assertEqual(len(page.main.text), 0)
            page.run()
        self._shows(self._act(page, _type("Two")), "204", "777")

    def test_no_report_buttons_without_a_game(self):
        """A report button would calculate the figures of a game that the page doesn't show. The message goes with the next player."""
        for name, act in (("unknown name", _type("Nobody")), ("several names", _type("Anna")), ("game that can't be read", _choose(BROKEN))):
            with self.subTest(name):
                page = self._act(self._open(), act)
                self.assertEqual([button.key for button in page.sidebar.button], [])
                self._shows(self._act(page, _type("777")), "204", "777")

    def test_a_list_of_games_that_cannot_be_read(self):
        """A click ends the first reading of the list, and the second one fails. The page says so, and the next player opens."""
        page = self._open()
        with patch.object(client, LIST, side_effect=StopException()):
            self._act(page, _type("Two"))
        with patch.object(client, LIST, side_effect=ValueError("This list can't be read.")):
            page.run()
        self.assertEqual([exception.value for exception in page.exception], [])
        self.assertIn("This list can't be read.", page.error[0].value)
        self._shows(self._act(page, _type("555")), "103")

    def test_a_game_without_a_report(self):
        self.without_report = ("102",)
        page = self._act(self._open(), _choose("102"), BUILD)
        for _ in range(2):
            self.assertEqual((page.session_state.session_id, len(page.exception), len(page.error), len(page.main.text)), (102, 0, 0, 0))
            self.assertIn("No report: both directions.", "".join(info.value for info in page.info))
            page.run()
        self._shows(self._act(page, _choose("103"), BUILD), "103")

    def test_the_page_still_says_that_a_newer_game_may_be_missing(self):
        self.incomplete = {"incomplete": "FFBridge's games of club X could not be read just now."}
        page = self._act(self._open(), _type("777"), BUILD)
        self._shows(page, "204", "777")
        for part in (page.main, page.sidebar):
            self.assertEqual(["so a newer game may be missing." in warning.value for warning in part.warning], [True])

    def test_a_game_and_a_forecast(self):
        """The later choice is shown. The game is not lost when a forecast was asked for while it was loading."""
        forecast = _choose("Entered game", "entry_forecast_selectbox")
        page = self._act(self._open(), _choose("102"), BUILD, forecast)
        for _ in range(2):
            self.assertEqual([title.value for title in page.subheader], ["Pre-game forecast: Entered game"])
            self.assertEqual((len(page.main.text), len(page.exception), len(page.error)), (0, 0, 0))
            page.run()
        self._shows(self._act(page, lambda page: page.sidebar.selectbox(key="entry_forecast_selectbox").select_index(0)), "102")
        self._shows(self._act(self._act(page, forecast), _choose("103"), BUILD), "103")
        self.assertEqual(page.sidebar.selectbox(key="entry_forecast_selectbox").index, 0)

    def test_a_report_whose_figures_are_calculated_first(self):
        for report, work in (("AI_Predictions", "cached_session_predictions"), ("Hand_Expectations", "attach_hand_expectations")):
            with self.subTest(report):
                self.asked.clear()
                page = self._act(self._open(), lambda page: page.sidebar.button(key=report).click(), work)
                self._shows(page, "103", report=report)
                self.assertEqual(self.asked.count(work), 2)  # the run that the click ended, and the next one


class _ClickedState:
    """st.session_state, with a click at its n-th use: Streamlit ends a run wherever the run uses it."""

    def __init__(self, values: dict, clicked_at: int):
        self.__dict__.update(values=values, uses=itertools.count(1), clicked_at=clicked_at)

    def _use(self) -> dict:
        if next(self.uses) == self.clicked_at:
            raise StopException()
        return self.values

    def __contains__(self, name) -> bool:
        return name in self._use()

    def get(self, name, default=None):
        return self._use().get(name, default)

    def __getattr__(self, name):
        return self._use()[name]

    def __setattr__(self, name, value) -> None:
        self._use()[name] = value


class PredictedTableTests(unittest.TestCase):
    def test_a_click_while_the_predicted_table_is_put_in_place(self):
        """The next report needs a table, and the predictions in it if the marks say that they are there."""
        boards = pl.DataFrame({"Board": [1, 2]})
        answer = (boards.with_columns(Pct_NS_Pred=0.5), {"predictions_available": True})
        for clicked_at in itertools.count(1):
            with duckdb.connect() as con, patch.object(predictions, "cached_session_predictions", return_value=answer):
                con.register("boards", boards)
                con.execute("CREATE TABLE self AS SELECT * FROM boards")
                values = {"con": con, "df": boards, "session_id": 103}
                finished = False
                with patch("streamlit.session_state", _ClickedState(values, clicked_at)):
                    try:
                        ffbridge_streamlit._attach_session_predictions()
                        finished = True
                    except StopException:
                        pass
                columns = [row[0] for row in con.execute("DESCRIBE self").fetchall()]
                self.assertIn("Board", columns)
                if finished or values.get("predictions_cached") or "Pct_NS_Pred" in values["df"].columns:
                    self.assertIn("Pct_NS_Pred", columns, clicked_at)
            if finished:
                break
        self.assertGreater(clicked_at, 6)


if __name__ == "__main__":
    unittest.main()
