"""One player's license or old Classic id can be another player's Lancelot id."""
import pathlib
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import polars as pl

import ffbridge_player_game_service as games
import ffbridge_postmortem_archive as archive
import ffbridge_postmortem_create as create
import ffbridge_postmortem_normalized as normalized
import ffbridge_postmortem_service as service
import ffbridge_streamlit as app
from test_ffbridge_archive_keeps_clubs import _club

# Ben's license is Ann's Lancelot id. Ann's Classic id is Cleo's Lancelot id.
PERSONS = pl.DataFrame(
    {
        "lancelot_person_id": ["500", "600", "700"],
        "license_number": ["9000001", "500", "9000003"],
        "classic_person_id": ["700", "900", "901"],
        "display_name": ["Ann Invented", "Ben Invented", "Cleo Invented"],
    }
)


class State(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


class PlayerNumberTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.production = root / "hierarchical"
        # Game 101 is Ann's club and Cleo's club, 102 Cleo's alone, 103 Ben's.
        ann, ben, cleo = _club(500), _club(600, boards=4), _club(700, boards=3)
        sessions = {"101": (ann, cleo), "102": (cleo,), "103": (ben,)}
        for index, (session_id, clubs) in enumerate(sessions.items()):
            frame = pl.concat(clubs).with_columns(pl.lit(date(2026, 8, 1 + index)).alias("Date"))
            archive.archive_session(frame, session_id, archive_dir=root / "seed-archive")
        normalized.build_normalized_subset(root / "seed-archive", root / "seed")
        normalized.initialize_hierarchical_layout(self.production, root / "seed" / "metadata.json")
        for index, (session_id, clubs) in enumerate(sessions.items()):
            frame = pl.concat(clubs).with_columns(pl.lit(date(2026, 8, 1 + index)).alias("Date"))
            normalized.write_hierarchical_session(
                frame, session_id=session_id, revision="r1", output_dir=self.production
            )
        service._player_sessions_cache.clear()
        create._resolve_cache.clear()
        self.search = patch.object(create.mlBridgeFFLib, "search_persons", return_value=[]).start()
        for patcher in (
            patch.object(service, "HIERARCHICAL_DIR", self.production),
            patch.object(service, "CACHE_DIR", root / "cache"),
            patch.object(archive, "DEFAULT_ARCHIVE_DIR", root / "flat"),
            patch.object(create, "_find_player_session_index_dir", return_value=root),
            patch.object(create.mlBridgeFFIndexLib, "load_persons", return_value=PERSONS),
            patch.object(create, "_session_player_ids", side_effect={"101": {"500", "700"}, "103": {"600"}}.get),
            patch.object(create, "ensure_lancelot_auth", return_value=create.LancelotAuth("t", "1", "9999999")),
        ):
            patcher.start()
        self.addCleanup(patch.stopall)
        self.addCleanup(service._player_sessions_cache.clear)
        self.addCleanup(create._resolve_cache.clear)

    def test_a_report_marks_only_the_player_s_own_boards(self):
        for player in ("9000001", "license:9000001", "lancelot:500"):
            frame, meta = service.load_postmortem(player, "101")
            self.assertEqual((meta["matched_player_id"], int(frame["Boards_I_Played"].sum())), ("500", 2))
            self.assertEqual(meta["player_id"], player)
            boards = service.hierarchical_board_results(player, "101")
            self.assertEqual(boards["row_count"], 2)

    def test_a_game_of_the_other_player_is_not_his(self):
        with self.assertRaises(service.PlayerNotInCopy):
            service.load_postmortem("9000001", "102")

    def test_the_latest_game_is_the_player_s_own(self):
        latest = {player: service.load_postmortem(player)[1]["session_id"] for player in ("9000001", "license:500", "9000003")}
        self.assertEqual(latest, {"9000001": "101", "license:500": "103", "9000003": "102"})

    def test_a_number_of_two_players(self):
        with self.assertRaisesRegex(create.PlayerNumberError, "license:500"):
            service.load_postmortem("500")
        # Only one of the two played the game.
        self.assertEqual(service.load_postmortem("500", "101")[1]["matched_player_id"], "500")
        self.assertEqual(service.load_postmortem("500", "103")[1]["matched_player_id"], "600")

    def test_a_player_whom_the_index_does_not_know(self):
        """Without Ben in the index his Lancelot id 600 is still his number, although it is Dan's license."""
        persons = PERSONS.filter(pl.col("lancelot_person_id") != "600").vstack(
            pl.DataFrame({"lancelot_person_id": ["800"], "license_number": ["600"], "classic_person_id": ["902"], "display_name": ["Dan Invented"]})
        )
        with patch.object(create.mlBridgeFFIndexLib, "load_persons", return_value=persons):
            with self.assertRaisesRegex(create.PlayerNumberError, "pass one of: lancelot:600; lancelot:800"):
                service.stored_player_id("600")
            self.assertEqual(service.stored_player_id("600", "103"), "600")
            self.assertEqual(service.load_postmortem("600", "103")[1]["matched_player_id"], "600")
            self.assertEqual(service.stored_player_id("license:600"), "800")
            self.assertEqual(service.stored_player_id("9000001"), "500")

    def test_leading_zeros_and_spaces(self):
        for number in ("lancelot:00500", "Lancelot: 500", "license:09000001", " 09000001 "):
            self.assertEqual(service.stored_player_id(number), "500")

    def test_a_license_that_the_index_does_not_know(self):
        with self.assertRaises(create.PlayerNumberError):
            create.resolve_player("license:9000009")
        self.search.return_value = [{"id": 800, "ffbId": "9000009", "migrationId": 902}]
        self.assertEqual(create.resolve_player("license:9000009").lancelot_id, "800")
        self.search.assert_called_with("9000009", "t")

    def test_a_shared_lancelot_id_does_not_stop_a_build(self):
        built = []

        def build(player_id, session_id, _entry, **_):
            built.append((create.resolve_player(player_id).lancelot_id, session_id))
            raise ValueError("end of the test")

        with (
            patch.object(create, "fetch_other_player_source_sessions", return_value=[{"session_id": "101", "date": "2026-08-01"}]),
            patch.object(create, "live_sessions_since_index", return_value=([], [])),
            patch.object(create.bridgeplus, "gap_session_entries", return_value=[]),
            patch.object(create.bridgeinter, "gap_session_entries", return_value=[]),
            patch.object(create, "build_lancelot_session_mldf", side_effect=build),
        ):
            job_id = service.generate_postmortems("license:9000001", session_id="101")["job_id"]
            create._job_threads[job_id].join(20)
        self.assertEqual(built, [("500", "101")])

    def test_the_game_summary_finds_the_player_s_seat(self):
        ann = create.resolve_player("license:9000001")
        self.assertTrue(games._player_matches({"id": 500, "migrationId": 700, "ffbId": "9000001"}, ann))
        self.assertFalse(games._player_matches({"id": 700, "migrationId": 901, "ffbId": "9000003"}, ann))

    def test_the_page_asks_for_a_license_as_a_license(self):
        def resolve(player_id):
            try:
                resolved = create.resolve_player(player_id)
            except ValueError as error:
                raise app.pm_api.FfbridgeApiClientError(str(error), status_code=400) from error
            return {"player_id": resolved.lancelot_id, "player_license_number": resolved.license_number}

        with patch.object(app.pm_api, "resolve_player", side_effect=resolve):
            self.assertEqual(app.search_members("500")["person_id"].to_list(), ["600"])
            # A license, the Lancelot id of an older link, and both with their kind.
            for number, asked in (
                ("500", "license:500"), ("600", "lancelot:600"), ("license:500", "license:500"), ("lancelot:600", "lancelot:600"),
            ):
                state = State(player_id=number)
                with patch.object(app.st, "session_state", state):
                    app.resolve_url_player_id_param(number)
                    self.assertEqual(state.lancelot_player_id, "600")
                    self.assertEqual(app._service_player(number), asked)

    def test_the_page_marks_only_the_player_s_own_boards(self):
        state = State(
            player_id="9000001", player_license_number="9000001", lancelot_player_id="500", classic_player_id="700",
            player_direction="N", partner_direction="S",
        )
        with patch.object(app.st, "session_state", state):
            frame = app.filter_dataframe(pl.concat([_club(500), _club(700, boards=3)]))
        self.assertEqual(frame["Boards_I_Played"].to_list(), [True] * 2 + [False] * 3)


if __name__ == "__main__":
    unittest.main()
