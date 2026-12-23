import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

import ffbridge_entries_forecast as ep


def _row(tid, day, p1, p2, e1, e2, *, lic1=None, lic2=None, lan1=None, lan2=None, n1=None, n2=None):
    return {
        "tournament_id": tid,
        "date": f"{day}T00:00:00+02:00",
        "player1_id": p1,
        "player2_id": p2,
        "player1_lancelot_id": lan1 or f"9{p1}",
        "player2_lancelot_id": lan2 or f"9{p2}",
        "player1_license_number": lic1 or f"0{p1}",
        "player2_license_number": lic2 or f"0{p2}",
        "player1_name": n1 or f"Name{p1} First",
        "player2_name": n2 or f"Name{p2} First",
        "player1_scratch_elo_after": e1,
        "player2_scratch_elo_after": e2,
    }


def _results():
    rows = [
        # Strong pair 11/12, together twice.
        _row("t1", "2026-09-01", "11", "12", 1900.0, 1880.0, n1="SALITA Robert", lic1="09500754"),
        _row("t2", "2026-10-01", "11", "12", 2000.0, 1980.0, n1="SALITA Robert", lic1="09500754"),
        # Average pair 21/22.
        _row("t1", "2026-09-01", "21", "22", 1500.0, 1500.0, n1="Jacoupy Christian", lic1="01353276"),
        # Weak pair 31/32.
        _row("t1", "2026-09-01", "31", "32", 1100.0, 1150.0),
        # Session on the prediction day must be ignored.
        _row("t9", "2026-10-23", "11", "12", 100.0, 100.0, n1="SALITA Robert", lic1="09500754"),
        # Two different players called Dupont Jean; 42 is more recent.
        _row("t1", "2026-09-01", "41", "43", 1400.0, 1400.0, n1="Dupont Jean"),
        _row("t2", "2026-10-01", "42", "43", 1600.0, 1400.0, n1="DUPONT Jean"),
    ]
    return pl.DataFrame(rows).lazy()


class NameTests(unittest.TestCase):
    def test_name_key_ignores_order_case_and_accents(self):
        self.assertEqual(ep.normalize_name("SALITA Robert"), ep.normalize_name("robert salita"))
        self.assertEqual(ep.normalize_name("Hélène Brâmi"), ep.normalize_name("BRAMI Helene"))


class ServiceResultsTests(unittest.TestCase):
    """The service's own Elo file: read once for all entry lists, and again when it is replaced."""

    ENTRIES = [["0011", "0012"], ["0021", "0022"], ["0031", "0032"]]

    def test_the_players_are_read_once_for_an_elo_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "elo.results.parquet"
            _results().collect().write_parquet(path)
            read = ep._player_long
            with patch.dict(os.environ, {"FFBRIDGE_ELO_RESULTS": str(path)}), patch.object(ep, "_all_players", None), \
                    patch.object(ep, "_player_long", side_effect=read) as reads:
                for day, read_now in (("2026-11-10", 1), ("2026-11-17", 0), ("2026-10-23", 1), ("2026-11-17", 0)):
                    expected = ep.forecast_entries(self.ENTRIES, day, results=_results(), sims=200)
                    before = reads.call_count
                    self.assertEqual(ep.forecast_entries(self.ENTRIES, day, sims=200), expected)
                    self.assertEqual(reads.call_count - before, read_now, day)

                newer = pl.concat([_results().collect(), pl.DataFrame([_row("t10", "2026-11-05", "31", "32", 2500.0, 2500.0)])])
                newer.write_parquet(path)
                rows = ep.forecast_entries(self.ENTRIES, "2026-11-17", sims=200)["rows"]
                self.assertTrue(rows[0]["Pair"].startswith("Name31"))


class PredictEntriesTests(unittest.TestCase):
    def predict(self, entries, **kwargs):
        return ep.forecast_entries(entries, "2026-10-23", results=_results(), sims=4000, **kwargs)

    def test_stronger_pair_is_predicted_first_and_field_averages_fifty(self):
        out = self.predict([["0011", "0012"], ["0021", "0022"], ["0031", "0032"]])
        rows = out["rows"]
        self.assertEqual([row["Rank_Forecast"] for row in rows], [1, 2, 3])
        self.assertTrue(rows[0]["Pair"].startswith("SALITA Robert"))
        self.assertAlmostEqual(sum(row["Pct_Forecast"] for row in rows) / 3, 50.0, places=1)
        self.assertGreater(rows[0]["P_Win"], rows[1]["P_Win"])
        self.assertAlmostEqual(sum(row["P_Win"] for row in rows), 100.0, delta=0.5)
        for row in rows:
            self.assertLessEqual(row["Rank_Forecast_Low"], row["Rank_Forecast_High"])
            self.assertAlmostEqual(
                row["Pct_Forecast_High"] - row["Pct_Forecast"], ep.Z95 * ep.PCT_RESIDUAL_SD, places=1
            )

    def test_uses_latest_rating_before_the_day_not_the_same_day(self):
        out = self.predict([["0011", "0012"], ["0021", "0022"]])
        top = out["rows"][0]
        self.assertEqual(top["Player1_Elo"], 2000.0)
        self.assertEqual(top["Pair_Elo"], 1990.0)
        self.assertEqual(top["Pair_Prior_Sessions"], 2)
        self.assertEqual(top["Ratings_Age_Days"], 22)

    def test_slope_matches_calibration(self):
        out = self.predict([["0011", "0012"], ["0031", "0032"]])
        gap = out["rows"][0]["Pair_Elo"] - out["rows"][1]["Pair_Elo"]
        pct_gap = out["rows"][0]["Pct_Forecast"] - out["rows"][1]["Pct_Forecast"]
        self.assertAlmostEqual(pct_gap, ep.PCT_PER_ELO * gap, places=1)

    def test_players_by_licence_lancelot_id_person_id_and_name(self):
        out = self.predict([
            "Robert Salita / 912",
            ["01353276", "22"],
        ])
        names = {row["Player1"] for row in out["rows"]}
        self.assertEqual(names, {"SALITA Robert", "Jacoupy Christian"})
        self.assertEqual(out["warnings"], [])

    def test_unrated_player_gets_field_median_and_low_confidence(self):
        out = self.predict([["0011", "0012"], ["0021", "Nobody Known"]])
        weak = next(row for row in out["rows"] if row["Player1"] == "Jacoupy Christian")
        self.assertTrue(weak["Low_Confidence"])
        self.assertEqual(weak["Unrated_Players"], ["Nobody Known"])
        self.assertTrue(any("Nobody Known" in note for note in out["warnings"]))

    def test_ambiguous_name_takes_most_recent_and_warns(self):
        out = self.predict([["Jean Dupont", "0021"], ["0031", "0032"]])
        row = next(row for row in out["rows"] if row["Player2"] == "Jacoupy Christian" or row["Player1"] == "DUPONT Jean")
        self.assertEqual(row["Player1_Elo"], 1600.0)
        self.assertTrue(any("ambiguous" in note for note in out["warnings"]))

    def test_orientation_ranks_within_each_direction(self):
        out = self.predict([
            {"players": ["0011", "0012"], "orientation": "NS"},
            {"players": ["0031", "0032"], "orientation": "NS"},
            {"players": ["0021", "0022"], "orientation": "EW"},
        ])
        ew = [row for row in out["rows"] if row["Orientation"] == "EW"]
        self.assertEqual(ew[0]["Rank_Forecast"], 1)
        self.assertEqual(ew[0]["P_Win"], 100.0)

    def test_mixed_orientation_is_an_error(self):
        with self.assertRaises(ValueError):
            self.predict([{"players": ["0011", "0012"], "orientation": "NS"}, ["0021", "0022"]])

    def test_same_player_in_two_pairs_is_an_error(self):
        with self.assertRaises(ValueError):
            self.predict([["0011", "0012"], ["0011", "0021"]])

    def test_entry_needs_two_players(self):
        with self.assertRaises(ValueError):
            self.predict([["0011"]])


class HandicapForecastTests(unittest.TestCase):
    def predict(self, entries):
        return ep.forecast_entries(entries, "2026-10-23", results=_results(), sims=4000)

    def test_handicap_is_scratch_plus_bonus_and_reorders_the_field(self):
        out = self.predict([
            {"players": ["0011", "0012"], "bonus": 0.0},
            {"players": ["0021", "0022"], "bonus": 6.0},
            {"players": ["0031", "0032"], "bonus": 16.0},
        ])
        self.assertEqual(out["scoring"], "handicap")
        self.assertIn("Handicap_Pct_Forecast", out["columns"])
        by_pair = {row["Pair"].split(" - ")[0]: row for row in out["rows"]}
        strong, weak = by_pair["SALITA Robert"], by_pair["Name31 First"]
        for row in out["rows"]:
            self.assertAlmostEqual(row["Handicap_Pct_Forecast"], row["Pct_Forecast"] + row["Handicap_Bonus"], places=1)
        # Scratch favours the strong pair; the 16-point bonus lifts the weak pair to the top.
        self.assertEqual(strong["Rank_Forecast"], 1)
        self.assertEqual(weak["Rank_Forecast"], 3)
        self.assertEqual(weak["Handicap_Rank_Forecast"], 1)
        self.assertGreater(weak["Handicap_P_Win"], weak["P_Win"])
        self.assertAlmostEqual(sum(row["Handicap_P_Win"] for row in out["rows"]), 100.0, delta=0.5)

    def test_scratch_fields_do_not_change_when_bonuses_are_added(self):
        plain = self.predict([["0011", "0012"], ["0021", "0022"], ["0031", "0032"]])
        with_bonus = self.predict([
            {"players": ["0011", "0012"], "bonus": 3.0},
            {"players": ["0021", "0022"], "bonus": 6.0},
            {"players": ["0031", "0032"], "bonus": 9.0},
        ])
        self.assertEqual(plain["scoring"], "scratch")
        self.assertNotIn("Handicap_Pct_Forecast", plain["rows"][0])
        for a, b in zip(plain["rows"], with_bonus["rows"]):
            for column in ep.ENTRY_COLUMNS:
                self.assertEqual(a[column], b[column], column)

    def test_bonus_for_some_pairs_only_fails(self):
        with self.assertRaises(ValueError):
            self.predict([{"players": ["0011", "0012"], "bonus": 3.0}, {"players": ["0021", "0022"]}])


def _hist(tid, day, club, e1, e2, bonus=None, series=386):
    return {
        "tournament_id": tid, "date": f"{day}T00:00:00+02:00", "series_id": series,
        "club_code": club, "player1_id": f"h{tid}{club}{e1}", "player2_id": f"g{tid}{club}{e2}",
        "player1_scratch_elo_before": e1, "player2_scratch_elo_before": e2, "iv_bonus": bonus,
    }


def _national_results(extra):
    return pl.concat([_results().collect(), pl.DataFrame(extra)], how="diagonal").lazy()


class NationalFieldTests(unittest.TestCase):
    def test_series_from_club_labels(self):
        self.assertEqual(ep.series_for_label("Simultané Octopus"), 386)
        self.assertEqual(ep.series_for_label("SIMULTANET"), 384)
        self.assertEqual(ep.series_for_label("Roy René"), 5)
        self.assertEqual(ep.series_for_label("Rondes de France"), 3)
        self.assertEqual(ep.series_for_label("Ronde de France"), 3)
        self.assertEqual(ep.series_for_label("Simultane Val de Seine"), 499)
        self.assertEqual(ep.series_for_label("FESTIVAL DES SIMULTANÉS"), 868)
        self.assertIsNone(ep.series_for_label("Tournoi de régularité"))

    def test_uses_latest_same_weekday_session_and_drops_own_club(self):
        # 2026-10-29 is a Thursday: 22 Oct (Thu) is used, not 26 Oct (Mon).
        rows = [
            _hist("s22", "2026-10-22", "5802079", 1500.0, 1500.0, 6.0),
            _hist("s22", "2026-10-22", "5500077", 1600.0, 1600.0, 3.0),
            _hist("s22", "2026-10-22", "5500077", 1400.0, 1400.0, 9.0),
            _hist("s26", "2026-10-26", "5500077", 1500.0, 1500.0, 6.0),
        ]
        field = ep.historical_field(pl.DataFrame(rows).lazy(), 386, "2026-10-29", "5802079", handicap=True)
        self.assertEqual(field["model_session_id"], "s22")
        self.assertEqual(field["other_club_pairs"], 2)
        self.assertEqual(field["replaced_own_club_pairs"], 1)
        # Predicted against their own club: 100 Elo either side of its mean.
        self.assertAlmostEqual(field["pct"][0] - 50.0, 100 * ep.PCT_PER_ELO, places=3)
        self.assertEqual(list(field["bonus"]), [3.0, 9.0])

    def test_handicap_field_skips_sessions_with_missing_bonuses(self):
        rows = [
            _hist("s22", "2026-10-22", "5500077", 1600.0, 1600.0, None),
            _hist("s15", "2026-10-15", "5500077", 1600.0, 1600.0, 3.0),
        ]
        results = pl.DataFrame(rows).lazy()
        self.assertEqual(ep.historical_field(results, 386, "2026-10-29", None, handicap=True)["model_session_id"], "s15")
        self.assertEqual(ep.historical_field(results, 386, "2026-10-29", None, handicap=False)["model_session_id"], "s22")

    def test_roy_rene_first_tuesday_uses_earlier_first_tuesdays_only(self):
        rows = [
            _hist("rr27", "2026-10-27", "5500077", 1500.0, 1500.0, 0.0, series=5),
            _hist("rr06", "2026-10-06", "5500077", 1500.0, 1500.0, 7.0, series=5),
        ]
        results = pl.DataFrame(rows).lazy()
        self.assertEqual(ep.historical_field(results, 5, "2026-11-03", None, handicap=True)["model_session_id"], "rr06")
        self.assertEqual(ep.historical_field(results, 5, "2026-11-10", None, handicap=False)["model_session_id"], "rr27")

    def test_national_places_put_a_dominant_pair_first(self):
        places = ep.national_places(np.array([80.0, 50.0]), np.full(50, 50.0), 2000, seed=3)
        self.assertEqual(places["rank"][0], 1)
        self.assertEqual(places["low"][0], 1)
        self.assertGreater(places["p_top10"][0], 0.99)
        self.assertTrue(1 <= places["expected"][1] <= 52)

    def test_forecast_adds_national_scratch_and_handicap_places(self):
        extra = [_hist("o22", "2026-10-16", "5500077", 1500.0 + 10 * i, 1500.0, float(i % 8)) for i in range(30)]
        out = ep.forecast_entries(
            [
                {"players": ["0011", "0012"], "bonus": 0.0},
                {"players": ["0021", "0022"], "bonus": 6.0},
                {"players": ["0031", "0032"], "bonus": 16.0},
            ],
            "2026-10-23",
            results=_national_results(extra),
            sims=1000,
            national_series=386,
            club_code="5802079",
        )
        self.assertEqual(out["national"]["pairs"], 33)
        self.assertEqual(out["national"]["model_session_id"], "o22")
        self.assertIn("National_Handicap_Rank_Forecast", out["columns"])
        for row in out["rows"]:
            self.assertTrue(1 <= row["National_Rank_Forecast"] <= 33)
            self.assertTrue(1 <= row["National_Handicap_Rank_Forecast"] <= 33)
            self.assertGreaterEqual(row["National_Rank_Forecast"], row["Rank_Forecast"])

    def test_no_session_to_model_on_gives_a_warning(self):
        out = ep.forecast_entries(
            [["0011", "0012"], ["0021", "0022"]], "2026-10-23",
            results=_national_results([_hist("o", "2026-10-15", "5500077", 1500.0, 1500.0)]),
            sims=500, national_series=386,
        )
        self.assertIsNone(out["national"])
        self.assertTrue(any("No national forecast" in w for w in out["warnings"]))


class SimulationTests(unittest.TestCase):
    def test_equal_pairs_split_wins_evenly(self):
        sim = ep.simulate_ranks(np.array([50.0, 50.0, 50.0, 50.0]), 6.0, 20000, seed=1)
        for p in sim["p_win"]:
            self.assertAlmostEqual(p, 0.25, delta=0.02)
        for value in sim["expected"]:
            self.assertAlmostEqual(value, 2.5, delta=0.05)


class ApiRouteTests(unittest.TestCase):
    def test_post_entries_returns_ranked_rows(self):
        import os
        import tempfile

        try:
            from fastapi.testclient import TestClient
            import ffbridge_postmortem_api_server as server
        except ImportError as exc:  # the server needs mlBridge beside it
            self.skipTest(f"API server not importable here: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x_Lancelot_API.results.parquet")
            _results().collect().write_parquet(path)
            old = os.environ.get("FFBRIDGE_ELO_RESULTS")
            os.environ["FFBRIDGE_ELO_RESULTS"] = path
            try:
                client = TestClient(server.app)
                ok = client.post(
                    "/forecasts/entries",
                    json={"entries": [["0011", "0012"], "0021 / 0022"], "date": "2026-10-23", "sims": 1000},
                )
                bad = client.post("/forecasts/entries", json={"entries": [["0011"]]})
            finally:
                if old is None:
                    os.environ.pop("FFBRIDGE_ELO_RESULTS", None)
                else:
                    os.environ["FFBRIDGE_ELO_RESULTS"] = old
        self.assertEqual(ok.status_code, 200, ok.text)
        body = ok.json()
        self.assertEqual(body["pairs"], 2)
        self.assertEqual(body["rows"][0]["Rank_Forecast"], 1)
        self.assertEqual(body["provenance"]["sims"], 1000)
        self.assertEqual(bad.status_code, 400)

    def test_upcoming_entries_resolve_a_licence_and_report_private(self):
        from unittest.mock import patch

        try:
            from fastapi.testclient import TestClient
            import ffbridge_postmortem_api_server as server
        except ImportError as exc:
            self.skipTest(f"API server not importable here: {exc}")
        person = server.create.ResolvedPlayer(
            lancelot_id="246273", license_number="9500754", requested_id="9500754", classic_person_id=None
        )
        client = TestClient(server.app)
        with patch.object(server.create, "resolve_player", return_value=person), \
                patch.object(server.entry_list, "upcoming_entries", return_value=[{"group_session_id": "422517"}]) as listed:
            ok = client.get("/entries/upcoming", params={"player_id": "9500754", "date_from": "2026-10-23"})
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertEqual(listed.call_args.kwargs["person_id"], "246273")
        self.assertEqual(ok.json()["player"], {"lancelot_id": "246273", "license_number": "9500754"})
        with patch.object(server.create, "resolve_player", return_value=person), \
                patch.object(server.entry_list, "upcoming_entries", side_effect=server.entry_list.EntriesPrivate("hidden")):
            private = client.get("/entries/upcoming", params={"player_id": "4958370"})
        self.assertEqual(private.status_code, 403)


if __name__ == "__main__":
    unittest.main()
