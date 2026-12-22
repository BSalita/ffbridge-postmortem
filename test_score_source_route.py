"""The score-source route: the pair's side, the arguments and the errors."""
import unittest
from unittest import mock

import polars as pl
from fastapi.testclient import TestClient

import ffbridge_postmortem_api_server as api
import ffbridge_postmortem_service as service
from mlBridge import mlBridgeScoreSourceReport as loader

URL = "/postmortems/1/score-source"


class ScoreSourceRouteTests(unittest.TestCase):
    def ask(self, payload, **params):
        frame, meta = pl.DataFrame({"Board": [1]}), {"pair_direction": "EW", "session_id": "2"}
        with mock.patch.object(service, "load_postmortem", return_value=(frame, meta)), \
                mock.patch.object(loader, "session_payload", side_effect=payload) as called:
            return TestClient(api.app).get(URL, params={"player_id": "1", **params}), called

    def test_side_board_and_language_are_passed_on(self) -> None:
        response, called = self.ask(lambda *a: {"why": None, "boards": []}, board=3, language="fr")
        self.assertEqual(response.json(), {"meta": {"pair_direction": "EW", "session_id": "2"}, "why": None, "boards": []})
        self.assertEqual(called.call_args.args[1:], ("EW", "Boards_I_Played", "fr", 3))

    def test_a_board_not_played_is_a_client_error(self) -> None:
        def missing(*args):
            raise ValueError("Board 40 is not among the pair's boards in this session")

        response, _called = self.ask(missing, board=40)
        self.assertIn(response.status_code, (400, 404, 422))
        self.assertIn("Board 40", response.text)

    def test_unknown_language_is_refused(self) -> None:
        self.assertEqual(self.ask(lambda *a: {}, language="de")[0].status_code, 422)


if __name__ == "__main__":
    unittest.main()
