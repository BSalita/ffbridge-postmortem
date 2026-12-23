"""FFBridge's sign-in ends after about an hour; the service then signs in again by itself."""
import unittest
from unittest.mock import Mock, patch

import requests

import ffbridge_postmortem_create as create

PERSON = {"id": 11, "ffbId": 4000011, "migrationId": 9011, "firstName": "Anna", "lastName": "TEST"}


class SignInTests(unittest.TestCase):
    """A stand-in for FFBridge that accepts one token at a time."""

    def setUp(self):
        self.valid, self.sign_ins, self.asked = "first", 0, []
        for patcher in (
            patch.dict(create.os.environ, {"FFBRIDGE_BEARER_TOKEN_LANCELOT": ""}),
            patch.object(create, "load_dotenv"),
            patch.object(create, "_auth", None),
            patch.dict(create._resolve_cache, clear=True),
            patch.dict(create._person_name_cache, clear=True),
            patch.object(create, "_firebase_refresh_token", side_effect=self._sign_in),
            patch.object(create.mlBridgeFFLib, "get_persons_me", return_value={"id": 1, "ffbId": 4000001}),
            patch.object(create.mlBridgeFFLib, "lancelot_get", side_effect=self._get),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _sign_in(self):
        self.sign_ins += 1
        return self.valid

    def _get(self, path, *, token=None, **_):
        self.asked.append(token)
        if token != self.valid:
            raise requests.HTTPError("401 Unauthorized", response=Mock(status_code=401))
        return {"items": [PERSON]}

    def test_a_name_is_found_after_the_sign_in_has_ended(self):
        self.assertEqual(create.resolve_player_query("Anna Test")[0].lancelot_id, "11")
        self.valid = "second"
        self.assertEqual(create.resolve_player_query("Anna Test")[0].lancelot_id, "11")
        self.assertEqual(create._person_name_parts("4000011"), ("TEST", "Anna"))
        self.assertEqual((self.sign_ins, self.asked), (2, ["first", "first", "second", "second"]))

    def test_a_running_build_uses_the_newer_sign_in(self):
        create.ensure_lancelot_auth()
        self.valid = "second"
        create.ensure_lancelot_auth(force=True)
        found = create._signed_in(lambda token: create.mlBridgeFFLib.search_persons("Anna Test", token), "first")
        self.assertEqual((len(found), self.sign_ins), (1, 2))

    def test_other_errors_and_a_second_refusal_are_passed_on(self):
        for status, calls in ((500, 1), (401, 2)):
            call = Mock(side_effect=requests.HTTPError("no", response=Mock(status_code=status)))
            with self.assertRaises(requests.HTTPError):
                create._signed_in(call)
            self.assertEqual(call.call_count, calls)


if __name__ == "__main__":
    unittest.main()
