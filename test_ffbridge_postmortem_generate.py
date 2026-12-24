import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

import polars as pl
import requests

import ffbridge_postmortem_create as create

# Game listing looks players up by name for organizer pages; keep these tests off the live API.
_no_name_lookup = patch.object(
    create, "_person_name_parts", side_effect=RuntimeError("tests do not look up player names")
)


def setUpModule():
    _no_name_lookup.start()


def tearDownModule():
    _no_name_lookup.stop()


class GenerateJobTests(unittest.TestCase):
    def tearDown(self):
        with create._jobs_lock:
            for job_id in ("test-job", "other-job"):
                create._jobs.pop(job_id, None)
                create._job_threads.pop(job_id, None)
                create._job_store_dirs.pop(job_id, None)

    def _job(self, *, continue_on_error: bool = True) -> create.GenerateJob:
        return create.GenerateJob(
            job_id="test-job",
            status="started",
            player_id="246273",
            player_license_number="9500754",
            requested_id="9500754",
            session_ids=["bad", "good"],
            force=False,
            started_at="2026-08-23T08:13:02",
            continue_on_error=continue_on_error,
        )

    @staticmethod
    def _create_result(_player_id, session_id, *_args, **_kwargs):
        if session_id == "bad":
            raise ValueError("bad score")
        return {
            "session_id": session_id,
            "player_id": "246273",
            "status": "ok",
            "cache_file": f"df-{session_id}-246273.parquet",
            "meta": None,
        }

    def test_range_job_records_error_and_continues(self):
        job = self._job()
        sessions = {"sessions": [{"session_id": "bad"}, {"session_id": "good"}]}

        with (
            patch.object(create, "list_source_sessions", return_value=sessions),
            patch.object(create, "create_lancelot_postmortem", side_effect=self._create_result),
            patch.object(create, "tqdm", side_effect=lambda values, **_kwargs: values),
            patch.object(create, "_persist_job"),
        ):
            create._run_generate_job(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
                False,
            )

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.failed_session_ids, ["bad"])
        self.assertEqual([result["status"] for result in job.results], ["error", "ok"])
        self.assertEqual(job.results[0]["error"], "bad score")
        self.assertEqual(job.progress["done"], 2)
        self.assertIsNone(job.progress["current_session_id"])

    def test_live_session_entry_survives_background_job_start(self):
        entry = {
            "session_id": "300753",
            "date": "2026-08-31",
            "group_id": "21333",
        }
        job = self._job()
        job.session_ids = ["300753"]
        job.session_entries = {"300753": entry}
        with (
            patch.object(
                create,
                "list_source_sessions",
                return_value={"sessions": [{"session_id": "282839"}]},
            ),
            patch.object(
                create,
                "create_lancelot_postmortem",
                return_value={
                    "session_id": "300753",
                    "player_id": "246273",
                    "status": "ok",
                    "cache_file": "df-300753-246273.parquet",
                },
            ) as create_postmortem,
            patch.object(create, "tqdm", side_effect=lambda values, **_kwargs: values),
            patch.object(create, "_persist_job"),
        ):
            create._run_generate_job(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
                False,
            )

        self.assertEqual(job.status, "ok")
        self.assertEqual(create_postmortem.call_args.args[2], entry)

    def test_stop_on_error_counts_failed_session(self):
        job = self._job(continue_on_error=False)
        sessions = {"sessions": [{"session_id": "bad"}, {"session_id": "good"}]}

        with (
            patch.object(create, "list_source_sessions", return_value=sessions),
            patch.object(create, "create_lancelot_postmortem", side_effect=self._create_result),
            patch.object(create, "tqdm", side_effect=lambda values, **_kwargs: values),
            patch.object(create, "_persist_job"),
        ):
            create._run_generate_job(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
                False,
            )

        self.assertEqual(job.status, "error")
        self.assertEqual(job.error, "bad score")
        self.assertEqual(job.progress["done"], 1)
        self.assertEqual(len(job.results), 1)

    def test_session_list_failure_finishes_job_as_error(self):
        job = self._job()

        with (
            patch.object(create, "list_source_sessions", side_effect=RuntimeError("API unavailable")),
            patch.object(create, "_persist_job"),
        ):
            create._run_generate_job(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
                False,
            )

        self.assertEqual(job.status, "error")
        self.assertEqual(job.error, "API unavailable")
        self.assertIsNotNone(job.finished_at)
        self.assertIsNone(job.progress["current_session_id"])

    def test_generate_status_loads_job_after_memory_store_is_cleared(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            job = self._job()
            job.status = "running"
            job.owner_id = "previous-process"
            create._persist_job(job, cache_dir)
            with create._jobs_lock:
                create._jobs.pop(job.job_id, None)
                create._job_store_dirs.pop(job.job_id, None)

            with patch.object(create, "DEFAULT_CACHE_DIR", cache_dir):
                result = create.generate_status(job.job_id)

            self.assertEqual(result["job_id"], job.job_id)
            self.assertEqual(result["status"], "running")
            self.assertEqual(result["owner_id"], "previous-process")

    def test_stale_job_is_claimed_for_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            job = self._job()
            job.status = "running"
            job.owner_id = "dead-process"
            job.heartbeat_at = "2020-01-01T00:00:00+00:00"
            create._persist_job(job, cache_dir)
            with create._jobs_lock:
                create._jobs.pop(job.job_id, None)
                create._job_threads.pop(job.job_id, None)

            auth = create.LancelotAuth("token", "246273", "9500754")
            with (
                patch.object(create, "ensure_lancelot_auth", return_value=auth),
                patch.object(create, "_start_job_thread") as start_job,
            ):
                create._recover_jobs_once(cache_dir)

            recovered = create._load_job_file(
                cache_dir / create._JOB_STORE_DIRNAME / f"{job.job_id}.json"
            )
            self.assertEqual(recovered.status, "recovering")
            self.assertEqual(recovered.owner_id, create._PROCESS_INSTANCE_ID)
            self.assertEqual(recovered.recovery_count, 1)
            start_job.assert_called_once()

    def test_repeatedly_interrupted_session_is_skipped_and_range_continues(self):
        job = self._job()
        job.session_attempts["bad"] = create._MAX_SESSION_PROCESS_ATTEMPTS
        sessions = {"sessions": [{"session_id": "bad"}, {"session_id": "good"}]}

        with (
            patch.object(create, "list_source_sessions", return_value=sessions),
            patch.object(
                create,
                "create_lancelot_postmortem",
                side_effect=self._create_result,
            ) as build,
            patch.object(create, "tqdm", side_effect=lambda values, **_kwargs: values),
            patch.object(create, "_persist_job"),
        ):
            create._run_generate_job(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
                False,
            )

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.failed_session_ids, ["bad"])
        self.assertEqual([result["status"] for result in job.results], ["error", "ok"])
        build.assert_called_once()
        self.assertEqual(build.call_args.args[1], "good")

    def test_second_range_job_is_durably_queued(self):
        job = self._job()
        job.job_id = "other-job"
        running_thread = Mock()
        running_thread.is_alive.return_value = True
        with create._jobs_lock:
            create._job_threads["test-job"] = running_thread

        with patch.object(create, "_persist_job") as persist:
            thread = create._start_job_thread(
                job,
                create.LancelotAuth("token", "246273", "9500754"),
                pathlib.Path("cache"),
            )

        self.assertIsNone(thread)
        self.assertEqual(job.status, "queued")
        self.assertIsNone(job.owner_id)
        persist.assert_called_once_with(job, pathlib.Path("cache"))

    def test_generate_aliases_reuse_same_canonical_player_job(self):
        job = self._job()
        job.player_id = "136662"
        job.player_license_number = "4958370"
        job.session_ids = ["300001"]
        job.progress = {"done": 0, "total": 1}
        resolved = create.ResolvedPlayer("136662", "4958370", "", "322582")
        identifiers = [
            "lancelot:136662",
            "classic:322582",
            "license:4958370",
        ]

        with (
            patch.object(create, "initialize_generate_jobs"),
            patch.object(
                create,
                "ensure_lancelot_auth",
                return_value=create.LancelotAuth("token", "246273", "9500754"),
            ),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(create, "_select_sessions_to_generate", return_value=[{"session_id": "300001"}]),
            patch.object(create, "cached_frame_usable", return_value=False),
            patch.object(create, "_load_jobs_from_store", return_value=[job]),
        ):
            results = [
                create.generate_postmortems(
                    identifier,
                    date_from="2025-01-01",
                    date_to="2026-12-31",
                )
                for identifier in identifiers
            ]

        self.assertEqual({result["player_id"] for result in results}, {"136662"})
        self.assertEqual({result["job_id"] for result in results}, {"test-job"})
        self.assertTrue(all(result["reused_job"] for result in results))

    def test_a_running_job_answers_only_for_its_own_games(self):
        job = self._job()
        job.player_id, job.session_ids = "246273", ["300001"]
        resolved = create.ResolvedPlayer("246273", "9500754", "9500754")
        archived = {"archive_file": "a.parquet", "revision": "r1"}

        def ask(session_id, *, ready):
            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(create, "initialize_generate_jobs"),
                patch.object(create, "resolve_player", return_value=resolved),
                patch.object(create, "ensure_lancelot_auth"),
                patch.object(create, "_select_sessions_to_generate", return_value=[{"session_id": session_id}]),
                patch.object(create, "_load_jobs_from_store", return_value=[job]),
                patch.object(create, "cached_frame_usable", return_value=ready),
                patch.object(create, "read_cached_frame", return_value=pl.DataFrame({"Board": [1]})),
                patch.object(create, "_archive_frame", return_value=(archived, None)),
                patch.object(create, "_start_job_thread") as start,
            ):
                create.cache_parquet_path(session_id, "246273", pathlib.Path(folder)).touch()
                return create.generate_postmortems("9500754", session_id=session_id, cache_dir=pathlib.Path(folder)), start

        result, start = ask("300002", ready=True)
        self.assertEqual((result["status"], result["session_id"]), ("cached", "300002"))
        start.assert_not_called()
        result, start = ask("300002", ready=False)
        self.assertNotEqual(result["job_id"], "test-job")
        self.assertEqual(start.call_args.args[0].session_ids, ["300002"])
        result, start = ask("300001", ready=False)
        self.assertEqual((result["job_id"], result["session_id"], result["reused_job"]), ("test-job", "300001", True))
        start.assert_not_called()

    def test_cached_generate_does_not_require_lancelot_auth(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "9500754", "597539"
        )
        session = {
            "session_id": "300749",
            "series_id": 1,
            "date": "2026-08-17",
        }
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            cache_path = create.cache_parquet_path(
                "300749", resolved.lancelot_id, cache_dir
            )
            cache_path.touch()
            with (
                patch.object(create, "initialize_generate_jobs"),
                patch.object(create, "resolve_player", return_value=resolved),
                patch.object(create, "_active_job_for_player", return_value=None),
                patch.object(
                    create,
                    "_select_sessions_to_generate",
                    return_value=[session],
                ),
                patch.object(
                    create.pl,
                    "read_parquet",
                    return_value=pl.DataFrame({"Board": [1], "Deal_Mismatch": [False]}),
                ),
                patch.object(
                    create.pl,
                    "read_parquet_schema",
                    return_value={
                        "Board": pl.Int64,
                        "DD_Lead_Cost": pl.UInt8,
                        "SD_Lead_Cost": pl.Float32,
                        "SC_Guess_Declarer": pl.Float32,
                    },
                ),
                patch.object(
                    create.postmortem_archive,
                    "archive_session",
                    return_value={
                        "archive_file": "session.parquet",
                        "revision": "rev-1",
                    },
                ),
                patch.object(
                    create,
                    "_write_hierarchical_if_configured",
                    return_value=None,
                ),
                patch.object(
                    create,
                    "ensure_lancelot_auth",
                    side_effect=AssertionError(
                        "cached generation must not authenticate"
                    ),
                ),
            ):
                result = create.generate_postmortems(
                    "9500754",
                    session_id="300749",
                    cache_dir=cache_dir,
                )

        self.assertEqual(result["status"], "cached")
        self.assertEqual(result["player_id"], "246273")
        self.assertEqual(result["session_id"], "300749")

    def test_uncached_generate_authenticates_before_starting_job(self):
        resolved = create.ResolvedPlayer(
            "246273", "9500754", "9500754", "597539"
        )
        auth = create.LancelotAuth("token", "246273", "9500754", "597539")
        session = {
            "session_id": "300749",
            "series_id": 1,
            "date": "2026-08-17",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "initialize_generate_jobs"),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(create, "_active_job_for_player", return_value=None),
            patch.object(
                create,
                "_select_sessions_to_generate",
                return_value=[session],
            ),
            patch.object(
                create,
                "ensure_lancelot_auth",
                return_value=auth,
            ) as ensure_auth,
            patch.object(create, "_persist_job"),
            patch.object(create, "_start_job_thread") as start_job,
        ):
            result = create.generate_postmortems(
                "9500754",
                session_id="300749",
                cache_dir=pathlib.Path(tmp),
            )

        self.assertEqual(result["status"], "started")
        ensure_auth.assert_called_once_with()
        start_job.assert_called_once()


class OtherPlayerSessionTests(unittest.TestCase):
    def test_shared_index_lists_only_target_player_in_date_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = pathlib.Path(tmp) / "player_session_index"
            results = pl.DataFrame(
                {
                    "tournament_id": ["300001", "300002", "300003"],
                    "tournament_name": ["One", "Two", "Three"],
                    "date": ["2025-02-01", "2024-12-31", "2025-03-01"],
                    "series_id": [1, 2, 3],
                    "team_id": ["11", "22", "33"],
                    "club_id": ["A", "B", "C"],
                    "club_name": ["Club A", "Club B", "Club C"],
                    "player1_name": ["Guy", "Guy", "Other"],
                    "player2_name": ["One", "Two", "Guy"],
                    "player1_lancelot_id": ["136662", "136662", "999"],
                    "player2_lancelot_id": ["111", "222", "136662"],
                    "player1_classic_person_id": ["322582", "322582", "888"],
                    "player2_classic_person_id": ["101", "202", "322582"],
                    "player1_license_number": ["4958370", "4958370", "999999"],
                    "player2_license_number": ["111111", "222222", "4958370"],
                }
            )
            create.mlBridgeFFIndexLib.build_and_write_index(
                results,
                index_dir=index_dir,
            )

            with patch.dict(
                create.os.environ,
                {"FFBRIDGE_PLAYER_SESSION_INDEX_DIR": str(index_dir)},
            ):
                sessions = create.fetch_other_player_source_sessions(
                    "136662",
                    date_from="2025-01-01",
                    date_to="2025-12-31",
                )

        self.assertEqual([row["session_id"] for row in sessions], ["300003", "300001"])
        self.assertEqual(
            sessions[0]["listing_source"],
            "shared Lancelot player-session index",
        )
        self.assertEqual(sessions[1]["club"], "Club A")

    def test_list_source_uses_shared_index_for_non_logged_in_player(self):
        auth = create.LancelotAuth("token", "246273", "9500754")
        resolved = create.ResolvedPlayer("136662", "4958370", "4958370", "322582")
        indexed = [
            {
                "session_id": "300001",
                "date": "2025-02-01",
                "club": "Club A",
            }
        ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "ensure_lancelot_auth", return_value=auth),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(
                create,
                "fetch_other_player_source_sessions",
                return_value=indexed,
            ) as indexed_source,
            patch.object(create, "fetch_logged_in_source_sessions") as logged_in,
            patch.object(create, "live_sessions_since_index", return_value=([], [])),
            patch.object(create.bridgeinter, "gap_session_entries", return_value=[]),
        ):
            result = create.list_source_sessions(
                "4958370",
                date_from="2025-01-01",
                date_to="2025-12-31",
                cache_dir=pathlib.Path(tmp),
            )

        self.assertEqual(result["player_id"], "136662")
        self.assertEqual(result["count"], 1)
        self.assertFalse(result["sessions"][0]["already_cached"])
        indexed_source.assert_called_once_with(
            "136662",
            date_from="2025-01-01",
            date_to="2025-12-31",
        )
        logged_in.assert_not_called()

    def test_list_source_uses_shared_index_for_logged_in_player(self):
        auth = create.LancelotAuth("token", "246273", "9500754")
        resolved = create.ResolvedPlayer("246273", "9500754", "246273", "597539")
        indexed = [
            {
                "session_id": "300749",
                "date": "2026-08-17",
                "club": "Bridge Club Levallois Perret",
            }
        ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "ensure_lancelot_auth", return_value=auth),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(
                create,
                "fetch_other_player_source_sessions",
                return_value=indexed,
            ) as indexed_source,
            patch.object(create, "fetch_logged_in_source_sessions") as logged_in,
            patch.object(create, "live_sessions_since_index", return_value=([], [])),
            patch.object(create.bridgeinter, "gap_session_entries", return_value=[]),
        ):
            result = create.list_source_sessions(
                "246273",
                cache_dir=pathlib.Path(tmp),
            )

        self.assertEqual(result["count"], 1)
        self.assertEqual(result["sessions"][0]["session_id"], "300749")
        indexed_source.assert_called_once()
        logged_in.assert_not_called()

    def test_list_source_does_not_require_lancelot_auth_when_index_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = pathlib.Path(tmp) / "player_session_index"
            create.mlBridgeFFIndexLib.build_and_write_index(
                pl.DataFrame(
                    {
                        "tournament_id": ["300749"],
                        "tournament_name": ["Octopus"],
                        "date": ["2026-08-17"],
                        "series_id": [1],
                        "team_id": ["15106224"],
                        "club_id": ["5802079"],
                        "club_name": ["Bridge Club Levallois Perret"],
                        "player1_name": ["SALITA"],
                        "player2_name": ["Jacoupy"],
                        "player1_lancelot_id": ["246273"],
                        "player2_lancelot_id": ["33351"],
                        "player1_classic_person_id": ["597539"],
                        "player2_classic_person_id": ["99497"],
                        "player1_license_number": ["9500754"],
                        "player2_license_number": ["33351"],
                    }
                ),
                index_dir=index_dir,
            )
            with (
                patch.dict(
                    create.os.environ,
                    {"FFBRIDGE_PLAYER_SESSION_INDEX_DIR": str(index_dir)},
                ),
                patch.object(
                    create,
                    "ensure_lancelot_auth",
                    side_effect=AssertionError("index listing must not login"),
                ),
                patch.object(create.bridgeplus, "gap_session_entries", return_value=[]),
            ):
                result = create.list_source_sessions(
                    "9500754",
                    cache_dir=pathlib.Path(tmp) / "cache",
                )

        self.assertEqual(result["player_id"], "246273")
        self.assertEqual(result["player_license_number"], "9500754")
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["sessions"][0]["session_id"], "300749")

    def test_games_published_after_the_index_are_added_once(self):
        auth = create.LancelotAuth("token", "246273", "9500754")
        resolved = create.ResolvedPlayer("56959", "1821439", "1821439")
        indexed = [{"session_id": "271195", "date": "2026-10-23", "club": "Bridge Club Levallois Perret"}]
        live = [
            {"session_id": "271195", "date": "2026-10-23", "club": "Bridge Club Levallois Perret"},
            {"session_id": "288725", "date": "2026-10-28", "club": "Bridge Club Levallois Perret",
             "listing_source": "live Lancelot lookup since the player-session index"},
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "ensure_lancelot_auth", return_value=auth),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(create, "fetch_other_player_source_sessions", return_value=indexed),
            patch.object(create, "live_sessions_since_index", return_value=(live, [])) as live_lookup,
            patch.object(create.bridgeplus, "gap_session_entries", return_value=[]),
            patch.object(create.bridgeinter, "gap_session_entries", return_value=[]),
        ):
            result = create.list_source_sessions("1821439", cache_dir=pathlib.Path(tmp))
        self.assertEqual([row["session_id"] for row in result["sessions"]], ["288725", "271195"])
        self.assertNotIn("incomplete", result)
        live_lookup.assert_called_once_with(resolved, indexed)

    def test_a_failing_live_lookup_still_lists_the_indexed_games(self):
        resolved = create.ResolvedPlayer("56959", "1821439", "1821439")
        indexed = [{"session_id": "271195", "date": "2026-10-23", "club": "Club"}]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(create, "fetch_other_player_source_sessions", return_value=indexed),
            patch.object(create, "live_sessions_since_index", side_effect=RuntimeError("sign-in failed")),
            patch.object(create.bridgeplus, "gap_session_entries", return_value=[]),
            patch.object(create.bridgeinter, "gap_session_entries", side_effect=RuntimeError("sign-in failed")),
        ):
            result = create.list_source_sessions("1821439", cache_dir=pathlib.Path(tmp))
        self.assertEqual([row["session_id"] for row in result["sessions"]], ["271195"])
        self.assertIn("newest games could not be read", result["incomplete"])

    def test_logged_in_search_me_is_used_only_when_index_is_missing(self):
        auth = create.LancelotAuth("token", "246273", "9500754")
        resolved = create.ResolvedPlayer("246273", "9500754", "246273", "597539")
        live = [
            {
                "session_id": "300749",
                "date": "2026-08-17",
                "club": "Bridge Club Levallois Perret",
            }
        ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "ensure_lancelot_auth", return_value=auth),
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(
                create,
                "fetch_other_player_source_sessions",
                side_effect=FileNotFoundError("no index"),
            ),
            patch.object(
                create,
                "fetch_logged_in_source_sessions",
                return_value=live,
            ) as logged_in,
        ):
            result = create.list_source_sessions(
                "246273",
                cache_dir=pathlib.Path(tmp),
            )

        self.assertEqual(result["count"], 1)
        logged_in.assert_called_once_with("token")

    def test_list_source_accepts_all_indexed_identifier_namespaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = pathlib.Path(tmp) / "player_session_index"
            create.mlBridgeFFIndexLib.build_and_write_index(
                pl.DataFrame(
                    {
                        "tournament_id": ["300001"],
                        "tournament_name": ["One"],
                        "date": ["2025-02-01"],
                        "series_id": [1],
                        "team_id": ["11"],
                        "club_id": ["A"],
                        "club_name": ["Club A"],
                        "player1_name": ["Guy"],
                        "player2_name": ["Partner"],
                        "player1_lancelot_id": ["136662"],
                        "player2_lancelot_id": ["111"],
                        "player1_classic_person_id": ["322582"],
                        "player2_classic_person_id": ["101"],
                        "player1_license_number": ["4958370"],
                        "player2_license_number": ["111111"],
                    }
                ),
                index_dir=index_dir,
            )
            auth = create.LancelotAuth("token", "246273", "9500754")
            identifiers = [
                "lancelot:136662",
                "classic:322582",
                "license:4958370",
            ]
            with (
                patch.dict(
                    create.os.environ,
                    {"FFBRIDGE_PLAYER_SESSION_INDEX_DIR": str(index_dir)},
                ),
                patch.object(create, "ensure_lancelot_auth", return_value=auth),
                patch.object(create, "live_sessions_since_index", return_value=([], [])),
                patch.object(create.bridgeplus, "gap_session_entries", return_value=[]),
                patch.object(create.bridgeinter, "gap_session_entries", return_value=[]),
            ):
                results = [
                    create.list_source_sessions(
                        identifier,
                        cache_dir=pathlib.Path(tmp) / "cache",
                    )
                    for identifier in identifiers
                ]

        self.assertEqual({result["player_id"] for result in results}, {"136662"})
        self.assertEqual({result["count"] for result in results}, {1})


class SessionRecencyTests(unittest.TestCase):
    def test_newest_first_puts_august_ahead_of_june(self):
        ordered = create.sessions_newest_first(
            [
                {"session_id": "282792", "date": "2026-06-01"},
                {"session_id": "282839", "date": "2026-08-25"},
                {"session_id": "300751", "date": "2026-08-24"},
            ]
        )
        self.assertEqual(
            [row["session_id"] for row in ordered],
            ["282839", "300751", "282792"],
        )


class ResultsPageUrlTests(unittest.TestCase):
    def test_pair_url_requires_group_and_session(self):
        self.assertEqual(
            create.ffbridge_results_page_url(
                session_id=300749,
                group_id=21333,
                team_id=15106224,
            ),
            "https://www.ffbridge.fr/competitions/results/groups/"
            "21333/sessions/300749/pairs/15106224",
        )
        self.assertEqual(
            create.ffbridge_results_page_url(session_id=300749, group_id=21333),
            "https://www.ffbridge.fr/competitions/results/groups/"
            "21333/sessions/300749/ranking",
        )
        self.assertIsNone(
            create.ffbridge_results_page_url(
                session_id=300749,
                group_id=None,
                team_id=15106224,
            )
        )

    def test_resolves_group_id_from_session_payload(self):
        payload = {
            "groupSessions": [
                {
                    "group": {
                        "id": 21333,
                        "phase": {
                            "stade": {
                                "organization": {
                                    "id": 5802079,
                                    "ffbCode": "5802079",
                                }
                            }
                        },
                    }
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                create,
                "_fetch_lancelot_json_cached",
                return_value=payload,
            ) as fetch:
                group_id = create.resolve_session_group_id(
                    300749,
                    organization_id="5802079",
                    cache_dir=pathlib.Path(tmp),
                )
        self.assertEqual(group_id, "21333")
        fetch.assert_called_once()

    def test_missing_lancelot_session_returns_none(self):
        response = Mock(status_code=404)
        error = requests.HTTPError("404 Client Error")
        error.response = response
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                create,
                "_fetch_lancelot_json_cached",
                side_effect=error,
            ):
                group_id = create.resolve_session_group_id(
                    993420,
                    cache_dir=pathlib.Path(tmp),
                )
        self.assertIsNone(group_id)

    def test_non_404_http_error_propagates(self):
        response = Mock(status_code=500)
        error = requests.HTTPError("500 Server Error")
        error.response = response
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                create,
                "_fetch_lancelot_json_cached",
                side_effect=error,
            ):
                with self.assertRaises(requests.HTTPError):
                    create.resolve_session_group_id(
                        300749,
                        cache_dir=pathlib.Path(tmp),
                    )


class JsonNormalizeApiTests(unittest.TestCase):
    def test_mixed_player_image_after_nulls(self):
        rows = [
            {"team": {"player1": {"id": index, "image": None}}}
            for index in range(120)
        ]
        rows.append(
            {
                "team": {
                    "player1": {
                        "id": 121,
                        "image": "femalechristinecharroux-594e50ec45e76_big.jpg",
                    }
                }
            }
        )
        frame = create.json_normalize_api(rows)
        self.assertEqual(frame.height, 121)
        self.assertEqual(
            frame["team_player1_image"][-1],
            "femalechristinecharroux-594e50ec45e76_big.jpg",
        )

    def test_session_meta_keeps_visitor_name_string_partner(self):
        ranking = [
            {
                "orientation": "NS",
                "section": "A",
                "tableNumber": 7,
                "simultaneousId": 5803081,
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
        ]
        resolved = create.ResolvedPlayer(
            lancelot_id="100544",
            license_number="2583335",
            requested_id="100544",
            classic_person_id="240070",
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(create, "resolve_player", return_value=resolved),
            patch.object(create, "_fetch_lancelot_json_cached", return_value=ranking),
        ):
            meta, _teams, team_d = create.lancelot_session_meta(
                "100544",
                "304735",
                {
                    "group_id": "23165",
                    "date": "2026-09-07",
                    "organization_id": "5803081",
                    "club": "Bridge Club De Bois Colombes",
                },
                cache_dir=tmp,
            )
        self.assertEqual(meta.player_id, "100544")
        self.assertIsNone(meta.partner_id)
        self.assertEqual(meta.player_name, "Juliette SYMCHOWICZ")
        self.assertEqual(meta.partner_name, "MADAR .")
        self.assertEqual(meta.player_direction, "S")
        self.assertEqual(meta.partner_direction, "N")
        self.assertFalse(
            create._ranking_player_id_matches(team_d.get("team_player1_id"), 100544)
        )


class AmbiguousPlayerTests(unittest.TestCase):
    def setUp(self):
        self.persons = pl.DataFrame(
            {
                "lancelot_person_id": ["93150", "777"],
                "classic_person_id": ["229130", "93150"],
                "license_number": ["111", "222"],
                "display_name": ["Michel RICHARD", "Someone Else"],
            }
        )

    def _resolve(self, player_id: str, session_id: str | None, played: set[str]):
        with (
            patch.object(create, "_find_player_session_index_dir", return_value=pathlib.Path(".")),
            patch.object(create.mlBridgeFFIndexLib, "load_persons", return_value=self.persons),
            patch.object(create, "_session_player_ids", return_value=played),
        ):
            return create.resolve_player(player_id, session_id=session_id)

    def test_session_picks_the_player_who_played_and_a_prefix_does_not_need_one(self):
        played = self._resolve("93150", "282864", {"93150"})
        self.assertEqual(played.lancelot_id, "93150")
        self.assertEqual(played.classic_person_id, "229130")
        prefixed = self._resolve("classic:93150", None, set())
        self.assertEqual(prefixed.lancelot_id, "777")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self._resolve("93150", None, {"93150"})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self._resolve("93150", "282864", {"1"})


if __name__ == "__main__":
    unittest.main()
