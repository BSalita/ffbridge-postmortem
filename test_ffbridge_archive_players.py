"""The players of the archived games are read once per copy and kept beside the archive."""
import os
import pathlib
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import polars as pl

import ffbridge_postmortem_archive as archive
import ffbridge_postmortem_normalized as normalized
import ffbridge_postmortem_service as service
from test_ffbridge_archive_keeps_clubs import _club


class ArchivePlayersTests(unittest.TestCase):
    """Game 101 is the club of players 10 to 13, game 102 that of players 20 to 23."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.production = root / "hierarchical"
        self.stored = self.production / "players.bin"
        archive.archive_session(pl.concat([_club(10), _club(20)]), "099", archive_dir=root / "seed-archive")
        normalized.build_normalized_subset(root / "seed-archive", root / "seed")
        normalized.initialize_hierarchical_layout(self.production, root / "seed" / "metadata.json")
        self.read = []
        scan = pl.scan_parquet

        def counted(paths, *args, **kwargs):
            if isinstance(paths, list):
                self.read += [pathlib.Path(path).parts[-4].removeprefix("session_id=") for path in paths]
            return scan(paths, *args, **kwargs)

        for patcher in (
            patch.object(service, "HIERARCHICAL_DIR", self.production),
            patch.object(service.pl, "scan_parquet", side_effect=counted),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(service._player_sessions_cache.clear)
        self._save("101", _club(10))
        self._save("102", _club(20))

    def _save(self, session_id: str, frame: pl.DataFrame, revision: str = "r1") -> None:
        """What opening a game does: a new copy and a new list of games."""
        path = self.production / "manifest.parquet"
        before = path.stat().st_mtime if path.is_file() else 0
        frame = frame.with_columns(pl.lit(date(2026, 8, int(session_id) - 100)).alias("Date"))
        normalized.write_hierarchical_session(frame, session_id=session_id, revision=revision, output_dir=self.production)
        os.utime(path, (before + 10, before + 10))

    def _games(self, new_process: bool = False) -> dict[str, list[str]]:
        """{game: its players}; ``self.read`` holds the games whose files were read for it."""
        self.read.clear()
        if new_process:
            service._player_sessions_cache.clear()
        rows = service._hierarchical_player_sessions()
        self.assertEqual(
            rows.schema,
            {"player_id": pl.String, "session_id": pl.String, "Date": pl.Date, "both_directions": pl.Boolean},
        )
        self.assertEqual(rows.height, rows.unique().height)
        self.assertTrue(all(row["Date"].day == int(row["session_id"]) - 100 for row in rows.iter_rows(named=True)))
        return {key[0]: sorted(group["player_id"]) for key, group in rows.group_by("session_id")}

    def test_only_new_copies_are_read(self):
        clubs = {"101": ["10", "11", "12", "13"], "102": ["20", "21", "22", "23"]}
        self.assertEqual((self._games(), sorted(self.read)), (clubs, ["101", "102"]))
        self._save("103", _club(30))
        clubs["103"] = ["30", "31", "32", "33"]
        self.assertEqual((self._games(), self.read), (clubs, ["103"]))
        # A new copy of a game replaces the players of the old one.
        self._save("101", pl.concat([_club(10), _club(40)]), revision="r2")
        clubs["101"] += ["40", "41", "42", "43"]
        self.assertEqual((self._games(), self.read), (clubs, ["101"]))
        # The other process, or the next start.
        self.assertEqual((self._games(new_process=True), self.read), (clubs, []))

    def test_a_game_without_players_is_read_once(self):
        nobody = _club(30).with_columns(pl.lit(None, dtype=pl.String).alias(f"Player_ID_{seat}") for seat in "NSEW")
        self._save("103", nobody)
        self.assertEqual((sorted(self._games()), sorted(self.read)), (["101", "102"], ["101", "102", "103"]))
        self.assertEqual((sorted(self._games(new_process=True)), self.read), (["101", "102"], []))

    def test_a_damaged_list_is_made_again(self):
        clubs = self._games()
        good = self.stored.read_bytes()
        for damaged in (b"", good[:32], good[: len(good) // 2], bytes(len(good)), good[:-9] + b"x" + good[-8:]):
            self.stored.write_bytes(damaged)
            self.assertEqual((self._games(new_process=True), sorted(self.read)), (clubs, ["101", "102"]))
            self.assertEqual((self._games(new_process=True), self.read), (clubs, []))
        service._store_copy_players(pl.DataFrame({"session_id": ["101"]}), self.stored)
        self.assertEqual((self._games(new_process=True), sorted(self.read)), (clubs, ["101", "102"]))

    def test_a_list_that_cannot_be_written_does_not_stop_the_answer(self):
        with patch.object(service.os, "replace", side_effect=PermissionError("in use")):
            self.assertEqual(sorted(self._games()), ["101", "102"])
        self.assertEqual([path.name for path in self.production.iterdir() if "players" in path.name], [])
        # A folder that can't be written refuses the clearing up as well.
        refused = PermissionError("read-only")
        with patch.object(pathlib.Path, "write_bytes", side_effect=refused), patch.object(pathlib.Path, "unlink", side_effect=refused):
            self.assertEqual(sorted(self._games(new_process=True)), ["101", "102"])

    def test_a_game_saved_while_the_list_is_read(self):
        read_parquet, waiting = pl.read_parquet, [_club(30)]

        def saved_meanwhile(source, *args, **kwargs):
            if waiting:
                self._save("103", waiting.pop())
            return read_parquet(source, *args, **kwargs)

        with patch.object(normalized.pl, "read_parquet", side_effect=saved_meanwhile):
            before = normalized.read_hierarchical_manifest(self.production)
        self.assertEqual(before["session_id"].to_list(), ["101", "102"])
        after = normalized.read_hierarchical_manifest(self.production)
        self.assertEqual(after["session_id"].to_list(), ["101", "102", "103"])


if __name__ == "__main__":
    unittest.main()
