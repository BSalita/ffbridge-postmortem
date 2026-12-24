"""One missing or damaged file in the archive takes only its own game away, not everybody's."""
import pathlib

import polars as pl

from test_ffbridge_archive_players import ArchivePlayersTests as Base, service, normalized


class DamagedFileTests(Base):
    def _results_file(self, session_id: str) -> pathlib.Path:
        row = normalized.newest_copy(self.production, session_id)
        return self.production / row["results_path"]

    def test_missing_file(self):
        self._results_file("101").unlink()
        self.assertEqual({"102"}, set(self._games(new_process=True)))

    def test_damaged_file_and_later_repaired(self):
        path = self._results_file("101")
        content = path.read_bytes()
        path.write_bytes(content[: len(content) // 2])
        self.assertEqual({"102"}, set(self._games(new_process=True)))
        path.write_bytes(content)
        self.assertEqual({"101", "102"}, set(self._games(new_process=True)))
