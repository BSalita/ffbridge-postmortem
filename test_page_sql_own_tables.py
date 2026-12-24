"""The SQL that a visitor types on the page works on the session's own tables only: no file, no other database, no extension."""
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import duckdb
import polars as pl

import ffbridge_streamlit as page


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def page_class_connection():
    """As PostmortemBase opens the session's connection, before the page does."""
    return object.__new__(page.FFBridgeApp).get_session_duckdb_connection()


class PageSqlTests(unittest.TestCase):
    def check(self, connect):
        frame = pl.DataFrame({'Board': [1, 2]})
        with tempfile.TemporaryDirectory() as folder, patch.object(page.st, 'session_state', SessionState()):
            saved = pathlib.Path(folder, 'saved.parquet')
            frame.write_parquet(saved)
            written = pathlib.Path(folder, 'written.csv')
            con = connect()
            con.register('self', frame)
            for sql in (
                f"SELECT content FROM read_text('{saved.as_posix()}')",
                f"SELECT * FROM '{saved.as_posix()}'",
                f"SELECT * FROM glob('{pathlib.Path(folder).as_posix()}/*')",
                f"COPY (SELECT * FROM self) TO '{written.as_posix()}'",
                f"ATTACH '{pathlib.Path(folder, 'other.duckdb').as_posix()}' AS other",
                "LOAD httpfs",
                "SET enable_external_access=true",
                "SET lock_configuration=false",
                "SET memory_limit='1GB'",
                f"ATTACH '{pathlib.Path.cwd().as_posix()}/:memory:' AS other",
                f"SELECT * FROM glob('{pathlib.Path.cwd().as_posix()}/.tmp/*')",
            ):
                with self.subTest(sql=sql.split('(')[0][:40]), self.assertRaises(duckdb.Error):
                    con.execute(sql).fetchall()
            self.assertFalse(written.exists())
            self.assertEqual(con.execute('SELECT SUM(Board) FROM self').fetchall(), [(3,)])
            con.close()

    def test_tables_that_the_page_shows(self):
        """Report tables (kept for the game) and typed questions run on the same connection."""
        frame = pl.DataFrame({'Board': [1, 2]})
        with tempfile.TemporaryDirectory() as folder, patch.object(page.st, 'session_state', SessionState(show_sql_query=False, df=frame)):
            saved = pathlib.Path(folder, 'saved.txt')
            saved.write_text('text of a file')
            app = page.st.session_state.app = object.__new__(page.FFBridgeApp)
            page.set_session_self_table(frame)
            question = f"SELECT t.content FROM self, read_text('{saved.as_posix()}') t LIMIT 1"
            for show, key in ((app.ShowDataFrameTable, 'sql_query_1'), (app.ShowDataFrameTable, 'user_query_main_doit_1'), (page.ShowDataFrameTable, 'any')):
                with self.subTest(key), patch.object(page.st, 'error') as error, patch.object(page.st, 'text'), patch.object(page.streamlitlib, 'ShowDataFrameTable'):
                    self.assertEqual(show(frame, key=key, query='SELECT Board FROM self')['Board'].to_list(), [1, 2])
                    self.assertIsNone(show(frame, key=key, query=question))
                    self.assertIn('file system operations are disabled', error.call_args.args[0])
            app.get_session_duckdb_connection().close()

    def test_connection_opened_by_the_page_class(self):
        self.check(page_class_connection)

    def test_connection_opened_by_the_page(self):
        self.check(page.get_session_duckdb_connection)


if __name__ == '__main__':
    unittest.main()
