"""The page's own ShowDataFrameTable shows what the shared class's shows, with less work."""
import types
import unittest
from unittest.mock import patch

import duckdb
import polars as pl

import ffbridge_streamlit as page
import mlBridge.mlBridgePostmortemLib as shared

QUERIES = (
    "SELECT * FROM self",
    "SELECT Board, Pct_NS FROM self WHERE Pct_NS > 0.5 ORDER BY Board",
    "select sum(Board) as total from self",
    "SELECT AVG(Pct_NS) AS average",
    "SELECT Missing FROM self",
    "SELECT Board FROM self WHERE Board > 99",
)


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class Connection:
    """DuckDB, with a list of what was asked."""

    def __init__(self, asked):
        self.con, self.asked = duckdb.connect(), asked

    def execute(self, query):
        self.asked.append(query)
        return self.con.execute(query)

    def sql(self, query):
        self.asked.append(query)
        return self.con.sql(query)


class ReportTableTests(unittest.TestCase):
    def setUp(self):
        self.shown, self.asked = [], []
        self.state = State(show_sql_query=True, db_connection=Connection(self.asked))
        screen = types.SimpleNamespace(
            session_state=self.state,
            **{kind: (lambda text, kind=kind: self.shown.append((kind, text))) for kind in ("text", "info", "error")},
        )
        for patcher in (
            patch.object(page, "st", screen),
            patch.object(shared, "st", screen),
            patch.object(
                page.streamlitlib, "ShowDataFrameTable",
                side_effect=lambda df, key, **layout: self.shown.append((key, df.to_dict(as_series=False), layout)),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = object.__new__(page.FFBridgeApp)

    def _table(self, pct=0.6):
        frame = pl.DataFrame({"Board": [1, 2, 3], "Pct_NS": [pct, 0.4, 0.7]})
        self.state.db_connection.con.register("source", frame)
        self.state.db_connection.con.execute('CREATE OR REPLACE TABLE "self" AS SELECT * FROM source')

    def _show(self, method, query, key="sql_query_1"):
        self.shown.clear()
        result = method(self.app, None, key, query=query, height_rows=9, hourglass_on_row_click=True)
        return (None if result is None else result.to_dict(as_series=False)), list(self.shown)

    def test_the_same_tables_and_texts(self):
        for loaded in (False, True):
            if loaded:
                self._table()
            for query in QUERIES:
                expected = self._show(shared.PostmortemBase.ShowDataFrameTable, query)
                self.assertEqual(self._show(page.FFBridgeApp.ShowDataFrameTable, query), expected, query)
        self.assertEqual(expected[0], {"Board": []})

    def test_a_long_answer_to_the_visitors_own_question_is_cut(self):
        self._table()
        long = "SELECT 'row ' || range AS t FROM self, range(80000)"      # 240,000 rows
        answer, shown = self._show(page.FFBridgeApp.ShowDataFrameTable, long, page.VISITOR_SQL_KEY + "0")
        self.assertEqual(len(answer["t"]), 100_000)
        self.assertIn("first 100,000 rows", shown[-1][1])
        self.assertEqual(len(self._show(page.FFBridgeApp.ShowDataFrameTable, long)[0]["t"]), 240_000)

    def test_the_columns_are_not_listed_for_every_query(self):
        self._table()
        self._show(page.FFBridgeApp.ShowDataFrameTable, QUERIES[1])
        self.assertFalse([query for query in self.asked if "DESCRIBE" in query.upper()])

    def test_a_report_s_queries_run_once_for_a_game(self):
        show = page.FFBridgeApp.ShowDataFrameTable
        self._table()
        self.state.df = object()
        first = self._show(show, QUERIES[1])
        self.asked.clear()
        self.assertEqual(self._show(show, QUERIES[1], key="sql_query_7")[0], first[0])
        self.assertEqual(self.asked, [])
        for change in ({"df": object()}, {"hand_expectations_request": ("deals", 40)}):
            self.asked.clear()
            self.state.update(change)
            self._show(show, QUERIES[1])
            self.assertEqual(len(self.asked), 2, change)

    def test_another_game_shows_its_own_results(self):
        show = page.FFBridgeApp.ShowDataFrameTable
        for pct in (0.6, 0.9):
            self._table(pct)
            self.state.df = object()
            self.assertEqual(self._show(show, QUERIES[1])[0]["Pct_NS"], [pct, 0.7])

    def test_a_visitor_s_own_query_runs_every_time(self):
        self._table()
        self.state.df = object()
        for _ in range(2):
            self.asked.clear()
            self._show(page.FFBridgeApp.ShowDataFrameTable, QUERIES[0], key="user_query_main_doit_0")
            self.assertEqual(len(self.asked), 2)


if __name__ == "__main__":
    unittest.main()
