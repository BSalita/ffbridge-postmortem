"""A game that is in the archive is built again without solving its deals again."""
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl

import ffbridge_postmortem_archive as archive
import ffbridge_postmortem_create as create
import ffbridge_postmortem_normalized as normalized
import test_ffbridge_archive_keeps_clubs as archive_tests

KEYS = ["PBN", "Dealer", "Vul"]


def _pbn(first: str) -> str:
    return f"N:{first}KQJ.T98.7654.32 {'5432.AKQ.T98.765'} {'T98.7654.32.AKQJ'} {'76.J32.AKQJ.T984'}"


class ArchivedDealsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        schema = create.AllHandRecordAugmentations(pl.DataFrame()).hrs_cache_df.schema
        self.columns = list(schema)
        solved = pl.DataFrame({name: [None] * 3 for name in schema}, schema=dict(schema)).with_columns(
            pl.Series("PBN", [_pbn("A"), _pbn("2"), _pbn("3")]), pl.lit("N").alias("Dealer"), pl.lit("None").alias("Vul"),
            pl.lit(7, pl.UInt8).alias("DD_N_C"), pl.lit(140, pl.Int16).alias("ParScore"),
            pl.Series("Probs_Trials", [40, 40, 10]), pl.lit(0.25, pl.Float32).alias("Probs_NS_N_C_7"),
        )
        self.frame = pl.concat([archive_tests._club(10, boards=3), archive_tests._club(20, boards=3)]).hstack(
            pl.concat([solved, solved])
        )
        archive.archive_session(self.frame, "099", archive_dir=self.root / "flat")
        normalized.build_normalized_subset(self.root / "flat", self.root / "seed")
        self.production = self.root / "hierarchical"
        normalized.initialize_hierarchical_layout(self.production, self.root / "seed" / "metadata.json")
        patcher = patch.object(normalized, "resolve_hierarchical_dir", return_value=self.production)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _archive(self, frame, revision):
        normalized.write_hierarchical_session(frame, session_id="100", revision=revision, output_dir=self.production)

    def test_the_deals_of_the_newest_copy_with_as_many_samples(self):
        self.assertIsNone(create.archived_deals(self.frame, "100", 40))
        self._archive(self.frame, "r1")
        deals = create.archived_deals(self.frame.reverse(), "100", 40)
        self.assertEqual(deals["PBN"].to_list(), [_pbn("2"), _pbn("A")])
        self.assertEqual(deals["Probs_NS_N_C_7"].to_list(), [0.25, 0.25])
        create.AllHandRecordAugmentations(self.frame, deals)  # accepts the columns and types
        self.assertEqual(create.archived_deals(self.frame, "100", 10)["PBN"].to_list(), [_pbn("3")])

    def test_a_corrected_deal_is_not_among_them(self):
        self._archive(self.frame, "r1")
        corrected = self.frame.with_columns(
            pl.when(pl.col("Board") == 1).then(pl.lit("W")).otherwise("Dealer").alias("Dealer")
        )
        self.assertEqual(create.archived_deals(corrected, "100", 40)["PBN"].to_list(), [_pbn("2")])

    def test_a_build_gets_them(self):
        self._archive(self.frame, "r1")
        given = []

        def augment(df, *_, hrs_cache_df=None, **__):
            given.append(hrs_cache_df)
            raise InterruptedError

        meta = SimpleNamespace(session_id="100", player_id="10")
        with (
            patch.object(create, "build_lancelot_session_mldf", return_value=SimpleNamespace(df=self.frame, meta=meta)),
            patch.object(create, "augment_and_cache_mldf", side_effect=augment),
            patch.object(create, "on_demand_lead_caches", return_value={}),
            patch.object(create, "resolve_player", return_value=create.ResolvedPlayer("10", None, "10")),
            self.assertRaises(InterruptedError),
        ):
            create.create_lancelot_postmortem("10", "100", archive_tests.ENTRY, cache_dir=self.root / "cache")
        self.assertEqual(given[0].select(KEYS).height, 2)


if __name__ == "__main__":
    unittest.main()
