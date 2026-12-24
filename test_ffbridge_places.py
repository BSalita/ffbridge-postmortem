"""The places in FFBridge's rankings: which list a place belongs to, and the place among all pairs."""
import unittest

import ffbridge_places as places


def _pairs(*rows: tuple) -> list:
    """(score, FFBridge's place, direction) of each pair."""
    return [places.Pair(*row) for row in rows]


def _overall(pairs: list) -> list:
    return [places.overall(pair, pairs, places.by_direction(pairs)) for pair in pairs]


class PlaceTests(unittest.TestCase):
    def test_a_list_for_each_direction(self):
        pairs = _pairs((60.0, 1, "NS"), (58.0, 1, "EW"), (57.0, 2, "EW"), (55.0, 3, "EW"), (55.0, 2, "NS"))
        self.assertTrue(places.by_direction(pairs))
        self.assertEqual([places.list_size(pair, pairs) for pair in pairs], [2, 3, 3, 3, 2])
        self.assertEqual(_overall(pairs), [1, 2, 3, 4, 4])

    def test_one_list(self):
        """Directions don't make two lists, and neither does a tie for the first place."""
        for pairs in (
            _pairs((60.0, 1, "NS"), (58.0, 2, "EW"), (57.0, 3, "EW"), (55.0, 4, "NS")),
            _pairs((60.0, 1, "NS"), (60.0, 1, "EW"), (57.0, 3, "EW"), (55.0, 4, "NS")),
            _pairs((60.0, 1, None), (58.0, 2, None), (57.0, 3, None), (55.0, 4, None)),
        ):
            with self.subTest(pairs):
                self.assertFalse(places.by_direction(pairs))
                self.assertEqual({places.list_size(pair, pairs) for pair in pairs}, {4})
                self.assertEqual(_overall(pairs), [pair.rank for pair in pairs])

    def test_two_pairs(self):
        self.assertTrue(places.by_direction(_pairs((62.0, 1, "NS"), (38.0, 1, "EW"))))
        self.assertFalse(places.by_direction(_pairs((62.0, 1, "NS"), (38.0, 2, "EW"))))
        self.assertFalse(places.by_direction(_pairs((50.0, 1, "NS"), (50.0, 1, "EW"))))

    def test_ties_are_those_of_ffbridge(self):
        """It knows more decimals: 58.47 can share a place with 58.48, and 55.00 can be before 55.00."""
        self.assertEqual(_overall(_pairs((60.0, 1, None), (58.48, 2, None), (58.47, 2, None), (50.0, 4, None))), [1, 2, 2, 4])
        two_lists = _pairs((58.48, 1, "NS"), (58.47, 1, "NS"), (50.0, 3, "NS"), (59.0, 1, "EW"), (50.0, 2, "EW"))
        self.assertEqual(_overall(two_lists), [2, 2, 4, 1, 4])
        club_of_a_national_game = _pairs((55.0, 21, "NS"), (55.0, 20, "EW"), (50.0, 90, "NS"))
        self.assertEqual(_overall(club_of_a_national_game), [2, 1, 3])

    def test_in_imps_and_without_a_result(self):
        self.assertEqual(_overall(_pairs((8.0, 1, None), (0.0, 2, None), (-12.5, 3, None), (None, None, None))), [1, 2, 3, 4])

    def test_places_of_lists_that_ffbridge_does_not_name(self):
        """Two lists without directions, or one for each section: the size of the list is not known."""
        pairs = _pairs((62.0, 1, None), (59.0, 1, None), (57.0, 2, None), (54.0, 2, None))
        self.assertFalse(places.by_direction(pairs))
        self.assertEqual({places.list_size(pair, pairs) for pair in pairs}, {None})
        self.assertEqual(_overall(pairs), [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
