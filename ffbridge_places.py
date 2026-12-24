"""The places in FFBridge's ranking of a game.

FFBridge ranks most games of one club in a list for each direction, and every other game in
one list for all its pairs. The ranking doesn't say which, but the places do: a place in a
list is one more than the number of pairs before it.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Iterable, List, NamedTuple, Optional

DIRECTIONS = ("NS", "EW")

# FFBridge shows two decimals. Pairs that it gives the same place can differ in the last one.
_SAME_SCORE = 0.015


class Pair(NamedTuple):
    """One pair of the ranking: its official percentage or IMPs, FFBridge's place and FFBridge's direction."""

    score: Optional[float]
    rank: Optional[int]
    direction: Optional[str]


def _is_one_list(pairs: List[Pair]) -> bool:
    if any(pair.rank is None for pair in pairs):
        return False
    ordered = sorted(pair.rank for pair in pairs)
    return all(rank == bisect_left(ordered, rank) + 1 for rank in ordered)


def by_direction(pairs: Iterable[Pair]) -> bool:
    """Whether FFBridge ranks North-South and East-West apart."""
    pairs = list(pairs)
    sides = [[pair for pair in pairs if pair.direction == direction] for direction in DIRECTIONS]
    if not all(sides) or sum(map(len, sides)) < len(pairs) or not all(map(_is_one_list, sides)):
        return False
    first = [pair.score or 0.0 for pair in pairs if pair.rank == 1]
    # Two first places with unlike scores are the winners of two lists.
    return not _is_one_list(pairs) or max(first) - min(first) > _SAME_SCORE


def list_size(own: Pair, pairs: Iterable[Pair]) -> Optional[int]:
    """How many pairs are in FFBridge's list that this pair's place belongs to; None if the ranking doesn't tell."""
    pairs = list(pairs)
    if by_direction(pairs):
        pairs = [pair for pair in pairs if pair.direction == own.direction]
    return len(pairs) if _is_one_list(pairs) else None


def overall(own: Pair, pairs: Iterable[Pair], two_lists: bool) -> int:
    """The place among all these pairs: by score, and tied where FFBridge's own list has a tie.

    Two pairs with the same score stand in the order of the list that has both. Pairs of
    different directions in ``two_lists`` have no such list, so they share a place.
    """

    def is_ahead(pair: Pair) -> bool:
        score, own_score = (float("-inf") if value is None else value for value in (pair.score, own.score))
        same_list = (not two_lists or pair.direction == own.direction) and None not in (pair.rank, own.rank)
        if same_list and pair.rank == own.rank and abs(score - own_score) <= _SAME_SCORE:
            return False
        return score > own_score or (score == own_score and same_list and pair.rank < own.rank)

    return 1 + sum(map(is_ahead, pairs))
