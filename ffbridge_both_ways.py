"""A player who sat in both directions of one game gets no report.

A report describes one direction, so it showed only a part of such a player's boards. The
player gets one sentence with FFBridge's official result instead; everybody else in the game
keeps the report. Set REPORTS_FOR_BOTH_DIRECTIONS to True to bring these reports back: it is
the only switch.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

REPORTS_FOR_BOTH_DIRECTIONS = False

# The value of "why" in an answer about where the score came from.
REASON = "both_directions"

# Why there is no official result to tell.
UNREAD, UNPUBLISHED, SEVERAL_PAIRS = "unread", "unpublished", "several_pairs"

# The reason alone, for lists of games.
LISTED = {
    "no_report": "No report for this game: the player sat both North-South and East-West, and a report covers only one direction.",
    "no_report_fr": "Pas de rapport pour cette partie : le joueur a joué en Nord-Sud et en Est-Ouest, et un rapport ne couvre qu'une seule orientation.",
}


class NoReport(Exception):
    """The player sat in both directions. ``answer`` is what every caller gets instead of a report."""

    def __init__(self, answer: Dict[str, Any]):
        super().__init__(answer["no_report"])
        self.answer = answer


def leaves_out(seats: Iterable[str]) -> bool:
    """Whether a player with these seats (N, E, S, W) in one game gets no report on it."""
    sides = {"NS" if seat in "NS" else "EW" for seat in seats}
    return len(sides) == 2 and not REPORTS_FOR_BOTH_DIRECTIONS


def _place(result: Dict[str, Any], french: bool) -> str:
    place, pairs = result.get("place"), result.get("pairs")
    if place is None or pairs is None:
        return ""
    if french:
        return f", {place}{'re' if place == 1 else 'e'} sur {pairs} paires"
    suffix = "th" if 10 <= place % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(place % 10, "th")
    return f", {place}{suffix} of {pairs} pairs"


def _result(name: str, name_fr: str, result: Dict[str, Any]) -> tuple[str, str]:
    missing = result.get("missing")
    if missing == SEVERAL_PAIRS:
        return (
            f"FFBridge lists {name} in several pairs of this game, each with a result of its own",
            f"la FFBridge inscrit {name_fr} dans plusieurs paires de cette partie, chacune avec son propre résultat",
        )
    if missing == UNPUBLISHED:
        return "FFBridge has not published the official result yet", "la FFBridge n'a pas encore publié le résultat officiel"
    official, official_fr = "FFBridge's official result over all the boards", "le résultat officiel de la FFBridge sur l'ensemble des donnes"
    if missing:
        return f"{official} can't be read just now", f"{official_fr} n'a pas pu être lu"
    if result["imps"] is None:
        score, score_fr = f"{result['percentage']:.2f}%", f"{result['percentage']:.2f} %"
    else:
        score, score_fr = f"{result['imps']:+g} IMPs", f"{result['imps']:+g} IMP"
    return (
        f"{official} is {score}{_place(result, False)}",
        f"{official_fr} est de {score_fr.replace('.', ',')}{_place(result, True)}",
    )


def sentences(name: Optional[str], result: Dict[str, Any]) -> Dict[str, str]:
    """Why there is no report, and the official result: ``no_report`` in English, ``no_report_fr`` in French.

    ``result`` holds FFBridge's own percentage or imps, with its place among so many pairs, or ``missing``.
    """
    english, french = _result(name or "the player", name or "le joueur", result)
    return {
        "no_report": (
            f"There is no report for this game because {name or 'the player'} sat both North-South and East-West, "
            f"and a report covers only one direction; {english}."
        ),
        "no_report_fr": (
            f"Il n'y a pas de rapport pour cette partie, car {name or 'le joueur'} a joué en Nord-Sud et en Est-Ouest "
            f"et un rapport ne couvre qu'une seule orientation ; {french}."
        ),
    }
