"""Flag FFBridge results whose club did not play the official deal.

FFBridge attaches every club's results to the simultaneous' official deals.
Some clubs play other hands (redealt or misduplicated boards), or enter a run
of boards under the wrong numbers; their tricks then sit far from the deal's
double dummy (DD) result. Normal clubs average 0.74 tricks from DD (99% under
1.03); clubs that played other hands average 3 or more.

A "club" here is a group of pairs that played each other in one section: the
connected pairs of the NS/EW lineup graph. Rows whose pairs lack player ids
join no group and are never flagged.
"""
from __future__ import annotations

import polars as pl


DEAL_MISMATCH_COLUMN = "Deal_Mismatch"
# A board is flagged when at least this many of a club's tables...
BOARD_MIN_RESULTS = 3
# ...average at least this many tricks from DD (0.075% of normal clubs' boards).
BOARD_MEAN_ABS_DD_DIFF = 3.5
# A whole club is flagged when at least this many of its results...
CLUB_MIN_RESULTS = 12
# ...average at least this many tricks from DD.
CLUB_MEAN_ABS_DD_DIFF = 2.5

SEATS = ("N", "E", "S", "W")
REQUIRED_COLUMNS = ("Board", "Tricks", "DD_Tricks", *(f"Player_ID_{seat}" for seat in SEATS))


def _pair_key(section: pl.Expr, first: str, second: str) -> pl.Expr:
    """Section plus the pair's two player ids in sorted order; null if one is missing."""
    a = pl.col(first).cast(pl.String)
    b = pl.col(second).cast(pl.String)
    return (
        pl.when(a.is_not_null() & b.is_not_null())
        .then(
            pl.concat_str(
                [
                    section,
                    pl.when(a <= b).then(a).otherwise(b),
                    pl.when(a <= b).then(b).otherwise(a),
                ],
                separator="|",
            )
        )
        .otherwise(None)
    )


def club_ids(frame: pl.DataFrame) -> pl.Series:
    """One group id per row (Int64): the connected lineup group the row belongs to."""
    section = (
        pl.col("Section_Name").cast(pl.String).fill_null("")
        if "Section_Name" in frame.columns
        else pl.lit("")
    )
    keys = frame.select(
        _pair_key(section, "Player_ID_N", "Player_ID_S").alias("ns"),
        _pair_key(section, "Player_ID_E", "Player_ID_W").alias("ew"),
    )
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        root = node
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for ns, ew in keys.drop_nulls().unique().iter_rows():
        parent[find("NS:" + ns)] = find("EW:" + ew)
    ns_keys = keys.get_column("ns").drop_nulls().unique().to_list()
    ew_keys = keys.get_column("ew").drop_nulls().unique().to_list()
    roots = sorted({find("NS:" + key) for key in ns_keys} | {find("EW:" + key) for key in ew_keys})
    number = {root: index for index, root in enumerate(roots)}
    ns_club = pl.DataFrame(
        {"ns": ns_keys, "_ns_club": [number[find("NS:" + key)] for key in ns_keys]},
        schema={"ns": pl.String, "_ns_club": pl.Int64},
    )
    ew_club = pl.DataFrame(
        {"ew": ew_keys, "_ew_club": [number[find("EW:" + key)] for key in ew_keys]},
        schema={"ew": pl.String, "_ew_club": pl.Int64},
    )
    return (
        keys.join(ns_club, on="ns", how="left", maintain_order="left")
        .join(ew_club, on="ew", how="left", maintain_order="left")
        .select(pl.coalesce("_ns_club", "_ew_club").alias("_club"))
        .to_series()
    )


def add_deal_mismatch(frame: pl.DataFrame) -> pl.DataFrame:
    """Return ``frame`` with a non-null Boolean Deal_Mismatch column (replaced if present).

    True for every row of a club whose results average CLUB_MEAN_ABS_DD_DIFF
    tricks or more from DD, and for every row of a club's board whose
    results average BOARD_MEAN_ABS_DD_DIFF or more. Passed-out and adjusted
    rows (no Tricks or DD_Tricks) take their club's and board's flag.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Deal check needs columns {missing}")
    if frame.is_empty():
        return frame.with_columns(pl.lit(False).alias(DEAL_MISMATCH_COLUMN))
    diff = (
        pl.col("Tricks").cast(pl.Int16, strict=False)
        - pl.col("DD_Tricks").cast(pl.Int16, strict=False)
    ).abs().cast(pl.Float64)
    flagged = (
        frame.select("Board", diff.alias("_diff"))
        .with_columns(club_ids(frame))
        .with_columns(
            pl.col("_diff").count().over("_club").alias("_club_n"),
            pl.col("_diff").mean().over("_club").alias("_club_mean"),
            pl.col("_diff").count().over("_club", "Board").alias("_board_n"),
            pl.col("_diff").mean().over("_club", "Board").alias("_board_mean"),
        )
        .select(
            (
                pl.col("_club").is_not_null()
                & (
                    (
                        (pl.col("_club_n") >= CLUB_MIN_RESULTS)
                        & (pl.col("_club_mean") >= CLUB_MEAN_ABS_DD_DIFF)
                    )
                    | (
                        (pl.col("_board_n") >= BOARD_MIN_RESULTS)
                        & (pl.col("_board_mean") >= BOARD_MEAN_ABS_DD_DIFF)
                    )
                )
            )
            .fill_null(False)
            .alias(DEAL_MISMATCH_COLUMN)
        )
    )
    return frame.with_columns(flagged.to_series())


def ensure_deal_mismatch(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` with Deal_Mismatch, computing it only when the column is absent."""
    if DEAL_MISMATCH_COLUMN in frame.columns:
        return frame
    return add_deal_mismatch(frame)


def deal_mismatch_notice(frame: pl.DataFrame, played: str = "Boards_I_Played") -> str | None:
    """English warning when any of the player's boards are flagged, else None."""
    if DEAL_MISMATCH_COLUMN not in frame.columns or played not in frame.columns:
        return None
    mine = frame.filter(pl.col(played).fill_null(False))
    flagged = mine.filter(pl.col(DEAL_MISMATCH_COLUMN)).get_column("Board").n_unique()
    if flagged == 0:
        return None
    total = mine.get_column("Board").n_unique()
    return (
        f"{flagged} of your {total} boards don't match FFBridge's official deals: "
        "your club's results on them are far from what the deals allow, as if other "
        "hands were played. Double dummy, lead and SuitC figures on those boards are "
        "not meaningful, and field rankings leave them out."
    )
