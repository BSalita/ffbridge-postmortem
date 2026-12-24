"""Normalized Parquet layout for FFBridge postmortem analytics."""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import pathlib
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import duckdb
import polars as pl
from tqdm import tqdm

import ffbridge_deal_check as deal_check
import ffbridge_postmortem_archive as archive


LAYOUT_VERSION = 4
KEY_COLUMNS = ("session_id", "Board")
SEATS = ("N", "E", "S", "W")
# Opening lead and its double-dummy score (mlBridgeAugmentLib.add_dd_lead_cost).
# Every FFBridge augmentation produces them.
LEAD_RESULT_COLUMNS: dict[str, pl.DataType] = {
    "Lead": pl.String,
    "DD_Lead_Cost": pl.UInt8,
    "Lead_Is_DD_Best": pl.Boolean,
}
# Single-dummy lead score (mlBridgeAugmentLib.add_sd_lead_score). Opt-in: a
# session augmented without it stores the whole set as nulls.
SD_LEAD_RESULT_COLUMNS: dict[str, pl.DataType] = {
    "SD_Lead_Tricks": pl.Float32,
    "SD_Lead_Best_Tricks": pl.Float32,
    "SD_Lead_Cost": pl.Float32,
    "SD_Lead_Is_Best": pl.Boolean,
    "SD_Lead_Best_Card": pl.String,
    "SD_Lead_Rank": pl.UInt8,
    "SD_Lead_Set_Pct": pl.Float32,
    "SD_Lead_Best_Set_Pct": pl.Float32,
    "SD_Lead_Set_Cost": pl.Float32,
    "SD_Lead_Luck": pl.Float32,
    "SD_Lead_Samples": pl.UInt16,
}
# SuitC board-result columns (mlBridgeSuitCLib.add_suitc_declarer_columns).
# Opt-in like the SD lead set: absent, the whole set is stored as nulls.
SC_RESULT_COLUMNS: dict[str, pl.DataType] = {
    "SC_Guess_Declarer": pl.Float32,
    "DD_Tricks_Diff_SC": pl.Float32,
}
# Opt-in sets: each is stored all-or-nothing.
OPTIONAL_RESULT_SETS: tuple[dict[str, pl.DataType], ...] = (SD_LEAD_RESULT_COLUMNS, SC_RESULT_COLUMNS)
# Every results column layout 4 adds (lead scores and SuitC).
OPENING_LEAD_COLUMNS: dict[str, pl.DataType] = {
    **LEAD_RESULT_COLUMNS,
    **SD_LEAD_RESULT_COLUMNS,
    **SC_RESULT_COLUMNS,
}
# True where the club's results do not fit the official deal (ffbridge_deal_check).
# Stored once metadata.json maps it: migrate_ffbridge_deal_mismatch.py adds the
# mapping and the column to every archived session.
DEAL_CHECK_RESULT_COLUMNS: dict[str, pl.DataType] = {
    deal_check.DEAL_MISMATCH_COLUMN: pl.Boolean,
}
DEAL_CHECK_MAPPING_ENTRY = {
    "table": "results",
    "storage_column": deal_check.DEAL_MISMATCH_COLUMN,
    "field": None,
}
# Table-contract or seat-perspective metrics, stored as plain results columns.
# Seed sessions can look board-invariant when every table plays the same
# contract, and the DD_ prefix would otherwise pack lead scores into the
# boards double_dummy struct.
# Matchpoints of the declaring side. Until 2026-12 mlBridge gave one number to the
# whole board, so existing archives map them to the boards table.
DECLARER_MATCHPOINT_COLUMNS = ("MP_DD_Score_Declarer", "MP_EV_Max_Declarer")
RESULT_ONLY_COLUMNS = frozenset(
    {
        *DECLARER_MATCHPOINT_COLUMNS,
        "Section_Name",
        "MP_DD_Pct_Declarer",
        "MP_EV_Max_Pct_Declarer",
        "MP_EV_Pct_Declarer",
        "MP_EV_Score_Declarer",
        "MP_Par_Declarer",
        "MP_Par_Pct_Declarer",
        *OPENING_LEAD_COLUMNS,
        *DEAL_CHECK_RESULT_COLUMNS,
    }
)
HIERARCHICAL_MANIFEST_SCHEMA: dict[str, pl.DataType] = {
    "session_id": pl.String,
    "revision": pl.String,
    "Date": pl.Date,
    "year": pl.Int32,
    "series_id": pl.String,
    "archived_at": pl.String,
    "board_rows": pl.Int64,
    "result_rows": pl.Int64,
    "boards_path": pl.String,
    "results_path": pl.String,
}
_HIERARCHICAL_LOCK = threading.RLock()
_DEFAULT_CACHE_DIR = pathlib.Path(
    os.environ.get(
        "FFBRIDGE_POSTMORTEM_CACHE_DIR",
        str(pathlib.Path(__file__).resolve().parent / "cache"),
    )
)


def resolve_hierarchical_dir(
    cache_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the hierarchical archive to read/write, or None if unpublished.

    Preference: explicit env, then the Elo data mount used by deploy, then
    the local postmortem cache. A path is used only when metadata.json exists
    so an empty default never shadows the flat archive.
    """
    env = os.environ.get("FFBRIDGE_POSTMORTEM_HIERARCHICAL_DIR", "").strip()
    if env:
        return pathlib.Path(env)
    cache_env = os.environ.get("FFBRIDGE_CACHE_DIR", "").strip()
    candidates = []
    if cache_env:
        candidates.append(
            pathlib.Path(cache_env) / "postmortem_archive_hierarchical"
        )
    candidates.append(pathlib.Path("/data/ffbridge/postmortem_archive_hierarchical"))
    cache_root = pathlib.Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE_DIR
    candidates.append(cache_root / "archive" / "hierarchical")
    for path in candidates:
        if (path / "metadata.json").is_file():
            return path
    return None


def hierarchical_has_session(output_dir: pathlib.Path, session_id: str) -> bool:
    manifest = latest_hierarchical_manifest(output_dir)
    if manifest.is_empty():
        return False
    return manifest.filter(pl.col("session_id") == str(session_id)).height > 0


def _atomic_write_parquet(frame: pl.DataFrame, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        frame.write_parquet(
            temporary,
            compression="zstd",
            statistics=True,
            row_group_size=131_072,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(value: Mapping[str, Any], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _board_columns(frames: Sequence[pl.DataFrame]) -> set[str]:
    common = set.intersection(*(set(frame.columns) for frame in frames))
    candidates = common - set(KEY_COLUMNS) - {"_result_row_id"}
    invariant = set(candidates)
    for frame in frames:
        ordered = sorted(invariant)
        for offset in range(0, len(ordered), 200):
            batch = ordered[offset : offset + 200]
            grouped = frame.group_by("Board").agg(
                *[
                    pl.col(column).hash(seed=0).n_unique().alias(column)
                    for column in batch
                ]
            )
            maxima = grouped.select(
                *[pl.col(column).max().alias(column) for column in batch]
            ).row(0, named=True)
            invariant.difference_update(
                column for column, count in maxima.items() if count > 1
            )
    return invariant


def _namespace(column: str, table: str) -> str | None:
    if column in RESULT_ONLY_COLUMNS:
        return None
    if table == "boards":
        if column in {"PBN", "Dealer", "Vul", "iVul", "Vul_NS", "Vul_EW"}:
            return "deal"
        if column.startswith(("DD_", "DDScore_", "DD_Score_")):
            return "double_dummy"
        if column.startswith("Par"):
            return "par"
        if column.startswith("EV_"):
            return "expected_value"
        return None
    if column.startswith(("Player_ID_", "Player_Name_", "Pair_ID", "Pair_Name")):
        return "players"
    if column.startswith("Pair_Number_"):
        return "players"
    if column in {
        "Contract",
        "Declarer",
        "Declarer_Direction",
        "Declarer_ID",
        "Declarer_Name",
        "Result",
        "Lead",
        "Tricks",
        "BidLvl",
        "BidSuit",
        "Dbl",
    }:
        return "contract"
    if column.startswith(("Score_", "Pct_", "MP_")):
        return "score"
    return None


def _correct_column_mapping(
    mapping: Mapping[str, Mapping[str, str | None]],
) -> dict[str, dict[str, str | None]]:
    corrected = {column: dict(entry) for column, entry in mapping.items()}
    for column in RESULT_ONLY_COLUMNS:
        if column in corrected:
            corrected[column] = {
                "table": "results",
                "storage_column": column,
                "field": None,
            }
    return corrected


def _require_layout_version(metadata: Mapping[str, Any]) -> None:
    if metadata.get("layout_version") != LAYOUT_VERSION:
        raise ValueError(
            f"Hierarchical archive is layout version "
            f"{metadata.get('layout_version')!r}, code requires {LAYOUT_VERSION}. "
            "Run migrate_ffbridge_hierarchical_layout.py on the archive."
        )


def _pack_structs(
    frame: pl.DataFrame,
    table: str,
) -> tuple[pl.DataFrame, dict[str, dict[str, str | None]]]:
    groups: dict[str, list[str]] = {}
    mapping: dict[str, dict[str, str | None]] = {}
    for column in frame.columns:
        namespace = _namespace(column, table)
        if namespace is None:
            mapping[column] = {
                "table": table,
                "storage_column": column,
                "field": None,
            }
            continue
        groups.setdefault(namespace, []).append(column)
        mapping[column] = {
            "table": table,
            "storage_column": namespace,
            "field": column,
        }
    packed = frame
    for namespace, columns in groups.items():
        packed = packed.with_columns(
            pl.struct([pl.col(column) for column in columns]).alias(namespace)
        ).drop(columns)
    return packed, mapping


def build_normalized_subset(
    archive_dir: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    session_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    root = pathlib.Path(archive_dir)
    output = pathlib.Path(output_dir)
    manifest = archive.latest_manifest(root)
    if session_ids is not None:
        wanted = [str(value) for value in session_ids]
        manifest = manifest.filter(pl.col("session_id").is_in(wanted))
    if manifest.is_empty():
        raise ValueError("No archived sessions selected for normalization")

    frames: list[pl.DataFrame] = []
    for row in manifest.iter_rows(named=True):
        frame = pl.read_parquet(root / row["fragment_path"]).with_columns(
            pl.lit(row["session_id"]).alias("session_id")
        )
        if "Board" not in frame.columns:
            raise ValueError(f"Session {row['session_id']} lacks Board")
        frames.append(frame.with_row_index("_result_row_id"))

    invariant = _board_columns(frames)
    invariant.difference_update(RESULT_ONLY_COLUMNS)
    board_columns = [
        column
        for column in frames[0].columns
        if column in invariant and column not in KEY_COLUMNS
    ]
    result_columns = [
        column
        for column in frames[0].columns
        if column not in invariant
        and column not in KEY_COLUMNS
        and column != "_result_row_id"
    ]
    board_frames: list[pl.DataFrame] = []
    result_frames: list[pl.DataFrame] = []
    for frame in frames:
        boards = (
            frame.select(*KEY_COLUMNS, *board_columns)
            .unique(subset=list(KEY_COLUMNS), keep="first", maintain_order=True)
        )
        expected_boards = frame.select(*KEY_COLUMNS).unique().height
        if boards.height != expected_boards:
            raise ValueError("Board normalization changed the board key cardinality")
        board_frames.append(boards)
        result_frames.append(
            frame.select(*KEY_COLUMNS, "_result_row_id", *result_columns)
        )

    boards_flat = pl.concat(board_frames, how="vertical_relaxed").sort(
        ["session_id", "Board"]
    )
    results_flat = pl.concat(result_frames, how="vertical_relaxed").sort(
        ["session_id", "Board", "_result_row_id"]
    )
    boards, board_mapping = _pack_structs(boards_flat, "boards")
    results, result_mapping = _pack_structs(results_flat, "results")
    mapping = {**board_mapping, **result_mapping}

    sessions = manifest.select(
        "session_id",
        "Date",
        "year",
        "series_id",
        "group_id",
        "organization_id",
        "organization_name",
        "revision",
        "row_count",
        "column_count",
    ).sort(["Date", "session_id"])
    _atomic_write_parquet(sessions, output / "sessions.parquet")
    _atomic_write_parquet(boards, output / "boards.parquet")
    _atomic_write_parquet(results, output / "results.parquet")
    metadata = {
        "layout_version": LAYOUT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_count": sessions.height,
        "board_rows": boards.height,
        "result_rows": results.height,
        "original_columns": len(mapping),
        "board_logical_columns": len(board_mapping),
        "result_logical_columns": len(result_mapping),
        "boards_storage_columns": boards.width,
        "results_storage_columns": results.width,
        "column_mapping": mapping,
    }
    _atomic_write_json(metadata, output / "metadata.json")
    return metadata


def initialize_hierarchical_layout(
    output_dir: pathlib.Path,
    seed_metadata_path: pathlib.Path,
) -> dict[str, Any]:
    """Initialize a production layout from a validated representative subset."""
    output = pathlib.Path(output_dir)
    seed = json.loads(pathlib.Path(seed_metadata_path).read_text(encoding="utf-8"))
    if seed.get("layout_version") != LAYOUT_VERSION:
        raise ValueError(
            f"Expected seed layout version {LAYOUT_VERSION}, got "
            f"{seed.get('layout_version')!r}. Migrate the seed archive with "
            "migrate_ffbridge_hierarchical_layout.py."
        )
    if not isinstance(seed.get("column_mapping"), dict):
        raise ValueError("Seed metadata lacks column_mapping")
    seed["column_mapping"] = _correct_column_mapping(seed["column_mapping"])
    seed["layout_version"] = LAYOUT_VERSION
    destination = output / "metadata.json"
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        _require_layout_version(existing)
        if existing["column_mapping"] != seed["column_mapping"]:
            raise ValueError("Hierarchical layout already has a different mapping")
        return existing
    metadata = {
        **seed,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layout_source": str(pathlib.Path(seed_metadata_path).resolve()),
        "production": True,
    }
    _atomic_write_json(metadata, destination)
    return metadata


def _hierarchical_manifest_path(output_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(output_dir) / "manifest.parquet"


def read_hierarchical_manifest(output_dir: pathlib.Path) -> pl.DataFrame:
    path = _hierarchical_manifest_path(output_dir)
    if not path.is_file():
        return pl.DataFrame(schema=HIERARCHICAL_MANIFEST_SCHEMA)
    # Polars opens a path more than once. When the page or the service replaced the list in
    # between, it saw the end of one list and the data of the other.
    frame = pl.read_parquet(io.BytesIO(path.read_bytes()))
    missing = set(HIERARCHICAL_MANIFEST_SCHEMA) - set(frame.columns)
    if missing:
        raise ValueError(f"Hierarchical manifest lacks columns: {sorted(missing)}")
    return frame.cast(HIERARCHICAL_MANIFEST_SCHEMA)


def latest_hierarchical_manifest(output_dir: pathlib.Path) -> pl.DataFrame:
    manifest = read_hierarchical_manifest(output_dir)
    if manifest.is_empty():
        return manifest
    return (
        manifest.sort(["session_id", "archived_at", "revision"])
        .unique(subset=["session_id"], keep="last", maintain_order=True)
        .sort(["Date", "session_id"])
    )


def newest_copy(output_dir: pathlib.Path | None, session_id: Any) -> dict[str, Any] | None:
    """The manifest row of the session's newest archived copy, or None."""
    if output_dir is None:
        return None
    rows = latest_hierarchical_manifest(output_dir).filter(
        pl.col("session_id") == str(session_id)
    )
    return rows.row(0, named=True) if rows.height else None


def archived_lineups(output_dir: pathlib.Path, row: Mapping[str, Any]) -> pl.DataFrame:
    """Section and player ids of every result in one archived copy."""
    mapping = _load_metadata(output_dir)["column_mapping"]
    return (
        pl.scan_parquet(pathlib.Path(output_dir) / str(row["results_path"]))
        .select(_mapped_expr(mapping, column) for column in archive.LINEUP_COLUMNS)
        .collect(engine="in-memory")
    )


def archived_board_columns(
    output_dir: pathlib.Path, row: Mapping[str, Any], columns: Sequence[str]
) -> pl.DataFrame:
    """``columns`` of every board in one archived copy; no columns if its layout lacks one of them."""
    mapping = _load_metadata(output_dir)["column_mapping"]
    if any(mapping.get(column, {}).get("table") != "boards" for column in columns):
        return pl.DataFrame()
    path = pathlib.Path(output_dir) / str(row["boards_path"])
    return _read_session_table([path], str(row["session_id"]), (), columns, mapping, "in-memory")


def _pack_with_mapping(
    frame: pl.DataFrame,
    table: str,
    mapping: Mapping[str, Mapping[str, str | None]],
) -> pl.DataFrame:
    # A set taken once: frame.columns rebuilds the column list on each access.
    present = set(frame.columns)
    keys = [column for column in (*KEY_COLUMNS, "_result_row_id") if column in present]
    key_set = set(keys)
    table_columns = [
        column
        for column, entry in mapping.items()
        if entry["table"] == table and column in present and column not in key_set
    ]
    direct = [
        column
        for column in table_columns
        if mapping[column]["field"] is None
    ]
    groups: dict[str, list[str]] = {}
    for column in table_columns:
        field = mapping[column]["field"]
        if field is not None:
            groups.setdefault(str(mapping[column]["storage_column"]), []).append(column)
    expressions: list[pl.Expr] = [pl.col(column) for column in keys]
    expressions.extend(pl.col(column) for column in direct)
    expressions.extend(
        pl.struct([pl.col(column) for column in columns]).alias(storage_column)
        for storage_column, columns in groups.items()
    )
    return frame.select(*expressions)


def _with_opening_lead_columns(
    frame: pl.DataFrame,
    mapping: Mapping[str, Any],
) -> pl.DataFrame:
    """Cast mapped lead columns to their stored types.

    The single-dummy lead set is all or nothing: absent, it is stored as nulls
    (stage 4 augments without it); partly present is an error.
    """
    for optional in OPTIONAL_RESULT_SETS:
        sd_mapped = [column for column in optional if column in mapping]
        if not sd_mapped:
            continue
        sd_present = [column for column in sd_mapped if column in frame.columns]
        if not sd_present:
            frame = frame.with_columns(
                pl.lit(None, dtype=optional[column]).alias(column)
                for column in sd_mapped
            )
        elif len(sd_present) != len(sd_mapped):
            name = "single-dummy lead" if optional is SD_LEAD_RESULT_COLUMNS else "SuitC"
            raise ValueError(
                f"Frame has only part of the {name} columns: "
                f"missing {sorted(set(sd_mapped) - set(sd_present))}"
            )
    present = set(frame.columns)
    return frame.with_columns(
        pl.col(column).cast(dtype, strict=True)
        for column, dtype in OPENING_LEAD_COLUMNS.items()
        if column in mapping and column in present
    )


def prepare_hierarchical_session(
    frame: pl.DataFrame,
    *,
    session_id: str,
    revision: str,
    output_dir: pathlib.Path,
    series_id: str | None = None,
) -> dict[str, Any]:
    """Write one immutable boards/results hierarchy without updating its manifest.

    Additive columns beyond the validated mapping are dropped. Missing
    validated columns still fail.
    """
    output = pathlib.Path(output_dir)
    metadata = _load_metadata(output)
    mapping = metadata["column_mapping"]
    if deal_check.DEAL_MISMATCH_COLUMN in mapping:
        frame = deal_check.ensure_deal_mismatch(frame).with_columns(
            pl.col(column).cast(dtype, strict=True)
            for column, dtype in DEAL_CHECK_RESULT_COLUMNS.items()
        )
    canonical = _with_opening_lead_columns(
        archive.canonicalize_frame(frame), mapping
    ).with_columns(
        pl.lit(str(session_id)).alias("session_id")
    ).with_row_index("_result_row_id")
    # They differ from table to table now. A layout that maps them to the boards
    # table cannot hold that, so they are stored empty there; the same values are in
    # MP_DD_Score_NS/EW and MP_EV_Max_NS/EW, by the side that declared.
    canonical = canonical.with_columns(
        pl.lit(None, dtype=canonical.schema[column]).alias(column)
        for column in DECLARER_MATCHPOINT_COLUMNS
        if column in canonical.columns
        and mapping.get(column, {}).get("table") == "boards"
    )
    expected = set(mapping) - {"session_id", "_result_row_id"}
    present = set(canonical.columns)
    missing = sorted(expected - present)
    extra = sorted(present - set(mapping) - {"session_id", "_result_row_id"})
    if missing:
        raise ValueError(
            "Hierarchical schema differs from the validated layout. "
            f"Missing={missing[:20]}, extra={extra[:20]}"
        )
    if extra:
        canonical = canonical.drop(extra)

    board_columns = {
        column
        for column, entry in mapping.items()
        if entry["table"] == "boards" and column not in KEY_COLUMNS
    }
    invariant = _board_columns([canonical])
    violations = sorted(board_columns - invariant)
    if violations:
        raise ValueError(
            "Columns classified as board-level vary within a board: "
            f"{violations[:20]}"
        )
    result_columns = [
        column
        for column, entry in mapping.items()
        if entry["table"] == "results"
        and column not in KEY_COLUMNS
        and column != "_result_row_id"
    ]
    boards_flat = (
        canonical.select(*KEY_COLUMNS, *sorted(board_columns))
        .unique(subset=list(KEY_COLUMNS), keep="first", maintain_order=True)
        .sort(["session_id", "Board"])
    )
    results_flat = canonical.select(
        *KEY_COLUMNS, "_result_row_id", *result_columns
    ).sort(["session_id", "Board", "_result_row_id"])
    boards = _pack_with_mapping(boards_flat, "boards", mapping)
    results = _pack_with_mapping(results_flat, "results", mapping)

    session_date = canonical["Date"].drop_nulls().first()
    if session_date is None:
        raise ValueError(f"Session {session_id} has no Date")
    if isinstance(session_date, datetime):
        session_date = session_date.date()
    elif not hasattr(session_date, "year"):
        session_date = datetime.fromisoformat(str(session_date)).date()
    year = int(session_date.year)
    relative = (
        pathlib.Path("fragments")
        / f"year={year}"
        / f"session_id={session_id}"
        / f"layout_version={LAYOUT_VERSION}"
        / f"revision={revision}"
    )
    boards_path = relative / "boards.parquet"
    results_path = relative / "results.parquet"
    absolute_boards = output / boards_path
    absolute_results = output / results_path
    if not absolute_boards.is_file():
        _atomic_write_parquet(boards, absolute_boards)
    if not absolute_results.is_file():
        _atomic_write_parquet(results, absolute_results)

    return {
        "session_id": str(session_id),
        "revision": revision,
        "Date": session_date,
        "year": year,
        "series_id": str(series_id) if series_id is not None else None,
        "archived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "board_rows": boards.height,
        "result_rows": results.height,
        "boards_path": boards_path.as_posix(),
        "results_path": results_path.as_posix(),
    }


def commit_hierarchical_records(
    records: Sequence[Mapping[str, Any]],
    output_dir: pathlib.Path,
) -> int:
    """Append prepared hierarchy records with one atomic manifest rewrite."""
    if not records:
        return 0
    output = pathlib.Path(output_dir)
    with _HIERARCHICAL_LOCK:
        manifest = read_hierarchical_manifest(output)
        existing_keys = set(
            zip(manifest["session_id"].to_list(), manifest["revision"].to_list())
        )
        rows: list[dict[str, Any]] = []
        for value in records:
            record = {name: value.get(name) for name in HIERARCHICAL_MANIFEST_SCHEMA}
            key = (str(record["session_id"]), str(record["revision"]))
            if key in existing_keys:
                continue
            for path_column in ("boards_path", "results_path"):
                fragment = output / str(record[path_column])
                if not fragment.is_file():
                    raise FileNotFoundError(
                        f"Prepared hierarchical fragment is missing: {fragment}"
                    )
            rows.append(record)
            existing_keys.add(key)
        if rows:
            additions = pl.DataFrame(
                rows,
                schema=HIERARCHICAL_MANIFEST_SCHEMA,
            )
            _atomic_write_parquet(
                pl.concat([manifest, additions]).sort(
                    ["session_id", "archived_at", "revision"]
                ),
                _hierarchical_manifest_path(output),
            )
        return len(rows)


def write_hierarchical_session(
    frame: pl.DataFrame,
    *,
    session_id: str,
    revision: str,
    output_dir: pathlib.Path,
    series_id: str | None = None,
) -> dict[str, Any]:
    """Write one immutable boards/results hierarchy and update its manifest."""
    record = prepare_hierarchical_session(
        frame,
        session_id=session_id,
        revision=revision,
        output_dir=output_dir,
        series_id=series_id,
    )
    committed = commit_hierarchical_records([record], output_dir)
    return {
        **record,
        "created": bool(committed),
        "boards_path": str(pathlib.Path(output_dir) / str(record["boards_path"])),
        "results_path": str(pathlib.Path(output_dir) / str(record["results_path"])),
    }


def _duckdb_compact(
    sources: Sequence[pathlib.Path],
    destination: pathlib.Path,
    order_columns: Sequence[str],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    source_sql = "[" + ", ".join(
        "'" + source.as_posix().replace("'", "''") + "'" for source in sources
    ) + "]"
    target = temporary.as_posix().replace("'", "''")
    order_sql = ", ".join(f'"{column}"' for column in order_columns)
    con = duckdb.connect()
    try:
        con.execute(
            f"COPY (SELECT * FROM read_parquet({source_sql}, union_by_name=true) "
            f"ORDER BY {order_sql}) TO '{target}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 131072)"
        )
    finally:
        con.close()
    os.replace(temporary, destination)


def compact_hierarchical_archive(
    output_dir: pathlib.Path,
    *,
    force: bool = False,
) -> dict[str, int]:
    """Compact latest board/result revisions into affected year/series partitions."""
    output = pathlib.Path(output_dir)
    latest = latest_hierarchical_manifest(output)
    if latest.is_empty():
        return {"partitions": 0, "board_rows": 0, "result_rows": 0}
    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in latest.iter_rows(named=True):
        groups.setdefault(
            (int(row["year"]), str(row["series_id"] or "unknown")), []
        ).append(row)
    rebuilt = 0
    board_rows = 0
    result_rows = 0
    for (year, series_id), rows in sorted(groups.items()):
        safe_series = series_id.replace("/", "_").replace("\\", "_")
        partition = output / "dataset" / f"year={year}" / f"series_id={safe_series}"
        state_path = partition / "state.json"
        newest_source = max(row["archived_at"] for row in rows)
        if not force and state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("newest_source") == newest_source:
                continue
        board_sources = [output / row["boards_path"] for row in rows]
        result_sources = [output / row["results_path"] for row in rows]
        board_destination = partition / "boards.parquet"
        result_destination = partition / "results.parquet"
        _duckdb_compact(
            board_sources,
            board_destination,
            ["session_id", "Board"],
        )
        _duckdb_compact(
            result_sources,
            result_destination,
            ["session_id", "Board", "_result_row_id"],
        )
        partition_board_rows = (
            pl.scan_parquet(board_destination).select(pl.len()).collect().item()
        )
        partition_result_rows = (
            pl.scan_parquet(result_destination).select(pl.len()).collect().item()
        )
        _atomic_write_json(
            {
                "layout_version": LAYOUT_VERSION,
                "generated_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "newest_source": newest_source,
                "sessions": len(rows),
                "board_rows": partition_board_rows,
                "result_rows": partition_result_rows,
            },
            state_path,
        )
        rebuilt += 1
        board_rows += partition_board_rows
        result_rows += partition_result_rows
    return {
        "partitions": rebuilt,
        "board_rows": board_rows,
        "result_rows": result_rows,
    }


def hierarchical_info(output_dir: pathlib.Path | None) -> dict[str, Any]:
    if output_dir is None:
        return {"configured": False, "available": False}
    output = pathlib.Path(output_dir)
    metadata_path = output / "metadata.json"
    if not metadata_path.is_file():
        return {
            "configured": True,
            "available": False,
            "directory": str(output),
        }
    layout_version = json.loads(metadata_path.read_text(encoding="utf-8")).get(
        "layout_version"
    )
    manifest = latest_hierarchical_manifest(output)
    board_paths = [output / value for value in manifest["boards_path"].to_list()]
    result_paths = [output / value for value in manifest["results_path"].to_list()]
    present = [path for path in (*board_paths, *result_paths) if path.is_file()]
    present_set = set(present)
    return {
        "configured": True,
        "available": True,
        "directory": str(output),
        "layout_version": layout_version,
        "layout_version_expected": LAYOUT_VERSION,
        "sessions": manifest.height,
        "date_min": str(manifest["Date"].min()) if manifest.height else None,
        "date_max": str(manifest["Date"].max()) if manifest.height else None,
        "board_files": sum(1 for path in board_paths if path in present_set),
        "result_files": sum(1 for path in result_paths if path in present_set),
        "missing_fragment_files": len(board_paths) + len(result_paths) - len(present),
        "bytes": sum(path.stat().st_size for path in present),
    }


def _load_metadata(output_dir: pathlib.Path) -> dict[str, Any]:
    path = pathlib.Path(output_dir) / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Normalized archive metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require_layout_version(payload)
    return payload


def _mapped_expr(
    mapping: Mapping[str, Mapping[str, str | None]],
    column: str,
) -> pl.Expr:
    entry = mapping[column]
    expression = pl.col(str(entry["storage_column"]))
    field = entry["field"]
    if field is not None:
        expression = expression.struct.field(str(field))
    return expression.alias(column)


def _read_session_table(
    files: Sequence[pathlib.Path],
    session_id: str,
    keys: Sequence[str],
    columns: Sequence[str],
    mapping: Mapping[str, Mapping[str, str | None]],
    engine: str,
) -> pl.DataFrame:
    """One session's keys and mapped columns from the board or the result files.

    Each stored struct is unnested once. One expression per column, about
    6,800 of them, takes ten times as long.
    """
    stored: dict[str, dict[str | None, str]] = {}
    for column in columns:
        entry = mapping[column]
        stored.setdefault(str(entry["storage_column"]), {})[entry["field"]] = column
    frame = (
        pl.scan_parquet(files)
        .filter(pl.col("session_id") == session_id)
        .select(*keys, *stored)
        .collect(engine=engine)
    )
    series = [frame[key] for key in keys]
    for storage, fields in stored.items():
        if None in fields:
            series.append(frame[storage].alias(fields[None]))
        else:
            unnested = frame[storage].struct.unnest()
            series.extend(unnested[field].alias(column) for field, column in fields.items())
    return pl.DataFrame(series)


def _table_files(output_dir: pathlib.Path, table: str) -> list[pathlib.Path]:
    output = pathlib.Path(output_dir)
    direct = output / f"{table}.parquet"
    return [direct] if direct.is_file() else []


def normalized_player_report(
    output_dir: pathlib.Path,
    *,
    session_id: str,
    player_ids: Sequence[str],
    columns: Sequence[str],
    only_player_rows: bool = True,
) -> pl.DataFrame:
    """Read only required leaves and reconstruct played-board report rows."""
    output = pathlib.Path(output_dir)
    metadata = _load_metadata(output)
    mapping = metadata["column_mapping"]
    manifest = latest_hierarchical_manifest(output)
    session_rows = manifest.filter(pl.col("session_id") == str(session_id))
    # One session's files are small (about 2k rows) but very wide (about 7k
    # columns). The in-memory engine reads them 10x faster than streaming
    # (1.8 s vs 19 s on Polars 1.44, 29 s on 2.0) with identical output.
    # Streaming is kept for the scan over every file.
    engine = "in-memory" if session_rows.height else "streaming"
    if session_rows.height:
        row = session_rows.row(0, named=True)
        results_files = [output / row["results_path"]]
        boards_files = [output / row["boards_path"]]
    else:
        results_files = _table_files(output, "results")
        boards_files = _table_files(output, "boards")
    if not results_files or not boards_files:
        raise FileNotFoundError(f"Normalized board/result files not found in {output}")
    missing = [column for column in columns if column not in mapping]
    selected_columns = [column for column in columns if column in mapping]
    if not selected_columns:
        raise ValueError(f"Normalized archive lacks report columns: {missing}")
    player_columns = [f"Player_ID_{seat}" for seat in SEATS]
    needed = list(dict.fromkeys([*selected_columns, *player_columns]))
    result_columns = [
        column
        for column in needed
        if column not in KEY_COLUMNS
        and column != "_result_row_id"
        and mapping[column]["table"] == "results"
    ]
    board_columns = [
        column
        for column in needed
        if column not in KEY_COLUMNS and mapping[column]["table"] == "boards"
    ]

    result = _read_session_table(
        results_files, str(session_id), (*KEY_COLUMNS, "_result_row_id"), result_columns, mapping, engine
    )
    if only_player_rows:
        result = result.filter(
            pl.any_horizontal(
                *[
                    pl.col(column).cast(pl.String).is_in(list(player_ids))
                    for column in player_columns
                ]
            )
        )
    if board_columns:
        boards = _read_session_table(
            boards_files, str(session_id), KEY_COLUMNS, board_columns, mapping, engine
        )
        result = result.join(boards, on=KEY_COLUMNS, how="left", validate="m:1")
    output_columns = list(dict.fromkeys(["Board", *selected_columns]))
    return result.sort("_result_row_id").select(*output_columns)


# Inputs a lead scorer needs, one row per stored result.
LEAD_INPUT_COLUMNS = (
    "Board",
    "Player_ID_N",
    "Player_ID_E",
    "Player_ID_S",
    "Player_ID_W",
    "PBN",
    "BidSuit",
    "Declarer_Direction",
)
# (manifest row, lead inputs) -> frame of _result_row_id plus LEAD_RESULT_COLUMNS
# and optionally the whole SD_LEAD_RESULT_COLUMNS set. Must be picklable when
# the migration runs with several workers.
LeadScorer = Callable[[Mapping[str, Any], pl.DataFrame], pl.DataFrame]


def _lead_inputs(
    boards_path: pathlib.Path,
    results_path: pathlib.Path,
    mapping: Mapping[str, Mapping[str, str | None]],
) -> pl.DataFrame:
    """_result_row_id plus LEAD_INPUT_COLUMNS for one stored session."""
    inputs = [column for column in LEAD_INPUT_COLUMNS if column != "Board"]
    result_inputs = [c for c in inputs if mapping[c]["table"] == "results"]
    board_inputs = [c for c in inputs if mapping[c]["table"] == "boards"]
    frame = pl.scan_parquet(results_path).select(
        "_result_row_id",
        "Board",
        *[_mapped_expr(mapping, column) for column in result_inputs],
    )
    if board_inputs:
        boards = pl.scan_parquet(boards_path).select(
            "Board", *[_mapped_expr(mapping, column) for column in board_inputs]
        )
        frame = frame.join(
            boards, on="Board", how="left", validate="m:1", maintain_order="left"
        )
    return frame.select("_result_row_id", *LEAD_INPUT_COLUMNS).collect(
        engine="in-memory"
    )


def _migrate_lead_fragment(
    output_text: str,
    row: Mapping[str, Any],
    mapping: Mapping[str, Mapping[str, str | None]],
    scorer: LeadScorer,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Write one session's layout-4 fragments: results gain the lead columns,
    boards are hard-linked unchanged."""
    output = pathlib.Path(output_text)
    old_tag = f"layout_version={LAYOUT_VERSION - 1}"
    new_tag = f"layout_version={LAYOUT_VERSION}"
    new_row = dict(row)
    for path_column in ("boards_path", "results_path"):
        relative = str(row[path_column])
        if old_tag not in relative:
            raise ValueError(f"Fragment is not {old_tag}: {relative}")
        new_row[path_column] = relative.replace(old_tag, new_tag)
    old_boards = output / str(row["boards_path"])
    old_results = output / str(row["results_path"])
    new_boards = output / str(new_row["boards_path"])
    new_results = output / str(new_row["results_path"])
    session_id = row["session_id"]
    if new_results.is_file():
        stored = pl.read_parquet(new_results, columns=["DD_Lead_Cost", "Lead"])
    else:
        results = pl.read_parquet(old_results)
        clash = [column for column in OPENING_LEAD_COLUMNS if column in results.columns]
        if clash:
            raise ValueError(f"Session {session_id} results already have {clash}")
        scored = scorer(row, _lead_inputs(old_boards, old_results, mapping))
        sd = [column for column in SD_LEAD_RESULT_COLUMNS if column in scored.columns]
        allowed = {"_result_row_id", *OPENING_LEAD_COLUMNS}
        missing = sorted({"_result_row_id", *LEAD_RESULT_COLUMNS} - set(scored.columns))
        unexpected = sorted(set(scored.columns) - allowed)
        if missing or unexpected:
            raise ValueError(
                f"Session {session_id} lead scorer returned missing={missing}, "
                f"unexpected={unexpected}"
            )
        if sd and len(sd) != len(SD_LEAD_RESULT_COLUMNS):
            raise ValueError(
                f"Session {session_id} lead scorer returned part of the SD lead set"
            )
        scored = _with_opening_lead_columns(scored, OPENING_LEAD_COLUMNS).with_columns(
            pl.col("_result_row_id").cast(results.schema["_result_row_id"])
        )
        if (
            scored.height != results.height
            or scored["_result_row_id"].n_unique() != results.height
        ):
            raise ValueError(
                f"Session {session_id} lead scorer returned {scored.height} rows "
                f"for {results.height} results"
            )
        results = results.join(
            scored.select("_result_row_id", *OPENING_LEAD_COLUMNS),
            on="_result_row_id",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if results.height != row["result_rows"]:
            raise ValueError(f"Row count changed for session {session_id}")
        _atomic_write_parquet(results, new_results)
        stored = results.select("DD_Lead_Cost", "Lead")
    if not new_boards.is_file():
        # Fragments are immutable, so the unchanged boards file is shared.
        new_boards.parent.mkdir(parents=True, exist_ok=True)
        os.link(old_boards, new_boards)
    stats = {
        "result_rows": stored.height,
        "leads": int(stored["Lead"].is_not_null().sum()),
        "dd_lead_scored": int(stored["DD_Lead_Cost"].is_not_null().sum()),
    }
    return new_row, stats


def migrate_hierarchical_layout(
    output_dir: pathlib.Path,
    scorer: LeadScorer,
    *,
    workers: int = 1,
    delete_old_fragments: bool = False,
) -> dict[str, Any]:
    """Migrate a layout-version-3 archive to 4 by adding opening-lead columns.

    ``scorer`` supplies Lead, DD_Lead_Cost and Lead_Is_DD_Best (and optionally
    the SD lead set) per stored result; a missing SD set is stored as nulls.
    New results fragments are written beside the originals under
    ``layout_version=4``; boards fragments are hard-linked unchanged. The
    manifest and metadata are swapped only after every fragment succeeds, and
    a rerun reuses fragments already written. Run with writers and readers
    stopped. The compacted ``dataset_domains`` then lacks the new columns;
    rebuild it with src/elo/compact_ffbridge_hierarchical_domains.py.
    """
    output = pathlib.Path(output_dir)
    from_version = LAYOUT_VERSION - 1
    metadata_path = output / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Hierarchical metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("layout_version") != from_version:
        raise ValueError(
            f"Migration expects layout version {from_version}, got "
            f"{metadata.get('layout_version')!r}"
        )
    old_mapping = metadata["column_mapping"]
    clash = [column for column in OPENING_LEAD_COLUMNS if column in old_mapping]
    if clash:
        raise ValueError(f"Layout already maps {clash}")
    absent = [column for column in LEAD_INPUT_COLUMNS if column not in old_mapping]
    if absent:
        raise ValueError(f"Layout lacks the lead inputs {absent}")
    new_mapping = {
        **old_mapping,
        **{
            column: {"table": "results", "storage_column": column, "field": None}
            for column in OPENING_LEAD_COLUMNS
        },
    }

    manifest = read_hierarchical_manifest(output)
    rows = list(manifest.iter_rows(named=True))
    migrated: list[tuple[dict[str, Any], dict[str, int]] | None] = [None] * len(rows)
    progress = tqdm(total=len(rows), desc="Migrating fragments")
    if workers > 1:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        try:
            futures = {
                executor.submit(
                    _migrate_lead_fragment, str(output), row, old_mapping, scorer
                ): index
                for index, row in enumerate(rows)
            }
            for future in concurrent.futures.as_completed(futures):
                migrated[futures[future]] = future.result()
                progress.update()
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        executor.shutdown(wait=True)
    else:
        for index, row in enumerate(rows):
            migrated[index] = _migrate_lead_fragment(
                str(output), row, old_mapping, scorer
            )
            progress.update()
    progress.close()
    new_rows = [item[0] for item in migrated if item is not None]
    if len(new_rows) != len(rows):
        raise RuntimeError("Some fragments were not migrated")
    totals = {
        key: sum(item[1][key] for item in migrated if item is not None)
        for key in ("result_rows", "leads", "dd_lead_scored")
    }

    with _HIERARCHICAL_LOCK:
        _atomic_write_parquet(
            pl.DataFrame(new_rows, schema=HIERARCHICAL_MANIFEST_SCHEMA),
            _hierarchical_manifest_path(output),
        )
        _atomic_write_json(
            {
                **metadata,
                "layout_version": LAYOUT_VERSION,
                "column_mapping": new_mapping,
                "original_columns": len(new_mapping),
                "migrated_from_layout_version": from_version,
                "migrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            metadata_path,
        )
    if delete_old_fragments:
        for row in rows:
            for path_column in ("boards_path", "results_path"):
                (output / str(row[path_column])).unlink(missing_ok=True)
    return {
        "fragments": len(new_rows),
        "added_columns": list(OPENING_LEAD_COLUMNS),
        **totals,
        "old_fragments_deleted": delete_old_fragments,
    }


# Stored columns the deal check reads, one row per stored result.
DEAL_CHECK_INPUT_COLUMNS = (
    "Section_Name",
    "Tricks",
    "DD_Tricks",
    *(f"Player_ID_{seat}" for seat in SEATS),
)


def _deal_mismatch_revision(revision: str) -> str:
    """The revision of a session fragment once Deal_Mismatch is added to it."""
    digest = hashlib.sha256(f"{revision}:{deal_check.DEAL_MISMATCH_COLUMN}".encode())
    return digest.hexdigest()[:16]


def _add_deal_mismatch_fragment(
    output_text: str,
    row: Mapping[str, Any],
    mapping: Mapping[str, Mapping[str, str | None]],
) -> tuple[dict[str, Any], int]:
    """Write a new revision of one session whose results gain Deal_Mismatch.

    The boards fragment is hard-linked unchanged. Returns the manifest row
    and the number of flagged results.
    """
    output = pathlib.Path(output_text)
    old_revision = str(row["revision"])
    revision = _deal_mismatch_revision(old_revision)
    new_row = dict(row)
    for path_column in ("boards_path", "results_path"):
        relative = str(row[path_column])
        tag = f"revision={old_revision}"
        if tag not in relative:
            raise ValueError(f"Fragment path lacks {tag}: {relative}")
        new_row[path_column] = relative.replace(tag, f"revision={revision}")
    new_row["revision"] = revision
    # Strictly later than the old revision, which the manifest's "latest" relies on.
    old_archived = datetime.fromisoformat(str(row["archived_at"]))
    new_row["archived_at"] = max(
        datetime.now(timezone.utc).replace(microsecond=0),
        old_archived + timedelta(seconds=1),
    ).isoformat(timespec="seconds")
    old_boards = output / str(row["boards_path"])
    new_boards = output / str(new_row["boards_path"])
    new_results = output / str(new_row["results_path"])
    session_id = row["session_id"]
    if new_results.is_file():
        flagged = pl.read_parquet(new_results, columns=[deal_check.DEAL_MISMATCH_COLUMN])
    else:
        results = pl.read_parquet(output / str(row["results_path"]))
        if deal_check.DEAL_MISMATCH_COLUMN in results.columns:
            raise ValueError(f"Session {session_id} results already have Deal_Mismatch")
        in_results = [c for c in DEAL_CHECK_INPUT_COLUMNS if mapping[c]["table"] == "results"]
        in_boards = [c for c in DEAL_CHECK_INPUT_COLUMNS if mapping[c]["table"] == "boards"]
        inputs = results.select("Board", *[_mapped_expr(mapping, c) for c in in_results])
        if in_boards:
            boards = pl.read_parquet(old_boards).select(
                "Board", *[_mapped_expr(mapping, c) for c in in_boards]
            )
            inputs = inputs.join(
                boards, on="Board", how="left", validate="m:1", maintain_order="left"
            )
        flagged = deal_check.add_deal_mismatch(inputs).select(
            deal_check.DEAL_MISMATCH_COLUMN
        )
        results = results.with_columns(flagged.to_series())
        if results.height != row["result_rows"]:
            raise ValueError(f"Row count changed for session {session_id}")
        _atomic_write_parquet(results, new_results)
    if not new_boards.is_file():
        # Fragments are immutable, so the unchanged boards file is shared.
        new_boards.parent.mkdir(parents=True, exist_ok=True)
        os.link(old_boards, new_boards)
    return new_row, int(flagged[deal_check.DEAL_MISMATCH_COLUMN].sum())


def add_deal_mismatch_to_archive(
    output_dir: pathlib.Path,
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """Add Deal_Mismatch to every archived session and to the layout's mapping.

    Each session whose latest fragment lacks the column gets a new revision:
    results gain the column, boards are hard-linked. The manifest rows are
    appended (older revisions stay), and metadata.json gains the mapping only
    after every session succeeded. A rerun skips finished sessions. Run with
    stage 4 and the postmortem readers stopped, then rebuild the compacted
    dataset with src/elo/compact_ffbridge_hierarchical_domains.py.
    """
    output = pathlib.Path(output_dir)
    metadata = _load_metadata(output)
    mapping = metadata["column_mapping"]
    absent = [column for column in DEAL_CHECK_INPUT_COLUMNS if column not in mapping]
    if absent:
        raise ValueError(f"Layout lacks the deal check inputs {absent}")
    latest = latest_hierarchical_manifest(output)
    pending = [
        row
        for row in latest.iter_rows(named=True)
        if deal_check.DEAL_MISMATCH_COLUMN
        not in pl.read_parquet_schema(output / str(row["results_path"]))
    ]
    done: list[tuple[dict[str, Any], int]] = []
    progress = tqdm(total=len(pending), desc="Adding Deal_Mismatch")
    if workers > 1 and pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_add_deal_mismatch_fragment, str(output), row, mapping)
                for row in pending
            ]
            for future in concurrent.futures.as_completed(futures):
                done.append(future.result())
                progress.update()
    else:
        for row in pending:
            done.append(_add_deal_mismatch_fragment(str(output), row, mapping))
            progress.update()
    progress.close()
    committed = commit_hierarchical_records([item[0] for item in done], output)
    still_missing = [
        str(row["session_id"])
        for row in latest_hierarchical_manifest(output).iter_rows(named=True)
        if deal_check.DEAL_MISMATCH_COLUMN
        not in pl.read_parquet_schema(output / str(row["results_path"]))
    ]
    if still_missing:
        raise RuntimeError(
            f"{len(still_missing)} sessions still lack Deal_Mismatch (archived during "
            f"the run?); run again. First: {still_missing[:10]}"
        )
    if deal_check.DEAL_MISMATCH_COLUMN not in mapping:
        new_mapping = {**mapping, deal_check.DEAL_MISMATCH_COLUMN: dict(DEAL_CHECK_MAPPING_ENTRY)}
        with _HIERARCHICAL_LOCK:
            _atomic_write_json(
                {
                    **metadata,
                    "column_mapping": new_mapping,
                    "original_columns": len(new_mapping),
                    "deal_mismatch_added_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                },
                output / "metadata.json",
            )
    return {
        "sessions": latest.height,
        "new_revisions": committed,
        "flagged_results": sum(item[1] for item in done),
        "mapping_added": deal_check.DEAL_MISMATCH_COLUMN not in mapping,
    }
