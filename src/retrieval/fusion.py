"""Combine the lists of several retrieval sources into one candidate table with DuckDB.

Every source (SASRec, GraphSAGE, repurchase, popularity) proposes its own list per
query. The union keeps each (query, article) pair once and records the position the
article had in every source (NULL if a source did not propose it). Scores are not
kept: the models' scores live on different scales, positions can be compared.

The resulting table is the input of the rank-fusion baseline and of the ranker.
"""

from collections.abc import Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

CANDIDATE_TABLE = "candidates"


def to_long(lists: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """Turn ``{query_id: [article, ...]}`` into one row per proposed article.

    Args:
        lists: Query ID to article IDs, best first.

    Returns:
        Table with ``query_id``, ``article_id`` and ``rank`` (1 = best).
    """
    lengths = [len(items) for items in lists.values()]
    return pd.DataFrame({
        "query_id": np.repeat(np.array(list(lists), dtype=object), lengths),
        "article_id": np.array([a for items in lists.values() for a in items], dtype=object),
        "rank": np.array([r for n in lengths for r in range(1, n + 1)], dtype=np.int32),
    })


def union_candidates(con: duckdb.DuckDBPyConnection, sources: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
    """Create the table ``candidates``: one row per (query, article) proposed by any source.

    Args:
        con: DuckDB connection that will hold the table.
        sources: Source name (a plain identifier) to that source's lists.

    Raises:
        ValueError: If there is no source or a name is not a plain identifier.
    """
    if not sources or not all(name.isidentifier() for name in sources):
        raise ValueError("sources need at least one entry with a plain identifier as name")
    parts = []
    for name, lists in sources.items():
        con.register(f"long_{name}", to_long(lists))
        parts.append(f"SELECT query_id, article_id, rank, '{name}' AS source FROM long_{name}")
    # One rank column per source; MIN ignores the rows of the other sources.
    columns = ", ".join(f"MIN(CASE WHEN source = '{name}' THEN rank END) AS {name}_rank" for name in sources)
    try:
        con.execute(f"""
            CREATE OR REPLACE TABLE {CANDIDATE_TABLE} AS
            SELECT query_id, article_id, {columns}
            FROM ({" UNION ALL ".join(parts)})
            GROUP BY query_id, article_id
        """)
    finally:
        for name in sources:
            con.unregister(f"long_{name}")


def coverage(con: duckdb.DuckDBPyConnection, targets: pd.DataFrame, source_names: Sequence[str]) -> pd.DataFrame:
    """Measure how many of the bought articles the candidates contain.

    Args:
        con: Connection with the table ``candidates``.
        targets: Table with ``query_id`` and ``article_id`` (what was really bought).
        source_names: The sources given to :func:`union_candidates`.

    Returns:
        One row per source and one for the union: ``recall`` (share of a query's
        targets among its candidates, averaged over all queries), ``candidates``
        (average number per query) and ``only_here`` (target pairs that no other
        source found).
    """
    con.register("coverage_targets", targets[["query_id", "article_id"]])
    try:
        # fetchall, not fetchone: DuckDB refuses further work while a result is still open.
        n_queries = con.execute("SELECT COUNT(DISTINCT query_id) FROM coverage_targets").fetchall()[0][0]
        found = ", ".join(f"c.{name}_rank IS NOT NULL AS {name}" for name in source_names)
        hits = con.execute(f"""
            WITH per_target AS (
                SELECT t.query_id, {found}, c.article_id IS NOT NULL AS union_all,
                       COUNT(*) OVER (PARTITION BY t.query_id) AS n_targets
                FROM coverage_targets t
                LEFT JOIN {CANDIDATE_TABLE} c ON t.query_id = c.query_id AND t.article_id = c.article_id
            )
            SELECT * FROM per_target
        """).df()
        rows = []
        for name in [*source_names, "union_all"]:
            column = hits[name].fillna(False).to_numpy(dtype=bool)
            where = "" if name == "union_all" else f"WHERE {name}_rank IS NOT NULL"
            size = con.execute(f"SELECT COUNT(*) FROM {CANDIDATE_TABLE} {where}").fetchall()[0][0]
            others = [hits[o].fillna(False).to_numpy(dtype=bool) for o in source_names if o != name]
            only = None if name == "union_all" else int((column & ~np.logical_or.reduce(others, initial=False) if others else column).sum())
            rows.append({
                "source": name,
                "recall": float((column / hits["n_targets"].to_numpy()).sum() / n_queries),
                "candidates": size / n_queries,
                "only_here": only,
            })
    finally:
        con.unregister("coverage_targets")
    return pd.DataFrame(rows)