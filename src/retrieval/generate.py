"""Ask every retrieval source for its candidates at one cutoff date.

The same code serves all periods: the early-stopping holdout (to choose the fusion
weights), week B (to train the ranker), week C (validation) and week D (final test).
Everything is computed from purchases before the cutoff; the models are the saved,
frozen ones.

Each source is built in two steps. ``prepare_*`` does the work that does not depend
on who is asking (loading the model, building the index) and returns a function that
answers for any list of customers. The batch pipeline prepares and calls once; the
API prepares at start-up and calls for every request. Both use the same code.

Input:  the pipeline outputs in ``data/processed/`` and the trained models in ``artifacts/``.
Output: ``{source: {customer_id: [article_id, ...]}}``, best first, for the sources
        ``sasrec``, ``graphsage``, ``repurchase`` and ``popularity``.
"""

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import torch

from src.config import PROCESSED_DIR
from src.data.settings import DataConfig
from src.models import graphsage_infer, sasrec_infer, train_graphsage, train_sasrec
from src.models.graph_data import encode_profiles, load_graph_data
from src.models.graphsage_data import article_catalog
from src.models.popularity import compute_popularity, top_k
from src.retrieval.faiss_index import ItemIndex
from src.retrieval.repurchase import repurchase_candidates

TABLES = ("transactions", "customers", "customer_index", "article_index", "sasrec_item_index")

# A prepared source: (connection, customer IDs) -> {customer_id: article IDs, best first}.
Source = Callable[[duckdb.DuckDBPyConnection, list[str]], dict[str, list[str]]]


def register_tables(con: duckdb.DuckDBPyConnection, processed_dir: Path = PROCESSED_DIR) -> None:
    """Create the views the sources read, pointing at the Parquet files.

    Args:
        con: DuckDB connection.
        processed_dir: Folder with the pipeline outputs.
    """
    for name in TABLES:
        path = (processed_dir / f"{name}.parquet").as_posix().replace("'", "''")
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    con.execute("CREATE OR REPLACE VIEW sasrec_items AS SELECT article_id, sasrec_idx FROM sasrec_item_index")


def prepare_sasrec(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff: date,
    device: torch.device, depth: int, processed_dir: Path = PROCESSED_DIR,
) -> Source:
    """Load SASRec and index the articles on sale.

    Returns:
        A source answering for the customers with at least one warm purchase before the cutoff.
    """
    model = train_sasrec.load_sasrec(device=device)
    n_items = json.loads((processed_dir / "mapping_manifest.json").read_text())["n_sasrec_items"]
    item_ids = con.execute("SELECT article_id FROM sasrec_items ORDER BY sasrec_idx").df()["article_id"].to_numpy()
    vectors = model.item_embedding.weight.detach().cpu().numpy()[1:]  # row 0 is padding
    allowed = sasrec_infer.catalog_mask(con, cutoff, config.catalog_lookback_weeks, n_items)[1:]
    index = ItemIndex(vectors[allowed], item_ids[allowed])
    max_len = model.position_embedding.num_embeddings

    def source(con: duckdb.DuckDBPyConnection, customer_ids: list[str]) -> dict[str, list[str]]:
        histories = sasrec_infer.build_query_histories(con, customer_ids, cutoff, max_len=max_len)
        if not histories:  # nobody has a warm purchase, for example one new customer
            return {}
        customers, queries = sasrec_infer.encode_histories(model, histories, device)
        lists, _ = index.search(queries, k=depth)
        return dict(zip(customers, lists))

    return source


def prepare_graphsage(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff: date,
    device: torch.device, depth: int, processed_dir: Path = PROCESSED_DIR,
) -> Source:
    """Load GraphSAGE, compute the article vectors and index the articles on sale.

    Returns:
        A source answering for every customer (without recent purchases it rests on the profile alone).
    """
    model, scaler, window_weeks = train_graphsage.load_graphsage(device=device)
    start = cutoff - timedelta(weeks=window_weeks)
    graph = load_graph_data(processed_dir)
    sample_ids = con.execute("SELECT customer_id FROM customer_index ORDER BY customer_idx").df()["customer_id"].tolist()
    graph_edges = torch.from_numpy(graphsage_infer.build_customer_edges(con, sample_ids, start, cutoff)).to(device)
    states = graphsage_infer.article_states(model, graph.customer_x.to(device), graph.article_x.to(device), graph_edges)

    article_ids = con.execute("SELECT article_id FROM article_index ORDER BY article_idx").df()["article_id"].to_numpy()
    allowed = article_catalog(con, cutoff, config.catalog_lookback_weeks, len(article_ids))
    index = ItemIndex(states[-1].cpu().numpy()[allowed], article_ids[allowed])

    def source(con: duckdb.DuckDBPyConnection, customer_ids: list[str]) -> dict[str, list[str]]:
        edges = torch.from_numpy(graphsage_infer.build_customer_edges(con, customer_ids, start, cutoff)).to(device)
        # Read only the asked customers' profiles, in the order of customer_ids.
        con.register("profile_query", pd.DataFrame({"customer_id": customer_ids, "row": range(len(customer_ids))}))
        try:
            profiles = con.execute("""
                SELECT c.age, c.fashion_news_frequency
                FROM profile_query q LEFT JOIN customers c USING (customer_id)
                ORDER BY q.row
            """).df()
        finally:
            con.unregister("profile_query")
        customer_x = torch.from_numpy(encode_profiles(profiles, scaler)).to(device)
        queries = graphsage_infer.embed_customers(model, customer_x, states, edges).cpu().numpy()
        lists, _ = index.search(queries, k=depth)
        return dict(zip(customer_ids, lists))

    return source


def prepare_sources(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff: date,
    device: torch.device, depth: int = 100, processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Source]:
    """Prepare all four sources for one cutoff date.

    Args:
        con: DuckDB connection; the views are created on it.
        config: Data configuration (catalog window).
        cutoff: First day that must NOT be used.
        device: Device for the two neural models.
        depth: Largest number of articles per source.
        processed_dir: Folder with the pipeline outputs.

    Returns:
        Source name to prepared source.
    """
    register_tables(con, processed_dir)
    popular = top_k(compute_popularity(con, cutoff, 1), k=depth)  # 1 week: chosen in Phase 1

    def repurchase(con: duckdb.DuckDBPyConnection, customer_ids: list[str]) -> dict[str, list[str]]:
        return repurchase_candidates(con, customer_ids, cutoff, config.catalog_lookback_weeks, k=depth)

    def popularity(con: duckdb.DuckDBPyConnection, customer_ids: list[str]) -> dict[str, list[str]]:
        return {customer: popular for customer in customer_ids}

    return {
        "sasrec": prepare_sasrec(con, config, cutoff, device, depth, processed_dir),
        "graphsage": prepare_graphsage(con, config, cutoff, device, depth, processed_dir),
        "repurchase": repurchase,
        "popularity": popularity,
    }


def generate_sources(
    con: duckdb.DuckDBPyConnection, config: DataConfig, cutoff: date, customer_ids: list[str],
    device: torch.device, depth: int = 100, processed_dir: Path = PROCESSED_DIR,
) -> dict[str, dict[str, list[str]]]:
    """Collect the candidate lists of all four sources.

    Args:
        con: DuckDB connection; the views are created on it.
        config: Data configuration (catalog window).
        cutoff: First day that must NOT be used.
        customer_ids: Customers to serve, each listed once.
        device: Device for the two neural models.
        depth: Largest number of articles per source.
        processed_dir: Folder with the pipeline outputs.

    Returns:
        Source name to ``{customer_id: article IDs}``.

    Raises:
        ValueError: If a customer is listed twice.
    """
    if len(set(customer_ids)) != len(customer_ids):
        raise ValueError("customer_ids must not contain duplicates")
    sources = prepare_sources(con, config, cutoff, device, depth, processed_dir)
    return {name: source(con, customer_ids) for name, source in sources.items()}