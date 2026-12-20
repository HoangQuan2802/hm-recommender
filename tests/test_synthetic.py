"""Tests for the synthetic data generator of demo mode.

A small shop is generated once and shared by the tests that only read it.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.data.ingestion import TABLES, ingest_table
from src.demo.synthetic import FILES, FIRST_DAY, LAST_DAY, MARKER, generate

SIZE = {"n_customers": 300, "n_products": 80}


@pytest.fixture(scope="module")
def shop(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, int]]:
    """Generate one small shop and return its folder and row counts."""
    folder = tmp_path_factory.mktemp("shop")
    return folder, generate(folder, seed=1, **SIZE)


def read(folder: Path, name: str) -> pd.DataFrame:
    """Read one generated file with every column as text, so leading zeros survive."""
    return pd.read_csv(folder / name, dtype=str)


def test_writes_files_and_marker(shop):
    folder, rows = shop
    assert set(rows) == set(FILES)
    for name in FILES:
        assert len(read(folder, name)) == rows[name]
    assert (folder / MARKER).exists()
    assert not list(folder.glob("*.tmp"))


def test_pipeline_can_ingest_the_files(shop, tmp_path):
    """The contract that matters: the real ingestion step accepts the files."""
    folder, rows = shop
    for spec in TABLES:
        parquet = ingest_table(spec, raw_dir=folder, processed_dir=tmp_path)
        count = duckdb.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet.as_posix()}')").fetchone()[0]
        assert count == rows[spec.source]


def test_transactions_refer_to_known_rows(shop):
    folder, _ = shop
    articles = read(folder, "articles.csv")
    customers = read(folder, "customers.csv")
    sales = read(folder, "transactions_train.csv")

    assert set(sales["article_id"]) <= set(articles["article_id"])
    assert set(sales["customer_id"]) <= set(customers["customer_id"])
    assert articles["article_id"].str.len().eq(10).all()  # leading zeros are kept
    days = sales["t_dat"].map(date.fromisoformat)
    assert FIRST_DAY <= days.min() and days.max() <= LAST_DAY


def test_every_part_of_the_system_has_something_to_do(shop):
    """Check the outcomes the system needs, however the generator produces them."""
    folder, _ = shop
    articles = read(folder, "articles.csv")
    sales = read(folder, "transactions_train.csv")

    # repurchase: the same customer buys the same article on two different days
    days_per_pair = sales.groupby(["customer_id", "article_id"])["t_dat"].nunique()
    assert (days_per_pair > 1).any()
    # cold-start customers next to regular ones
    days_per_customer = sales.groupby("customer_id")["t_dat"].nunique()
    assert (days_per_customer <= 2).any() and (days_per_customer >= 10).any()
    # item cold start: some articles are first sold late
    first_sale = sales.groupby("article_id")["t_dat"].min()
    assert (first_sale > "2020-08-01").any()
    # popularity: the best selling tenth is far above its share
    sold = sales["article_id"].value_counts()
    assert sold.head(len(sold) // 10).sum() > 0.25 * len(sales)
    # colour variants
    assert articles.groupby("product_code").size().max() > 1


def test_same_seed_gives_the_same_files(shop, tmp_path):
    folder, _ = shop
    generate(tmp_path / "again", seed=1, **SIZE)
    generate(tmp_path / "other", seed=2, **SIZE)
    for name in FILES:
        assert (tmp_path / "again" / name).read_bytes() == (folder / name).read_bytes()
    assert (tmp_path / "other" / FILES[2]).read_bytes() != (folder / FILES[2]).read_bytes()


@pytest.mark.parametrize("name", FILES)
def test_refuses_to_replace_data_it_did_not_write(tmp_path, name):
    """Protects the real H&M files: any one of them is enough to stop."""
    (tmp_path / name).write_text("real data", encoding="utf-8")

    with pytest.raises(FileExistsError):
        generate(tmp_path, **SIZE)

    assert (tmp_path / name).read_text(encoding="utf-8") == "real data"
    assert [path.name for path in tmp_path.iterdir()] == [name]  # nothing was added


def test_can_replace_its_own_files(tmp_path):
    generate(tmp_path, seed=1, **SIZE)
    first = (tmp_path / FILES[2]).read_bytes()
    generate(tmp_path, seed=2, **SIZE)
    assert (tmp_path / FILES[2]).read_bytes() != first