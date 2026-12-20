"""Invent a small shop with the same file layout as the H&M dataset.

Nothing here is read from the real data: no rows, no statistics, no names. The
generator is a few hand-written rules, so that everybody can run the pipeline and
the public image contains no H&M data. The numbers it leads to say nothing about
the quality of the system.

The rules only need to give every part of the system something to do:

    popularity      a few articles sell much more than the rest
    taste           each customer prefers some categories (sequence and graph models)
    repurchase      customers sometimes buy the same article again
    colour variants several articles share one product
    cold start      some articles launch late, some customers shop only once or twice

Output: ``articles.csv``, ``customers.csv`` and ``transactions_train.csv`` in the folder
given with ``--out``, plus a marker file that says they are synthetic.

Usage (from the project root):
    python -m src.demo.synthetic --out <folder>
"""

import argparse
import hashlib
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FIRST_DAY = date(2020, 3, 2)   # start of Period A in configs/data.yaml
LAST_DAY = date(2020, 9, 22)   # end of the test week
FILES = ("articles.csv", "customers.csv", "transactions_train.csv")
MARKER = "SYNTHETIC_DATA"      # its presence allows the files to be replaced

N_GROUPS = 4    # like ladies, men, children, sport
N_TYPES = 24    # product types, spread evenly over the groups
N_COLOURS = 12


def make_articles(rng: np.random.Generator, n_products: int) -> pd.DataFrame:
    """Create products and their colour variants.

    Args:
        rng: Random generator.
        n_products: Number of products; each gets 1 to 4 colours.

    Returns:
        One row per article with the columns the pipeline reads.
    """
    rows = []
    for product in range(n_products):
        kind = int(rng.integers(N_TYPES))
        group = kind % N_GROUPS
        colours = rng.choice(N_COLOURS, size=int(rng.integers(1, 5)), replace=False)
        for variant, colour in enumerate(colours):
            code = f"{product + 1:07d}"
            rows.append({
                "article_id": f"{code}{variant + 1:03d}",
                "product_code": code,
                "prod_name": f"Demo product {product + 1}",
                "product_type_no": kind,
                "product_type_name": f"Type {kind:02d}",
                "product_group_name": f"Product group {kind % 6}",
                "graphical_appearance_no": int(rng.integers(6)),
                "colour_group_code": int(colour),
                "colour_group_name": f"Colour {colour:02d}",
                "perceived_colour_value_name": f"Value {colour % 4}",
                "perceived_colour_master_name": f"Master {colour % 6}",
                "department_no": kind * 2 + int(rng.integers(2)),
                "index_group_no": group,
                "index_group_name": f"Index group {group}",
                "index_name": f"Index {group}",
                "section_name": f"Section {kind % 8}",
                "garment_group_no": kind % 10,
                "garment_group_name": f"Garment group {kind % 10}",
            })
    articles = pd.DataFrame(rows)
    articles["graphical_appearance_name"] = "Appearance " + articles["graphical_appearance_no"].astype(str)
    articles["department_name"] = "Department " + articles["department_no"].astype(str)
    return articles


def make_customers(rng: np.random.Generator, n_customers: int) -> pd.DataFrame:
    """Create customer profiles with the columns of the original file.

    Args:
        rng: Random generator.
        n_customers: Number of customers.

    Returns:
        One row per customer. A few ages are missing on purpose.
    """
    news = rng.choice(["NONE", "Regularly", "Monthly"], size=n_customers, p=[0.6, 0.38, 0.02])
    age = pd.array(rng.integers(16, 75, size=n_customers), dtype="Int64")
    age[rng.random(n_customers) < 0.02] = pd.NA
    return pd.DataFrame({
        # 64 hexadecimal characters, the same shape as the real identifiers.
        "customer_id": [hashlib.sha256(f"demo-{i}".encode()).hexdigest() for i in range(n_customers)],
        "FN": np.where(news == "NONE", None, "1.0"),
        "Active": np.where(news == "NONE", None, "1.0"),
        "club_member_status": "ACTIVE",
        "fashion_news_frequency": news,
        "age": age,
        "postal_code": "demo",
    })


def make_transactions(
    rng: np.random.Generator, articles: pd.DataFrame, customers: pd.DataFrame
) -> pd.DataFrame:
    """Simulate the purchases of every customer.

    Args:
        rng: Random generator.
        articles: Output of :func:`make_articles`.
        customers: Output of :func:`make_customers`.

    Returns:
        One row per purchased article.
    """
    n_days = (LAST_DAY - FIRST_DAY).days + 1
    n_articles = len(articles)
    popularity = rng.pareto(1.5, size=n_articles) + 0.05  # long tail
    # Most articles are on sale from the start, the rest launch at a random later day.
    launch = np.where(rng.random(n_articles) < 0.8, 0, rng.integers(1, n_days, size=n_articles))
    kinds = articles["product_type_no"].to_numpy()
    groups = articles["index_group_no"].to_numpy()
    base_price = rng.uniform(0.005, 0.06, size=N_TYPES)

    rows = []
    for customer_id in customers["customer_id"]:
        # Taste: one favourite group and three favourite types inside it.
        group = int(rng.integers(N_GROUPS))
        favourites = rng.choice(np.arange(group, N_TYPES, N_GROUPS), size=3, replace=False)
        taste = np.where(np.isin(kinds, favourites), 20.0, np.where(groups == group, 2.0, 0.2))
        weights = popularity * taste
        # Many customers shop once or twice, some shop often.
        n_visits = min(int(rng.geometric(0.12)), 40)
        days = np.sort(rng.choice(n_days, size=n_visits, replace=False))
        owned: list[int] = []
        for day in days:
            available = np.where(launch <= day, weights, 0.0)
            basket = rng.choice(n_articles, size=int(rng.integers(1, 4)), replace=False, p=available / available.sum())
            if owned and rng.random() < 0.15:  # buy something again
                basket = np.append(basket, rng.choice(owned))
            for article in basket:
                owned.append(int(article))
                rows.append((FIRST_DAY + timedelta(days=int(day)), customer_id, article))

    transactions = pd.DataFrame(rows, columns=["t_dat", "customer_id", "row"])
    chosen = transactions.pop("row").to_numpy()
    transactions["article_id"] = articles["article_id"].to_numpy()[chosen]
    transactions["price"] = (base_price[kinds[chosen]] * rng.uniform(0.9, 1.1, size=len(chosen))).round(6)
    transactions["sales_channel_id"] = rng.integers(1, 3, size=len(chosen))
    return transactions.sort_values(["t_dat", "customer_id", "article_id"], ignore_index=True)


def generate(out_dir: Path, seed: int = 42, n_customers: int = 5000, n_products: int = 600) -> dict[str, int]:
    """Write the three CSV files.

    Args:
        out_dir: Folder to write to; created if needed.
        seed: The same seed gives the same files.
        n_customers: Number of customers.
        n_products: Number of products (about 2.5 articles each).

    Returns:
        Number of rows per file.

    Raises:
        FileExistsError: If the folder holds data files that this generator did not write.
    """
    existing = [name for name in FILES if (out_dir / name).exists()]
    if existing and not (out_dir / MARKER).exists():
        raise FileExistsError(f"{out_dir} holds data that is not synthetic ({existing[0]}); choose another folder")

    rng = np.random.default_rng(seed)
    articles = make_articles(rng, n_products)
    customers = make_customers(rng, n_customers)
    transactions = make_transactions(rng, articles, customers)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MARKER).write_text("Invented by src.demo.synthetic. Not H&M data.\n", encoding="utf-8")
    tables = dict(zip(FILES, (articles, customers, transactions)))
    for name, table in tables.items():
        temp = out_dir / (name + ".tmp")  # never leave a half-written file behind
        table.to_csv(temp, index=False)
        temp.replace(out_dir / name)
    return {name: len(table) for name, table in tables.items()}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Generate synthetic data for demo mode.")
    parser.add_argument("--out", type=Path, required=True, help="folder for the CSV files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name, rows in generate(args.out, args.seed).items():
        logger.info("Wrote %s: %s rows", name, f"{rows:,}")


if __name__ == "__main__":
    main()