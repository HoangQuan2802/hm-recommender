# H&M Recommender

A multi-stage, cold-start-aware recommendation system for fashion retail, built on the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset: DuckDB data pipeline, SASRec and GraphSAGE retrieval with FAISS, XGBRanker on top,
served with FastAPI, packaged with Docker and checked by GitHub Actions.

## Try it

The Docker image contains a demo system built on **synthetic data**. Build it yourself:

```bash
docker build -t hm-recommender .
docker run --rm -p 127.0.0.1:8000:8000 hm-recommender
```

Then open http://127.0.0.1:8000/docs and send `{"customer_id": "someone-new", "k": 5}` to
`POST /recommendations`.

The demo shows that the system runs end to end. Its recommendations and scores say nothing about quality:
for that, see [Results](#results), measured on the real data.

## How it works

![System architecture](docs/architecture.webp)

| Stage | What it does |
|---|---|
| SASRec | Predicts the next items from the order of past purchases |
| Feature-aware GraphSAGE | Embeds customers and articles from the purchase graph and their attributes; works for new customers |
| Repurchase | Offers articles the customer bought before |
| Popularity | Recent best sellers; the fallback when nothing is known |
| XGBRanker | Re-orders up to 100 candidates per source using 32 features |

Weighted Reciprocal Rank Fusion is implemented as the baseline that the learned ranker has to beat.

## Data processing with DuckDB

The data has 31.8 million transactions, 1.37 million customers and 105,000 articles. All of it is
processed with SQL in DuckDB on a laptop, without a database server or a cluster.

- **Layers:** raw CSV files are never modified; they become typed, compressed Parquet with an explicit schema
  (IDs stay text, so leading zeros survive); model inputs and features are built from those.
- **Everything is SQL:** customer sampling, temporal splits, purchase sequences, graph edges, ranking features,
  candidate union and the queries behind each API request.
- **No future information:** every feature is computed from purchases strictly before the cutoff date.
- **Safe to re-run:** outputs are written to a temporary file and renamed when complete; manifests record how
  they were built.
- **Fast enough to serve:** a copy of the purchases sorted by customer lets DuckDB skip most of the file,
  which cut a request from about 1.3 s to about 0.3 s.

## Results

Each system is measured alone, on the same queries. A query is one customer in one week; the targets are the
products bought on the first shopping day of that week. The system was frozen after week C, and week D was
scored once.

**Final test, 16-22 September 2020 (68,984 queries)**

| System | Recall@10 | NDCG@10 | Hit Rate@10 | Recall@20 |
|---|---|---|---|---|
| Popularity | 0.0226 | 0.0144 | 0.0522 | 0.0384 |
| SASRec alone | 0.0200 | 0.0161 | 0.0368 | 0.0252 |
| GraphSAGE alone | 0.0122 | 0.0071 | 0.0271 | 0.0208 |
| Repurchase | 0.0409 | 0.0316 | 0.0681 | 0.0459 |
| Weighted RRF | 0.0479 | 0.0327 | 0.0839 | 0.0611 |
| **XGBRanker** | **0.0619** | **0.0452** | **0.1143** | **0.0816** |

On the validation week (9-15 September, 72,019 queries) XGBRanker reached Recall@10 0.0613, so the result
carried over to unseen data. Full tables are in [`reports/`](reports/).

**Recall@10 by customer group (final test)**

"Warm" means the customer is in the training sample of 20,000.

| Customer group | Queries | Popularity | Weighted RRF | XGBRanker |
|---|---|---|---|---|
| Warm | 2,758 | 0.0237 | 0.0439 | 0.0651 |
| Unseen, 1-2 shopping days | 6,373 | 0.0230 | 0.0576 | 0.0636 |
| Unseen, longer history | 54,281 | 0.0225 | 0.0493 | 0.0661 |
| New, no history | 5,572 | 0.0218 | 0.0256 | 0.0179 |

## Cold start

- **Customers:** models trained on 20,000 customers serve customers they never saw, because they read
  purchases and attributes instead of customer IDs.
- **Articles:** articles that were never sold before the cutoff are not in the served catalog. In a separate
  experiment with a launch list known in advance, GraphSAGE (attributes only) reached Recall@10 0.061 on week C
  and 0.048 on week B, against about 0.010 for random. A simple "new colours of best sellers" rule reached
  0.037 and 0.066, so the model does not consistently beat it.

## Limitations

- For customers without any history, XGBRanker is **below** popularity on the final test.
- GraphSAGE alone does not beat popularity in any customer group.
- New articles are not recommended.
- Models were trained on a sample of 20,000 customers; hyperparameters were only lightly tuned.
- The evaluation covers single weeks in September 2020 (seasonality, COVID period).
- The API has no authentication and processes one request at a time.

## Reproduce with the real data

The H&M data is **not** part of this repository or the image. Download it from Kaggle after accepting the
competition rules.

Requirements: Python 3.11. The training was done on Windows with an NVIDIA GPU.

```bash
python -m venv .venv
# activate the environment, then:
pip install -r requirements-torch.txt
pip install -r requirements.txt
```

Put `articles.csv`, `customers.csv` and `transactions_train.csv` in `data/raw/`, then run:

```bash
python -m src.data.ingestion
python -m src.data.sampling
python -m src.data.temporal_split
python -m src.data.mappings
python -m src.data.sequences
python -m src.data.graph
python -m src.data.features
python -m src.models.train_sasrec
python -m src.models.train_graphsage
python -m src.ranking.train_ranker
python -m src.evaluation.compare
python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

The same pipeline on synthetic data, in a separate folder, is one command: `python -m src.demo.build`.

## Engineering

- **Tests:** `python -m pytest tests` (170 tests, no real data needed).
- **CI/CD:** GitHub Actions runs the tests, builds the image, calls the API of a running container and then
  publishes the image to GHCR.
- **Experiment tracking:** trained models and evaluation results are recorded in MLflow (local).

## Project layout

```text
configs/      settings (periods, models, fusion)
notebooks/    analysis, in the order it was done
reports/      evaluation results (aggregates only)
src/data/       DuckDB pipeline
src/models/     SASRec, GraphSAGE, popularity
src/retrieval/  FAISS, candidate sources, rank fusion
src/ranking/    features and XGBRanker
src/evaluation/ metrics and system comparison
src/serving/    recommender and API
src/demo/       synthetic data and demo build
src/tracking/   MLflow logging
tests/
```

## Future work

Diversity re-ranking, serving newly launched articles, a popularity fallback for customers without history,
text features for articles, and a ScaNN versus FAISS benchmark.

## Data usage

The dataset belongs to H&M and is subject to the Kaggle competition rules. This repository contains only
source code, synthetic data generation and aggregate results.
