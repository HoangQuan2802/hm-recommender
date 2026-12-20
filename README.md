# H&M Recommender

A multi-stage, cold-start-aware recommendation system for fashion retail, built on the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset: DuckDB data pipeline, SASRec and GraphSAGE retrieval with FAISS, XGBRanker on top,
served with FastAPI, packaged with Docker and checked by GitHub Actions.

## What problem it solves

A fashion shop has over 100,000 articles; a customer will look at about ten. The task is:
**given what is known about a customer today, which 10 articles are they most likely to buy next?**

This is hard for three reasons:

1. **Too many articles** to score each one carefully for every request.
2. **Little history:** the median customer has shopped on only three days.
3. **Cold start:** new customers and new articles have no purchases to learn from.

The system answers in two stages. First, four simple or specialised **candidate sources** each propose up to
100 articles (fast, narrows 100,000 down to a few hundred). Then one **ranker** looks closely at those few
hundred and orders them (slower per article, but more accurate).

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

### A request, step by step

1. The API receives a customer ID.
2. DuckDB reads that customer's purchases made before the cutoff date.
3. The four candidate sources each propose up to 100 articles that are currently on sale
   (sold in the previous 4 weeks).
4. The lists are merged and duplicates removed.
5. XGBRanker scores every remaining article and the best ones are returned, each with the sources that
   proposed it.

### The models and their roles

| Component | Question it answers | Uses | Works without history? |
|---|---|---|---|
| SASRec | What usually comes after these purchases? | Order of past purchases | No |
| GraphSAGE | What do similar customers buy, and what looks like it? | Purchase graph, article attributes, customer profile | Yes, from the profile |
| Repurchase | What might they buy again? | Own past purchases | No |
| Popularity | What is selling right now? | Everyone's recent purchases | Yes |
| XGBRanker | Of all these candidates, which come first? | 32 features | Yes, but weak |

#### SASRec: the order of purchases

- **Role:** finds what a customer is likely to want *next*, based on the sequence of what they bought.
- **Idea:** a small Transformer, the same family of models as language models. Where a language model reads
  words and predicts the next word, SASRec reads articles and predicts the next article. Its *self-attention*
  lets it decide which earlier purchases matter for the next one.
- **Example (illustrative):** swimwear bought recently says more about the next purchase than a winter coat
  bought months ago.
- **Settings:** vectors of size 64, 2 blocks, 2 attention heads, the last 50 purchases.
- **Weak points:** it only knows articles with at least 10 purchases in the training sample, needs at least one
  such purchase by the customer, and is poor at predicting repeat purchases.

#### Feature-aware GraphSAGE: the network of customers and articles

- **Role:** finds articles through connections between customers, and describes customers or articles that have
  little or no history by their **attributes**.
- **Idea:** purchases form a graph with customers on one side and articles on the other. Each node learns its
  vector by combining its own features with those of its neighbours, two steps away: *"customers who bought
  what you bought also bought..."*.
- **Feature-aware:** articles carry 11 attributes (type, colour, department and so on) and customers carry age
  and newsletter settings. An article with few sales still has a meaningful vector.
- **Inductive:** it learns how to build a vector from features and neighbours, not one fixed vector per ID, so
  it can handle a customer it never saw in training.
- **Settings:** vectors of size 64, 2 layers, the last 8 weeks of purchases (fashion changes fast).
- **Weak points:** on its own it does not beat popularity (see Results).

#### FAISS: finding the nearest articles

FAISS is not a model. SASRec and GraphSAGE each turn the customer into a vector; FAISS finds the article
vectors with the highest inner product with it, meaning the best match. Each model has its own index, holding
only articles that are on sale. The search is exact (`IndexFlatIP`).

#### Repurchase: buying again

- **Role:** people rebuy things, such as another size or a replacement. The neural models are weak at this, and
  no model is needed: a SQL query lists the customer's own past articles that are still on sale, most recent
  first.
- **Strength:** the strongest single source by Recall@10.

#### Popularity: the safety net

- **Role:** the best sellers of the last week, the same list for everyone. It is the baseline every model has
  to beat and the fallback when nothing is known about a customer.

#### XGBRanker: the final decision

- **Role:** combines everything. For each (customer, candidate article) pair, gradient-boosted decision trees
  compute a score from 32 features, and the candidates are sorted by it.
- **Learning to rank:** it learns to put the article that was actually bought above the others *for the same
  customer*, instead of predicting a yes or no for each article alone.

| Feature group | Count | Examples |
|---|---|---|
| Which sources proposed it | 5 | rank in each source, number of sources |
| The article | 13 | sales in the last 1 and 4 weeks, days since first sale, price, type, colour |
| The customer | 8 | number of purchases, days since the last one, average price, age |
| This customer and this article | 6 | times bought before, same product in another colour, share of this type in their history |

The most important features are the days since the customer bought the article, how often they bought the
same product, and the article's rank in the repurchase list.

#### Weighted Reciprocal Rank Fusion: the baseline for the ranker

A simple formula without training. An article earns points from each source that lists it, more for a higher
position: `score = sum of weight / (60 + rank)`. The weights (repurchase 2, SASRec 1, popularity 1,
GraphSAGE 0.5) were chosen on a separate week. XGBRanker has to beat this to justify its complexity, and it
does.

### Why several sources

Coverage is the share of the articles really bought that appear among the candidates (validation week, 100 per
source). The ranker cannot recommend what no source proposed.

| Source | SASRec | GraphSAGE | Repurchase | Popularity | All four |
|---|---|---|---|---|---|
| Coverage | 5.8% | 6.1% | 5.0% | 10.0% | **19.8%** |

The sources find different articles, so together they cover about twice as much as the best one alone. For the
simple fusion baseline, however, the neural models add little: on the tuning week, repurchase and popularity
alone reached Recall@10 0.0451 against 0.0461 for the best combination of all four. Their separate effect on
XGBRanker was not measured.

### Who gets what

| Customer | SASRec | GraphSAGE | Repurchase | Popularity |
|---|---|---|---|---|
| Has bought popular-enough articles | yes | yes | yes, if still on sale | yes |
| Registered, never bought | no | yes (profile) | no | yes |
| Unknown ID | no | yes (empty profile) | no | yes |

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

How to read the metrics (higher is better):

| Metric | Meaning |
|---|---|
| Recall@10 | Of the articles the customer bought, the share found in the 10 recommendations |
| Hit Rate@10 | Share of customers with at least one correct article among the 10 |
| NDCG@10 | Like recall, but a correct article near the top counts more |

The numbers look small because the task is hard: a few correct articles must be picked from tens of thousands
on sale. XGBRanker's Hit Rate@10 of 0.114 means about 1 customer in 9 gets at least one article they then buy.

The time split that keeps the evaluation honest:

| Period | Dates (2020) | Used for |
|---|---|---|
| A | 2 Mar - 1 Sep | training SASRec and GraphSAGE |
| B | 2 - 8 Sep | training XGBRanker, choosing fusion weights |
| C | 9 - 15 Sep | validation: comparing designs |
| D | 16 - 22 Sep | final test, once |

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
