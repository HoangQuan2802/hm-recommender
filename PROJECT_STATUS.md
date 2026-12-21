# H&M Recommender — Project Status

## Project Overview

- Project: H&M Recommender
- Dataset: H&M Personalized Fashion Recommendations
- Target effort: 37 hours
- Actual effort: 0 hours
- Overall status: Complete (optional extensions listed at the end)
- Current phase: All phases complete

## Agreed Architecture

- Sequential model: SASRec
- Graph model: Feature-aware GraphSAGE
- Retrieval: FAISS IndexFlatIP
- Candidate generation: Candidate union and deduplication
- Hybrid baseline: Weighted Reciprocal Rank Fusion
- Final ranking: XGBRanker
- Business re-ranking: Eligibility (catalog filter inside every source); diversity is future work
- Cold-start fallback: Popularity
- Experiment tracking: MLflow
- Model serving: FastAPI
- Containerization: Docker
- CI/CD: GitHub Actions and GHCR

## Dataset Configuration

- Dataset version: Kaggle competition files, downloaded 2026-12-15
- Transaction count: 31,788,324 (2018-09-20 to 2020-09-22)
- Selected customer count: 20,000
- Selected product count: about 9,800 warm articles (10 or more purchases in the sample)
- Sampling strategy: Customer-level sample of 20,000 with at least 3 shopping days since 2020-03-02 (before 2020-09-02), selected by md5(customer_id + seed 42)
- Prediction target: Distinct products bought on the first shopping date inside the evaluation window
- Period A (retrieval training): 2020-03-02 to 2020-09-01
- Internal early-stopping holdout: 2020-08-26 to 2020-09-01
- Period B (ranker training): 2020-09-02 to 2020-09-08
- Period C (validation): 2020-09-09 to 2020-09-15
- Period D (final test): 2020-09-16 to 2020-09-22
- Model parameters: frozen after Period A; user histories update up to each cutoff
- Cold-start definitions: Defined relative to the frozen training sample (before 2020-09-02).
  - Users: warm (in sample); unseen few-shot (1-2 shopping days); unseen rich-history (3+ days, not in sample);
    metadata-only (no history); zero-information (metadata-only with profile masked, popularity fallback).
  - Items: warm (10+ purchases in sample); few-shot (1-9); unseen existing (sold before cutoff, not in sample);
    new after cutoff (first sale on or after 2020-09-02).
- Candidate catalog assumptions: Catalog at each cutoff = articles with at least one sale in the previous 4 weeks (about 29,000).
  Covers 94.0-95.6% of weekly targets; the rest is a hard ceiling. A separate cold-item variant adds articles first sold
  inside the evaluation week, assuming metadata was registered at launch (slight upward bias, documented).

## Feasibility Findings

- Customers: 1,371,980 in metadata, 1,362,281 with purchases
- Articles: 105,542 in metadata, 104,547 with sales
- No transaction refers to an unknown customer or article
- Shopping days per customer: median 3, mean 6.7, p90 17
- Customers with 1 shopping day: 32.9%; with 3 or more: 53.7%
- Multi-item shopping days: 70.4% (median basket size 2)
- Duplicated transaction rows: 9.4% (kept, not removed)
- Customer-article pairs bought on more than one day: 4.2%
- Interaction density: 0.019%
- Top 10% of articles account for 60.8% of sales
- Per week in B/C/D: about 5,400-5,700 first-time customers and 670-1,020 first-time articles
- Sample of 20,000 customers: about 407,000 transactions, 29,302 distinct articles
- Warm article: 10 or more purchases in the training sample (9,824 articles, 85.0% of training transactions)
- Share of week-C targets that are warm articles: 50.8% (the ceiling for a warm-only model like SASRec)
- 25% of week-C targets were never bought by the sample in the training window
- Warm threshold chosen before any model training and must not change after seeing results
- New articles (first sale on or after 2020-09-02) make up 5.4%, 16.2% and 23.2% of targets in B, C, D: a frozen model becomes stale quickly.

## Implementation Progress

- [x] Phase 1: Dataset feasibility and EDA
- [x] Phase 2: Data engineering and temporal splitting
- [x] Phase 3: SASRec
- [x] Phase 4: GraphSAGE and cold-start training
- [x] Phase 5: FAISS and candidate fusion
- [x] Phase 6: Ranking features and XGBRanker
- [x] Phase 7: Evaluation and cold-start analysis
- [x] Phase 8: MLflow and artifact management
- [x] Phase 9: FastAPI and Docker
- [x] Phase 10: Testing and CI/CD
- [x] Phase 11: Documentation and release

## Model Configurations

### SASRec

- Implementation: PyTorch, trained by `python -m src.models.train_sasrec` (settings in configs/sasrec.yaml)
- Chosen on the holdout only: dim 64, 2 blocks, 2 heads, dropout 0.2, lr 0.003, patience 10 (batch 256),  max length 50
- Early stopping metric: Recall@10 on new items (items the customer had not bought yet) on the holdout week
- Holdout new-item Recall@10: about 0.019-0.020 vs 0.0117 for popularity (not comparable with week C)
- Repurchase is weak (holdout 0.34 vs 0.84 for "repeat newest 10"): to be handled by a separate candidate source and a ranker feature
- Final model is trained on the part of Period A before the holdout week (holdout is only about 3% of positions)
- Training sequences: 19,990 customers, 309,756 items, median length 12, 2.5% longer than 50

### GraphSAGE

- Implementation: PyTorch Geometric, trained by `python -m src.models.train_graphsage` (settings in configs/graphsage.yaml)
- Architecture: bipartite customer-article graph, two-directional mean SAGEConv, 2 layers, dim 64, dropout 0.2, dot product
- Customer features: profile only (standardised age, age-missing flag, newsletter flag). Purchase counts and recency are
  left out on purpose (they leak the target); they are reserved for XGBRanker
- Article features: 11 categorical columns, one-hot (564 features), encoder fitted on the 29,302 training articles;
  unseen categories encode as zeros (469 articles affected); text features not used yet
- Graph: purchases of the last 8 weeks only (106,349 edges at the holdout cutoff, 99,948 at the week-C cutoff)
- Training objective: sampled softmax with 2,000 random negatives (replaced BPR); batch 4096, lr 0.01, patience 10
- Leakage control: target edges are hidden from message passing
- Cold-start simulation: in every step 10% of customers and 10% of articles lose all their edges
- Early stopping: new-item Recall@10 on the holdout week (3,815 customers)
- Tuned on the holdout: loss and graph window. Not tuned: dim, layers, dropout, cold rates
- Inference is inductive: article vectors come from the sample graph, any customer is embedded from profile and
  recent purchases
- Runs are not bit-identical on GPU (non-deterministic neighbor aggregation), so the saved model is the reference
- Neighbor sampling: not used

### Candidate retrieval and fusion

- FAISS IndexFlatIP (exact search), one index per model, holding only the articles on sale at the cutoff
- Four sources, up to 100 articles each: SASRec (FAISS), GraphSAGE (FAISS), repurchase (DuckDB SQL), popularity (DuckDB SQL)
- One code path for every cutoff: src/retrieval/generate.py
- Union and deduplication in DuckDB; the candidate table keeps each source's rank, not its score
- Baseline fusion: Weighted RRF, constant 60 (not tuned)
- Weights chosen on 20,000 week-B queries (64 combinations): SASRec 1, GraphSAGE 0.5, repurchase 2, popularity 1
- Planned after the full system works: benchmark ScaNN against FAISS

### XGBRanker

- Trained by `python -m src.ranking.train_ranker` (settings in configs/ranker.yaml)
- Objective rank:ndcg, early stopping on NDCG@10 with patience 200, learning rate 0.05, depth 6 (not tuned)
- Training data: 20,000 week-B queries, up to 100 candidates per source; queries without a bought candidate are
  dropped (7,660 remain, 20% of them used only for early stopping)
- 32 features: source ranks (5), article popularity, age, price and category (13), customer behaviour and profile (8),
  customer x article history (6)
- Early stopping at patience 50 was unstable (34 to 221 trees across seeds); patience 200 was chosen after looking at
  week C, so week-C numbers may be slightly optimistic
- Saved model: 387 trees, validation NDCG@10 0.154 (week B, not comparable with week C)
- Candidates are not bit-identical between runs (GPU), so the saved model is the reference

## Experiment Results

### Popularity baseline (validation week C, 72,019 queries)

- Lookback chosen on validation: 1 week before the cutoff
- Recall@10 0.0193, NDCG@10 0.0118, Hit Rate@10 0.0480, Recall@20 0.0306, NDCG@20 0.0153
- Longer lookbacks are worse (13 weeks: Recall@10 0.0085)
- Week D: see "Final test" below

### SASRec vs popularity (validation week C, 72,019 queries, SASRec with popularity fallback)

- Recall@10 0.0246 (popularity 0.0193), NDCG@10 0.0192 (0.0118), Hit Rate@10 0.0452 (0.0480), Recall@20 0.0318 (0.0306)
- Recall@10 by cohort (popularity -> SASRec): warm 0.0187 -> 0.0251, unseen few-shot 0.0218 -> 0.0340,
  unseen rich-history 0.0189 -> 0.0238, new without history 0.0209 (fallback, unchanged)
- 89.8% of queries have a SASRec list (a warm item in the history); the rest use popularity
- SASRec serves customers outside the training sample, because it reads item sequences, not customer IDs
- Week D: see "Final test" below

### GraphSAGE model selection (holdout week)

- Saved model (best epoch 39): Recall@10 0.0180, new-item 0.0132; popularity on the same customers 0.0188 / 0.0178
- Exploratory runs, mean of 3 seeds, new-item Recall@10 (run outside the repository):
  softmax 25 weeks 0.0064, 8 weeks 0.0122, 4 weeks 0.0124; BPR 8 weeks 0.0113
- Adding a popularity score to GraphSAGE reached about 0.023. Rejected for model evaluation, so that each model's own
  performance stays visible; kept as a system-level option for cold-start and few-shot customers

### GraphSAGE alone vs popularity (validation week C, 72,019 queries, no fallback)

- Recall@10 0.0133 (popularity 0.0193), NDCG@10 0.0080 (0.0118), Hit Rate@10 0.0288 (0.0480), Recall@20 0.0223 (0.0306)
- Recall@10 by cohort (popularity / GraphSAGE): warm 0.0187 / 0.0144, unseen few-shot 0.0218 / 0.0185,
  unseen rich-history 0.0189 / 0.0130, new without history 0.0209 / 0.0104
- Customers with purchases in the 8-week window: 0.0154; without: 0.0099
- Targets on articles with no edge in the graph: 29,093 pairs, 65 found in the top 20
- Conclusion: GraphSAGE alone does not beat popularity in any cohort and does not yet solve item cold start
- Week D: see "Final test" below

### Candidate sources and fusion (validation week C, 72,019 queries)

- Repurchase alone: Recall@10 0.0407, NDCG@10 0.0316, Hit Rate@10 0.0682, Recall@20 0.0453
- Candidate coverage with 100 per source (share of a query's targets, averaged): SASRec 0.0582, GraphSAGE 0.0606,
  repurchase 0.0501, popularity 0.1001, union 0.1981 (291.6 candidates per query)
- 0.198 is the ceiling for any ranker on these candidates
- Weighted RRF, equal weights: Recall@10 0.0382, Recall@20 0.0533
- Weighted RRF, weights from week B: Recall@10 0.0479, NDCG@10 0.0333, Hit Rate@10 0.0846, Recall@20 0.0603
- On week B, repurchase + popularity alone reach 0.0451 against 0.0461 for the best combination: the two neural
  models add little to Recall@10
- Week D: see "Final test" below

### XGBRanker vs Weighted RRF (validation week C, 72,019 queries)

- XGBRanker: Recall@10 0.0612, NDCG@10 0.0448, Hit Rate@10 0.1129, Recall@20 0.0800
- Weighted RRF: Recall@10 0.0479, NDCG@10 0.0333, Hit Rate@10 0.0846, Recall@20 0.0603
- Recall@10 by cohort (RRF -> XGBRanker): warm 0.0484 -> 0.0662, unseen few-shot 0.0589 -> 0.0652,
  unseen rich-history 0.0490 -> 0.0640, new without history 0.0224 -> 0.0230
- Most important features: days since the article was bought, purchases of the same product, repurchase rank
- Scores above come from the notebook run of the ranker; the saved model is scored in the Phase 7 comparison below

### Phase 7: all systems on validation week C (72,019 queries, saved models)

Produced by `python -m src.evaluation.compare`; full table in reports/evaluation_validation.json.

| System | Recall@10 | NDCG@10 | Hit Rate@10 | Recall@20 |
|---|---|---|---|---|
| Popularity | 0.0193 | 0.0118 | 0.0480 | 0.0306 |
| SASRec alone | 0.0224 | 0.0179 | 0.0402 | 0.0286 |
| GraphSAGE alone | 0.0133 | 0.0080 | 0.0288 | 0.0223 |
| Repurchase | 0.0407 | 0.0316 | 0.0682 | 0.0453 |
| Weighted RRF | 0.0479 | 0.0333 | 0.0846 | 0.0603 |
| XGBRanker | 0.0613 | 0.0448 | 0.1129 | 0.0797 |

- SASRec alone on the queries it covers (64,641): Recall@10 0.0249
- XGBRanker Recall@10 by user cohort: warm 0.0650, unseen few-shot 0.0661, unseen rich-history 0.0641,
  new without history 0.0239 (popularity 0.0209, GraphSAGE 0.0104)
- The zero-information cohort (profile masked) was not evaluated separately

### Phase 7: item cold start (week C, notebooks/15_item_cold_start.ipynb)

Item groups use only information before the cutoff. "Found" = share of all bought (query, article) pairs in the top 10.

| Item group | Share of targets | SASRec | GraphSAGE | Repurchase | Popularity | RRF | XGBRanker |
|---|---|---|---|---|---|---|---|
| Warm | 53.70% | 2.81% | 1.89% | 3.75% | 3.09% | 4.94% | 6.82% |
| Few-shot | 23.89% | 0.00% | 0.12% | 2.30% | 0.24% | 2.11% | 2.43% |
| Unseen by sample | 17.72% | 0.00% | 0.11% | 1.31% | 0.00% | 1.20% | 1.81% |
| New | 4.69% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

- New articles score 0 by design: the catalog only holds articles sold in the previous 4 weeks
- Cold items in the catalog are found mostly through repurchase

#### New articles only, given a launch list (separate experiment, not part of the system)

Candidates: articles first sold in the week; queries: customers who bought one. GraphSAGE uses article attributes only.

| Recall@10 | Week C | Week B |
|---|---|---|
| GraphSAGE | 0.0606 | 0.0480 |
| GraphSAGE, customer vectors shuffled | 0.0308 | 0.0212 |
| New colours of recent best sellers (no model) | 0.0365 | 0.0656 |
| Random | 0.0097 | 0.0106 |

- GraphSAGE is well above random and shows real personalisation in both weeks
- It beats the simple rule on week C but loses on week B (week B was run outside the repository)
- Assumption: the list of launched articles is known in advance; purchases of that week are never used as input

### Future work

- Diversity re-ranking (limit colour variants of one product in the top 10)
- Adding launch-list articles to the served candidates
- Popularity by age group or onboarding preferences for new customers
- Serve customers without history with popularity instead of the ranker (to be validated on new data)

### Final test: week D (68,984 queries, scored once after freezing)

Produced by `python -m src.evaluation.compare --period test --final`; full table in reports/evaluation_test.json.

| System | Recall@10 | NDCG@10 | Hit Rate@10 | Recall@20 |
|---|---|---|---|---|
| Popularity | 0.0226 | 0.0144 | 0.0522 | 0.0384 |
| SASRec alone | 0.0200 | 0.0161 | 0.0368 | 0.0252 |
| GraphSAGE alone | 0.0122 | 0.0071 | 0.0271 | 0.0208 |
| Repurchase | 0.0409 | 0.0316 | 0.0681 | 0.0459 |
| Weighted RRF | 0.0479 | 0.0327 | 0.0839 | 0.0611 |
| XGBRanker | 0.0619 | 0.0452 | 0.1143 | 0.0816 |

| Recall@10 by user cohort | Queries | Popularity | Weighted RRF | XGBRanker |
|---|---|---|---|---|
| Warm | 2,758 | 0.0237 | 0.0439 | 0.0651 |
| Unseen few-shot | 6,373 | 0.0230 | 0.0576 | 0.0636 |
| Unseen rich-history | 54,281 | 0.0225 | 0.0493 | 0.0661 |
| New without history | 5,572 | 0.0218 | 0.0256 | 0.0179 |

- The full system keeps its level from validation (Recall@10 0.0613 on week C, 0.0619 on week D)
- Known weakness: for customers without history XGBRanker is below popularity and Weighted RRF on week D
  (it was above popularity on week C). Not changed, because week D is used up
- Item cold start was analysed on week C only

## Existing Artifacts

Trained models (local only): `artifacts/sasrec/`, `artifacts/graphsage/` and `artifacts/ranker/`.

Data artifacts in `data/processed/` (local only, rebuilt by the pipeline): Silver Parquet tables, customer sample,
ID mappings, evaluation queries, SASRec sequences, graph edges, article features and encoder.

### Experiment tracking (MLflow 3.18.2, local only)

- `python -m src.tracking.log_models`: one run per trained model (settings, results, learning curve, model files),
  recorded after training without retraining; a model is identified by the SHA-256 of its file
- `python -m src.tracking.log_evaluations`: one run per system and week, copied from reports/*.json
- Storage: `mlflow.db` (SQLite) and `mlruns/`, both ignored by git
- UI: `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`
- Not used: model registry and remote tracking server

## Serving and Packaging (Phase 9)

- Inference core: `src/serving/recommender.py` serves one customer at a time with the evaluated system;
  200 of 200 sampled customers got the same list as the batch pipeline
- Latency on real data: about 270-280 ms per request (local machine), using a copy of the purchases sorted by customer
- API: FastAPI, `GET /health` and `POST /recommendations` (src/serving/api.py); unknown IDs are served as new customers
- API limits: no authentication (run locally only); requests are processed one at a time
- Demo data: `src/demo/synthetic.py` invents a small shop from hand-written rules; nothing is read from H&M data.
  Its scores say nothing about the quality of the system
- Workspace: the environment variable `HM_WORKSPACE` moves configs, data, artifacts and reports to another folder
- Demo build: `python -m src.demo.build` runs the whole pipeline on synthetic data (about 1 minute)
- Docker: `docker build -t hm-recommender .` builds the demo into the image (about 2.4 GB, mostly libraries);
  checked to contain only code, settings and synthetic data
- Run: `docker run --rm -p 127.0.0.1:8000:8000 hm-recommender`, then open http://127.0.0.1:8000/docs
- Not tested: serving the real data from inside Docker

## Testing and CI/CD (Phase 10)

- GitHub Actions (.github/workflows/ci.yml), on pushes to main and on pull requests
- Job `test`: 170 tests on Ubuntu with CPU PyTorch; they create their own small data
- Job `image` (pushes only, after the tests pass): builds the Docker image, calls the API of a running
  container, then publishes it to ghcr.io/hoangquan2802/hm-recommender (tags: latest and commit SHA)
- Not covered: GPU training and runs on the real data, which cannot be done in CI

## Documentation (Phase 11)

- README.md: the problem, a request step by step, the role of every model (SASRec, GraphSAGE, FAISS,
  repurchase, popularity, XGBRanker, weighted RRF), how to read the metrics, results on the final week,
  cold start, limitations, how to reproduce with the real data, project layout
- Architecture diagram: docs/architecture.webp (offline pipeline, artifacts, online serving, CI/CD)
- DuckDB data processing is described in its own README section
- Limitations are stated openly: no gain for customers without history, GraphSAGE alone below popularity,
  new articles not served, single-week evaluation, API without authentication
- Data licensing: the repository and the image hold only code, synthetic data and aggregate results

## Confirmed Technical Decisions

- Do not implement a standalone Content-Based Recommendation Engine.
- Retain customer and product metadata as model features.
- Use GraphSAGE instead of LightGCN.
- Train retrieval engines independently.
- Use separate FAISS indexes.
- Combine recommendation candidates before final ranking.
- Use XGBRanker as the learned fusion layer.
- Evaluate warm-start and cold-start scenarios separately.
- Prevent temporal and graph-based leakage.
- Separate offline training from online inference.
- Articles below the warm threshold are not discarded: they form the few-shot item cohort.
- SASRec sequences: Period A purchases of sample customers, warm articles only.
- Same-day copies of one article are merged; repurchases on another day are kept.
- Items bought on the same day are ordered by article_id (a modeling approximation, because the data has no time of day).
- 73.8% of neighboring items in the sequences (before merging copies) were bought on the same day.
- Planned experiment: after the baseline SASRec, train only on next-day targets and compare on validation week C.
- Customer features are computed per cutoff over a rolling 184-day window: purchase count, shopping days, days since last purchase, average price, has_history.
- Profile features kept: age (with missing flag) and a newsletter flag; they are an undated snapshot (documented assumption).
- Dropped: club_member_status (99.1% ACTIVE), FN and Active (duplicate the newsletter flag), postal_code.
- Phase 2 complete. 29 tests cover metrics, sequences, graph edges, customer features and evaluation queries.
- Data licensing: the public repo and Docker image contain only code, synthetic data and aggregate results; no H&M data, samples, images or re-mapped IDs.
- Report every model on its own; combining signals (e.g. popularity for cold-start users) belongs to the system layer.
- 170 tests (Phases 1-9).
- System frozen after the week-C comparison: no model, weight or feature changes before or after week D.
- Fusion weights and ranker are learned from week B; week C is used only to compare.

## Known Risks

- Insufficient distinct shopping dates for SASRec.
- Unreliable ordering of transactions within the same date.
- Missing historical product availability information.
- GraphSAGE target-edge leakage.
- Poor representation quality for isolated cold nodes.
- Incompatible embedding spaces.
- Ranking training contamination.
- Limited implementation and computational budget.
- Evaluation covers single weeks in September 2020 only (seasonality, COVID period).
- A random customer sample yields too few cold-start evaluation queries.

## Next Implementation Step

All planned phases are complete. Optional extensions, none needed for the delivered system:

- ScaNN versus FAISS benchmark (agreed to do only after the full system works)
- Ablation of XGBRanker without SASRec and GraphSAGE, to measure their separate contribution
- Adding launch-list articles to the served candidates
- SASRec trained only on next-day targets; TF-IDF text features for articles
- Diversity re-ranking and a popularity fallback for customers without history