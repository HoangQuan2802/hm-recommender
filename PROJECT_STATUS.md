# H&M Recommender — Project Status

## Project Overview

- Project: H&M Recommender
- Dataset: H&M Personalized Fashion Recommendations
- Target effort: 37 hours
- Actual effort: 0 hours
- Current phase: Phase 1 — Dataset Feasibility
- Overall status: Not started

## Agreed Architecture

- Sequential model: SASRec
- Graph model: Feature-aware GraphSAGE
- Retrieval: FAISS IndexFlatIP
- Candidate generation: Candidate union and deduplication
- Hybrid baseline: Weighted Reciprocal Rank Fusion
- Final ranking: XGBRanker
- Business re-ranking: Eligibility and basic diversity
- Cold-start fallback: Popularity
- Experiment tracking: MLflow
- Model serving: FastAPI
- Containerization: Docker
- CI/CD: GitHub Actions and GHCR

## Dataset Configuration

- Dataset version: Pending
- Transaction count: Pending
- Selected customer count: Pending
- Selected product count: Pending
- Sampling strategy: Pending
- Prediction target: Pending feasibility assessment
- Training cutoff: Pending
- Ranker training period: Pending
- Validation period: Pending
- Test period: Pending
- Cold-start definitions: Pending
- Candidate catalog assumptions: Pending

## Implementation Progress

- [ ] Phase 1: Dataset feasibility and EDA
- [ ] Phase 2: Data engineering and temporal splitting
- [ ] Phase 3: SASRec
- [ ] Phase 4: GraphSAGE and cold-start training
- [ ] Phase 5: FAISS and candidate fusion
- [ ] Phase 6: Ranking features and XGBRanker
- [ ] Phase 7: Evaluation and cold-start analysis
- [ ] Phase 8: MLflow and artifact management
- [ ] Phase 9: FastAPI and Docker
- [ ] Phase 10: Testing and CI/CD
- [ ] Phase 11: Documentation and release

## Model Configurations

### SASRec

- Implementation: Pending
- Embedding dimension: Initial proposal 64
- Maximum sequence length: Initial proposal 50
- Transformer blocks: Initial proposal 2

### GraphSAGE

- Implementation: PyTorch Geometric
- Number of layers: Initial proposal 2
- Aggregation: Mean
- Embedding dimension: Initial proposal 64
- Decoder: Dot product
- Training objective: Initial proposal BPR
- Cold-start simulation: Pending detailed design

### FAISS

- Index type: Initial proposal IndexFlatIP
- SASRec retrieval depth: Initial proposal 100
- GraphSAGE retrieval depth: Initial proposal 100

### XGBRanker

- Objective: Initial proposal rank:ndcg
- Ranking features: Pending
- Training query definition: Pending
- Hyperparameters: Pending

## Experiment Results

No experiments have been executed.

## Existing Artifacts

No trained model artifacts are available.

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

## Known Risks

- Insufficient distinct shopping dates for SASRec.
- Unreliable ordering of transactions within the same date.
- Missing historical product availability information.
- GraphSAGE target-edge leakage.
- Poor representation quality for isolated cold nodes.
- Incompatible embedding spaces.
- Ranking training contamination.
- Limited implementation and computational budget.

## Next Implementation Step

Initialize the development environment and GitHub repository, acquire the H&M dataset, and conduct the dataset feasibility assessment.

Do not begin full model training until dataset suitability and the evaluation protocol have been confirmed.