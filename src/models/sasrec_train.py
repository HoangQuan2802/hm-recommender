"""Training utilities for SASRec: scoring on the early-stopping holdout.

The holdout metric only decides when to stop training. It is NOT comparable with
the week-C results: its targets contain warm items only (the only ones SASRec knows).
"""

"""Training utilities for SASRec: the loss, scoring on the holdout, and the training loop.

The holdout metric only decides when to stop training. It is NOT comparable with
the week-C results: its targets contain warm items only (the only ones SASRec knows).
"""

import copy
import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.evaluation.metrics import ndcg_at_k, recall_at_k
from src.models.sasrec import SASRec
from src.models.sasrec_data import PAD

logger = logging.getLogger(__name__)


def next_item_loss(model: SASRec, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the next-item predictions at every real (non-padding) position.

    Args:
        model: The model being trained.
        inputs: Item numbers, shape (batch, length).
        targets: The item bought next at each position, same shape; 0 marks padding.

    Returns:
        A scalar loss (lower is better).
    """
    hidden = model(inputs)
    valid = targets != PAD                              # skip padded positions
    scores = model.score_items(hidden[valid])[:, 1:]    # drop column 0: padding is not an item
    return F.cross_entropy(scores, targets[valid] - 1)  # item numbers start at 1, columns at 0


@torch.no_grad()
def evaluate_holdout(model: SASRec, loader: DataLoader, device: torch.device, k: int = 10) -> dict[str, float]:
    """Average Recall@K and NDCG@K of the next-day predictions on the holdout.

    Besides the plain scores, ``new_recall`` measures only the items the customer had
    never bought: seen items are removed from the answer and from the recommendations.
    SASRec's job is to find new items (repurchases get their own candidate source).

    Args:
        model: The model to score (switched to evaluation mode, then restored).
        loader: Loader over :class:`HoldoutDataset` (history, 0/1 answer vector).
        device: Device the model lives on.
        k: Length of the recommendation list.

    Returns:
        ``{"recall": ..., "ndcg": ..., "new_recall": ...}`` averaged over the holdout cases
        (``new_recall`` only over cases that have at least one new item).
    """
    was_training = model.training
    model.eval()
    recalls, ndcgs, new_recalls = [], [], []
    for history, answer in loader:
        history_dev = history.to(device)
        hidden = model(history_dev)[:, -1]  # left padding: the last position is the newest item
        scores = model.score_items(hidden)
        scores[:, 0] = -torch.inf           # the padding column is not an item
        top = scores.topk(k, dim=1).indices.cpu().numpy()
        scores.scatter_(1, history_dev, -torch.inf)  # forbid every item already in the history
        top_new = scores.topk(k, dim=1).indices.cpu().numpy()

        for i in range(len(history)):
            seen = set(history[i].tolist())
            relevant = set(np.flatnonzero(answer[i].numpy()).tolist())
            # Only equality matters to the metric functions, so item numbers work as IDs.
            recalls.append(recall_at_k(top[i].tolist(), relevant, k))
            ndcgs.append(ndcg_at_k(top[i].tolist(), relevant, k))
            if relevant - seen:
                new_recalls.append(recall_at_k(top_new[i].tolist(), relevant - seen, k))
    model.train(was_training)
    return {
        "recall": float(np.mean(recalls)),
        "ndcg": float(np.mean(ndcgs)),
        "new_recall": float(np.mean(new_recalls)),
    }

def train_sasrec(
    model: SASRec,
    train_loader: DataLoader,
    holdout_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 100,
    patience: int = 5,
    learning_rate: float = 1e-3,
    monitor: str = "new_recall",
) -> tuple[list[dict], int]:
    """Train with early stopping and keep the weights of the best epoch.

    After every epoch the model is scored on the holdout (no learning there).
    Training stops when the ``monitor`` score on the holdout has not improved for ``patience`` epochs.

    Args:
        model: Model to train, already on ``device``.
        train_loader: Loader over :class:`NextItemDataset`.
        holdout_loader: Loader over :class:`HoldoutDataset`.
        device: Device the model lives on.
        max_epochs: Upper limit on the number of epochs.
        patience: Epochs without improvement before stopping.
        learning_rate: Step size of the Adam optimizer.
        monitor: Holdout score that decides the best epoch (a key of :func:`evaluate_holdout`).

    Returns:
        The per-epoch history (loss and holdout metrics) and the number of the best epoch.
        The model is left holding the weights of that best epoch.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict] = []
    best_score, best_epoch, best_weights = -1.0, 0, None

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for inputs, targets in train_loader:
            loss = next_item_loss(model, inputs.to(device), targets.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scores = evaluate_holdout(model, holdout_loader, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **scores})
        logger.info(
            "epoch %3d  train loss %.3f  holdout recall@10 %.4f  new-item recall@10 %.4f",
            epoch, history[-1]["train_loss"], scores["recall"], scores["new_recall"],
        )

        if scores[monitor] > best_score:
            best_score, best_epoch = scores[monitor], epoch
            best_weights = copy.deepcopy(model.state_dict())  # a copy: later epochs keep changing the model
        elif epoch - best_epoch >= patience:
            logger.info("Stop: no improvement for %d epochs (best epoch %d)", patience, best_epoch)
            break

    model.load_state_dict(best_weights)
    return history, best_epoch