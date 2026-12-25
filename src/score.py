"""Score models and simple rivals on tasks with two known kinds and one newcomer."""

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from model import NanoTabPFN


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = NanoTabPFN(saved["width"], saved["layers"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


@torch.no_grad()
def predict(model, x, y, logits=False):
    """Probabilities (splits, new rows, 3) for a stack of same-shaped tables."""
    x = torch.as_tensor(standardize(x, y.shape[1]), dtype=torch.float32)
    z = model(x, torch.as_tensor(y, dtype=torch.float32))
    return (z if logits else z.softmax(-1)).numpy()


def standardize(x, labelled):
    """In double precision, so that large raw values survive the cast to 32 bits."""
    mean, std = x[:, :labelled].mean(1, keepdims=True), x[:, :labelled].std(1, ddof=1, keepdims=True)
    return (x - mean) / (std + 1e-12)


def auroc(score, positive):
    """Row-wise area under the ROC curve; score and positive are (splits, rows)."""
    ranks = rankdata(score, axis=1)
    n1 = positive.sum(1)
    n0 = positive.shape[1] - n1
    return ((ranks * positive).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def doubt(p):
    """How unsure a two-answer model is: one minus its highest probability."""
    known = p[..., :2] / p[..., :2].sum(-1, keepdims=True)
    return 1 - known.max(-1)


def rivals(x, y, alarm=0.05):
    """Classic newcomer detectors that only look at the labelled rows. For each one: a score for every
    new row (higher = stranger) and an answer, 0, 1 or 2 for neither.

    Nearest neighbour and Mahalanobis need a threshold. It is set on the labelled rows, each scored
    with itself left out, so that a share `alarm` of them would be called strangers. The other two
    bring their own."""
    z = np.clip(standardize(x, y.shape[1]), -100, 100)
    scores, answers = {}, {}

    def keep(name, score, kind, stranger):
        scores.setdefault(name, []).append(score)
        answers.setdefault(name, []).append(np.where(stranger, 2, kind))

    for table, labels in zip(z, y):
        known, new = table[: len(labels)], table[len(labels):]
        apart = np.sqrt(((table[:, None] - known[None]) ** 2).sum(-1))
        among, nearest = apart[: len(labels)] + np.diag(np.full(len(labels), np.inf)), apart[len(labels):]
        kind = labels[nearest.argmin(1)]
        keep("nearest neighbour", nearest.min(1), kind, nearest.min(1) > np.quantile(among.min(1), 1 - alarm))

        rows = np.arange(len(labels))
        left_out = [mahalanobis(known[rows != i], labels[rows != i], known[i:i + 1]).min() for i in rows]
        gap = mahalanobis(known, labels, new)
        keep("Mahalanobis", gap.min(1), gap.argmin(1), gap.min(1) > np.quantile(left_out, 1 - alarm))

        for name, detector in (("local outlier factor", LocalOutlierFactor(n_neighbors=10, novelty=True)),
                               ("isolation forest", IsolationForest(random_state=0))):
            detector.fit(known)
            keep(name, -detector.score_samples(new), kind, detector.predict(new) == -1)
    return {name: (np.stack(scores[name]), np.stack(answers[name])) for name in scores}


def mahalanobis(known, labels, new):
    """Squared distance from each new row to the middle of each kind, in units of the kinds' shared spread."""
    means = np.stack([known[labels == k].mean(0) for k in (0, 1)])
    precision = LedoitWolf(assume_centered=True).fit(known - means[labels]).precision_
    gap = new[:, None] - means[None]
    return np.einsum("nkd,de,nke->nk", gap, precision, gap)
