"""A world small enough to check by hand.

Every kind is a round cloud in two columns: its centre is drawn from N(0, 2.5^2) and its rows
from N(centre, 1). Two kinds have labelled rows. The third only turns up among the new rows, one in
three of them. Here Bayes' rule has a closed form, so we can see whether the network found it."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import NanoTabPFN
from tables import IGNORE, NEITHER

APART = 2.5


def tables(count, labelled, new, generator):
    centre = APART * torch.randn(count, 3, 2, generator=generator)
    y = torch.randint(0, 2, (count, labelled), generator=generator)
    y[:, :2] = torch.tensor([0, 1])  # both kinds have a labelled row
    kind = torch.randint(0, 3, (count, new), generator=generator)
    rows = torch.cat([y, kind], 1).unsqueeze(-1).expand(-1, -1, 2)
    return centre.gather(1, rows) + torch.randn(count, labelled + new, 2, generator=generator), y, kind


def by_hand(x, y, strangers=True):
    """Exact probabilities (count, new, 3). Before we look at a new row all three kinds are equally
    likely, or only the two known ones in a world without strangers. A known kind's centre is averaged
    over what its labelled rows leave open; a stranger's centre could be anywhere."""
    labelled = y.shape[1]
    known, new = x[:, :labelled], x[:, labelled:]
    log_p = []
    for k in (0, 1):
        mine = (y == k).float().unsqueeze(-1)
        certainty = mine.sum(1, keepdim=True) + 1 / APART**2
        middle = (known * mine).sum(1, keepdim=True) / certainty
        log_p.append(log_normal(new - middle, 1 + 1 / certainty.squeeze(-1)))
    log_p.append(log_normal(new, torch.tensor(1 + APART**2)) + (0 if strangers else -math.inf))
    return torch.stack(log_p, -1).softmax(-1)


def log_normal(gap, variance):
    return -0.5 * (gap**2).sum(-1) / variance - torch.log(variance)


def train(arm, steps, seed=0, width=48, layers=2, batch=64):
    torch.manual_seed(seed)
    model = NanoTabPFN(width, layers, standardize=False)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        x, y, answer = tables(batch, torch.randint(4, 31, (), generator=generator).item(), 20, generator)
        answer[answer == NEITHER] = NEITHER if arm == "neither" else IGNORE
        loss = F.cross_entropy(model(x, y.float()).reshape(-1, 3), answer.reshape(-1), ignore_index=IGNORE)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def check(model, arm, count=4000):
    """Network against formula on tables neither has seen."""
    x, y, kind = tables(count, 20, 20, torch.Generator().manual_seed(99))
    network, exact = model(x, y.float()).softmax(-1), by_hand(x, y, strangers=arm == "neither")
    gap = (network - exact).abs().max(-1).values
    scored = kind < 3 if arm == "neither" else kind < 2
    loss = [-p.gather(-1, kind.unsqueeze(-1)).squeeze(-1)[scored].log().mean().item() for p in (network, exact)]
    same = (network.argmax(-1) == exact.argmax(-1)).float().mean().item()
    return {"arm": arm, "average_gap": gap.mean().item(), "same_answer": same, "loss_network": loss[0], "loss_formula": loss[1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["baseline", "neither"])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = time.time()
    model = train(args.arm, args.steps)
    result = check(model, args.arm) | {"steps": args.steps, "seconds": round(time.time() - start)}
    Path("weights").mkdir(exist_ok=True)
    torch.save({"weights": model.state_dict(), **result}, f"weights/bayes-{args.arm}.pt")
    print(json.dumps(result))
