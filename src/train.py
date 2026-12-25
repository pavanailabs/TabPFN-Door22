"""Train nanoTabPFN on practice tables. The two arms see the same tables, start from the same
weights and take the same steps. They differ in one line: the right answer for a new row whose
kind has no labelled example.

    python src/train.py baseline --seed 0 --out weights/baseline-0.pt
    python src/train.py neither --seed 0 --out weights/neither-0.pt
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import NanoTabPFN
from tables import IGNORE, NEITHER, practice_tables


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(arm, seed=0, steps=3000, batch=32, lr=1e-3, style="clouds", share=1.0, width=96, layers=3,
          device=None, snapshots=(), log=500):
    """Returns the model, {step: weights} for the steps in `snapshots`, and the seconds it took."""
    device = device or best_device()
    torch.manual_seed(seed)
    model = NanoTabPFN(width, layers).to(device)
    generator = torch.Generator().manual_seed(1000 + seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=device != "cpu")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    copy = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    kept, start = {0: copy()} if 0 in snapshots else {}, time.time()
    for step in range(1, steps + 1):
        labelled = torch.randint(10, 61, (), generator=generator).item()
        columns = torch.randint(2, 11, (), generator=generator).item()
        x, y, answer = practice_tables(batch, labelled, 30, columns, generator, style, share)
        stranger = answer == NEITHER

        # the one change: the right answer for a row whose kind has no label in the table
        answer[stranger] = NEITHER if arm == "neither" else IGNORE

        logits = model(x.to(device), y.float().to(device))
        loss = F.cross_entropy(logits.reshape(-1, 3), answer.reshape(-1).to(device), ignore_index=IGNORE)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if log and step % log == 0:
            print(f"{arm} seed {seed} step {step} loss {loss.item():.3f} {time.time() - start:.0f} s", flush=True)
        if step in snapshots:
            kept[step] = copy()
    return model.cpu().eval(), kept, time.time() - start


def save(path, weights, **about):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights, "width": 96, "layers": 3, **about}, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["baseline", "neither"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--style", default="clouds", choices=["clouds", "slices"], help="slices = the cookbook's tables")
    parser.add_argument("--share", type=float, default=100, help="percent of the practice tables with a hidden kind")
    parser.add_argument("--snapshots", type=int, nargs="*", default=(), help="also save the weights at these steps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, kept, seconds = train(args.arm, args.seed, args.steps, style=args.style, share=args.share / 100, snapshots=args.snapshots)
    about = {"arm": args.arm, "seed": args.seed, "steps": args.steps, "style": args.style, "share": args.share}
    save(args.out, model.state_dict(), seconds=round(seconds), **about)
    for step, weights in kept.items():
        save(args.out.with_name(f"{args.out.stem}-step{step}.pt"), weights, **about | {"steps": step})
