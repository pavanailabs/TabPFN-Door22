"""Run a Prior Labs nanoTabPFN notebook exactly as published, keep what it prints and save the
model it trained.

The notebooks are fetched from github.com/PriorLabs/tabpfn-cookbook at a fixed commit
and are not copied into this repo.
"""

import argparse
import contextlib
import io
import time
import urllib.request
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient

COMMIT = "718d30bbcee662c71165cdfef739546da9022883"
URL = "https://raw.githubusercontent.com/PriorLabs/tabpfn-cookbook/{}/notebooks/{}.ipynb"
NOTEBOOKS = {  # file, and the variable that holds the finished model
    "lesson": ("pretrain_nanotabpfn_teaching", "large"),  # the one used in the DeepLearning.AI course
    "from-scratch": ("pretrain_nanotabpfn", "model"),  # the follow-up it links to, for real tables
}


def printed(notebook):
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream" and output.name == "stdout":
                yield output.text


def fetch(name):
    with urllib.request.urlopen(URL.format(COMMIT, NOTEBOOKS[name][0])) as response:
        return nbformat.reads(response.read().decode(), as_version=4)


def cookbook_model(weights="weights/course/from-scratch.pt"):
    """The model of the from-scratch notebook with the weights that notebook trained. Its class is
    taken from the notebook itself: the cells that hold the imports, the sizes and the network."""
    cells = [c.source for c in fetch("from-scratch").cells if c.cell_type == "code"]
    scope = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for part in ("import math", "def sample_prior_batch", "class NanoTabPFNModel"):
            exec(next(c for c in cells if part in c), scope)
    model = scope["make_model"]()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = model.cpu().eval()
    return lambda x, y: model(x, y, train_test_split_index=y.shape[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=NOTEBOOKS)
    parser.add_argument("--out", type=Path, default=Path("results/course"))
    parser.add_argument("--weights", type=Path, default=Path("weights/course"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.weights.mkdir(parents=True, exist_ok=True)
    file, variable = NOTEBOOKS[args.name]

    notebook = fetch(args.name)
    target = (args.weights / f"{args.name}.pt").resolve()
    save = f"torch.save({{k: v.cpu() for k, v in {variable}.state_dict().items()}}, {str(target)!r})"
    notebook.cells.append(nbformat.v4.new_code_cell(save))
    start = time.time()
    NotebookClient(notebook, timeout=None, kernel_name="python3").execute()
    text = "\n".join(printed(notebook))
    text += f"\n[{file}.ipynb at {COMMIT[:7]}, {time.time() - start:.0f} s]\n"
    (args.out / f"{args.name}.txt").write_text(text)
    print(text)
