"""Practice tables. Every table has labelled rows of exactly two kinds of thing, and new rows to
predict. Some of the new rows are of a third kind that has no labelled row."""

import math

import torch

NEITHER = 2  # the third answer
IGNORE = -100  # cross_entropy skips these rows


def random_network(z, units, generator):
    """The cookbook's random network: 1 to 3 layers, one activation per table, sparse weights.
    Returns every hidden unit it computed, (tables, rows, all units)."""
    tables = z.shape[0]
    pick = lambda low, high, *shape: torch.randint(low, high + 1, shape, generator=generator)
    activation = pick(0, 2, tables).view(tables, 1, 1)
    h, seen = z, []
    for _ in range(pick(1, 3).item()):
        w = torch.randn(tables, h.shape[2], units, generator=generator) / math.sqrt(h.shape[2])
        w = w * (torch.rand(w.shape, generator=generator) > 0.3)
        h = torch.bmm(h, w) + 0.1 * torch.randn(tables, 1, units, generator=generator)
        h = torch.where(activation == 0, torch.tanh(h), torch.where(activation == 1, torch.relu(h), h))
        seen.append(h)
    return seen


def clouds(tables, rows, columns, three, generator):
    """Every kind is a cloud of a few hidden causes. The columns are what a random network makes of
    them, plus a shift that each kind has of its own in every column, plus noise."""
    uniform = lambda low, high, *shape: low + (high - low) * torch.rand(shape, generator=generator)
    normal = lambda *shape: torch.randn(shape, generator=generator)
    causes = torch.randint(2, 7, (), generator=generator).item()
    share = uniform(0.3, 1.3, tables, 3)
    share[~three, 2] = 0.0
    kind = torch.multinomial(share, rows, replacement=True, generator=generator)
    of_kind = lambda v: v.gather(1, kind.unsqueeze(-1).expand(-1, -1, v.shape[2]))

    centre = uniform(0.5, 3.5, tables, 1, 1) * normal(tables, 3, causes)
    spread = uniform(0.05, 1.3, tables, 3, causes)
    z = of_kind(centre) + of_kind(spread) * normal(tables, rows, causes)
    units = max(columns, torch.randint(8, 33, (), generator=generator).item())
    seen = torch.cat(random_network(z, units, generator), 2)
    chosen = torch.rand(tables, seen.shape[2], generator=generator).argsort(1)[:, :columns]
    x = seen.gather(2, chosen.unsqueeze(1).expand(-1, rows, -1))
    x = x / (x.std(1, keepdim=True) + 1e-6)
    shift = uniform(0.0, 1.0, tables, 1, 1) * normal(tables, 3, columns)
    noise = uniform(0.0, 0.3, tables, 1, 1) * normal(tables, rows, columns)
    return x + of_kind(shift) + noise, kind


def slices(tables, rows, columns, three, generator):
    """The cookbook's tables: Gaussian columns, and the kinds are slices of a random function of them."""
    x = torch.randn(tables, rows, columns, generator=generator)
    units = torch.randint(8, 33, (), generator=generator).item()
    h = random_network(x, units, generator)[-1]
    w = torch.randn(tables, h.shape[2], 1, generator=generator) / math.sqrt(h.shape[2])
    f = torch.bmm(h, w).squeeze(-1)
    f = f + 0.3 * torch.rand(tables, 1, generator=generator) * torch.randn(tables, rows, generator=generator)
    # every kind gets at least 15% of the rows, as the outer kinds do in the cookbook
    cuts = (0.15 + 0.55 * torch.rand(tables, 2, generator=generator)).sort(1).values
    cuts[:, 1] += 0.15
    cuts[~three, 0] = 0.15 + 0.7 * torch.rand(int((~three).sum()), generator=generator)
    cuts[~three, 1] = 2.0  # one cut only: two kinds
    rank = f.argsort(1).argsort(1) / rows
    return x, (rank.unsqueeze(-1) >= cuts.unsqueeze(1)).sum(-1)


def practice_tables(tables, labelled, new, columns, generator, style="clouds", share=1.0):
    """Returns x (tables, rows, columns) with the labelled rows first, the kind of the labelled rows
    (0 or 1) and the kind of the new rows, where 2 is a kind with no labelled row. A third kind
    exists in a `share` of the tables."""
    pool = 4 * (labelled + new)
    three = torch.rand(tables, generator=generator) < share
    x, kind = {"clouds": clouds, "slices": slices}[style](tables, pool, columns, three, generator)
    # shuffle the kinds, so that any of the three can be the hidden one, number 2
    order = torch.rand(tables, 3, generator=generator)
    order[~three, 2] = 2.0  # tables with two kinds keep both
    kind = order.argsort(1).argsort(1).gather(1, kind)
    # labelled rows: two of each known kind, then whatever comes next, but never the hidden kind
    early = kind[:, :-new]
    nth = torch.stack([(early == k).cumsum(1) for k in range(3)], 2).gather(2, early.unsqueeze(-1)).squeeze(-1)
    turn = torch.where(early == 2, 2, torch.where(nth <= 2, 0, 1))
    chosen = turn.argsort(dim=1, stable=True)[:, :labelled]
    # new rows: the last ones, as they come
    rows = torch.cat([chosen, torch.arange(pool - new, pool).expand(tables, -1)], 1)
    kind = kind.gather(1, rows)
    x = x.gather(1, rows.unsqueeze(-1).expand(-1, -1, columns))
    return x, kind[:, :labelled], kind[:, labelled:]


def how_strange(style, batches=40):
    """How well the plain distance to the nearest labelled row picks out the strangers: AUROC, .5 is a coin flip."""
    from score import auroc, standardize

    generator, scores = torch.Generator().manual_seed(5), []
    for i in range(batches):
        labelled = 20 + i % 41
        x, _, kind = practice_tables(32, labelled, 30, 2 + i % 9, generator, style)
        x, stranger = standardize(x.double().numpy(), labelled), (kind == NEITHER).numpy()
        nearest = ((x[:, labelled:, None] - x[:, None, :labelled]) ** 2).sum(-1).min(-1)
        both = stranger.any(1) & ~stranger.all(1)
        scores += list(auroc(nearest[both], stranger[both].astype(float)))
    return sum(scores) / len(scores)


if __name__ == "__main__":
    for style in ("slices", "clouds"):
        print(f"{style}: distance picks out a stranger with an AUROC of {how_strange(style):.2f}")
