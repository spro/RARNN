from itertools import islice

import torch
import torch.nn.functional as F

from rarnn.model import EOS_INDEX
from rarnn.vectors import embed


def step_loss(parser, context, words, targets):
    """Loss for one phrase: which parts it has, and which words they cover."""
    keys = [parser.token_index[key] for key, _, _ in targets] + [EOS_INDEX]
    keys = torch.tensor(keys)
    context = torch.tensor(parser.token_index[context])

    logits, attention = parser.model(context, embed(parser.vectors, words), keys)
    loss = F.cross_entropy(logits, keys)

    if targets:
        coverage = torch.zeros(len(targets), len(words))
        for row, (_, start, end) in zip(coverage, targets):
            row[start:end] = 1
        # The last row is EOS, which has no words
        loss = loss + F.mse_loss(attention[:-1], coverage, reduction="sum")
    return loss


def train(parser, examples, n_examples, learning_rate=1e-3, weight_decay=1e-6, log=None):
    """Train on the first `n_examples` of `examples`.

    The learning rate falls to zero by the end. With an update for every phrase,
    a constant rate leaves the final model at the mercy of the last few examples.

    Calls `log(number of examples, average loss)` every 500 examples.
    """
    optimizer = torch.optim.Adam(
        parser.model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_iters=n_examples)
    parser.model.train()
    losses = []
    for i, example in enumerate(islice(examples, n_examples), 1):
        for step in example.steps():
            loss = step_loss(parser, *step)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        if log and i % 500 == 0:
            log(i, sum(losses) / len(losses))
            losses = []
    parser.model.eval()


def evaluate(parser, examples):
    """Fractions of examples parsed correctly.

    `exact` needs every label and every span right. `labels` ignores the spans.
    """
    parsed = [(parser.parse_words(example.words), example.tree) for example in examples]
    return {
        "exact": sum(tree == target for tree, target in parsed) / len(parsed),
        "labels": sum(tree.keys() == target.keys() for tree, target in parsed) / len(parsed),
    }
