"""Examples: a list of words and the tree of intents they should parse to."""

import json
import random
import re
from dataclasses import dataclass, field

from nalgene import walk_tree

EOS = "EOS"


def tokenize(text):
    """Lowercase, drop punctuation and split numbers into digits."""
    text = re.sub(r"(\d)", r"\1 ", text.lower())
    return re.sub(r"[^a-z0-9 ']", " ", text).split()


@dataclass
class Tree:
    """A phrase, value or ref covering words `start` up to (not including) `end`."""

    key: str
    start: int
    end: int
    children: list["Tree"] = field(default_factory=list)

    @property
    def is_phrase(self):
        return self.key.startswith("%")

    def keys(self):
        """The tree without its positions."""
        return self.key, [child.keys() for child in self.children]

    def to_dict(self):
        result = {"key": self.key, "span": [self.start, self.end]}
        if self.children:
            result["children"] = [child.to_dict() for child in self.children]
        return result

    @classmethod
    def from_dict(cls, data):
        children = [cls.from_dict(child) for child in data.get("children", [])]
        return cls(data["key"], *data["span"], children)

    def format(self, words, indent=0):
        line = f"{'    ' * indent}{self.key}: {' '.join(words[self.start : self.end])}"
        return "\n".join([line, *(child.format(words, indent + 1) for child in self.children)])


@dataclass
class Example:
    words: list[str]
    tree: Tree

    def steps(self):
        """The separate predictions that make up this parse, one for each phrase.

        Yields `(context, words, targets)`. Targets are `(key, start, end)`,
        positioned relative to the phrase's own words.
        """

        def visit(node):
            if node.start == node.end:
                return
            targets = [(c.key, c.start - node.start, c.end - node.start) for c in node.children]
            yield node.key, self.words[node.start : node.end], targets
            for child in node.children:
                if child.is_phrase:
                    yield from visit(child)

        return visit(self.tree)

    def to_json(self):
        return json.dumps({"text": " ".join(self.words), "tree": self.tree.to_dict()})

    @classmethod
    def from_json(cls, line):
        data = json.loads(line)
        return cls(data["text"].split(), Tree.from_dict(data["tree"]))


def output_tokens(grammar):
    """Everything the model can predict: the grammar's phrases, refs and values."""
    return [EOS] + [child.key for child in grammar if child.type in ("phrase", "ref", "value")]


def generate_example(grammar, rng=random):
    flat, root = walk_tree(grammar, grammar["%"], rng=rng)

    # Words from the grammar go through the same tokenizer as real input, which
    # can split or drop them, so map old positions to new ones
    words, offsets = [], [0]
    for node in flat:
        words += tokenize(node.key)
        offsets.append(len(words))

    def convert(node):
        start, end, _ = node.position
        # Values and refs are leaves: what's inside them isn't parsed further
        children = [convert(c) for c in node if c.type != "word"] if node.type == "phrase" else []
        return Tree(node.key, offsets[start], offsets[end + 1], children)

    root.position = (0, len(flat) - 1, len(flat))
    return Example(words, convert(root))


def generate_examples(grammar, rng=random, exclude=()):
    """Generate examples forever, leaving out any sentence in `exclude`."""
    while True:
        example = generate_example(grammar, rng)
        if example.words and " ".join(example.words) not in exclude:
            yield example


def mix_examples(generated, extra, rng=random):
    """Alternate generated examples with ones from the list `extra`, reshuffled each time through."""
    extra = list(extra)
    while extra:
        rng.shuffle(extra)
        for example in extra:
            yield next(generated)
            yield example
    yield from generated


def generate_test_set(grammar, n, seed, min_words=5):
    """Distinct sentences to hold out of training.

    Short ones are left out: there are so few of them ("thanks", "hey maia")
    that holding them out would leave nothing to learn them from.
    """
    examples = {}
    for example in generate_examples(grammar, random.Random(seed)):
        if len(example.words) >= min_words:
            examples.setdefault(" ".join(example.words), example)
        if len(examples) == n:
            return list(examples.values())


def load_examples(path):
    with open(path, encoding="utf-8") as f:
        return [Example.from_json(line) for line in f if line.strip()]


def save_examples(path, examples):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(example.to_json() + "\n" for example in examples)
