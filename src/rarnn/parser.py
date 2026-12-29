import torch

from rarnn.data import Tree, tokenize
from rarnn.model import EOS_INDEX, RARNN
from rarnn.vectors import embed, load_vectors

# Deeper than any tree the grammar makes. An undertrained model can otherwise
# keep predicting phrases inside phrases forever.
MAX_DEPTH = 10


class Parser:
    """A model along with the vocabulary and word vectors it was trained with."""

    def __init__(self, tokens, vectors="static", hidden_size=100):
        self.tokens = tokens
        self.token_index = {token: i for i, token in enumerate(tokens)}
        self.vectors_name = vectors
        self.vectors = load_vectors(vectors)
        self.hidden_size = hidden_size
        self.model = RARNN(self.vectors.size, len(tokens), hidden_size)

    @torch.no_grad()
    def predict(self, context, words):
        """The parts of one phrase, as `(key, start, end)`."""
        context = torch.tensor(self.token_index[context])
        logits, attention = self.model(context, embed(self.vectors, words))

        parts = []
        for index, weights in zip(logits.argmax(1).tolist(), attention):
            if index == EOS_INDEX:
                break
            selected = (weights > 0.5).nonzero().flatten().tolist()
            # Nothing selected means there's nothing further to parse
            start, end = (selected[0], selected[-1] + 1) if selected else (0, 0)
            parts.append((self.tokens[index], start, end))
        return parts

    def parse_words(self, words):
        def visit(key, start, end, path):
            node = Tree(key, start, end)
            step = (key, start, end)
            if node.is_phrase and start < end and step not in path and len(path) < MAX_DEPTH:
                for child, child_start, child_end in self.predict(key, words[start:end]):
                    node.children.append(
                        visit(child, start + child_start, start + child_end, [*path, step])
                    )
            return node

        return visit("%", 0, len(words), [])

    def parse(self, text):
        """Returns `(words, tree)`."""
        words = tokenize(text)
        return words, self.parse_words(words)

    def save(self, path):
        torch.save(
            {
                "tokens": self.tokens,
                "vectors": self.vectors_name,
                "hidden_size": self.hidden_size,
                "weights": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=True)
        weights = saved.pop("weights")
        parser = cls(**saved)
        parser.model.load_state_dict(weights)
        return parser
