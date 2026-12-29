"""Word vectors, the model's input.

Each kind is created with the words it will need, looks up one word at a time,
and scales vectors to the same length so they can be swapped freely.
"""

import gzip
import zlib

import numpy as np
import torch

LENGTH = 4.0


def scale(vector):
    return vector / vector.norm().clamp(min=1e-6) * LENGTH


class HashVectors:
    """A fixed random vector for each word, seeded by the word itself.

    Needs no download and tells any two words apart, but knows nothing about
    which words are similar.
    """

    def __init__(self, size=100):
        self.size = size
        self.cache = {}

    def __getitem__(self, word):
        if word not in self.cache:
            generator = torch.Generator().manual_seed(zlib.crc32(word.encode()))
            self.cache[word] = scale(torch.randn(self.size, generator=generator))
        return self.cache[word]


class StaticVectors:
    """Pretrained vectors from a model2vec model, downloaded on first use.

    Built from word pieces, so every word gets a vector.
    """

    def __init__(self, name="minishlab/potion-base-8M"):
        from model2vec import StaticModel

        self.model = StaticModel.from_pretrained(name)
        self.size = self.model.dim
        self.cache = {}

    def __getitem__(self, word):
        if word not in self.cache:
            self.cache[word] = scale(torch.from_numpy(self.model.encode(word)).float())
        return self.cache[word]


class GloVeVectors:
    """Pretrained vectors from a GloVe text file, which can be gzipped.

    Missing words get a random vector. That matters for the Twitter vectors,
    which have no digits: without it every number would look the same.
    """

    def __init__(self, path):
        self.words = {}
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                word, *values = line.rstrip().split(" ")
                if len(values) > 1:  # Skip the "count size" header some copies have
                    self.words[word] = np.array(values, dtype=np.float32)
        self.size = len(next(iter(self.words.values())))
        self.missing = HashVectors(self.size)

    def __getitem__(self, word):
        if word in self.words:
            return scale(torch.from_numpy(self.words[word]))
        return self.missing[word]


def load_vectors(name="static"):
    """`static`, `hash`, or the path of a GloVe file."""
    if name == "static":
        return StaticVectors()
    if name == "hash":
        return HashVectors()
    return GloVeVectors(name)


def embed(vectors, words):
    return torch.stack([vectors[word] for word in words])
