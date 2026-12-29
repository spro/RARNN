import random
from itertools import islice
from pathlib import Path

import pytest
import torch
from nalgene import load_grammar, parse_string, tokenizeLeaf

from rarnn import Parser, tokenize
from rarnn.data import (
    Example,
    generate_example,
    generate_examples,
    generate_test_set,
    load_examples,
    output_tokens,
)
from rarnn.markup import MarkupError, allowed_children, from_markup, to_markup
from rarnn.train import evaluate, train
from rarnn.vectors import LENGTH, GloVeVectors

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def grammar():
    return load_grammar(ROOT / "grammar.nlg")


def small_grammar(source):
    parsed = parse_string(".", source)
    parsed.map_leaves(tokenizeLeaf)
    return parsed


def test_tokenize():
    assert tokenize("What's the E-mail at 8:30?") == ["what's", "the", "e", "mail", "at", "8", "3", "0"]


def test_generated_words_match_the_tokenizer(grammar):
    for example in islice(generate_examples(grammar, random.Random(0)), 500):
        assert tokenize(" ".join(example.words)) == example.words


def test_spans_follow_words_split_by_the_tokenizer():
    g = small_grammar("%\n    send @email at $time\n\n@email\n    an e-mail\n\n$time\n    8 : 30\n")
    example = generate_example(g)
    email, time = example.tree.children
    assert example.words[email.start : email.end] == ["an", "e", "mail"]
    assert example.words[time.start : time.end] == ["8", "3", "0"]


def test_children_stay_inside_their_parent(grammar):
    def check(node):
        for child in node.children:
            assert node.start <= child.start <= child.end <= node.end
            check(child)

    for example in islice(generate_examples(grammar, random.Random(0)), 500):
        check(example.tree)


def test_example_json_round_trip(grammar):
    example = generate_example(grammar, random.Random(0))
    assert Example.from_json(example.to_json()) == example


def test_saved_test_set_matches_the_grammar(grammar):
    # Fails when grammar.nlg changes: run `rarnn make-test`
    saved = load_examples(ROOT / "data/test.jsonl")
    assert saved == generate_test_set(grammar, len(saved), seed=2027)


def test_markup_round_trip(grammar):
    allowed = allowed_children(grammar)
    for example in islice(generate_examples(grammar, random.Random(0)), 300):
        assert from_markup(to_markup(example), allowed) == example


@pytest.mark.parametrize(
    "text",
    [
        "[% [%thanks thanks]",
        "[% [%thanks thanks]] ok",
        "[% [%action turn it on]]",
        "[% [%sequence play it]]",
        "[% [%greeting ]]",
        "[%thanks thanks]",
        "[% hi]",
        "hi",
        "",
    ],
)
def test_bad_markup_is_rejected(grammar, text):
    with pytest.raises(MarkupError):
        from_markup(text, allowed_children(grammar))


@pytest.mark.parametrize("name", ["natural", "rewritten", "written"])
def test_data_files_fit_the_grammar(grammar, name):
    allowed = allowed_children(grammar)
    for example in load_examples(ROOT / f"data/{name}.jsonl"):
        assert from_markup(to_markup(example), allowed) == example


def test_glove_vectors(tmp_path):
    path = tmp_path / "glove.txt"
    path.write_text("hello 0.5 1\nthere 3 4\n")
    vectors = GloVeVectors(path)
    assert vectors.size == 2
    # Same direction as the file, at the common length
    assert vectors["there"].tolist() == pytest.approx([LENGTH * 0.6, LENGTH * 0.8])
    assert vectors["7"].tolist() != vectors["8"].tolist()


def test_untrained_model_still_finishes(grammar):
    torch.manual_seed(0)
    parser = Parser(output_tokens(grammar), "hash")
    for example in islice(generate_examples(grammar, random.Random(0)), 5):
        parser.parse_words(example.words)


def test_learns_saves_and_loads(tmp_path):
    g = small_grammar(
        "%\n    %light\n    %light and %light\n\n%light\n    turn the $room light @on\n    @on the $room light\n\n"
        "$room\n    office\n    kitchen\n\n@on\n    on\n"
    )
    torch.manual_seed(0)
    parser = Parser(output_tokens(g), "hash")
    train(parser, generate_examples(g, random.Random(0)), 400, learning_rate=1e-3)
    test = list(islice(generate_examples(g, random.Random(1)), 30))
    scores = evaluate(parser, test)
    assert scores["exact"] > 0.9

    parser.save(tmp_path / "model.pt")
    assert evaluate(Parser.load(tmp_path / "model.pt"), test) == scores
