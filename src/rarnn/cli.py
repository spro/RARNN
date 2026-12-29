import argparse
import json
import random

import torch
from nalgene import load_grammar

from rarnn.data import (
    generate_examples,
    generate_test_set,
    load_examples,
    mix_examples,
    output_tokens,
    save_examples,
)
from rarnn.parser import Parser
from rarnn.train import evaluate, train


TEST = ["data/test.jsonl", "data/natural.jsonl"]
EXTRA = ["data/rewritten.jsonl", "data/written.jsonl"]


def print_scores(parser, paths):
    for path in paths:
        examples = load_examples(path)
        scores = evaluate(parser, examples)
        print(
            f"{path}: {scores['exact']:.1%} exact, {scores['labels']:.1%} labels only, "
            f"{len(examples)} sentences"
        )


def run_train(args):
    torch.manual_seed(args.seed)
    grammar = load_grammar(args.grammar)
    rng = random.Random(args.seed)
    held_out = {" ".join(x.words) for path in args.test for x in load_examples(path)}
    extra = [x for path in args.extra for x in load_examples(path)]
    extra = [x for x in extra if " ".join(x.words) not in held_out]
    examples = mix_examples(generate_examples(grammar, rng, held_out), extra, rng)

    parser = Parser(output_tokens(grammar), args.vectors)
    try:
        train(
            parser,
            examples,
            args.examples,
            args.learning_rate,
            log=lambda n, loss: print(f"{n} examples, loss {loss:.3f}", flush=True),
        )
    except KeyboardInterrupt:
        print("Stopped early")
        parser.model.eval()
    parser.save(args.model)
    print(f"Saved {args.model}")
    print_scores(parser, args.test)


def run_eval(args):
    print_scores(Parser.load(args.model), args.test)


def run_parse(args):
    words, tree = Parser.load(args.model).parse(args.text)
    if args.json:
        print(json.dumps({"words": words, "tree": tree.to_dict()}))
    else:
        print(tree.format(words))


def run_make_test(args):
    examples = generate_test_set(load_grammar(args.grammar), args.n, args.seed)
    save_examples(args.output, examples)
    print(f"Saved {len(examples)} examples to {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rarnn", description="Parse nested intents.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, run, help, options):
        sub = commands.add_parser(name, help=help)
        sub.set_defaults(run=run)
        if "model" in options:
            sub.add_argument("--model", default="rarnn.pt", help="model file")
        if "grammar" in options:
            sub.add_argument("--grammar", default="grammar.nlg", help="nalgene grammar")
        if "test" in options:
            sub.add_argument("--test", nargs="+", default=TEST, help="test example files")
        return sub

    sub = command("train", run_train, "train and score a model", ["model", "grammar", "test"])
    sub.add_argument("--examples", type=int, default=15000, help="how many to train on")
    sub.add_argument(
        "--extra", nargs="*", default=EXTRA, help="example files to mix in with generated ones"
    )
    sub.add_argument("--learning-rate", type=float, default=1e-3)
    sub.add_argument(
        "--vectors", default="static", help="static (default), hash, or the path of a GloVe file"
    )
    sub.add_argument("--seed", type=int, default=1)

    command("eval", run_eval, "score a saved model", ["model", "test"])

    sub = command("parse", run_parse, "parse a sentence", ["model"])
    sub.add_argument("text")
    sub.add_argument("--json", action="store_true")

    sub = command("make-test", run_make_test, "regenerate the test set", ["grammar"])
    sub.add_argument("--output", default=TEST[0])
    sub.add_argument("-n", type=int, default=500)
    sub.add_argument("--seed", type=int, default=2027)

    args = parser.parse_args(argv)
    args.run(args)
