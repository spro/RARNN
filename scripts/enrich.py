"""Make training data with natural phrasing, using Claude Haiku.

    uv run scripts/enrich.py rewrite 60   # Reword sentences from the grammar
    uv run scripts/enrich.py write 60     # Write new ones from scratch

The number is how many batches of 25 to ask for. Runs through the `claude`
command line, so it uses whatever account that is signed in to. Lines whose
labels don't fit the grammar, or changed in the rewrite, are thrown away.
"""

import argparse
import json
import random
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from nalgene import load_grammar

from rarnn.data import generate_examples, load_examples, save_examples
from rarnn.markup import MarkupError, allowed_children, from_markup, to_markup

MODEL = "claude-haiku-5-5"
BATCH = 25
OUTPUTS = {"rewrite": "data/rewritten.jsonl", "write": "data/written.jsonl"}

TOPICS = [
    "one or two device commands",
    "questions about prices, temperatures or device states",
    "alarms and delayed or scheduled actions (%alarm, %timer)",
    "conditions (%if) with alerts or actions",
    "two or three chained actions",
    "music and volume",
    "a mix of everything",
]

SYSTEM = """You write training data for a voice assistant that controls a smart home. Output is parsed by a program.

Markup: each labelled span is [LABEL words and nested spans]. The whole sentence is wrapped in [% ...]. % labels are phrases, $ labels are values, @ labels are specific entities. Example:
[% hey maia [%if when [%condition [%getValue [%getPrice the price of [%asset [@btc bitcoin]]]] is [%operator [@greater_than above]] [$number 500]] then [%sequence please [%action [%setLightState turn [%light_state [@off off]] [%light_name [@office_light the office light]]]] and [%action [%playMusic play some [$artist_name bon jovi]]]]] thanks]

Allowed parts of each phrase:
{allowed}

Rules: use only these labels, nested only as allowed. Every bracket closes. Each label covers the exact words that express it, and the @ or $ span is never empty. Write only the markup, one sentence per line, with no numbering, blank lines or commentary."""

REWRITE = """Rewrite each line the way a real person might say it to a voice assistant: vary the verbs, word order, politeness and how things are named. Keep the meaning, the same labels and the same nesting (reordering parts is fine). Keep numbers, names and colors as they are. Write exactly one line for each line, in order.

{lines}"""

WRITE = """Write {n} varied sentences that real people might say to this assistant, focused on: {topic}. Vary verbs, word order, length, politeness and how things are named. Batch {batch}: make these different from the obvious ones."""


def ask(system, prompt):
    """Returns `(lines, cost in dollars)`."""
    command = ["claude", "-p", "--model", MODEL, "--effort", "low", "--output-format", "json"]
    # Leave out personal settings, tools and skills: they only add cost
    command += ["--system-prompt", system, "--tools", "", "--setting-sources", ""]
    command += ["--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]
    result = subprocess.run(
        command, input=prompt, capture_output=True, text=True, cwd=tempfile.gettempdir()
    )
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    reply = json.loads(result.stdout)
    return [x for x in reply["result"].splitlines() if x.strip()], reply["total_cost_usd"]


def labels(node):
    """A tree's labels, ignoring the order of siblings."""
    return node.key, sorted(labels(child) for child in node.children)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=OUTPUTS)
    parser.add_argument("batches", type=int)
    parser.add_argument("--grammar", default="grammar.nlg")
    parser.add_argument("--output", help="default: data/rewritten.jsonl or data/written.jsonl")
    args = parser.parse_args()

    grammar = load_grammar(args.grammar)
    allowed = allowed_children(grammar)
    reachable, queue = set(), ["%"]
    while queue:
        key = queue.pop()
        if key not in reachable:
            reachable.add(key)
            queue += allowed[key]
    system = SYSTEM.format(
        allowed="\n".join(
            f"{key}: {', '.join(sorted(parts))}"
            for key, parts in allowed.items()
            if parts and key in reachable
        )
    )

    def run(batch):
        if args.mode == "write":
            topic = TOPICS[batch % len(TOPICS)]
            return None, *ask(system, WRITE.format(n=BATCH, topic=topic, batch=batch))
        sources = []
        for example in generate_examples(grammar, random.Random(1000 + batch)):
            if len(example.words) >= 4:
                sources.append(example)
            if len(sources) == BATCH:
                break
        prompt = REWRITE.format(lines="\n".join(to_markup(x) for x in sources))
        return sources, *ask(system, prompt)

    held_out = {
        " ".join(x.words) for path in ("test", "natural") for x in load_examples(f"data/{path}.jsonl")
    }
    kept, rejected, total_cost = {}, Counter(), 0
    with ThreadPoolExecutor(6) as pool:
        for sources, lines, cost in pool.map(run, range(args.batches)):
            total_cost += cost
            if sources and len(sources) != len(lines):
                rejected["wrong number of lines"] += len(lines)
                continue
            for i, line in enumerate(lines):
                try:
                    example = from_markup(line, allowed)
                    if sources and labels(example.tree) != labels(sources[i].tree):
                        raise MarkupError("labels changed")
                except MarkupError as error:
                    rejected[str(error)] += 1
                    continue
                text = " ".join(example.words)
                if text not in held_out:
                    kept.setdefault(text, example)

    output = args.output or OUTPUTS[args.mode]
    save_examples(output, kept.values())
    print(f"Saved {len(kept)} examples to {output}, ${total_cost:.2f}")
    for reason, count in rejected.most_common():
        print(f"  Rejected {count}: {reason}")


if __name__ == "__main__":
    main()
