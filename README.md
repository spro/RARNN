# Recursive Application of Recurrent Neural Networks

A simple model for intent parsing that supports complex nested intents.

![](https://i.imgur.com/DBNHrnR.png)

## Model

The core of the model is a regular seq2seq/encoder-decoder model with attention. The attention model is from [Luong et al.'s "Effective Approaches to Attention-based Neural Machine Translation"](https://arxiv.org/abs/1508.04025) using dot-product based attention energies, with one important difference: there is no softmax layer, allowing attention to focus on multiple tokens at once. Instead a sigmoid layer is added to squeeze outputs between 0 and 1.

The decoder takes one additional input `context` which represents the type of phrase, e.g. `%setLightState`. At the top level node the context is always `%`.

The encoder encodes the input sequence into a series of vectors using a bidirectional GRU. The decoder "translates" this into a sequence of phrase tokens, given the encoder outputs and current context, e.g. "turn off the office light" + `%setLightState` &rarr; `[$on_off, $light]`.

Once the decoder has chosen tokens and alignments, the phrase tokens and selection of inputs are used as the context and inputs of the next iteration. This recurs until no more phrase tokens are found.

## Usage

Clone [Nalgene](https://github.com/spro/nalgene) next to this repo, then:

```
$ uv run rarnn train
$ uv run rarnn parse "text me when bitcoin drops below 40000"
```

Add `--json` to `parse` for machine-readable output. `uv run rarnn eval` scores a saved model, and `uv run pytest` runs the tests.

Words are represented by [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) vectors, a 30 MB download on first use. `train --vectors path/to/glove.txt` uses GloVe instead.

`rarnn.ipynb` is the original 2017 notebook. It needs the PyTorch of the time and won't run against this version.

## Data

Of course in order to parse a nested intent structure, we need nested intent training data. Examples are generated with a natural language templating language called [Nalgene](https://github.com/spro/nalgene) which produces both a flat string (input) and a parse tree (output). Templates define a number of `%phrases` and `$values` (leaf nodes) as well as filler `~synonyms`. The generator takes a random walk down the tree to build each example. Here's a snippet from the grammar file:

```
%if
    ~if %condition then %sequence

%sequence
    ~please? %action
    ~please? %action ~also ~please? %action

%getSwitchState
    the $switch_name state
   
%getTemperature
    the temperature in the $room_name
    the $room_name temperature

%getPrice
    price of $asset
    $asset price
```

Sentences from the grammar are always labelled correctly but sound alike, so Claude Haiku adds more natural ones. `scripts/enrich.py` asks it to reword sentences from the grammar and to write new ones, and keeps the lines whose labels fit the grammar.

| File | Contents |
| --- | --- |
| `data/rewritten.jsonl` | Grammar sentences reworded by Haiku, for training |
| `data/written.jsonl` | Sentences written by Haiku, for training |
| `data/test.jsonl` | Grammar sentences of five or more words, held out of training |
| `data/natural.jsonl` | 60 natural sentences written by Claude Opus, held out of training |

## Results

Averages over two or three training runs of 15,000 examples. Exact means every label and word span is right.

| Training data | `test` exact | `natural` exact | `natural` labels only |
| --- | --- | --- | --- |
| Grammar | 82% | 8% | 32% |
| Written by Haiku | 0% | 20% | 72% |
| Grammar and rewritten | 82% | 28% | 63% |
| Grammar, rewritten and written | 85% | 22% | 73% |

Runs vary: three more with the last mix scored 72 to 90% on `test` and 62 to 73% on `natural` labels. `natural` is small and was written by a Claude model too, so it may favor the Haiku data. Sentences from real people would be a better test.

## Author

Sean Robertson

```bibtex
@misc{Robertson2017,
    author = {Robertson, Sean},
    title = {Recursive Application of Recurrent Neural Networks},
    year = {2017},
    url = {https://github.com/spro/RARNN}
}
```

