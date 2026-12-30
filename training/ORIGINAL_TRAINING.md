# Original CodeMind prototype training

This workflow trains the **original CodeMind architecture** with CodeMind's own
UTF-8 byte tokenizer. It does not download Qwen, call Groq, or use third-party
model weights.

## Run it

- Push changes to `model/`, `training/`, or `tests/` on `main`, or
- Open GitHub Actions → **Train original CodeMind prototype** → **Run workflow**.

The workflow validates the dataset and model, runs unit tests, then trains a
small 128-wide, 2-layer prototype on GitHub's CPU runner. The trainer packs
UTF-8 token sequences into per-category streams and learns causal next-token
prediction over sampled windows. It holds out a validation portion per category
and reports validation loss and perplexity during training. The checkpoint and
tokenizer are uploaded as a workflow artifact.

## What the first run means

The starter set and coding curriculum are small, original, CC0-1.0 seed
examples written for pipeline validation. They are not a broad knowledge
corpus. A successful training run proves that the model can learn and save
weights; it does not make it a capable general-purpose assistant. Expect weak, repetitive output until the dataset, tokenizer,
architecture, training duration, and evaluation suite are substantially
improved.

The artifact is an original CodeMind checkpoint, not a Qwen adapter. It is not
automatically connected to the website chat. A separate inference service and
generation/evaluation path are still required.

## Curriculum mix

Training samples are drawn using this target distribution:

- 30% natural language and conversation
- 25% general knowledge, maths, and reasoning
- 25% programming and debugging
- 10% Geometry Dash
- 10% safety and instruction following

These are sampling weights, not claims about dataset coverage. Add more reviewed,
licensed examples to `training/data/starter.jsonl` and `training/data/coding.jsonl`
as the curriculum grows.

## Markdown

The chat renderer supports headings, paragraphs, bold and italic text, inline
code, fenced code blocks, ordered and unordered lists, blockquotes, horizontal
rules, tables, and HTTP(S) links. Model prompts also request Markdown output.


## Scorer-guided learning

The Scorer page can save a scored submission to browser-local storage only after
the user ticks the ownership/permission checkbox and clicks **Save scored
example**. **Export learning JSONL** downloads those approved records.

To include the examples in a GitHub Actions training run, add the exported file
as `training/data/scorer-learning.jsonl` in the repository. The workflow
combines it with the starter curriculum, validates the provenance fields, and
trains on the combined dataset. Do not add private, identifying, or third-party
work without permission. Scorer scores and feedback are training signals, not
proof that an answer is correct; review examples before committing them.


## Learnable sparse connections

Each decoder layer includes a sparse feature-connection path. Every hidden feature
has a small fixed set of candidate incoming links; their trainable weights start
small and are adjusted by backpropagation. Useful links can grow stronger and
unhelpful links can shrink. The mask keeps the layer sparse and prevents training
from silently turning it into a dense layer.

Important: the current CodeMind tokenizer is UTF-8 byte-level, so these are
connections between learned hidden features, **not a literal word-to-word graph**.
A true word association graph needs a word/subword tokenizer and a separate
validated lexical-memory design. This addition does not create pretrained
knowledge or connect the prototype checkpoint to website inference.


## Autoregressive training and evaluation

The decoder uses causal self-attention with rotary position embeddings, so a
position can attend only to earlier tokens. Training shifts the labels by one
position and minimizes cross-entropy for the next token. Generation repeatedly
samples a token and appends it to the context. The trainer reports validation
loss and perplexity; compare those metrics across runs, and also use held-out
human-reviewed coding, reasoning, factuality, and safety tasks.

The current seed corpus is still far too small to teach broad language ability.
Do not treat repeated passes over the same small files as equivalent to a large
pretraining corpus. Add substantial, diverse, permission-cleared data with
accurate category labels and provenance before expecting useful general chat.

## Live inference status

The website currently uses `local-chat.js`, a hand-written rules and retrieval
engine. It does not load the PyTorch checkpoint. The checkpoint is not a browser
model format, and the site cannot execute it directly. A separate inference
runtime and a tested export/serving path are required before the trained model
can answer website messages. This is deliberately not represented as complete.

## Three original model profiles

The training workflow now builds three separate CodeMind configurations:

| Profile | Width | Layers | Experts | Expert width |
|---|---:|---:|---:|---:|
| Spark | 128 | 2 | 4 | 256 |
| Core | 192 | 4 | 4 | 384 |
| Forge | 256 | 6 | 8 | 512 |

They share CodeMind's tokenizer, causal attention, rotary positions, and sparse
expert design, but have independently trained checkpoints. These are modest
experimental sizes, not billion-parameter models.

The Cloudflare Worker exposes `GET /models` as a model registry. It deliberately
does not call a third-party foundation model. Checkpoint files are not yet
published to Cloudflare, and the Worker reports inference as unavailable until
a compatible runtime and model artifacts are deployed.
