# Original CodeMind prototype training

This workflow trains the **original CodeMind architecture** with CodeMind's own
UTF-8 byte tokenizer. It does not download Qwen, call Groq, or use third-party
model weights.

## Run it

- Push changes to `model/`, `training/`, or `tests/` on `main`, or
- Open GitHub Actions → **Train original CodeMind prototype** → **Run workflow**.

The first run validates the dataset and model, runs unit tests, then trains a
small 128-wide, 2-layer prototype for 30 steps on GitHub's CPU runner. The
checkpoint and tokenizer are uploaded as a workflow artifact.

## What the first run means

The starter set is a small, original, CC0-1.0 seed dataset written for pipeline
validation. It is not a broad knowledge corpus. Thirty steps prove that the
model can train and save weights; they do not make it a capable general-purpose
assistant. Expect weak, repetitive output until the dataset, tokenizer,
architecture, training duration, and evaluation suite are substantially
improved.

The artifact is an original CodeMind checkpoint, not a Qwen adapter. It is not
automatically connected to the website chat. A separate inference service and
generation/evaluation path are still required.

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
