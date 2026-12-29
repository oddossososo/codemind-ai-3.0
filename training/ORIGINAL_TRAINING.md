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
