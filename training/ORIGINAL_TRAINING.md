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
