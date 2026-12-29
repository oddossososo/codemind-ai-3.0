# CodeMind AI

A coding-focused AI workspace with a Cloudflare-hosted website and chat inference, plus a separate original-model training experiment.

## Cloudflare deployment

- **Website:** Cloudflare Pages project `codemind-ai`.
- **Chat API:** Cloudflare Worker `codemind-ai-api`.
- **Inference:** Cloudflare Workers AI using Meta Llama 3.1 8B Instruct FP8 (`@cf/meta/llama-3.1-8b-instruct-fp8`) through the Worker `AI` binding.
- **Frontend client:** `hosted-model.js`.
- **Worker source/config:** `cloudflare/worker.js` and `wrangler.toml`.

The live chat does not download a model to the visitor's device. Workers AI runs inference on Cloudflare infrastructure. Usage is subject to Cloudflare's plan limits and model availability.

Cloudflare Pages is currently deployed by Direct Upload. GitHub remains the source repository. The Cloudflare Git integration returned an internal installation error during setup, so new commits do not automatically update the Pages site yet. GitHub Pages remains enabled as a backup.

## GitHub Actions training

The **Train original CodeMind model** workflow runs:
- On pushes affecting `model/`, `training/`, `tests/`, or its workflow.
- Weekly on Monday.
- Manually through GitHub Actions.

It validates the reviewed starter curriculum, runs the model/tokenizer tests, trains CodeMind's small original sparse-MoE prototype, and uploads a checkpoint artifact for 30 days.

The current starter experiment uses a small CPU configuration (128 hidden size, 2 layers, 4 experts, 200 steps). It is a training-pipeline proof, not a production-scale model. The checkpoint is **not** automatically loaded into Workers AI: live chat uses Cloudflare-hosted Llama 3.1 8B FP8. Scorer-approved examples can be exported from the browser and included in the next original-model training run.

See [the original training guide](training/ORIGINAL_TRAINING.md).

## Other backend features

The static website and normal AI chat now use Cloudflare. Other server-backed features (Agent Mode, GitHub repository operations, multi-source search, live chat, image generation, and scoring) still use the existing Render backend URL configured in `app.js`. Those features have not yet been migrated to Cloudflare Workers.

## Separate Stage 1 LoRA experiment

The [Stage 1 LoRA guide](training/STAGE1_LORA.md) documents an optional Qwen-based data-pipeline experiment. That adapter is not original CodeMind and is not used by the original training workflow.

## Data and safety

Use reviewed, licensed datasets with source and license metadata. Keep held-out evaluation data separate. Never commit credentials, private personal data, model weights, or large datasets to the source repository.

## Geometry Dash data providers

The server's `/api/gd` level-search action uses GDBrowser as its primary source and also queries `dashtools@1.0.8` as a secondary source. DashTools candidates are individually checked against GDBrowser before being returned, so an unverified candidate is never presented as a confirmed level. DashTools is an experimental community library; its server requests run in an isolated worker with a timeout so a failed request cannot take down the main API process.


## Word dictionary and learned associations

CodeMind now includes word-level lexical memory in \`model/word_lexicon.py\`.
The training workflow builds a 50,000-word dictionary from Princeton WordNet 3.0,
including definitions, synonyms, hypernyms, hyponyms, similar words and antonyms.
Relations start with different strengths and can be adjusted using reviewed
feedback through \`WordLexicon.adjust()\`. Definitions and weighted relations are
also added to the language training curriculum.

The dictionary is separate from the byte tokenizer and does not itself provide
pretrained understanding. WordNet licensing and attribution:
https://wordnet.princeton.edu/license-and-commercial-use


## Multilingual vocabulary and automatic language tuning

The training workflow builds a vocabulary from all languages exposed by the
installed wordfreq wordlists (up to 50,000 ranked entries per language). These
are broad vocabulary lists, not literally every word ever used and not full
dictionaries with definitions. English entries are enriched with Princeton
WordNet definitions and semantic relations where available. Source and license
metadata are stored per entry; review upstream licenses before redistribution.

The hosted chat detects the language of each latest user message (including
common non-Latin scripts and several Latin-script languages) and instructs the
model to answer in that language. Detection is heuristic, so ambiguous short
messages fall back to the browser language. This changes response-language
behavior; it does not fine-tune model weights or guarantee perfect translation.
