# CodeMind AI

A coding-focused AI workspace with a Cloudflare-hosted website and chat inference, plus a separate original-model training experiment.

## Cloudflare deployment

- **Website:** Cloudflare Pages project `codemind-ai`.
- **Chat API:** Cloudflare Worker `codemind-ai-api`.
- **Inference runtime:** Original CodeMind PyTorch inference server in a Cloudflare Container.
- **Model storage:** Server-side files under `/models/<profile>/final.pt`; they are never sent to the browser.
- **Frontend client:** `hosted-model.js`, which sends the selected profile and prompt to the Cloudflare Worker. If the inference service or checkpoint is unavailable, it falls back to the lightweight browser prototype.

The website model picker offers Spark, Core, and Forge. These are architecture/training profiles, not pretrained models. Real profile switching becomes active only when matching checkpoints are available to the container.

Cloudflare Containers require the Workers Paid plan and have usage-based compute, memory, disk, and network charges. The Container and Worker configuration is prepared in `wrangler.toml`; a Wrangler deployment and trained checkpoint placement are still required before server-side generation is live.

Cloudflare Pages is currently deployed by Direct Upload. GitHub remains the source repository. New commits do not automatically update the Pages site until the Pages deployment is run.

## GitHub Actions training

The **Train original CodeMind model** workflow runs:
- On pushes affecting `model/`, `training/`, `tests/`, or its workflow.
- Weekly on Monday.
- Manually through GitHub Actions.

It validates the reviewed starter and coding curricula, runs the model/tokenizer tests, and trains CodeMind's original approximately 985,088-parameter sparse-MoE prototype (128 hidden size, 2 layers, 4 experts, 200 steps by default). The sampling mix is 30% conversation, 25% general reasoning, 25% coding, 10% Geometry Dash, and 10% safety. It uploads a checkpoint artifact for 30 days.

This is a training-pipeline proof, not a production-scale model. The checkpoint is **not** connected to live chat yet. Live chat currently uses CodeMind's separate browser-based rules-and-retrieval prototype; it does not load this neural-network checkpoint. Scorer-approved examples can be exported from the browser and included in the next original-model training run.

See [the original training guide](training/ORIGINAL_TRAINING.md).

## Retired backend

The legacy Render/Express backend has been removed from this repository. There is no Render deployment, server process, server URL, or backend API key requirement.

The static website uses Cloudflare Pages. Chat inference and web search use the Cloudflare Worker configured in `cloudflare/worker.js` and `wrangler.toml`. The following legacy server features are retired and are not available in the static app: Agent Mode, GitHub OAuth/repository editing, shared live chat, image generation, and server-backed scoring. Browser-local chat history, project notes, the test lab, and scorer-example export remain local features.

The original CodeMind training workflow continues to run through GitHub Actions; it does not require the removed Node server.

## Separate Stage 1 LoRA experiment

The [Stage 1 LoRA guide](training/STAGE1_LORA.md) documents an optional Qwen-based data-pipeline experiment. That adapter is not original CodeMind and is not used by the original training workflow.

## Data and safety

Use reviewed, licensed datasets with source and license metadata. Keep held-out evaluation data separate. Never commit credentials, private personal data, model weights, or large datasets to the source repository.


## Original model family

CodeMind has three independently trainable architecture profiles: **Spark**
(128 hidden, 2 layers, 4 experts), **Core** (192 hidden, 4 layers, 4 experts),
and **Forge** (256 hidden, 6 layers, 8 experts). They are original model
configurations, not pretrained foundation models. The Cloudflare Worker exposes
their registry at `/models`; model checkpoints and live neural inference are
not yet deployed. The website's current chat remains a separate local
rules-and-retrieval prototype.


## Developer API

See [API.md](API.md) for the CodeMind REST API, bearer-key authentication,
project-key creation and revocation, and request examples. API key storage uses
Cloudflare D1. The API currently authenticates and records key usage, but chat
generation remains unavailable until original model checkpoints are deployed
to an inference runtime.
