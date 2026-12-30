# CodeMind Cloudflare inference

This is the original CodeMind PyTorch inference service. It runs inside a Cloudflare
Container; visitors call the API Worker and never download model weights.

## Model files

Place each trained checkpoint at:

- `/models/spark/final.pt`
- `/models/core/final.pt`
- `/models/forge/final.pt`

The checkpoint must be produced by this repository's `training/train.py` using the
matching profile. Architecture profiles are not trained models: missing files are
reported as `MODEL_WEIGHTS_NOT_DEPLOYED`.

The container reads files from `CODEMIND_MODEL_DIR` (default `/models`). Mount an
R2 bucket at that path using a supported FUSE adapter, or stage the selected
checkpoint into the container's model directory during image build. Do not put
large checkpoints in the browser bundle.

## Deploy

Cloudflare Containers require the Workers Paid plan. Deploy with Wrangler from the
repository root after Docker is available:

```sh
npx wrangler deploy
```

The Wrangler config provisions a 2-vCPU / 6-GiB / 12-GB instance with one maximum
instance. Adjust the instance allocation only after checking the account's limits
and costs. Container requests incur Workers, Durable Objects, CPU, memory, disk,
and network usage.

## API

The API Worker authenticates developer keys, validates the selected model ID, and
forwards authenticated `POST /v1/chat/completions` requests to this container.
The container also exposes `GET /health` and `GET /v1/models` internally.

## Important status

The container source and routing configuration are a deployable foundation, not
proof that inference is live. The three training artifacts must exist and be
placed in `/models`, and the Worker/container deployment must complete before
the API can generate answers.
