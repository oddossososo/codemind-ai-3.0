# CodeMind Developer API

Base URL: `https://codemind-ai-api.codemind-ai.workers.dev`

## Model selection

Choose one of the original CodeMind profiles:

| Model ID | Profile | Description |
|---|---|---|
| `codemind-spark` | Spark | Smallest |
| `codemind-core` | Core | Balanced |
| `codemind-forge` | Forge | Largest |

`GET /v1/models` returns model metadata and whether each trained checkpoint is available.

## Chat completions

`POST /v1/chat/completions`

Headers:

- `Authorization: Bearer cm_live_YOUR_KEY`
- `Content-Type: application/json`

Example:

```json
{
  "model": "codemind-core",
  "messages": [
    { "role": "user", "content": "Explain recursion." }
  ]
}
```

The API validates the developer key, forwards the selected model to the Cloudflare inference container, and returns an OpenAI-style chat completion.

## Website chat

The CodeMind website uses `POST /web/chat/completions`. It does not expose a developer key in browser JavaScript. The Worker accepts only the configured CodeMind website origins and applies a per-IP rate limit before forwarding requests to the same inference container.

If the selected checkpoint is missing, the website currently falls back to the small browser-based CodeMind prototype. No trained model weights are downloaded to the visitor's device.

## Inference deployment

The original PyTorch inference server and Cloudflare Container configuration are in:

- `Dockerfile.inference`
- `cloudflare/inference/server.py`
- `cloudflare/inference/README.md`
- `cloudflare/worker.js`
- `wrangler.toml`

The container expects checkpoints at `/models/spark/final.pt`, `/models/core/final.pt`, and `/models/forge/final.pt`. These files must be produced by the matching CodeMind training profile and placed in the container's model directory. The architecture profiles alone are not trained weights.

Cloudflare Containers require the Workers Paid plan and incur usage-based charges. Check the account's plan and the current Cloudflare pricing before deploying the container.

## Key administration

The owner admin key is separate from project keys. Keep it private and use it only from a trusted terminal or backend.

Create a project key:

```bash
curl -X POST "https://codemind-ai-api.codemind-ai.workers.dev/admin/keys" \
  -H "Authorization: Bearer $CODEMIND_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name":"my-project"}'
```

The response includes a `cm_live_` key exactly once. Store it securely; only its SHA-256 hash and a short prefix are saved in D1.

Revoke a project key:

```bash
curl -X POST "https://codemind-ai-api.codemind-ai.workers.dev/admin/keys/revoke" \
  -H "Authorization: Bearer $CODEMIND_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"id":"KEY_ID_FROM_CREATE_RESPONSE"}'
```

## Security notes

- D1 stores hashes, not raw project API keys.
- Project keys can be revoked.
- Never expose project keys or the owner admin key in client-side code.
- The owner admin key can create and revoke project keys.
- Usage counts and last-used timestamps are recorded.
