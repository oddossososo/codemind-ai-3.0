# CodeMind Developer API

Base URL: `https://codemind-ai-api.codemind-ai.workers.dev`

The API uses bearer tokens. Never put a private API key in browser JavaScript, a mobile app bundle, or a public Git repository. Call CodeMind from your own backend and keep the key in an environment secret.

## Available endpoints

### List models

`GET /v1/models`

Returns Spark, Core, and Forge profile metadata. This endpoint is public.

### Chat completions

`POST /v1/chat/completions`

Headers:

- `Authorization: Bearer cm_live_YOUR_KEY`
- `Content-Type: application/json`

Request:

```json
{
  "model": "codemind-spark",
  "messages": [
    { "role": "user", "content": "Explain recursion." }
  ]
}
```

This route uses an OpenAI-style messages shape. It currently returns
`503 MODEL_WEIGHTS_NOT_DEPLOYED` until the original CodeMind checkpoints are
deployed to a compatible inference runtime. API key authentication and
accounting are active; text generation is not yet active.

## Key administration

The owner admin key is separate from project keys. Keep it private and use it
only from a trusted terminal or backend.

Create a project key:

```bash
curl -X POST "https://codemind-ai-api.codemind-ai.workers.dev/admin/keys" \
  -H "Authorization: Bearer $CODEMIND_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name":"my-project"}'
```

The response includes a `cm_live_` key exactly once. Store it securely; only
its SHA-256 hash and a short prefix are saved in D1.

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
- Do not expose keys in client-side code.
- The owner admin key can create and revoke project keys; treat it like a password.
- Usage counts and last-used timestamps are recorded.
- Generation remains unavailable until checkpoints and an inference runtime are deployed.
