# CodeMind AI

A coding-focused AI workspace with no-key, on-device chat.

## AI chat — no account or API key

CodeMind uses WebLLM to run **Qwen3.5 4B** directly in the browser with WebGPU:

- Tries **Qwen3.5 4B** first for stronger reasoning and general coding help.
- Automatically falls back to **Qwen3 1.7B**, then **Qwen3 0.6B**, if the device cannot load the larger model.
- Downloads model files from a public model host and lets the browser cache them for later sessions.
- Ordinary chat inference runs locally; prompts are processed on the device and do not require a hosted AI account or API key.

The first model load can take a while and downloads several gigabytes for the main model. A compatible WebGPU browser and enough available graphics memory are required. If the main model cannot load, CodeMind tries smaller models automatically. Local models are still less capable than the largest hosted frontier models, and answer quality and speed depend on the device. Check important code and facts.

## Features

- Chat history stored in the browser
- Coding help for planning, debugging, refactoring, and explaining code
- Optional public web search through the separately hosted backend
- Geometry Dash lookup endpoints through the community GDBrowser API
- Optional GitHub App workflows and server-backed features
- Live room, guest inbox, and essay tools in the optional backend

## Run locally

For local AI chat, serve index.html, app.js, and styles.css from any static web server. No .env file, AI key, or account is required.

To run the optional Node.js backend:

    npm install
    npm start

Then open http://localhost:3000. The backend's optional integrations may require their own configuration; they are not needed for local AI chat.

## Configuration

The included .env.example only contains the optional server port. Do not add or publish private keys in frontend code.

## Deployment and privacy

- GitHub Pages can host the frontend and local AI chat.
- Model files are fetched from the public model host; once loaded, inference runs locally in the browser.
- If you ask for live web search, the search query is sent to the optional backend and its public search providers.
- Browser chat history is stored in localStorage; it is not cloud-synced or encrypted.
- Authenticated GitHub commits and other server-backed features still require a separately configured backend.
- Never commit API keys, private keys, passwords, or private user data.

## License

BSD 3-Clause. See LICENSE.

## Future large-model target

The planned large-model target is **250B total parameters**, using a sparse Mixture-of-Experts (MoE) design. This is a roadmap only: CodeMind does **not** currently contain or run a trained 250B model. The current browser chat model remains Qwen3.5 4B with smaller automatic fallbacks. See [the 250B model roadmap](docs/250b-model-roadmap.md) for the proposed architecture and build stages.
