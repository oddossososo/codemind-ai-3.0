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


### 250B architecture implementation

A PyTorch sparse-MoE decoder definition now lives in `model/architecture.py`. Its default configuration calculates to **250,001,887,232 parameters (250.0019B)**, with 64 experts and top-2 routing. This is an architecture implementation only: there are no trained 250B weights, and the browser app does not use this model yet. A reduced configuration should be used for functional tests; the full configuration requires distributed accelerator infrastructure and must not be instantiated on an ordinary computer.


### Training curriculum

The initial training mix is configured in `training/curriculum.json`:

- Natural language: weight 50
- General intelligence (including coding, maths, science and reasoning): weight 30
- Safety and appropriate refusals: weight 10
- Geometry Dash knowledge: weight 20

These are **sampling weights**, not percentages; they total 110 and are normalized by the future data loader. The curriculum defines pretraining, supervised fine-tuning, reasoning/tool-use training, safety fine-tuning, preference optimization, and held-out evaluation. This configuration does not start training or provide datasets/weights. Training requires licensed data and distributed accelerator infrastructure.


## Original CodeMind model (prototype)

The repository includes an original small-model architecture and a CodeMind-owned UTF-8 byte tokenizer. The prototype trainer no longer imports Qwen or a Hugging Face tokenizer. It can create CodeMind checkpoints from a reviewed dataset. **No trained CodeMind checkpoint or training dataset is currently included, and the website still uses its temporary Qwen browser model until an original checkpoint and a compatible browser inference runtime are built and tested.** Do not describe the original model as trained or deployed yet.

The repository now includes:
- `training/prepare_data.py`: checks JSONL records, category names, non-empty text, and source/license provenance.
- `model/tokenizer.py`: CodeMind's own fixed-vocabulary UTF-8 byte tokenizer (259 token IDs), with no dependency on a third-party model tokenizer.
- `training/train.py`: a small-scale PyTorch trainer using the CodeMind tokenizer, four curriculum sampling weights, AdamW, gradient clipping, periodic checkpoints, and optional PyTorch DistributedDataParallel.
- `training/requirements.txt`: optional training dependencies.

### Prepare data

Create your own licensed and reviewed `training-data.jsonl`. Each line must be a JSON object with these fields:

```json
{"text":"An example training passage or instruction-response sample.","category":"natural_language","source":"Dataset name and version","license":"License identifier and permitted use"}
```

Use one of these category values: `natural_language`, `general_intelligence`, `safety_refusal`, or `geometry_dash`. Include records for all four categories. Do not put private data, credentials, or material you do not have permission to use in the dataset.

Install dependencies and validate the data:

```bash
python -m pip install -r training/requirements.txt
python training/prepare_data.py training-data.jsonl
```

### Run a small prototype

```bash
python training/train.py --data training-data.jsonl --steps 1000 --output checkpoints/codemind-small
```

For a multi-process run on a compatible multi-GPU machine, use `torchrun --nproc_per_node=NUMBER training/train.py ...`. Start with a reduced configuration and a small, reviewed dataset. Checkpoints are written to the output directory.

**Important limits:** this is a prototype trainer, not a production 250B training system. The current model code has no expert-parallel sharding, memory-efficient distributed optimizer, production data streaming, or large-scale checkpoint orchestration. The script intentionally rejects larger prototype configurations. It does not download datasets, create model weights automatically, or launch training by itself. A real 250B run needs a separately engineered distributed MoE implementation, licensed datasets, and substantial accelerator infrastructure. The browser app continues to use its existing Qwen model until a trained model is safely evaluated and deployed.
