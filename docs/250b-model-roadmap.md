# CodeMind 250B Model Roadmap

## Target

CodeMind's future large-model target is **250 billion total parameters (250B)** using a sparse Mixture-of-Experts (MoE) transformer.

This is an architecture target, not a trained or downloadable model. The current deployed chat model remains the small browser model documented in the README until a real 250B checkpoint and inference service exist.

## Proposed parameter budget

A starting design to evaluate:

| Component | Approximate parameters |
|---|---:|
| Shared transformer trunk, embeddings, output and shared layers | 10B |
| 64 routed experts × 3.75B each | 240B |
| Routing and auxiliary components | Included in the 250B budget |
| **Total target** | **250B** |

Use top-2 expert routing as the initial experiment. With 64 experts, only two routed experts are selected per token, alongside the shared trunk. The approximate active count is therefore much smaller than 250B; exact active parameters depend on the final layer layout.

These figures are a design proposal, not measured model specifications. The final budget must be verified from the implemented tensor shapes.

## Build stages

1. **Specification:** finalize tokenizer, context length, layer count, hidden size, expert layout, attention design, and parameter-count calculator.
2. **Small-scale prototype:** implement the architecture at a size that can be tested affordably; verify forward pass, routing, loss, checkpoint save/load, and deterministic parameter counting.
3. **Distributed training:** add multi-GPU/multi-node training, sharded optimizer states, checkpoint resume, monitoring, and fault recovery.
4. **Evaluation:** test coding, reasoning, instruction following, factuality, safety, and throughput against fixed benchmarks.
5. **Serving:** deploy quantized/sharded inference on suitable accelerator infrastructure and connect it to CodeMind through a backend API.

## Requirements and constraints

- A 250B model cannot run inside GitHub Pages or a normal browser tab.
- Training requires a large accelerator cluster, high-bandwidth networking, substantial storage, curated data, and significant operating budget.
- Inference also requires accelerator infrastructure; quantization and MoE sparsity reduce costs but do not make it lightweight.
- Do not label CodeMind as 250B, claim it is trained, or route user traffic to it until a real checkpoint is trained, parameter-counted, evaluated, and deployed.
- Keep the existing browser model as the working fallback while the large-model project is developed.

## Acceptance criteria

- A script reports the exact total and active parameter counts from the implemented model.
- Unit tests cover expert routing and checkpoint round trips.
- A reproducible training configuration and dataset provenance are recorded.
- Benchmark results and deployment health checks pass before the model is marked production-ready.
