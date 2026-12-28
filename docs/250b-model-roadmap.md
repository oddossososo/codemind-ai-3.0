# CodeMind 250B Model Roadmap

## Target

CodeMind's future large-model target is **250 billion total parameters (250B)** using a sparse Mixture-of-Experts (MoE) transformer.

This is an architecture target, not a trained or downloadable model. The current deployed chat model remains the small browser model documented in the README until a real 250B checkpoint and inference service exist.

## Proposed parameter budget

The first implementation is in `model/architecture.py`. Its default configuration uses a 65,536-token vocabulary, width 4,096, 48 decoder layers, 64 experts per layer, top-2 routing, and expert intermediate width 6,530. It ties the output projection to the token embedding.

The implementation's parameter estimator reports **250,001,887,232 parameters (250.0019B)** for that configuration, including attention, routers, experts, embeddings, and normalization scales. This is a calculated architecture count, not a trained checkpoint. Only two experts are selected per token in each MoE layer, alongside the shared attention and embedding pathways.

## Build stages

1. **Specification:** refine tokenizer, context length, layer count, hidden size, expert layout, attention design, and parameter-count calculator.
2. **Small-scale prototype:** test the implementation with reduced dimensions; verify forward pass, routing, loss, checkpoint save/load, and deterministic parameter counting.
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
