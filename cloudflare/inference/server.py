#!/usr/bin/env python3
"""CodeMind original-model inference server for Cloudflare Containers.

Weights are mounted at /models/<profile>/final.pt. No browser downloads and
no third-party hosted language model are used.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

import torch

sys.path.insert(0, "/app/model")
from architecture import CodeMindMoE, ModelConfig
from tokenizer import CodeMindTokenizer, VOCAB_SIZE

MODEL_DIR = Path(os.environ.get("CODEMIND_MODEL_DIR", "/models"))
PROFILES = {
    "codemind-spark": {"hidden_size": 128, "num_layers": 2, "num_experts": 4, "experts_per_token": 2, "expert_intermediate_size": 256, "max_seq_len": 256},
    "codemind-core": {"hidden_size": 192, "num_layers": 4, "num_experts": 4, "experts_per_token": 2, "expert_intermediate_size": 384, "max_seq_len": 256},
    "codemind-forge": {"hidden_size": 256, "num_layers": 6, "num_experts": 8, "experts_per_token": 2, "expert_intermediate_size": 512, "max_seq_len": 256},
}
NAMES = {"codemind-spark": "CodeMind Spark", "codemind-core": "CodeMind Core", "codemind-forge": "CodeMind Forge"}
_loaded: dict[str, tuple[CodeMindMoE, CodeMindTokenizer]] = {}
_lock = threading.Lock()


def checkpoint_path(model_id: str) -> Path:
    profile = model_id.removeprefix("codemind-")
    return MODEL_DIR / profile / "final.pt"


def load_model(model_id: str):
    if model_id not in PROFILES:
        raise ValueError("Unknown CodeMind model.")
    if model_id in _loaded:
        return _loaded[model_id]
    with _lock:
        if model_id in _loaded:
            return _loaded[model_id]
        path = checkpoint_path(model_id)
        if not path.is_file():
            raise FileNotFoundError(f"Trained weights are not installed for {model_id}.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config_data = checkpoint.get("config") or {}
        expected = PROFILES[model_id]
        for key, value in expected.items():
            if key in config_data and config_data[key] != value:
                raise ValueError(f"Checkpoint configuration mismatch for {model_id}: {key}.")
        config = ModelConfig(vocab_size=VOCAB_SIZE, **expected)
        model = CodeMindMoE(config)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        _loaded[model_id] = (model, CodeMindTokenizer())
        return _loaded[model_id]


def model_status():
    return [
        {"id": model_id, "name": NAMES[model_id], "checkpointAvailable": checkpoint_path(model_id).is_file()}
        for model_id in PROFILES
    ]


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ok": True, "service": "CodeMind original inference", "models": model_status()})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": model_status()})
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 32000:
                self.send_json(413, {"error": "Request body must be between 1 and 32000 bytes."})
                return
            body = json.loads(self.rfile.read(length))
            model_id = str(body.get("model", "codemind-spark"))
            model, tokenizer = load_model(model_id)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self.send_json(400, {"error": "Provide chat messages."})
                return
            prompt = "\n".join(f"{str(m.get('role', 'user')).upper()}: {str(m.get('content', ''))[:6000]}" for m in messages[-10:])
            prompt += "\nASSISTANT:"
            config = model.config
            ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
            ids = ids[-max(4, config.max_seq_len - 128):]
            input_ids = torch.tensor([ids], dtype=torch.long)
            max_tokens = min(128, max(1, config.max_seq_len - len(ids)))
            generated = model.generate(input_ids, max_new_tokens=max_tokens, temperature=0.7, top_k=40, eos_token_id=258)
            answer = tokenizer.decode(generated[0, len(ids):].tolist()).strip()
            if not answer:
                answer = "I couldn't generate a response from this checkpoint."
            self.send_json(200, {
                "id": "cm-" + os.urandom(8).hex(),
                "object": "chat.completion",
                "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]
            })
        except FileNotFoundError as exc:
            self.send_json(503, {"error": {"message": str(exc), "code": "MODEL_WEIGHTS_NOT_DEPLOYED"}})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            self.send_json(500, {"error": {"message": "Inference failed.", "detail": str(exc)[:300]}})

    def log_message(self, *_args):
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
