import sys
import unittest

import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "training"))

from architecture import CodeMindMoE, ModelConfig, estimate_parameters
from tokenizer import CodeMindTokenizer, VOCAB_SIZE
from word_lexicon import WordLexicon
from prepare_data import validate
from train import build_token_streams, sample_batch
from profiles import PROFILES


class CodeMindModelTests(unittest.TestCase):
    def test_tokenizer_round_trip(self):
        tokenizer = CodeMindTokenizer()
        text = "Markdown **bold** and code: `x = 1` 🌱"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(VOCAB_SIZE, 259)

    def test_small_model_forward_and_backward(self):
        config = ModelConfig(vocab_size=VOCAB_SIZE, hidden_size=128, num_layers=1,
                             num_experts=2, experts_per_token=2,
                             expert_intermediate_size=128, max_seq_len=32)
        model = CodeMindMoE(config)
        tokens = torch.tensor([[257, 72, 105, 258, 256]], dtype=torch.long)
        labels = tokens.clone()
        labels[labels == 256] = -100
        output = model(tokens, labels=labels)
        self.assertTrue(torch.isfinite(output["loss"]).item())
        output["loss"].backward()
        self.assertIsNotNone(model.embedding.weight.grad)
        self.assertGreater(estimate_parameters(config), 0)

    def test_three_original_model_profiles_are_distinct(self):
        self.assertEqual(set(PROFILES), {"spark", "core", "forge"})
        sizes = [p.hidden_size * p.layers * p.expert_width for p in PROFILES.values()]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(len({p.id for p in PROFILES.values()}), 3)

    def test_packed_streams_have_train_and_validation_data(self):
        tokenizer = CodeMindTokenizer()
        pools = {
            "natural_language": ["hello world", "how are you", "good morning"],
            "general_intelligence": ["one plus one", "two plus two", "three plus three"],
            "coding": ["print(1)", "print(2)", "print(3)"],
            "geometry_dash": ["jump", "fly", "wave"],
            "safety_refusal": ["stay safe", "ask an adult", "avoid danger"],
        }
        train, validation = build_token_streams(pools, tokenizer, 8, 7)
        self.assertEqual(set(train), set(pools))
        self.assertEqual(set(validation), set(pools))
        self.assertTrue(all(len(tokens) > 1 for tokens in train.values()))
        batch = sample_batch(train, list(train), [1, 1, 1, 1, 1], 2, 8, torch.device("cpu"))
        self.assertEqual(tuple(batch.shape), (2, 8))

    def test_autoregressive_generation_appends_tokens(self):
        config = ModelConfig(vocab_size=VOCAB_SIZE, hidden_size=128, num_layers=1,
                             num_experts=2, experts_per_token=2,
                             expert_intermediate_size=128, max_seq_len=16)
        model = CodeMindMoE(config)
        prompt = torch.tensor([[257, 72, 105]], dtype=torch.long)
        generated = model.generate(prompt, max_new_tokens=3, temperature=0, eos_token_id=None)
        self.assertEqual(generated.shape, (1, 6))
        self.assertTrue(torch.equal(generated[:, :3], prompt))

    def test_sparse_connections_learn_only_masked_links(self):
        from architecture import SparseConnections
        layer = SparseConnections(width=16, fan_in=3)
        self.assertEqual(int(layer.connection_mask.sum().item()), 48)
        self.assertTrue(torch.all(layer.connection_mask.sum(dim=1) == 3).item())
        x = torch.randn(2, 4, 16, requires_grad=True)
        layer(x).sum().backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_word_lexicon_weighted_relations_learn(self):
        lexicon = WordLexicon([{"word": "apple", "definition": "a fruit", "pos": "n",
            "relations": [{"word": "fruit", "type": "hypernym", "strength": 0.78},
                          {"word": "pear", "type": "similar", "strength": 0.48}]}])
        self.assertEqual(lexicon.definition("APPLE"), "a fruit")
        self.assertEqual(lexicon.related("apple")[0]["word"], "fruit")
        before = lexicon.related("apple")[0]["strength"]
        self.assertTrue(lexicon.adjust("apple", "fruit", reward=1.0))
        self.assertGreater(lexicon.related("apple")[0]["strength"], before)

    def test_config_rejects_invalid_expert_count(self):
        config = ModelConfig(vocab_size=VOCAB_SIZE, hidden_size=128, num_layers=1,
                             num_experts=2, experts_per_token=3,
                             expert_intermediate_size=128, max_seq_len=32)
        with self.assertRaises(ValueError):
            config.validate()

    def test_starter_dataset_has_all_categories(self):
        path = ROOT / "training" / "data" / "starter.jsonl"
        count, categories, errors = validate(path)
        self.assertEqual(errors, [])
        self.assertEqual(count, 23)
        self.assertEqual(set(categories), {"natural_language", "general_intelligence", "safety_refusal", "geometry_dash"})


if __name__ == "__main__":
    unittest.main()
