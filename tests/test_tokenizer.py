import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from tokenizer import CodeMindTokenizer, VOCAB_SIZE, PAD_ID, BOS_ID, EOS_ID


class CodeMindTokenizerTests(unittest.TestCase):
    def test_special_ids_and_vocab(self):
        self.assertEqual(VOCAB_SIZE, 259)
        self.assertEqual((PAD_ID, BOS_ID, EOS_ID), (256, 257, 258))

    def test_utf8_round_trip(self):
        tokenizer = CodeMindTokenizer()
        text = "CodeMind AI — hello 🌏"
        ids = tokenizer.encode(text)
        self.assertEqual(ids[0], BOS_ID)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertEqual(tokenizer.decode(ids), text)

    def test_save_and_load(self):
        tokenizer = CodeMindTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            tokenizer.save_pretrained(directory)
            loaded = CodeMindTokenizer.from_pretrained(directory)
            self.assertEqual(loaded.decode(loaded.encode("test")), "test")


if __name__ == "__main__":
    unittest.main()
