"""Word-level lexical memory seeded from WordNet with adjustable edge strengths."""
from __future__ import annotations
import json
from pathlib import Path

class WordLexicon:
    BASE = {"synonym": 0.90, "hypernym": 0.78, "hyponym": 0.74, "antonym": 0.62, "similar": 0.48, "related": 0.32}
    def __init__(self, records=()):
        self.entries, self.edges = {}, {}
        for record in records: self.add_record(record)
    @classmethod
    def from_jsonl(cls, path):
        with Path(path).open(encoding="utf-8") as handle:
            return cls(json.loads(line) for line in handle if line.strip())
    def add_record(self, record):
        word = str(record.get("word", "")).strip().lower()
        if not word: raise ValueError("Lexicon records need a word")
        self.entries[word] = {"definition": str(record.get("definition", "")).strip(), "pos": str(record.get("pos", "unknown"))}
        self.edges.setdefault(word, {})
        for relation in record.get("relations", []):
            target, kind = str(relation.get("word", "")).strip().lower(), str(relation.get("type", "related")).lower()
            if target and target != word:
                strength = float(relation.get("strength", self.BASE.get(kind, 0.3)))
                self.edges[word][target] = {"type": kind, "strength": max(0.0, min(1.0, strength))}
    def related(self, word, limit=10):
        found = [{"word": target, **edge} for target, edge in self.edges.get(word.strip().lower(), {}).items()]
        return sorted(found, key=lambda item: item["strength"], reverse=True)[:max(0, limit)]
    def definition(self, word):
        return self.entries.get(word.strip().lower(), {}).get("definition", "")
    def adjust(self, word, related_word, reward, rate=0.05):
        edge = self.edges.get(word.strip().lower(), {}).get(related_word.strip().lower())
        if edge is None: return False
        reward = max(-1.0, min(1.0, float(reward)))
        edge["strength"] = max(0.0, min(1.0, edge["strength"] + rate * reward))
        return True
    def save_jsonl(self, path):
        output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for word in sorted(self.entries):
                relations = [{"word": target, "type": edge["type"], "strength": edge["strength"]} for target, edge in sorted(self.edges.get(word, {}).items())]
                handle.write(json.dumps({"word": word, **self.entries[word], "relations": relations}, ensure_ascii=False) + "\n")
