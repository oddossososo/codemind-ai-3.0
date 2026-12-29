#!/usr/bin/env python3
"""Export a compact WordNet 3.0 word dictionary to CodeMind JSONL."""
import argparse, json
from pathlib import Path
import nltk
from nltk.corpus import wordnet as wn
STRENGTH = {"synonym": 0.90, "hypernym": 0.78, "hyponym": 0.74, "antonym": 0.62, "similar": 0.48}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("training/data/wordnet.jsonl"))
    parser.add_argument("--max-words", type=int, default=50000)
    args = parser.parse_args()
    nltk.download("wordnet", quiet=True)
    rows = {}
    for synset in wn.all_synsets():
        for lemma in synset.lemmas():
            word = lemma.name().replace("_", " ").lower()
            if not word or len(word) > 64: continue
            row = rows.setdefault(word, {"word": word, "definition": synset.definition(), "pos": synset.pos(), "relations": {}})
            rels = row["relations"]
            for other in synset.lemmas():
                target = other.name().replace("_", " ").lower()
                if target != word: rels[(target, "synonym")] = STRENGTH["synonym"]
            for related_synsets, kind in ((synset.hypernyms(), "hypernym"), (synset.hyponyms(), "hyponym"), (synset.similar_tos(), "similar")):
                for related_synset in related_synsets:
                    for name in related_synset.lemma_names():
                        target = name.replace("_", " ").lower()
                        if target != word: rels[(target, kind)] = STRENGTH[kind]
            for antonym in lemma.antonyms():
                target = antonym.name().replace("_", " ").lower()
                if target != word: rels[(target, "antonym")] = STRENGTH["antonym"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for word in sorted(rows)[:args.max_words]:
            row = rows[word]
            row["relations"] = [{"word": target, "type": kind, "strength": strength} for (target, kind), strength in sorted(row["relations"].items())]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Exported {min(len(rows), args.max_words):,} words to {args.output}")
    print("Source: Princeton WordNet 3.0; review its license before redistribution.")
if __name__ == "__main__": main()
