#!/usr/bin/env python3
"""Build a multilingual CodeMind vocabulary from wordfreq plus English WordNet.

wordfreq supplies ranked vocabulary (not definitions) for its supported
languages. WordNet enriches English entries with definitions and semantic
relations. No finite public wordlist contains literally every word.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("training/data/multilingual-lexicon.jsonl"))
    parser.add_argument("--max-words-per-language", type=int, default=50000,
                        help="Maximum ranked words per supported language; use 0 for wordfreq's full returned list.")
    parser.add_argument("--include-wordnet", action="store_true", default=True)
    args = parser.parse_args()

    from wordfreq import available_languages, top_n_list
    rows = {}
    languages = sorted(available_languages())
    for language in languages:
        words = top_n_list(language, args.max_words_per_language or 50000)
        for rank, raw_word in enumerate(words, 1):
            word = raw_word.strip()
            if not word:
                continue
            key = (language, word.casefold())
            rows.setdefault(key, {
                "word": word, "language": language, "rank": rank,
                "definition": "", "pos": "unknown", "relations": [],
                "source": "wordfreq multilingual wordlist",
                "license": "CC-BY-SA-4.0"
            })

    # Add dictionary meanings and semantic edges for English where available.
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        nltk.download("wordnet", quiet=True)
        for synset in wn.all_synsets():
            for lemma in synset.lemmas():
                word = lemma.name().replace("_", " ")
                key = ("en", word.casefold())
                row = rows.setdefault(key, {
                    "word": word, "language": "en", "rank": 0,
                    "definition": "", "pos": synset.pos(), "relations": [],
                    "source": "Princeton WordNet 3.0",
                    "license": "WordNet 3.0 License"
                })
                if not row["definition"]:
                    row["definition"] = synset.definition()
                    row["pos"] = synset.pos()
                    row["source"] = "wordfreq + Princeton WordNet 3.0"
                    row["license"] = "wordfreq CC-BY-SA-4.0; WordNet 3.0 License"
                relations = {(r["word"], r["type"]): r for r in row["relations"]}
                for other in synset.lemmas():
                    target = other.name().replace("_", " ")
                    if target.casefold() != word.casefold():
                        relations[(target, "synonym")] = {"word": target, "type": "synonym", "strength": 0.90}
                for related, kind, strength in (
                    (synset.hypernyms(), "hypernym", 0.78),
                    (synset.hyponyms(), "hyponym", 0.74),
                    (synset.similar_tos(), "similar", 0.48),
                ):
                    for related_synset in related:
                        for target in related_synset.lemma_names():
                            target = target.replace("_", " ")
                            if target.casefold() != word.casefold():
                                relations[(target, kind)] = {"word": target, "type": kind, "strength": strength}
                for antonym in lemma.antonyms():
                    target = antonym.name().replace("_", " ")
                    relations[(target, "antonym")] = {"word": target, "type": "antonym", "strength": 0.62}
                row["relations"] = list(relations.values())
    except LookupError:
        print("WordNet data unavailable; continuing with multilingual vocabulary only.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for key in sorted(rows):
            handle.write(json.dumps(rows[key], ensure_ascii=False) + "\n")
    counts = {}
    for language, _ in rows:
        counts[language] = counts.get(language, 0) + 1
    print(f"Exported {len(rows):,} vocabulary entries across {len(counts)} languages.")
    print("Vocabulary source: wordfreq (ranked words, not full dictionary definitions).")
    print("English definitions/relations: Princeton WordNet 3.0.")
if __name__ == "__main__":
    main()
