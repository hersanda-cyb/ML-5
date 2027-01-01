"""Ablasi M3: seberapa besar pengaruh pencarian semantik terhadap konteks yang dikirim ke LLM?

Membandingkan tiga cara mengambil konteks. Tidak memakai LLM, jadi tidak butuh API key.
    semantik  : MiniLM + cosine similarity (dipakai di agent)
    kata kunci: jumlah kata yang sama dengan pertanyaan
    tanpa M3  : semua dokumen dikirim utuh

Jalankan: python ablation.py
"""
import json
import re
from pathlib import Path

from retrieval import build_index, search

PAPER1, PAPER2, KLARNA = ("paper1_long_horizon_rl.txt", "paper2_agentflow.txt",
                          "report3_klarna_case_study.txt")
QUESTIONS = [
    ("How can agents learn without expert demonstrations?", PAPER1),
    ("What replaces the separately trained critic?", PAPER1),
    ("How is the update kept stable for long text outputs?", PAPER1),
    ("Which part double-checks that a step did what it was meant to do?", PAPER2),
    ("How are the components of the framework kept in sync?", PAPER2),
    ("What is wrong with hand-written prompts for agents?", PAPER2),
    ("How much money did the company save?", KLARNA),
    ("Why do most AI projects fail before launch?", KLARNA),
    ("How much faster do customers get a reply?", KLARNA),
]
TOP_K = 3


def words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def keyword_search(query, chunks):
    return sorted(chunks, key=lambda c: -len(words(query) & words(c["text"])))[:TOP_K]


def main():
    chunks, embeddings = build_index()
    methods = {
        "semantik": lambda q: search(q, chunks, embeddings, top_k=TOP_K),
        "kata kunci": lambda q: keyword_search(q, chunks),
        "tanpa M3": lambda q: chunks,
    }
    results = {}
    for name, method in methods.items():
        first = precision = size = 0
        for question, target in QUESTIONS:
            found = method(question)
            first += found[0]["doc"] == target
            precision += sum(c["doc"] == target for c in found) / len(found)
            size += sum(len(c["text"]) for c in found)
        n = len(QUESTIONS)
        results[name] = {
            "dokumen_teratas_benar": None if name == "tanpa M3" else f"{first}/{n}",
            "potongan_relevan_persen": round(100 * precision / n, 1),
            "rata_karakter_konteks": round(size / n),
        }
        print(f"{name:11s} {results[name]}")
    Path(__file__).with_name("ablation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
