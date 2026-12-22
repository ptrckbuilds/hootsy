"""Which chunk size finds the right passage most often?

Run: python -m scripts.chunk_experiment
Each golden question has an "evidence" phrase from the chapter. A search counts as
correct when a returned chunk contains that phrase.
"""

import sys

import numpy as np

from app import llm
from scripts.common import index, load_golden, pages_from_argv


def main():
    pages = pages_from_argv(sys.argv)
    questions, _ = load_golden()
    queries = llm.embed_queries([g["q"] for g in questions])
    print("max words | overlap | chunks | right chunk 1st | in top 4 | in top 10 | words sent")
    for max_words, overlap in [(80, 30), (140, 0), (140, 30), (250, 30)]:
        chunks, vectors = index(pages, max_words=max_words, overlap_words=overlap)
        ranks, words = [], []
        for g, query in zip(questions, queries):
            order = np.argsort(-(vectors @ query))
            texts = [chunks[i]["text"] for i in order]
            ranks.append(next((r for r, t in enumerate(texts, 1) if g["evidence"] in t), 999))
            words.append(sum(len(t.split()) for t in texts[:4]))
        n = len(questions)
        first, four, ten = (sum(r <= k for r in ranks) for k in (1, 4, 10))
        print(
            f"{max_words:9} | {overlap:7} | {len(chunks):6} | {first:12}/{n} | {four:5}/{n}"
            f" | {ten:6}/{n} | {np.mean(words):.0f}"
        )
        for g, rank in zip(questions, ranks):
            if rank > 4:
                print(f"            missed (rank {rank}): {g['q']}")


if __name__ == "__main__":
    main()
