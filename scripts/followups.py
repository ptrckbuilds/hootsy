"""Do follow-up questions work better when the last question is remembered?

Run: python -m scripts.followups
Each question in tests/followups.json is asked twice: with the earlier question, and without.
"""

from app import extract, rag
from scripts.common import index, load_golden


def main():
    chunks, vectors = index(extract.extract_pages("Sound.pdf"))
    questions, should_refuse = load_golden("tests/followups.json")
    print("memory | right passage found | answered | outside question refused")
    details = []
    for memory in (False, True):
        found = answered = refused = 0
        for g in questions + should_refuse:
            previous = None
            if memory:
                first = rag.answer(g["previous"], chunks, vectors)
                previous = {"question": g["previous"], "answer": first["answer"]}
            result = rag.answer(g["q"], chunks, vectors, previous)
            if g.get("refuse"):
                refused += not result["grounded"]
            else:
                found += any(g["evidence"] in s["text"] for s in result["sources"])
                answered += result["grounded"]
            details.append(f"\n{'with' if memory else 'without'} memory | {g['previous']} -> {g['q']}\n  {result['answer']}")
        n = len(questions)
        print(f"{'yes' if memory else 'no':6} | {found:16}/{n} | {answered:5}/{n} | {refused}/{len(should_refuse)}")
    print("\n".join(details))


if __name__ == "__main__":
    main()
