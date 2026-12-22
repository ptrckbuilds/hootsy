"""Full test, chat model included.

Run: python -m scripts.evaluate                       (golden questions)
     python -m scripts.evaluate tests/unseen.json     (questions never used for tuning)
"""

import sys

from app import extract, images, rag
from scripts.common import index, load_golden


def main():
    chunks, vectors = index(extract.extract_pages("Sound.pdf"))
    items = images.load_images()
    questions, should_refuse = load_golden(*sys.argv[1:2])
    found = answered = right_image = refused = 0

    for g in questions:
        result = rag.answer(g["q"], chunks, vectors)
        image = images.pick_image(g["q"], result["answer"], items) if result["grounded"] else None
        image_id = image["id"] if image else None
        has_evidence = any(g["evidence"] in s["text"] for s in result["sources"])
        image_ok = image_id in g["images"]
        found += has_evidence
        answered += result["grounded"]
        right_image += image_ok
        flags = [name for name, ok in [("ANSWER", result["grounded"]), ("SOURCE", has_evidence), ("IMAGE", image_ok)] if not ok]
        print(f"\n{'CHECK ' + ','.join(flags) if flags else 'OK'} | {g['q']}")
        print(f"  score {result['top_score']:.2f}, image {image_id} {image['score'] if image else ''}")
        print("  " + result["answer"].replace("\n", " "))

    for g in should_refuse:
        result = rag.answer(g["q"], chunks, vectors)
        refused += not result["grounded"]
        print(f"\n{'CHECK REFUSAL' if result['grounded'] else 'OK refused'} | {g['q']}")
        print(f"  score {result['top_score']:.2f}: {result['answer'][:300]}")

    n = len(questions)
    print(f"\nRight passage retrieved : {found}/{n}")
    print(f"Chapter question answered: {answered}/{n}")
    print(f"Image choice correct     : {right_image}/{n}")
    print(f"Outside question refused : {refused}/{len(should_refuse)}")


if __name__ == "__main__":
    main()
