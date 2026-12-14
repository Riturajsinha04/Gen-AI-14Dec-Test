import json
from rag import answer

QUESTIONS = [
    "According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?",
    "In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?",
    "How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?",
    "What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?",
    "Which political coalition won the 2024 Indian General Election?",
]


def main() -> None:
    results = []
    txt_lines = []

    for idx, question in enumerate(QUESTIONS, start=1):
        result = answer(question)
        entry = {
            "id": f"Q{idx}",
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        }
        results.append(entry)

        block = (
            f"Q{idx}: {question}\n"
            f"Answer: {result['answer']}\n"
            f"Sources: {result['sources']}\n"
            + "-" * 72
        )
        print(block)
        txt_lines.append(block)

    with open("assessment_output.json", "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2, ensure_ascii=False)

    with open("assessment_output.txt", "w", encoding="utf-8") as tf:
        tf.write("\n".join(txt_lines) + "\n")

    print("Saved assessment_output.json and assessment_output.txt")


if __name__ == "__main__":
    main()
