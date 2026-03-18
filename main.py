"""
Run the agent on every question from sample_question.txt and save Q&A to tested_answer.txt.
"""
import os
import re

from dotenv import load_dotenv
load_dotenv()


def load_questions(path: str) -> list[tuple[int, str]]:
    """Load numbered questions from a text file. Returns [(number, question_text), ...]."""
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Skip section headers (no leading digit)
            m = re.match(r"^(\d+)\.\s*(.+)$", line)
            if m:
                num = int(m.group(1))
                q = m.group(2).strip()
                if q:
                    questions.append((num, q))
    return questions


def run_agent(query: str) -> str:
    """Run the agent for one query and return the final answer."""
    try:
        from agent.state import initial_state
        from agent.graph import app
    except ImportError:
        return "[Agent not available]"
    try:
        state = app.invoke(initial_state(query))
        return (state.get("answer") or "").strip() or "[No answer]"
    except Exception as e:
        return f"[Error: {e}]"


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    questions_path = os.path.join(root, "sample_question.txt")
    output_path = os.path.join(root, "tested_answer.txt")

    questions = load_questions(questions_path)
    if not questions:
        print("No questions found in", questions_path)
        return

    print(f"Running agent on {len(questions)} questions from {questions_path} ...")
    results = []
    for i, (num, q) in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] Q{num}: {q[:50]}...")
        answer = run_agent(q)
        results.append((num, q, answer))

    lines = []
    for num, q, answer in results:
        lines.append(f"Question {num}: {q}")
        lines.append(f"Answer: {answer}")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).strip() + "\n")

    print(f"Saved {len(results)} Q&A pairs to {output_path}")


if __name__ == "__main__":
    main()
