"""The questions that turn the puzzle model into a checker of its own solutions. Shared by training and inference."""
import hashlib

CHECK_SYSTEM = "You check solutions to logic and aptitude puzzles. A solution can look convincing and still contain a false step."


def check_messages(question, solution):
    return [{"role": "system", "content": CHECK_SYSTEM},
            {"role": "user", "content": f"PUZZLE\n{question.strip()}\n\nSOLUTION\n{solution.strip()}\n\nIs the final answer of this solution right? Reply with yes or no."}]


def check_prompt(tok, question, solution):
    return tok.apply_chat_template(check_messages(question, solution), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def versus_prompt(tok, question, solution, other):
    """Two solutions with different answers, side by side."""
    return tok.apply_chat_template([{"role": "system", "content": CHECK_SYSTEM},
                                    {"role": "user", "content": f"PUZZLE\n{question.strip()}\n\nSOLUTION A\n{solution.strip()}\n\nSOLUTION B\n{other.strip()}\n\n"
                                     "The two solutions end with different answers. Is the final answer of solution A right? Reply with yes or no."}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def set_aside(puzzle_id, share):
    """True for a fixed share of the practice puzzles. The solver never trains on them; the checker trains only on them. Otherwise the
    checker would learn to recognise solutions that the solver has seen in training, which does not help with new puzzles."""
    return int(hashlib.md5(puzzle_id.encode()).hexdigest(), 16) % 1000 < 1000 * share
