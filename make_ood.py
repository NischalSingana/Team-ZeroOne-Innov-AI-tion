"""External out-of-distribution check: 10 BIG-Bench-Hard logic tasks (MIT licence). Evaluation only, never trained on.

python make_ood.py <folder with the BBH json files> data/eval_bbh.jsonl
"""
import json
import random
import sys

T = {"web_of_lies": "yes or no", "navigate": "yes or no", "boolean_expressions": "True or False", "object_counting": None, "multistep_arithmetic_two": None, "tracking_shuffled_objects_five_objects": "l",
     "logical_deduction_five_objects": "l", "date_understanding": "l", "temporal_sequences": "l", "penguins_in_a_table": "l"}
random.seed(1)
out = []
for t, k in T.items():
    ex = [e for e in json.load(open(f"{sys.argv[1]}/{t}.json"))["examples"] if len(e["input"]) < 1500]
    for e in random.sample(ex, 20):
        if k is None:
            h, a, ty = "Answer with just the integer.", e["target"], "integer"
        elif k == "l":
            h, a, ty = "Answer with just the letter of the correct option.", e["target"].strip("()"), "name"
        else:
            h, a, ty = f"Answer with just the word ({k}).", e["target"], "word"
        out.append(dict(id=f"bbh{len(out):04d}", family=t, split="unseen", difficulty=0, answer_type=ty, question=e["input"].strip() + "\n" + h, answer=a, solution=""))
open(sys.argv[2], "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(len(out))
