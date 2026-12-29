"""Surface augmentation of the provided training puzzles: new names and new wording, same logic and answer."""
import random
import re
from .common import MALE, FEMALE

KM = "Aarav Aditya Arjun Dev Farhan Gaurav Harsh Imran Ishaan Kabir Karthik Manav Nikhil Omkar Pranav Rahul Ravi Rohan Siddharth Suresh Tarun Varun Vikram Yash".split()
KF = "Aditi Ananya Asha Bhavna Diya Divya Gauri Harini Isha Kavya Lakshmi Leela Meera Nisha Pooja Priya Riya Shreya Sneha Swati Tanvi Zoya".split()
RE_NAME = re.compile(r"\b(" + "|".join(KM + KF) + r")\b")
SWAP = [(r"sits immediately to the left of", ["is directly to the left of", "has the seat just left of"]), (r"sits immediately to the right of", ["is directly to the right of", "has the seat just right of"]),
        (r"is an immediate neighbour of", ["sits right beside", "is adjacent to"]), (r"sit next to each other", ["are neighbours", "occupy adjacent seats"]),
        (r"Exactly (\w+) people sit between", [r"There are \1 people seated between"]), (r"are sitting in a row", ["are seated in a line", "sit side by side in a row"]),
        (r"is on the day immediately before", ["is exactly one day before", "takes place the day before"]), (r"is on the day immediately after", ["is exactly one day after", "takes place the day after"]),
        (r"is on an earlier day than", ["takes place earlier in the week than", "comes before"]), (r"are on consecutive days", ["are on back-to-back days"]),
        (r"starts from home and walks", ["leaves home and goes"]), (r"turns left and walks", ["takes a left and covers", "makes a left turn and goes"]), (r"turns right and walks", ["takes a right and covers", "makes a right turn and goes"]),
        (r"What is the straight-line distance", ["What is the shortest distance"]), (r"Pointing to a", ["Showing a", "Looking at a"]),
        (r"Complete the number series:", ["Continue this series:", "Work out the next number:"]), (r"What number should replace the question mark:", ["Which number fits in place of '?':"]),
        (r"In a certain code language,", ["In a secret language,"]), (r"A wall clock is set to the correct time at", ["A clock is set right at"])]


def augment(r):
    r = dict(r)
    if random.random() < .75:
        f = sorted(set(RE_NAME.findall(r["question"])))
        m, w = random.sample(MALE, len(MALE)), random.sample(FEMALE, len(FEMALE))
        mp = {n: (m if n in KM else w).pop() for n in f}
        if mp:
            for k in ("question", "solution", "answer"):
                r[k] = RE_NAME.sub(lambda x: mp.get(x.group(), x.group()), r[k])
    for a, b in SWAP:
        if random.random() < .45:
            r["question"] = re.sub(a, random.choice(b), r["question"])
    return r
