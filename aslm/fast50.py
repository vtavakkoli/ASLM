"""Deterministic short-answer FastEval-50, aligned with the previous lab suite."""
import random
import re


def cases():
    out = []
    rng = random.Random(16050)
    for _ in range(10):
        a,b = rng.randint(12,99),rng.randint(2,12)
        out.append(("arithmetic", f"What is {a} multiplied by {b}?", str(a*b)))
    for _ in range(10):
        a,b,c = rng.sample(range(10,100),3)
        out.append(("reasoning", f"Which is the largest integer: {a}, {b}, {c}?", str(max(a,b,c))))
    for country,city in [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Canada","Ottawa"),("Egypt","Cairo"),("Norway","Oslo"),("Spain","Madrid"),("Portugal","Lisbon"),("Greece","Athens"),("Finland","Helsinki")]:
        out.append(("knowledge",f"What is the capital of {country}?",city))
    for word in ["planet","garden","window","silver","orange","forest","pencil","bridge","winter","camera"]:
        out.append(("extraction",f"Return the first three letters of the word {word}.",word[:3]))
    for _ in range(10):
        a,b = rng.randint(1,20),rng.randint(1,20)
        out.append(("code",f"What integer does Python expression ({a} + {b}) % 7 evaluate to?",str((a+b)%7)))
    return out


def selected(limit):
    """For mini-smoke tests select across categories; keep original order for 50."""
    items = cases()
    if not 1 <= limit <= 50:
        raise ValueError("limit must be 1..50")
    return items if limit == 50 else [items[(i%5)*10+i//5] for i in range(limit)]


def correct(text, answer):
    norm = lambda x: re.sub(r"[.!?]+$", "", x.strip().lower()).strip()
    return norm(text) == norm(answer)


def options_for(category, question, answer, index):
    """Four unique choices, deliberately balanced correct-label positions."""
    rng = random.Random(16051 + index)
    if category == "arithmetic":
        n = int(answer)
        pool = [str(n+d) for d in (-10,-1,1,10,20,100) if n+d >= 0]
    elif category == "reasoning":
        pool = re.findall(r"\d+", question) + [str(int(answer)+1),str(int(answer)+2)]
    elif category == "knowledge":
        pool = ["Paris","Tokyo","Rome","Ottawa","Cairo","Oslo","Madrid","Lisbon","Athens","Helsinki"]
    elif category == "extraction":
        word = question.rstrip(".").split()[-1]
        pool = [word[1:4], word[-3:], word[:3][::-1], word[2:5], "xyz"]
    elif category == "code":
        pool = [str(n) for n in range(7)]
    else:
        raise ValueError("unrecognized category")
    distractors = list(dict.fromkeys(x for x in pool if x != answer))
    if len(distractors) < 3:
        raise ValueError("too few distractors")
    rng.shuffle(distractors)
    choices = distractors[:3]
    label = index % 4
    choices.insert(label, answer)
    return choices, label
