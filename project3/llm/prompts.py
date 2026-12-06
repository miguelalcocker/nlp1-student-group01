"""How an MNLI pair becomes a chat prompt, and which answers stand for the three labels.

A framing fixes the instruction, how the pair is written in the user turn, and the answer string
for each label (in label order: entailment, neutral, contradiction). Demonstrations are earlier
user/assistant turns written in the same format, so the model sees exactly the answer format it is
asked for, and fine-tuning (LoRA) uses the same messages with the gold answer appended.
"""
import re

LABELS = ("entailment", "neutral", "contradiction")

FRAMINGS = {
    # the tutorial's multiple choice with letters
    "letter": dict(
        system="You are given a premise and a hypothesis. Decide whether the premise entails the hypothesis, "
               "is neutral towards it, or contradicts it. The options are: (A) entailment, (B) neutral, "
               "(C) contradiction. Just respond with the letter of the option (A/B/C).",
        user="Premise: {p}\nHypothesis: {h}\nAnswer:",
        answers=("A", "B", "C")),
    # the label name itself
    "word": dict(
        system="You are given a premise and a hypothesis. Decide whether the premise entails the hypothesis, "
               "is neutral towards it, or contradicts it. Just respond with one word: entailment, neutral or "
               "contradiction.",
        user="Premise: {p}\nHypothesis: {h}\nAnswer:",
        answers=("entailment", "neutral", "contradiction")),
    # a question in plain words, no NLI vocabulary
    "yesno": dict(
        system="Read the two sentences and answer the question. Just respond with one word: yes, maybe or no.",
        user="Sentence 1: {p}\nSentence 2: {h}\nIf sentence 1 is true, is sentence 2 also true?",
        answers=("yes", "maybe", "no")),
    # GPT-3's prompt for ANLI/RTE (Brown et al., 2020)
    "tfn": dict(
        system="Just respond with one word: True, False or Neither.",
        user="{p}\nQuestion: {h} True, False or Neither?",
        answers=("True", "Neither", "False")),
}

# Alternative wordings of the instruction, same answers and user turn (question: does the wording matter?)
INSTRUCTIONS = {
    "yesno": [
        FRAMINGS["yesno"]["system"],
        "You will see two sentences and a question about them. Answer yes if sentence 2 must be true, no if it "
        "must be false, and maybe if it could be either. Respond with one word: yes, maybe or no.",
        "You are a careful reader. Assume sentence 1 is true and decide what follows for sentence 2. "
        "Respond with exactly one word: yes, maybe or no.",
    ],
    "letter": [
        FRAMINGS["letter"]["system"],
        "Classify the relation between the premise and the hypothesis. (A) entailment: the hypothesis must be true. "
        "(B) neutral: it may or may not be true. (C) contradiction: it must be false. Respond with A, B or C only.",
        "You are an expert annotator of natural language inference. Choose (A) entailment, (B) neutral or "
        "(C) contradiction for the premise and hypothesis. Respond with the letter only.",
    ],
    "word": [
        FRAMINGS["word"]["system"],
        "Classify the relation between the premise and the hypothesis. Respond with exactly one word: "
        "entailment, neutral or contradiction.",
        "You are an expert annotator of natural language inference. Entailment: if the premise is true, the "
        "hypothesis must be true. Contradiction: if the premise is true, the hypothesis must be false. Neutral: "
        "neither. Respond with one word: entailment, neutral or contradiction.",
    ],
}


def user_turn(framing: str, premise: str, hypothesis: str) -> str:
    return FRAMINGS[framing]["user"].format(p=premise.strip(), h=hypothesis.strip())


def messages(framing: str, premise: str, hypothesis: str, demos=(), system: str | None = None) -> list[dict]:
    """demos: iterable of (premise, hypothesis, label) shown as earlier turns."""
    f = FRAMINGS[framing]
    out = [{"role": "system", "content": system or f["system"]}]
    for p, h, y in demos:
        out += [{"role": "user", "content": user_turn(framing, p, h)},
                {"role": "assistant", "content": f["answers"][y]}]
    out.append({"role": "user", "content": user_turn(framing, premise, hypothesis)})
    return out


def parse(framing: str, text: str) -> int:
    """Label of a free response: the first answer word it contains, or -1 (the tutorial's parser
    returned the first letter found anywhere, so any response with a capital A counted as A)."""
    if framing == "letter":       # standalone capital letters only, so the article "a" is not an answer
        m = re.search(r"\b([ABC])\b", text)
        return "ABC".index(m.group(1)) if m else -1
    answers = [a.lower() for a in FRAMINGS[framing]["answers"]]
    words = re.findall(r"[a-z]+", text.lower())
    for w in words:
        if w in answers:
            return answers.index(w)
    return -1
