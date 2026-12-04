"""Select a checkpoint from the conversation alone, before generation."""

import re


CHOICES = re.compile(r"(?:^|\s)\(?([a-d])[.):]\s+", re.I)
CODE = re.compile(
    r"```(?:python|javascript|java|cpp|sql)\b|^\s*def \w+\(|"
    r"\b(?:write|implement|debug|complete|fix)\b.{0,45}\b(?:function|algorithm|query)\b",
    re.I | re.M,
)
CALCULATION = re.compile(
    r"\b(?:calculate|compute|simplify|solve|evaluate)\b|"
    r"\bhow (?:many|much|long|far)\b|\bwhat (?:fraction|percentage|percent)\b|"
    r"\d\s*[-+*/×÷^]\s*\d",
    re.I,
)


def route(messages):
    """Use the adapter for dialogue and as the default for ambiguous input."""
    if len(messages) != 1 or messages[0]["role"] != "user":
        return "adapter"
    prompt = messages[0]["content"]
    choices = [letter.lower() for letter in CHOICES.findall(prompt)]
    multiple_choice = any(choices[i:i + 3] == ["a", "b", "c"] for i in range(len(choices)))
    if multiple_choice or CODE.search(prompt):
        return "base"
    if re.search(r"\d", prompt) and CALCULATION.search(prompt):
        return "base"
    return "adapter"
