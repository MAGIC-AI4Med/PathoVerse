"""Parse the option labels shared by generation and evaluation."""

import re


def choice(text):
    match = re.search(r"^\s*([A-Z])(?:[\).:\s]|$)", text or "")
    if not match:
        match = re.search(
            r"(?:answer|option|choice)\s*(?:is|:)??\s*\(?([A-Z])\b", text or "", re.I
        )
    return match.group(1).upper() if match else ""


def choices(row):
    text = row["conversations"][0]["value"]
    block = text.split("<CHOICES>", 1)[-1].replace("<image>", "")
    return dict(re.findall(r"^[ \t]*([A-Z])[).:][ \t]*(.+?)[ \t]*$", block, re.M))
