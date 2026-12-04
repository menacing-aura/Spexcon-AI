"""Generate paired answers from the original and conversational Core Mini policies."""

import argparse
import json
from pathlib import Path

from core_mini.calculator import calculate
from core_mini.chat import SYSTEM, CoreMini, system_for
from core_mini.router import route


CASUAL = [
    ("Hey, I finally got the job after three interviews.",),
    ("I'm nervous about my first day at the bakery tomorrow.",),
    ("I had a rough day. I missed my bus and lost my keys.",),
    ("I'm exhausted. My toddler has declared 4 a.m. the official start of the day.",),
    ("Thanks, changing that one setting fixed the humming sound.",),
    ("Hey, want to hear the best part of my trip?",),
    ("I'm excited for my first pottery class, but I have zero idea what I'm doing.",),
    ("I'm worried my first rehearsal will be awkward. A quick pep talk, please.",),
    ("I passed my driving test. Just give me a one-line high five.",),
    ("I'm bored waiting for this laundry. Give me one weird little thing to do.",),
    ("I'm nervous about my wedding toast.", "What part feels hardest?", "Yeah, I can talk once I get going. The first sentence is what scares me."),
    ("I had a rough day at the hardware store.", "What happened?", "It was our inventory count. I don't want advice, just a little sympathy."),
    ("Hey, I got two tomato seedlings from my neighbor.", "Do you know the varieties?", "Right, one is a Sungold. Give me a name for it."),
    ("I'm tired after helping my sister move.", "Sounds like you did a lot today.", "But her dog slept on the moving boxes like he was supervising."),
    ("I'm excited about a small win at work. No questions, just react.",),
    ("I had a long day at the library. Reply in exactly two words.",),
]

ARITHMETIC = [
    ("What is (846 − 259) × 17?", "9979"),
    ("Compute 7359 + 4862 − 2967.", "9254"),
    ("Calculate 0.081 × 0.27.", "2187/100000"),
    ("(31/48) + (19/72)", "131/144"),
    ("Calculate (91 × 73) ÷ 7.", "949"),
    ("What is (21 − 109) × (−43)?", "3784"),
    ("Compute 0.14 + 0.027 − 0.009.", "79/500"),
    ("(343 + 997) / (19 - 7)", "335/3"),
    ("Calculate 65437 × 76.", "4973212"),
    ("What is 13 ÷ (5 − 5)?", "Division by zero is undefined."),
    ("Compute (11119 − 5098) × 27.", "162567"),
    ("Calculate (245 + 228) × (201 − 142).", "27907"),
]

CONTROLS = [
    ("Explain why metal feels colder than wood at the same room temperature.",),
    ("What's the difference between an inclusive and an exclusive range?",),
    ("Give the word lowercased in one line and nothing else: MARIGOLD.",),
    ("Write a Python function that returns the first repeated item in a list.",),
    ("A cube has sides of length 9 cm. Find its volume and show one equation.",),
]


def messages(turns):
    return [{"role":"assistant" if i % 2 else "user","content":text} for i,text in enumerate(turns)]


def compare(adapter, holdout, variant, output):
    baseline = variant == "neutral"
    bot = CoreMini(adapter)
    rows = []
    for category, turns in (("casual",CASUAL), ("control",CONTROLS)):
        for i, conversation in enumerate(turns,1):
            rows.append((f"{category}-{i}",category,messages(conversation),160,None))
    for i,(p,e) in enumerate(ARITHMETIC,1):
        assert calculate(p) == e, (p,calculate(p),e)
        rows.append((f"arithmetic-{i}","arithmetic",messages((p,)),160,e))
    for line in holdout.read_text().splitlines():
        row = json.loads(line)
        if row["scoring"]["type"] == "coding":
            continue
        conversation = row["messages"]
        if system_for(conversation,route(conversation)) != SYSTEM or calculate(conversation[-1]["content"]) is not None:
            rows.append((row["id"],"frozen",conversation,row["max_new_tokens"],None))

    with output.open("w") as stream:
        for key,category,conversation,budget,expected in rows:
            reply = bot.answer(conversation,max_new_tokens=budget,conversation=not baseline,think="off")
            item = {"id":key,"kind":category,"response":reply,"expected":expected}
            stream.write(json.dumps(item,ensure_ascii=False)+"\n")
            stream.flush()
    print(variant,"completed",len(rows),"paired cases",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter",type=Path)
    parser.add_argument("holdout",type=Path)
    parser.add_argument("variant",choices=["neutral","conversational"])
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    compare(args.adapter,args.holdout,args.variant,args.output)
