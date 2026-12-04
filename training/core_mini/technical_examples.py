"""Deterministic technical practice for the Core Mini adapter continuation."""

import math
import random


CONCEPTS = [
    ("Why must binary search start with a sorted sequence?", "A comparison only rules out an entire half if the elements are ordered."),
    ("A sort is stable. What happens to two records with the same key?", "Their relative order in the input is preserved."),
    ("Why can adding one item to a dynamic array sometimes take linear time?", "When capacity is exhausted, the implementation can allocate a larger buffer and copy the existing elements."),
    ("What distinguishes a stack from a queue?", "A stack removes the most recently inserted item. A FIFO queue removes the earliest item still waiting."),
    ("Which assumption lets breadth-first search find a path of minimum cost?", "Each edge must have the same nonnegative cost. Breadth-first search minimizes the number of edges."),
    ("Can two distinct keys have the same hash value?", "Yes. A hash table must resolve collisions and compare keys to distinguish entries."),
    ("Why use a validation set while selecting a model?", "It estimates performance on examples outside the training set and helps choose settings. Reserve a separate test set for the final evaluation."),
    ("Why fit a standardization transform using only training examples?", "The mean and scale are learned parameters. Including evaluation data would leak information about the evaluation distribution."),
    ("An image classifier gets 99% accuracy when 99% of images are background. What else would you measure?", "Check the confusion matrix and per-class precision and recall. A classifier that always predicts background could also get 99% accuracy."),
    ("Why could low training error coexist with high test error?", "The model may have fit idiosyncrasies of the training sample, or the test distribution may differ. Compare validation performance under a representative split."),
    ("Does correlation establish that one variable causes the other?", "No. A third variable, selection effects or chance can produce an association. Causal conclusions need additional evidence or assumptions."),
    ("Can an event have high precision but low recall in a classifier?", "Yes. A strict threshold may flag only a few clear positives, so most flags are correct while many real positives are missed."),
    ("Why is the median sometimes more useful than the mean for reporting wait times?", "A few extremely long waits can move the mean substantially. The median describes the middle observed wait."),
    ("What information does a confidence interval from repeated sampling describe?", "With the model assumptions satisfied, intervals constructed by the same procedure cover the fixed parameter at the stated rate in repeated samples."),
    ("A sample is very large but is drawn only from volunteers. Which problem remains?", "Selection bias can remain. More volunteers reduce random error without making the sample representative."),
    ("If A implies B, what can we infer from B alone?", "A does not follow. Other conditions could also produce B."),
    ("What is the contrapositive of 'if a shape is a square, it is a rectangle'?", "If a shape is not a rectangle, it is not a square."),
    ("A statement holds for several integers. Does this prove it for all integers?", "No. A finite list of examples can support a conjecture, but a proof must cover every integer in the stated domain."),
    ("When is a square matrix invertible?", "It is invertible exactly when its columns are linearly independent, equivalently when its determinant is nonzero."),
    ("A matrix has more columns than rows. Can every column be independent?", "No. The columns live in a space whose dimension equals the number of rows."),
    ("Why do we quote the sampling rate when reporting a discrete signal frequency?", "The sampling rate links sample indices to time. Different continuous frequencies can yield identical samples through aliasing."),
    ("Two ideal resistors are wired in parallel. What quantity is equal for both?", "They share the same voltage difference because their ends connect to the same two nodes."),
    ("How does a moving object's velocity differ from its speed?", "Velocity includes direction. Speed is the magnitude of velocity."),
    ("Why distinguish real output from nominal output in economics?", "Nominal output uses current prices. Real output adjusts for price changes so production levels can be compared over time."),
    ("Does a fall in the inflation rate imply falling prices?", "No. If inflation stays positive, the price level is still rising, just more slowly."),
    ("A project uses an hour of an engineer's time. What is its opportunity cost?", "It is the value of the best alternative use of that hour that was forgone."),
]


def problems(rng):
    n, m = rng.sample(range(3, 26), 2)
    h = rng.randint(4, 14)
    count = 2 ** h
    percent = rng.choice([20, 25, 40, 50, 60, 75, 80, 90])
    positives, misses = n * percent, n * (100-percent)
    return [
        (f"A complete binary tree has levels 0 through {h}, all full. How many leaves?", count, f"At depth {h} there are 2^{h} = {count} nodes."),
        (f"A {n} by {m} matrix is multiplied by a {m} by {h} matrix. How many entries are in the result?", n*h, f"The result has {n} rows and {h} columns."),
        (f"An algorithm halves a list of {count} items each round. How many halvings leave one item?", h, f"2^{h} = {count}, so it takes {h} halvings."),
        (f"Dataset A has {n} copies of 12 and dataset B has {n*3} copies of {4*m}. What is their combined mean?", 3+3*m, f"The groups have weights 1/4 and 3/4. Compute 12/4 + 3×{4*m}/4."),
        (f"A test detects {positives} true positives and misses {misses} positives, with {m} false alarms. What is recall as a percentage?", percent, f"Recall is TP/(TP+FN) = {positives}/{positives+misses}. False alarms do not enter that denominator."),
        (f"Each of {n} equally weighted observations has {m} added to it. By how much does their variance change?", 0, "Translation shifts observations and their mean equally, preserving every deviation."),
        (f"A constant current of {n} mA flows through an ideal {m} kΩ resistor. What voltage in volts is across it?", n*m, f"V = IR. Milliamps times kiloohms gives volts: {n} × {m}."),
        (f"A sensor samples a periodic signal {n*100} times per second. How many samples are collected in {h} seconds?", n*100*h, f"Multiply {n*100} samples per second by {h} seconds."),
        (f"A cart moves at a steady {n} m/s for {m} seconds, then rests for {h} seconds. How far in meters does it travel?", n*m, f"Only the moving interval adds distance: {n} × {m}."),
        (f"A price index rises from 100 to {100+n}. If an item exactly follows the index and cost {100*m} units initially, what does it cost now?", (100+n)*m, f"Multiply the initial price by {100+n}/100."),
        (f"A simple undirected graph has {n} vertices and each pair is linked exactly once. How many edges?", math.comb(n,2), f"Choose two endpoints without ordering: {n} × {n-1}/2."),
        (f"A table has {n*m} rows, divided evenly between {n} groups. How many rows does GROUP BY return when there is one aggregate per group?", n, f"Grouping produces one output row per distinct group, hence {n}."),
        (f"A fair {n}-sided die is rolled {n*m} times. What is the expected number of occurrences of one particular face?", m, f"Multiply {n*m} by the single-roll probability 1/{n}."),
        (f"A circular buffer holds {count} elements. Using zero-based indexing, which slot follows slot {count-1}?", 0, f"The next index is ({count-1}+1) modulo {count}."),
    ]


def examples(seed=3407):
    rng = random.Random(seed)
    pairs = list(CONCEPTS)
    for i in range(16):
        for j, (prompt, answer, explanation) in enumerate(problems(rng)):
            if (i+j) % 2:
                choices = [answer, answer+1, answer+2, max(0, answer-1) if answer else 3]
                rng.shuffle(choices)
                prompt += "\n" + "\n".join(f"{letter}. {v}" for letter, v in zip("ABCD", choices))
                letter = "ABCD"[choices.index(answer)]
                if i % 3:
                    pairs.append((prompt+"\nGive just the option letter.", letter))
                else:
                    pairs.append((prompt+"\nChoose and explain.", f"{letter}. {explanation} The answer is {answer}."))
            else:
                pairs.append((prompt, f"{explanation} The answer is {answer}."))
    return [{"id": f"technical-{i}", "category": "technical", "messages": [
        {"role": "user", "content": q}, {"role": "assistant", "content": a},
    ]} for i,(q,a) in enumerate(dict(pairs).items())]
