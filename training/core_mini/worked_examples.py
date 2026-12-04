"""Worked technical examples for the 12-update continuation."""

from fractions import Fraction


CONCEPTS = [
    ("A 2×2 producer-consumer queue receives A, then B. The consumer removes one item before C arrives. What remains in FIFO order?", "The removal takes A because it arrived first. B stays in the queue and C goes behind it. The remaining order is B, C."),
    ("An array uses binary search. Why can comparing its midpoint to a query rule out the right half only when order is known?", "In ascending order, every value on the right is at least the midpoint. If the query is lower than the midpoint, those values are all too large. Without that order guarantee, a smaller value could appear to the right."),
    ("A stable sort groups orders by priority. Orders K and L share priority 2, with K earlier in the input. What can you conclude about their relative order?", "Equal keys compare as ties. Stability preserves input order within a tie, so K precedes L regardless of where the priority-2 group lands."),
    ("A program visits every vertex reachable from a root once while examining each outgoing edge once. What is the time cost measured in visited vertices and edges?", "Processing vertices costs O(V), and examining the visited adjacency lists costs O(E) in total. The costs add to O(V + E)."),
    ("A router diagram has two paths with the same hop count but different total edge weights. Can ordinary breadth-first search distinguish which is cheaper?", "Breadth-first search orders paths by their edge count. Both paths occupy the same layer even if their weights differ, so the cheapest weighted path needs a method that considers the weights."),
    ("A hash table finds matching hash values for two unequal keys. Why is key comparison still necessary?", "A hash maps many possible keys to a smaller range of values. Equal hashes therefore identify possible matches only. Comparing the actual keys distinguishes a collision from a true match."),
    ("A database transaction debits one balance and credits another. What property prevents committing just the debit after a crash?", "Atomicity treats the debit and credit as one operation. A failed transaction rolls back both changes, so a partial debit does not become a committed state."),
    ("Two tables contain aligned lists of employees and departments. Why join on department ID instead of row number?", "IDs express the relationship between records. Row numbers can change after sorting, filtering or insertion, so positional joins may pair an employee with the wrong department."),
    ("A service answers the same pure function call repeatedly. When is memoization correct?", "Memoization reuses an output indexed by the inputs. Reuse is correct when those inputs capture everything that determines the result. If the result also depends on time or external state, the key must reflect it or the cache can go stale."),
    ("An audio sample stream is too slow to distinguish two input frequencies. Why does doubling the number of samples at the same sample rate have limited value?", "Longer measurement improves frequency resolution within the representable band. It leaves the sample spacing unchanged, so frequencies that alias at this rate can still generate the same samples."),
    ("Two ideal resistors meet at a junction with no other connection there. Compare their currents.", "There is one path through the junction. Charge cannot accumulate indefinitely there, so the current entering equals the current leaving. Both resistors carry the same current."),
    ("A voltage source drives two identical resistors in parallel. What happens to its total current when one branch is removed?", "Each branch originally draws V/R at the same voltage. Removing a branch removes its V/R contribution, so the source current falls from 2V/R to V/R."),
    ("A cart turns at constant speed. Why can it still accelerate?", "Acceleration measures change in velocity. As the cart turns, the velocity vector changes direction even while its magnitude stays fixed."),
    ("An object starts at rest. A constant net force is halved while the mass stays fixed. What happens to acceleration?", "Newton's second law gives acceleration as net force divided by mass. With the same mass and half the force, the acceleration is halved."),
    ("A graph displays height against time for a rising elevator. What indicates increasing upward speed?", "Speed upward is the slope of the height curve. A positive slope that grows steeper means the elevator's upward velocity is increasing."),
    ("A test classifier sees many negative examples. Explain why a threshold change can improve precision while hurting recall.", "Raising the threshold can remove doubtful false positives, so more of the predictions kept are correct. It can also remove true positives, increasing missed positives and reducing recall."),
    ("A feature is measured in meters during training and centimeters during inference. Why can a model fail even if the measurements refer to the same lengths?", "The model sees numbers on the scale used during training. A length of 2 meters arrives as 200 centimeters, so it looks a hundred times larger unless preprocessing converts it consistently."),
    ("Validation accuracy rises while training loss falls. Which data split should supply the final accuracy estimate after tuning?", "The validation set has influenced the tuning decisions, so its score can favor the settings selected on it. Evaluate the selected settings on a held-out test set for the final estimate."),
    ("All survey responses come from morning commuters. How can the estimate be precise and still systematically wrong for all commuters?", "A large sample can make the morning estimate precise. If evening commuters have different responses, omitting them shifts the estimate for the full population regardless of sample size."),
    ("A researcher adds 4 to every observation. What changes in the mean and in standard deviation?", "The mean rises by 4. Deviations from the mean stay the same because each value and the mean shift together. Standard deviation is therefore unchanged."),
    ("Of two mutually exclusive events, one has probability 0.2 and the other 0.3. Why can you add the probabilities for either event?", "Their outcomes cannot occur together, so the two outcome sets have no shared probability mass. The union has probability 0.2 + 0.3 = 0.5."),
    ("If every object in set A lies in set B, does membership in B certify membership in A?", "Membership in A is sufficient for membership in B. B can contain extra objects. Pick an object in B outside A as a counterexample to the reverse implication."),
    ("A statement claims all samples meet a threshold. What evidence is sufficient to refute it?", "One sample within the claimed population that misses the threshold refutes the universal claim. Examples meeting it cannot cancel the counterexample."),
    ("Two nonzero vectors point along the same line. Why are they linearly dependent?", "One is a scalar multiple of the other. Subtracting that multiple gives zero with nonzero coefficients, which is the definition of dependence."),
    ("A transformation maps two distinct input vectors to a single output vector. Can it have a two-sided inverse?", "An inverse would need to recover both inputs from the same output. A function assigns one result to that output, so it cannot recover both. The original transformation is not injective."),
    ("A price index rises while the volume of production stays fixed. Explain how nominal production value and real output can move differently.", "Nominal value multiplies quantities by current prices, so it can rise on prices alone. Real output values those quantities at constant prices, so constant volumes give constant real output."),
    ("A price level rises from 100 to 110 and then to 115. Did inflation slow or did prices fall?", "The price level rose in both periods. The first inflation rate is 10%, while the second is 5/110, about 4.55%. Inflation slowed while prices continued rising."),
    ("A buyer values one extra unit at 8 dollars and its marginal cost is 11 dollars. Why does producing that unit reduce total surplus?", "The extra unit adds 8 dollars of benefit and uses 11 dollars of resources. The difference is negative 3 dollars, so it lowers total surplus."),
    ("A model memorizes rare phrases in its dataset and scores worse on newly written examples. What result would support an overfitting explanation?", "Training performance would keep improving while held-out performance stagnates or falls under the same metric. That gap is consistent with learning sample-specific patterns that fail to transfer."),
    ("A program's average response time falls while its 99th percentile rises. How is this possible?", "Many requests can get faster while a small number become much slower. The average combines all requests, while the 99th percentile describes the upper tail and can move in the opposite direction."),
]


def worked_pairs():
    yield from CONCEPTS
    for n, copies, correction in [(4, 5, 6), (6, 3, 12), (8, 4, 16), (12, 2, 18)]:
        yield (
            f"A trace has {n} response times with mean 40 ms. One time was recorded {correction} ms too high. What is the corrected mean?",
            f"The total is lower by {correction} ms. Divide that correction across {n} observations to get a mean of 40 − {correction}/{n} = {40-Fraction(correction,n)} ms.",
        )
        yield (
            f"A batch contains {n*copies} items. An equal fraction of 1/{copies} goes to each worker. How many items does each get?",
            f"Every worker receives one of {copies} equal parts. Divide {n*copies} by {copies} to get {n} items per worker.",
        )
        yield (
            f"A resistor of {copies} Ω carries a current of {n} A. What power does it dissipate?",
            f"The voltage across it is IR. Multiplying that voltage by the current gives I²R = {n}² × {copies} = {n*n*copies} W.",
        )
        yield (
            f"A signal generator takes {n*copies} samples during a period of {copies} seconds. What is its sampling frequency?",
            f"Frequency in samples per second is count divided by elapsed time. {n*copies}/{copies} = {n} Hz.",
        )
        yield (
            f"An investment in equipment raises output from {100*n} to {100*n+10*copies} units. Prices stay fixed. What is percentage real output growth?",
            f"Real growth compares quantity change with initial quantity. Multiply {10*copies}/{100*n} by 100% to obtain {Fraction(10*copies,n)}%.",
        )
        yield (
            f"A scalar regression model predicts {n} for one case whose observed value is {n+copies}. What squared error does that case contribute?",
            f"The prediction differs from the observation by {copies}. Squaring gives a per-case squared error of {copies*copies}.",
        )
        yield (
            f"A linear map sends u to {n} and v to {copies}. What does it send 2u − 3v to?",
            f"Linearity lets us apply the same coefficients to the two images. The image is 2 × {n} − 3 × {copies} = {2*n-3*copies}.",
        )
