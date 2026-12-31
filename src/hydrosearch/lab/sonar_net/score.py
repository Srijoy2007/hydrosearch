import numpy as np

from hydrosearch.lab.tune import count_hits

MAX_FALSE = 0.01    #NOTE: per empty


#NOTE: picture = (recording, truth, found)
def cutoff(pictures, max_false=MAX_FALSE):
    empty = [found[:, 4] for _, truth, found in pictures if len(truth) == 0]
    if not empty:
        raise ValueError("no empty pictures, so false alarms can't be measured")
    scores = np.sort(np.concatenate(empty))[::-1]
    allowed = int(max_false * len(empty) + 1e-9)    #NOTE: rounding
    return float(scores[allowed]) if len(scores) > allowed else 0.0


def score(pictures, min_score):
    people = hits = empty = false = 0
    for _, truth, found in pictures:
        kept = found[found[:, 4] > min_score]    #NOTE: strictly above
        if len(truth):
            people += len(truth)
            hits += count_hits(kept, truth)[0]
        else:
            empty += 1
            false += len(kept)
    return {"people": people, "hits": hits, "found": hits / people if people else None,
            "empty": empty, "false": false / empty if empty else None}


def by_recording(pictures, min_score):
    names = sorted({name for name, _, _ in pictures})
    return {name: score([p for p in pictures if p[0] == name], min_score) for name in names}


def average_and_worst(rows):
    found = [row["found"] for row in rows.values() if row["found"] is not None]
    return float(np.mean(found)), min(found)


#NOTE: same pictures
def compare(first, second, first_min, second_min):
    if len(first) != len(second):
        raise ValueError("both networks must be scored on the same pictures")
    better = worse = 0
    for (_, truth, a), (_, _, b) in zip(first, second):
        if len(truth):
            one = count_hits(a[a[:, 4] > first_min], truth)[0]
            two = count_hits(b[b[:, 4] > second_min], truth)[0]
            better += two > one
            worse += two < one
    return {"second_better": better, "second_worse": worse}
