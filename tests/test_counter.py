import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from counter import LineCounter, filter_boxes


def bag(cx):
    return [cx - 150, 400, cx + 150, 1080]


def test_counts_crossing_once():
    c = LineCounter(line_x=1150)
    c.update([bag(950)])
    out = c.update([bag(1200)])
    assert out[0][2] is True and c.count == 1
    c.update([bag(1400)])
    assert c.count == 1


def test_two_bags_count_twice():
    c = LineCounter(line_x=1150)
    for centres in ([950], [1200], [1400, 850], [1600, 1050], [1250]):
        c.update([bag(cx) for cx in centres])
    assert c.count == 2


def test_filter_removes_background_and_dupes():
    cand = [(0.8, [900, 430, 1250, 1080]),
            (0.6, [905, 435, 1245, 1075]),   # duplicate of first
            (0.9, [1400, 300, 1680, 450]),   # background, bottom too high
            (0.5, [500, 280, 720, 820])]     # next bag on line
    keep = filter_boxes(cand)
    assert len(keep) == 2
