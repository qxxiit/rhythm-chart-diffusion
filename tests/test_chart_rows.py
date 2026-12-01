"""scripts/chart_rows.py: the rows of a chart's tokens."""

import numpy as np

from scripts.chart_rows import rows_of
from src.data.tokenizer import EMPTY, K, TAP


def test_beats_chords_and_runs():
    t = np.full((96, K), EMPTY, dtype=np.int8)
    for r in range(0, 48, 12):                 # 4 beats of 2-note chords: a run of 4
        t[r, [0, 2]] = TAP
    t[48, [0, 1, 2]] = TAP                     # a 3-note chord, the run's 5th
    for r in (66, 78, 90):                     # three single notes off the beat
        t[r, 1] = TAP
    beats, chords, big, run4, notes = rows_of(t)
    assert beats == 5 / 8 and chords == 5 / 8 and big == 1 / 8 and run4 == 5 / 8 and notes == 14
    assert rows_of(t[:24]) is None
