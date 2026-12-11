"""scripts/playtest_swap.py: the lane measure the swap rule uses."""

import zipfile

import numpy as np

from scripts.playtest_swap import LIMIT, imbalance, osz_imbalance
from src.data.tokenizer import EMPTY, HOLD_BODY, HOLD_END, HOLD_START, TAP, K


def test_the_most_used_lane_over_the_least_used():
    t = np.full((48, K), EMPTY, dtype=np.int8)
    t[0:40:4, 0] = TAP                       # 10 onsets
    t[0:16:4, 1] = TAP                       # 4
    t[0, 2], t[1:5, 2], t[5, 2] = HOLD_START, HOLD_BODY, HOLD_END
    t[8:28:4, 2] = TAP                       # 1 + 5 = 6: a long note counts once
    t[0:20:4, 3] = TAP                       # 5
    assert imbalance(t) == 10 / 4 and imbalance(t.reshape(-1)) == 10 / 4
    assert imbalance(t) > LIMIT


def test_the_same_from_an_osz(tmp_path):
    lines = ["64,192,0,1,0,0:0:0:0:", "64,192,500,1,0,0:0:0:0:", "64,192,900,1,0,0:0:0:0:",
             "192,192,0,1,0,0:0:0:0:", "320,192,0,128,0,400:0:0:0:0:", "448,192,0,1,0,0:0:0:0:",
             "448,192,500,1,0,0:0:0:0:"]
    osz = tmp_path / "a.osz"
    with zipfile.ZipFile(osz, "w") as z:
        z.writestr("a.osu", "[General]\nMode: 3\n\n[HitObjects]\n" + "\n".join(lines) + "\n")
    assert osz_imbalance(osz) == 3.0
