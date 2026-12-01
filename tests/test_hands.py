"""src/models/hands.py: split chord runs swap hands; the loudest bars take more notes."""

import numpy as np

from src.data.tokenizer import BAR, EMPTY, HOLD_BODY, HOLD_END, HOLD_START, K, TAP, grammar_violations
from src.models.hands import drop_chords, hand_swap, split_runs


def _song(rows: dict[int, tuple[int, ...]], n: int = 4 * BAR) -> np.ndarray:
    s = np.full((n, K), EMPTY, dtype=np.int8)
    for r, lanes in rows.items():
        s[r, list(lanes)] = TAP
    return s


def test_a_run_of_split_chords_swaps_hands_and_keeps_off_its_neighbours():
    song = _song({0: (0, 2), 3: (1, 3), 6: (0, 2), 9: (1, 3), 24: (0, 2)})
    assert split_runs(song, len(song)) == [[0, 3, 6, 9]]          # 24 stands alone
    out = song.copy()
    assert hand_swap(out, len(out)) == 4
    assert [tuple(np.flatnonzero(out[r])) for r in (0, 3, 6, 9)] == [(0, 1), (2, 3), (0, 1), (2, 3)]
    assert tuple(np.flatnonzero(out[24])) == (0, 2)
    assert len(grammar_violations(out)) == 0
    again = song.copy()                                            # the same run: the same out
    hand_swap(again, len(again))
    assert np.array_equal(again, out)
    near = _song({0: (1,), 2: (0, 2), 5: (1, 3), 8: (0, 2), 11: (1, 3)})   # lane 1 right before:
    hand_swap(near, len(near))                                     # the run starts on the right
    assert tuple(np.flatnonzero(near[2])) == (2, 3)
    boxed = _song({0: (1,), 1: (3,), 2: (0, 2), 5: (1, 3), 6: (0,), 7: (3,)})
    assert hand_swap(boxed, len(boxed)) == 0                       # no phase fits: left


def test_a_long_note_over_the_run_leaves_it():
    song = _song({0: (0, 2), 3: (1, 3), 6: (0, 2)})
    song[0, 2], song[1:3, 2], song[3, 2] = HOLD_START, HOLD_BODY, HOLD_END
    song[3, 3] = TAP
    assert hand_swap(song.copy(), len(song)) == 0


def test_the_loudest_bars_take_chords_on_the_strong_beats():
    rows = {b * BAR + r: ((r // 6) % 2,) for b in range(8) for r in range(0, BAR, 6)}
    song = _song(rows, 8 * BAR)
    loud = np.array([0, 1, 2, 3, 4, 5, 7, 6.0])                     # bar 6 the loudest (top 10%)
    strength = np.zeros(len(song)); strength[6 * BAR + 12] = 5.0
    out = song.copy()
    added = drop_chords(out, len(out), loud, strength, gain=0.25, top=0.1)
    assert added == 2                                              # 8 notes in bar 6, a quarter
    new = np.argwhere((out == TAP) & (song != TAP))
    assert all(6 * BAR <= r < 7 * BAR for r, _ in new)
    assert 6 * BAR + 12 in new[:, 0]                               # the strongest row first
    for r, k in new:                                               # the other hand
        assert (k >= 2) != (np.flatnonzero(song[r])[0] >= 2)
    assert len(grammar_violations(out)) == 0


def test_rows_of_three_are_kept_on_the_strongest_sounds():
    from src.models.hands import big_share, thin_chords
    rows = {r: (0, 1, 2) for r in range(0, 4 * BAR, 12)}             # 16 rows of 3
    song = _song(rows)
    song[24, 3] = TAP                                                # one of 4
    strength = np.zeros(len(song)); strength[[0, 48]] = 9.0
    out = song.copy()
    removed = thin_chords(out, len(out), strength, share=2 / 16)
    sizes = np.isin(out, (TAP,)).sum(1)
    assert sizes[0] == 3 and sizes[48] == 3                          # the two strongest stay
    assert (sizes[sizes > 0] <= 3).all() and (sizes[[12, 24, 36]] == 2).all()
    assert removed == 14 + 1
    assert len(grammar_violations(out)) == 0
    assert big_share(1.3) == 0 and 0.06 < big_share(3.0) < 0.07 and big_share(4.0) > 0.1


def test_a_run_of_chords_follows_the_sound():
    from src.models.hands import chord_runs, vary_chords
    song = _song({r: (0, 1, 2) for r in range(0, 8 * 12, 12)})       # 3 3 3 3 3 3 3 3
    song[3 * BAR, 0] = song[3 * BAR, 3] = TAP                        # a lone chord: no run
    assert chord_runs(song, len(song)) == [list(range(0, 96, 12))]
    strength = np.zeros(len(song))
    strength[[0, 48]], strength[[24, 72]] = 9.0, 5.0                 # strong, middle, weak between
    out = song.copy()
    removed = vary_chords(out, len(out), strength)
    assert (out != EMPTY).sum(1)[:96:12].tolist() == [3, 1, 2, 1, 3, 1, 2, 1]
    assert removed == 4 * 2 + 2 * 1
    assert (out[3 * BAR] != EMPTY).sum() == 2
    assert len(grammar_violations(out)) == 0
    held = _song({r: (0, 1) for r in range(0, 48, 12)})              # a long note's start stays
    held[0, 0], held[1:5, 0], held[5, 0] = HOLD_START, HOLD_BODY, HOLD_END
    vary_chords(held, len(held), np.arange(len(held), dtype=float))
    assert held[0, 0] == HOLD_START and len(grammar_violations(held)) == 0
