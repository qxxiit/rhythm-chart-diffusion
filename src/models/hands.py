"""Two passes for new songs' charts (scripts/generate_system.py; not in the system): fast chord
streams that swap hands, and the loudest bars a little denser. Plain token edits, no model.

The user, 11/29, of the old complaints: few left/right-hand alternations in the chord streams
(폭타), the drops easy. On val (the system as frozen against the human charts, SR 3+, per 1,000
fast moves, 1/4 beat or less apart): a one-hand chord to the other hand's (12 -> 34, 34 -> 12)
human 35.4, the system 23.3; a split chord to a split chord (13 -> 24, 14 -> 23, ...) 21.8
against 28.7. The loudest 20% bars' notes over the song's median bar 1.160 against 1.131
(-0.030 [-0.056, -0.007] per song). EXPERIMENTS 2026-11-29 (1).
"""

from __future__ import annotations

import numpy as np

from src.data.tokenizer import BAR, D, EMPTY, HOLD_BODY, HOLD_END, HOLD_START, K, TAP

FAST = 3                         # cells (1/4 beat): a fast move
LEFT, RIGHT = (0, 1), (2, 3)


def _onsets(song: np.ndarray) -> np.ndarray:
    return np.isin(song, (TAP, HOLD_START))


def _held(song: np.ndarray) -> np.ndarray:
    """[rows] a long note's body or end in some lane."""
    return np.isin(song, (HOLD_BODY, HOLD_END)).any(axis=1)


def split_runs(song: np.ndarray, n_cells: int) -> list[list[int]]:
    """Runs of 2+ rows, each 2 taps on both hands (13, 14, 23, 24), each FAST or less after
    the one before, no long note in any lane over them."""
    on = _onsets(song[:n_cells])
    taps = (song[:n_cells] == TAP)
    held = _held(song[:n_cells])
    rows = np.flatnonzero(on.any(axis=1))
    runs, cur = [], []
    for r in rows:
        lanes = np.flatnonzero(on[r])
        ok = (len(lanes) == 2 and taps[r, lanes].all() and not held[r]
              and lanes[0] < 2 <= lanes[1] and (song[r, lanes] != HOLD_START).all())
        if ok and cur and r - cur[-1] <= FAST and not held[cur[-1]:r + 1].any():
            cur.append(int(r))
            continue
        if len(cur) >= 2:
            runs.append(cur)
        cur = [int(r)] if ok else []
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def hand_swap(song: np.ndarray, n_cells: int, share: float = 1.0,
              rng: np.random.Generator | None = None) -> int:
    """A share of the runs of split chords (split_runs; 1: all, no rng) become one-hand chords
    swapping hands, 12 34 12 ... or 34 12 34 ...: first the hand of the run's first chord's
    lower lane's partner (13 -> 12 first, 24 -> 34 first), so a run that comes back the same
    comes out the same; else the other phase; the phase must keep off the lanes of the onsets
    FAST or less before and after the run (none fits: the run is left). In place; returns the
    rows changed. On val, SR 3+, all the runs: 23.3 -> 32.1 a 1,000 fast moves (human 35.4),
    split to split 28.7 -> 20.6 (21.8), a hand to the other 485 -> 499 (509), fast jacks 82 ->
    80 (63), no grammar violation."""
    on = _onsets(song[:n_cells])
    changed = 0
    for run in split_runs(song, n_cells):
        if share < 1.0 and (rng is None or rng.random() >= share):
            continue
        before = [r for r in range(max(run[0] - FAST, 0), run[0]) if on[r].any()]
        after = [r for r in range(run[-1] + 1, min(run[-1] + FAST + 1, n_cells)) if on[r].any()]
        lead = LEFT if np.flatnonzero(on[run[0]])[0] == 0 else RIGHT
        for first in (lead, RIGHT if lead == LEFT else LEFT):
            other = RIGHT if first == LEFT else LEFT
            hands = [first if i % 2 == 0 else other for i in range(len(run))]
            if before and on[np.ix_(before, list(hands[0]))].any():
                continue
            if after and on[np.ix_(after, list(hands[-1]))].any():
                continue
            for r, h in zip(run, hands):
                song[r] = EMPTY
                song[r, list(h)] = TAP
            on[run] = song[run] == TAP
            changed += len(run)
            break
    return changed


def drop_chords(song: np.ndarray, n_cells: int, bar_loud: np.ndarray, strength: np.ndarray,
                gain: float, top: float = 0.2) -> int:
    """The loudest `top` of the bars (bar_loud: a value a bar) take `gain` more notes than
    they have: a second tap beside a lone tap on the beat or the half beat, on the other hand,
    the strongest rows first (strength: [rows], the audio's onset strength), in a lane free FAST
    before and after and not held. In place; returns the notes added. On val, SR 3+, gain 0.05:
    the loudest 20% bars' notes over the median bar 1.131 -> 1.162 (human 1.160), 0.7% more
    notes in all."""
    n_bars = min(n_cells // BAR, len(bar_loud))
    if n_bars < 4:
        return 0
    loud = np.flatnonzero(bar_loud[:n_bars] >= np.quantile(bar_loud[:n_bars], 1 - top))
    on = _onsets(song[:n_cells])
    busy = np.isin(song[:n_cells], (HOLD_START, HOLD_BODY, HOLD_END))
    want = int(round(gain * on[np.concatenate([np.arange(b * BAR, (b + 1) * BAR)
                                                for b in loud])].sum()))
    cand = []
    for b in loud:
        for r in range(b * BAR, (b + 1) * BAR):
            if r % (D // 2) == 0 and on[r].sum() == 1 and song[r, on[r]].item() == TAP:
                cand.append(r)
    cand.sort(key=lambda r: -float(strength[r]) if r < len(strength) else 0.0)
    added = 0
    for r in cand:
        if added >= want:
            break
        lane = int(np.flatnonzero(on[r])[0])
        hand = RIGHT if lane < 2 else LEFT
        lo, hi = max(r - FAST, 0), min(r + FAST + 1, n_cells)
        free = [k for k in hand if not on[lo:hi, k].any() and not busy[lo:hi, k].any()]
        if not free:
            continue
        k = free[0] if len(free) == 1 or (r // D) % 2 == 0 else free[1]
        song[r, k] = TAP
        on[r, k] = True
        added += 1
    return added


BIG_SHARE = ((1.6, 0.0), (2.0, 0.007), (3.0, 0.063), (4.0, 0.104), (5.0, 0.13))
"""Rows of 3+ notes among the onset rows of the human charts by SR (val, 240 songs: 0 under SR
1.6, 0.007 at 1.6-2.5, 0.063 at 2.5-3.5, 0.104 at 3.5-4.5), interpolated."""


def big_share(sr: float) -> float:
    xs, ys = zip(*BIG_SHARE)
    return float(np.interp(sr, xs, ys))


def thin_chords(song: np.ndarray, n_cells: int, strength: np.ndarray, share: float) -> int:
    """Rows of 3+ notes are kept on the strongest sounds up to `share` of the onset rows; the
    others lose taps down to 2 notes (a long note's start stays; the tap dropped is the one
    whose lane has the nearest onset before or after, so the row leans away from a jack). In
    place; returns the notes taken out. The user, 11/30, of new songs' charts: too many 3- and
    4-note chords (SR 4: 0.22-0.24 of the rows against the human charts' 0.10)."""
    on = _onsets(song[:n_cells])
    rows = np.flatnonzero(on.any(axis=1))
    big = [int(r) for r in rows if on[r].sum() >= 3]
    keep = int(round(share * len(rows)))
    big.sort(key=lambda r: -float(strength[r]) if r < len(strength) else 0.0)
    out = 0
    for r in big[keep:]:
        out += _thin_row(song, on, r, 2, n_cells)
    return out


def _thin_row(song: np.ndarray, on: np.ndarray, r: int, size: int, n_cells: int) -> int:
    """Row r loses taps down to `size` notes (a long note's start stays): each time the tap
    whose lane has the nearest onset before or after. Returns the taps taken out."""
    out = 0
    while on[r].sum() > size:
        taps = [k for k in range(K) if song[r, k] == TAP]
        if not taps:
            break

        def near(k: int) -> int:
            lo, hi = max(r - 2 * D, 0), min(r + 2 * D + 1, n_cells)
            d = [abs(q - r) for q in range(lo, hi) if q != r and on[q, k]]
            return min(d) if d else 10 ** 6

        k = min(taps, key=lambda k: (near(k), k))
        song[r, k] = EMPTY
        on[r, k] = False
        out += 1
    return out


def chord_runs(song: np.ndarray, n_cells: int, min_len: int = 4, gap: int = D) -> list[list[int]]:
    """Runs of min_len+ onset rows one after another, every one a chord (2+ notes), each `gap`
    cells or less after the one before."""
    on = _onsets(song[:n_cells])
    rows = np.flatnonzero(on.any(axis=1))
    runs, cur = [], []
    for r in rows:
        ok = on[r].sum() >= 2
        if ok and cur and r - cur[-1] <= gap:
            cur.append(int(r))
            continue
        if len(cur) >= min_len:
            runs.append(cur)
        cur = [int(r)] if ok else []
    if len(cur) >= min_len:
        runs.append(cur)
    return runs


def vary_chords(song: np.ndarray, n_cells: int, strength: np.ndarray, min_len: int = 4,
                depth: float = 0.75) -> int:
    """In a run of chords (chord_runs) the chord's size follows the sound: `depth` of its
    rows change, the weakest first: two in three of them come down to one note, the others lose
    one note (depth 0.75: 3 3 3 3 3 3 3 3 -> 3 1 2 1 3 1 2 1 when every other sound is weak). Taps
    only, as thin_chords takes them. In place; returns the notes taken out. The user, 11/30: a
    long stretch of nothing but chords is dull; put single notes in or vary the chord."""
    on = _onsets(song[:n_cells])
    out = 0
    for run in chord_runs(song, n_cells, min_len):
        order = sorted(run, key=lambda r: (float(strength[r]) if r < len(strength) else 0.0, r))
        n = int(len(run) * depth)
        for i, r in enumerate(order[:n]):
            size = 1 if i < round(n * 2 / 3) else max(int(on[r].sum()) - 1, 1)
            out += _thin_row(song, on, r, size, n_cells)
    return out
