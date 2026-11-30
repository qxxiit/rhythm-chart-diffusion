"""Reverse process (design doc §4.8): fill MASK cells with the denoiser under the hold grammar.

    sample_window   one 384-cell window, T steps; step t opens ~1/t of the MASK cells left
                    (order "block": beat by beat, left to right; steps 0: one cell per
                    forward pass, the ceiling of parallel sampling)
    generate_song   a whole song, window by window
        mode="continue"     every window after the first keeps the last 2 bars of the
                            previous one fixed and fills 6 new bars (§4.8 청크 이어 생성)
        mode="independent"  every chunk on its own, holds closed at chunk edges (실험 큐 3c)
    forward_lanes   afterwards (lanes="forward"): choose the lanes of every tap row once
                    more, left to right, with the lanes before it as just chosen and the
                    rhythm after it known, but not its lanes. One forward pass per row.
    refine_lanes    afterwards: re-choose the lanes of tap rows with the whole rest of
                    the chart as context, rhythm and chord sizes kept (generate_song's
                    refine= sweeps). Sampling commits lanes early, when little is open
                    yet; this lets every lane choice see what came after it as well.
    copy_bars       afterwards (copy_bias): offer every bar a copy of an earlier bar
                    whose audio is similar, as it is or mirrored, and take it when the
                    model scores it within copy_bias of the bar it replaces. Human charts
                    copy about a sixth of their bars, most from far back (a section that
                    comes back); sampled ones almost none.
    copy_sections   afterwards (sections): a stretch of bars whose music comes back from
                    8+ bars before takes the notes of that earlier stretch as a whole
                    when the model likes their rhythm as well, bar by bar (or, back, the
                    earlier stretch takes the later one's when that has more notes).
    strong_chords   after the carry (strong): in a beat with a chord on a weak onset and a
                    single note on a strong one, a tap of the chord moves to the single
                    note: chords on the strong sounds.
    align_alike     after the copies (alike): a bar that sounds like others but shares the
                    rhythm of none of them takes the rhythm of one of them.
    untangle_jacks  near the end (untangle): a chord's tap that takes its lane again within
                    1/6 beat of a note there goes (or moves to a lane where it makes no
                    jack; the window by grade).
    cap_chords      last (chord_cap): below an SR (Easy by default in generate.py), rows
                    holding more notes than the ranking criteria's guidelines allow keep
                    the taps the model likes most.
    clean_holds     afterwards: a release followed too soon by an onset in its lane
                    moves back, and holds shorter than min_hold cells become taps.
                    Cells are sampled one by one, so a hold can be closed by the grammar
                    rather than by the model: an onset sampled as HOLD_START must be
                    followed by BODY or END even where the model expects nothing, which
                    makes holds of 1-3 cells, and an early END splits a long hold into
                    END-then-START pairs. hold_bias (log scale) on the hold classes sets
                    how readily holds start at all (-inf: none).

Grammar per lane: x[i+1] in {BODY, END}  <=>  x[i] in {START, BODY}.
A cell being opened only looks at neighbours that are already open, so every
adjacent pair is checked by whichever of the two opens later; cells opened in
the same step go left to right. PAD, and the outside of a closed window edge,
count as EMPTY. A run of MASK cells between two open cells can always be
filled, so sampling never gets stuck.
"""

from __future__ import annotations

import math
from itertools import combinations, pairwise, permutations

import numpy as np
import torch

from src.data.beat_grid import from_timing_points
from src.data.structure_input import STRUCT_CH, lag_rows, ref_rows
from src.data.tokenizer import (
    BAR,
    BEATS_PER_CHUNK,
    EMPTY,
    HOLD_BODY,
    HOLD_END,
    HOLD_START,
    MASK,
    PAD,
    TAP,
    D,
    K,
    L,
)
from src.evaluation.playability import BEAT_180, LN_MIN_BEATS, chord_cap, grade_of, over_cap
from src.evaluation.structure import (
    SECTION_BARS,
    SECTION_LAG,
    SECTION_SIM,
    section_runs,
    ssm_audio,
)
from src.models.diffusion import N_CLASSES, Styled

_OPENS = np.array([False, False, True, True, False])     # START, BODY leave a hold open
_NEEDS = np.array([False, False, False, True, True])     # BODY, END continue one


def allowed(left: int | None, right: int | None) -> np.ndarray:
    """Classes 0..4 a cell may take between these neighbours (None = not open yet)."""
    ok = np.ones(N_CLASSES, dtype=bool)
    if left is not None:                 # a hold open on the left must go on; none may not
        ok &= _NEEDS if left in (HOLD_START, HOLD_BODY) else ~_NEEDS
    if right is not None:                # a cell the right continues must leave a hold open
        ok &= _OPENS if right in (HOLD_BODY, HOLD_END) else ~_OPENS
    return ok


def _neighbour(v: int) -> int | None:
    return None if v == MASK else (EMPTY if v == PAD else int(v))


STATS = {"passes": 0, "copied_bars": 0, "changed_holds": 0, "rest_bars": 0,
         "filled_holes": 0, "carried_bars": 0, "carried_ln_bars": 0,
         "tidied_holds": 0, "section_bars": 0, "section_back": 0, "capped_rows": 0,
         "untangled": 0, "untangle_moved": 0, "aligned_bars": 0, "strong_moved": 0,
         "more_holds": 0, "thinned_bars": 0, "recheck_out": 0, "recheck_in": 0,
         "select_windows": 0, "select_gain": 0.0, "lane_select_windows": 0,
         "lane_select_gain": 0.0, "lane_seams": 0, "rest_bars_kept": 0, "answered_beats": 0,
         "dense_taps": 0, "held_down": 0, "releases_snapped": 0, "chords_thinned": 0,
         "chords_added": 0, "bars_mirrored": 0, "bars_repeated": 0}
                                         # passes, copies, hold changes, bars left empty,
                                         # stream holes filled, rhythms carried over (of
                                         # them, bars with long notes), long notes turned
                                         # into taps, bars of sections copied (of them,
                                         # backwards), rows whose chords were capped, chord
                                         # taps out of jacks (of them, moved to a free lane),
                                         # bars aligned with the bars that sound like them,
                                         # chord taps moved to a stronger onset, taps
                                         # made long notes up to the share asked,
                                         # bars thinned to one or two onset rows,
                                         # rows the model doubted emptied, rows it
                                         # wanted filled (evaluate.py reports them per
                                         # song)


@torch.no_grad()
def denoiser_probs(model, x: np.ndarray, mel: torch.Tensor, s: float, b: float) -> np.ndarray:
    """p(x0 | x) for one window: [L, K, 5] float64."""
    STATS["passes"] += 2 if getattr(model, "guidance", 0) else 1     # guidance: two passes
    device = mel.device
    was_training = model.training
    model.eval()
    logits = model(torch.as_tensor(x, dtype=torch.long, device=device)[None], mel[None],
                   torch.tensor([s], dtype=torch.float32, device=device),
                   torch.tensor([b], dtype=torch.float32, device=device))
    model.train(was_training)
    return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy().astype(np.float64)


@torch.no_grad()
def denoiser_probs_batch(model, xs: np.ndarray, mel: torch.Tensor, s: float,
                         b: float) -> np.ndarray:
    """p(x0 | x) for k windows of the same rows at once (one forward pass of k): [k, L, K, 5]."""
    k = len(xs)
    STATS["passes"] += k * (2 if getattr(model, "guidance", 0) else 1)
    device = mel.device
    was_training = model.training
    model.eval()
    logits = model(torch.as_tensor(xs, dtype=torch.long, device=device),
                   mel[None].expand(k, -1, -1),
                   torch.full((k,), float(s), dtype=torch.float32, device=device),
                   torch.full((k,), float(b), dtype=torch.float32, device=device))
    model.train(was_training)
    return torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)


ORDERS = ("random", "confidence", "noisy", "block")
SCHEDULES = ("linear", "cosine")


def open_share(t: int, steps: int, schedule: str = "linear") -> float:
    """The share of the MASK cells still left that open at step t (steps count down to 1).
    linear: 1/t, so every step opens about as many cells (the reverse of the forward
    process, §4.8). cosine: the window's MASK share is cos(pi/2 (steps - t) / steps) before
    step t (MaskGIT's schedule): few cells while little of the chart is in view, more as
    it fills (DECISIONS 2026-11-05). Step 1 opens what is left."""
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")
    if t <= 1:
        return 1.0
    if schedule == "linear":
        return 1.0 / t
    before = math.cos(math.pi / 2 * (steps - t) / steps)
    after = math.cos(math.pi / 2 * (steps - t + 1) / steps)
    return 1.0 - after / before


def steps_name(steps: int) -> str:
    """How file and directory names show a step count: 128, or seq for steps 0."""
    return "seq" if steps <= 0 else str(steps)


def _class_weight(hold_bias: float, empty_bias: float) -> np.ndarray | None:
    """Multipliers on p(class) for hold_bias / empty_bias (None when both are 0)."""
    if hold_bias == 0 and empty_bias == 0:
        return None
    hold = float(np.exp(min(hold_bias, 20.0)))
    return np.array([float(np.exp(min(empty_bias, 20.0))), 1.0, hold, hold, hold])


def _spread(cells: np.ndarray, count: int, group: np.ndarray,
            rng: np.random.Generator) -> np.ndarray:
    """count of the cells, at most one per group as long as groups last: random
    round robin (first a random cell of each group, groups in random order, then
    second cells, ...)."""
    if count <= 0:
        return cells[:0]
    perm = rng.permutation(len(cells))
    g = np.asarray(group)[perm]
    by_group = np.argsort(g, kind="stable")             # groups together, each in perm order
    sorted_g = g[by_group]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(sorted_g)) + 1])
    sizes = np.diff(np.concatenate([starts, [len(g)]]))
    rank = np.empty(len(g), dtype=np.int64)             # rank of each (permuted) cell in its group
    rank[by_group] = np.arange(len(g)) - np.repeat(starts, sizes)
    by_rank = perm[np.argsort(rank, kind="stable")]
    return cells[np.sort(by_rank[:count])]


def _open_cells(x: np.ndarray, pick: np.ndarray, probs: np.ndarray, rng: np.random.Generator,
                left_closed: bool, right_closed: bool, weight: np.ndarray | None,
                row_bias: np.ndarray | None = None,
                row_onset: np.ndarray | None = None) -> None:
    """Draw the picked cells from probs under the grammar; cells of one step go lane by
    lane, left to right, so each sees the neighbours opened before it. row_bias [L]: an
    extra log bias on EMPTY per row (sample_window's row_empty_bias); row_onset [L]: a log
    penalty on the onset classes (TAP, HOLD_START) per row (row_onset_bias), which leaves
    the body and release of a long note as they were."""
    for c, k in pick[np.lexsort((pick[:, 0], pick[:, 1]))]:
        left = _neighbour(x[c - 1, k]) if c > 0 else (EMPTY if left_closed else None)
        right = _neighbour(x[c + 1, k]) if c + 1 < L else (EMPTY if right_closed else None)
        ok = allowed(left, right)
        p = probs[c, k] * ok
        if weight is not None:
            p = p * weight
        if row_bias is not None and row_bias[c] != 0:
            p = p.copy()
            p[EMPTY] *= float(np.exp(min(row_bias[c], 20.0)))
        if row_onset is not None and row_onset[c] != 0:
            p = p.copy()
            p[[TAP, HOLD_START]] *= float(np.exp(-min(row_onset[c], 20.0)))
        p = p / p.sum() if p.sum() > 0 else ok / ok.sum()
        x[c, k] = rng.choice(N_CLASSES, p=p)


def sample_window(model, x: np.ndarray, mel: torch.Tensor, s: float, b: float, *,
                  steps: int = 32, order: str = "random", rng: np.random.Generator | None = None,
                  left_closed: bool = True, right_closed: bool = True,
                  temperature: float = 1.0, hold_bias: float = 0.0, empty_bias: float = 0.0,
                  spread: bool = False, row_empty_bias: np.ndarray | None = None,
                  row_onset_bias: np.ndarray | None = None,
                  schedule: str = "linear") -> np.ndarray:
    """Fill the MASK cells of one window. Cells that are not MASK are kept as they are.

    x      [L, K] tokens: MASK where to generate, PAD past the end of the song
    mel    [L * 4, n_mels] tensor on the model's device
    steps  forward passes for the window. 0: one cell per pass ("sequential"), so no two
           cells are ever drawn from the same prediction: the ceiling of parallel
           sampling for the order, at one pass per MASK cell (1,152-1,536 per window)
    order  "random": each MASK cell opens with probability 1/t at step t (§4.8)
           "confidence": the round(n / t) most confident MASK cells open (MaskGIT, 큐 9)
           "noisy": the same count, ranked by log confidence + temperature * (t / steps) *
                    Gumbel noise (MaskGIT's choice temperature): close to random early,
                    close to confidence late. temperature 0 = "confidence"
           "block": beats (D = 12 rows) left to right; each beat's MASK cells open in
                    random order over its share of the steps (the steps go to the beats
                    in proportion to their MASK cells, at least one each), with every
                    beat before it complete and every beat after it still MASK
                    (semi-autoregressive, as block diffusion / LLaDA's semi-AR sampling)
    spread: cells that open in the same step come from different beats ("random") or
           different rows ("block") as long as there are enough of them; how many open
           stays as without it, only which go together changes (same forward passes)
    left_closed / right_closed: whether the window edge is a song edge, where a
           hold cannot come in or stay open.
    hold_bias: added to the log probability of START, BODY and END wherever a cell has
           a choice (where the grammar forces a hold to go on, all of its options are
           hold classes and the bias cancels). -inf: no holds.
    empty_bias: added to the log probability of EMPTY the same way: > 0 fewer notes,
           < 0 more (to compare samplers at the same density). Biases change what a cell
           becomes, never which cells open (the confidence score is unbiased).
    row_empty_bias: [L] more of the same per row, on top of empty_bias (generate_song's
           loud_bias: fewer notes where the music is quiet)
    row_onset_bias: [L] subtracted from the log probability of TAP and HOLD_START per row
           (generate_song's onset_bias): fewer notes start there, while long notes that
           pass through go on (an EMPTY bias would also cut their bodies)
    schedule: how many cells open at each step (open_share): "linear" as above, "cosine"
           few at first and more later; for "random", "confidence" and "noisy" ("block"
           and steps 0 keep their own)
    """
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")
    x = np.array(x, dtype=np.int64)
    rng = rng or np.random.default_rng()
    weight = _class_weight(hold_bias, empty_bias)
    if order == "block":
        _sample_blocks(model, x, mel, s, b, steps, rng, left_closed, right_closed, weight, spread,
                       row_empty_bias, row_onset_bias)
        return x
    sequential = steps <= 0
    if sequential:
        steps = int((x == MASK).sum())
    for t in range(steps, 0, -1):
        todo = np.argwhere(x == MASK)
        if len(todo) == 0:
            break
        probs = denoiser_probs(model, x, mel, s, b)
        if t == 1:
            pick = todo
        elif order == "random":
            if sequential:
                pick = todo[[int(rng.integers(len(todo)))]]
            else:
                share = 1.0 / t if schedule == "linear" else open_share(t, steps, schedule)
                chosen = rng.random(len(todo)) < share
                if schedule != "linear" and not chosen.any():    # no pass spent on nothing
                    chosen[int(rng.integers(len(todo)))] = True
                pick = (_spread(todo, int(chosen.sum()), todo[:, 0] // D, rng) if spread
                        else todo[chosen])
        else:
            score = np.log(probs[todo[:, 0], todo[:, 1]].max(axis=-1) + 1e-12)
            if order == "noisy" and temperature > 0:
                score = score + temperature * (t / steps) * rng.gumbel(size=len(todo))
            count = round(len(todo) / t) if schedule == "linear" else round(
                len(todo) * open_share(t, steps, schedule))
            pick = todo[np.argsort(-score, kind="stable")[:max(1, count)]]
        _open_cells(x, pick, probs, rng, left_closed, right_closed, weight, row_empty_bias,
                    row_onset_bias)
    return x


def _block_steps(counts: np.ndarray, steps: int) -> np.ndarray:
    """steps over blocks in proportion to their MASK cells, at least one each;
    steps 0: one per MASK cell."""
    if steps <= 0:
        return counts.copy()
    cum = np.concatenate([[0], np.cumsum(counts)])
    edges = np.round(steps * cum / cum[-1]).astype(np.int64)
    return np.maximum(np.diff(edges), 1)


def _sample_blocks(model, x: np.ndarray, mel: torch.Tensor, s: float, b: float, steps: int,
                   rng: np.random.Generator, left_closed: bool, right_closed: bool,
                   weight: np.ndarray | None, spread: bool,
                   row_bias: np.ndarray | None = None,
                   row_onset: np.ndarray | None = None) -> None:
    """order="block" for sample_window: x is filled in place."""
    open_rows = np.flatnonzero((x == MASK).any(axis=1))
    if len(open_rows) == 0:
        return
    blocks = np.unique(open_rows // D)
    counts = np.array([int((x[blk * D:(blk + 1) * D] == MASK).sum()) for blk in blocks])
    for blk, n_steps in zip(blocks, _block_steps(counts, steps), strict=True):
        lo = blk * D
        for t in range(int(n_steps), 0, -1):
            todo = np.argwhere(x[lo:lo + D] == MASK)
            if len(todo) == 0:
                break
            todo[:, 0] += lo
            probs = denoiser_probs(model, x, mel, s, b)
            if t == 1:
                pick = todo
            elif steps <= 0:
                pick = todo[[int(rng.integers(len(todo)))]]
            else:
                chosen = rng.random(len(todo)) < 1.0 / t
                pick = (_spread(todo, int(chosen.sum()), todo[:, 0], rng) if spread
                        else todo[chosen])
            _open_cells(x, pick, probs, rng, left_closed, right_closed, weight, row_bias,
                        row_onset)


def _lane_sets(free: list[int], n: int, p_tap: np.ndarray, p_empty: np.ndarray,
               temperature: float, rng: np.random.Generator,
               bonus: np.ndarray | None = None) -> tuple[int, ...]:
    """Pick n of the free lanes for the taps of one row: the model's cells are
    independent given the context, so a lane set scores sum log p(TAP) over its lanes
    + sum log p(EMPTY) over the other free lanes (+ bonus[k] for each chosen lane k);
    sampled at the temperature (0 = the best set)."""
    sets = list(combinations(free, n))
    score = np.array([sum(np.log(p_tap[k] + 1e-12) for k in c)
                      + sum(np.log(p_empty[k] + 1e-12) for k in free if k not in c)
                      + (sum(bonus[k] for k in c) if bonus is not None else 0.0)
                      for c in sets])
    if temperature <= 0:
        return sets[int(np.argmax(score))]
    w = np.exp((score - score.max()) / temperature)
    return sets[int(rng.choice(len(sets), p=w / w.sum()))]


# Long-note rules by target SR, from the human charts (docs/_stats/hold_stats.csv, train):
# min_hold is about the 10th percentile of long-note length (Easy 6, Normal 5, Hard and
# up 3 cells), release_gap keeps the next press in a lane at least 6 cells (Easy) or 3
# cells after a release, as for 99% (Easy) and 97% (all grades) of human long notes.
HOLD_RULES = ((2.0, 6, 5), (2.7, 5, 2), (float("inf"), 3, 2))   # (SR below, min_hold, gap)


def hold_rules(s: float) -> tuple[int, int]:
    """(min_hold, release_gap) for a target SR."""
    return next((m, g) for upper, m, g in HOLD_RULES if s < upper)


def clean_holds(song: np.ndarray, *, min_hold: int = 3, release_gap: int = 2) -> np.ndarray:
    """Long notes as players expect them; [n_rows, K] tokens, changed in place.

    1. A release followed by an onset in its lane with fewer than release_gap empty
       cells between moves back until there are release_gap (the onset wins, as in
       the tokenizer's collision rule).
    2. A hold shorter than min_hold cells (1/12 beat each) becomes a tap at its start.
    Onsets never move, so the rhythm, F1 and the lane patterns stay as they were;
    only releases change. The grammar holds throughout.
    """
    onset_classes = (TAP, HOLD_START)
    for k in range(song.shape[1]):
        col = song[:, k]
        for start in np.flatnonzero(col == HOLD_START):
            end = start + 1
            while end < len(col) and col[end] == HOLD_BODY:
                end += 1
            if end >= len(col) or col[end] != HOLD_END:
                continue                                  # open at the edge: leave it
            if release_gap > 0:
                ahead = np.flatnonzero(np.isin(col[end + 1:end + 1 + release_gap], onset_classes))
                if len(ahead):
                    new_end = end + 1 + int(ahead[0]) - release_gap - 1
                    col[max(new_end, start) + 1:end + 1] = EMPTY
                    if new_end > start:
                        col[new_end] = HOLD_END
                    end = max(new_end, start)
            if end - start < max(min_hold, 1):
                col[start] = TAP
                col[start + 1:end + 1] = EMPTY
    return song


def _after_release(song: np.ndarray, row: int, lane: int, release_gap: int) -> bool:
    """True if an onset at (row, lane) would come too soon after a release in its lane."""
    if release_gap <= 0:
        return False
    return bool(np.any(song[max(0, row - release_gap):row, lane] == HOLD_END))


def _free_lanes(song: np.ndarray, row: int, release_gap: int) -> tuple[list[int], int]:
    """(lanes whose cell may hold a tap of this row, taps among them). A row has a lane
    choice when 0 < taps < len(lanes): its taps can move, holds and the rest never do."""
    cells = song[row]
    free = [k for k in range(K) if cells[k] in (EMPTY, TAP)
            and not _after_release(song, row, k, release_gap)]
    return free, int(sum(cells[k] == TAP for k in free))


def lane_choice_rows(song: np.ndarray, n_rows: int, release_gap: int = 0) -> list[tuple]:
    """(row, free lanes, taps) of every row before n_rows that has a lane choice."""
    out = []
    for row in range(min(n_rows, len(song))):
        free, n = _free_lanes(song, row, release_gap)
        if 0 < n < len(free):
            out.append((row, free, n))
    return out


def jack_bonus(song: np.ndarray, row: int, jack_bias: float) -> np.ndarray | None:
    """Log-score bonus per lane for repeating the lanes of the previous onset row, if
    it is at most a beat (D cells) earlier; None when there is nothing to add."""
    if jack_bias == 0:
        return None
    onset = np.isin(song[max(0, row - D):row], (TAP, HOLD_START)).any(axis=1)
    hits = np.flatnonzero(onset)
    if len(hits) == 0:
        return None
    prev = song[max(0, row - D) + hits[-1]]
    return np.where(np.isin(prev, (TAP, HOLD_START)), jack_bias, 0.0)


def unit_temperature(song: np.ndarray, row: int, temperature: float,
                     inner: float | None = None, unit: int = D) -> float:
    """The lane temperature of a row (2026-11-17 (1)): the lane passes draw the first onset
    row of each unit (unit cells from row 0, a beat by default) at `temperature` and its later
    onset rows at `inner`, so a figure is picked freely where it starts and then followed
    rather than drawn again row by row; inner None: every row at temperature."""
    if inner is None:
        return temperature
    a = row - row % unit
    return inner if bool(np.isin(song[a:row], (TAP, HOLD_START)).any()) else temperature


def forward_lanes(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                  n_cells: int, *, temperature: float = 0.5, rng: np.random.Generator | None = None,
                  release_gap: int = 0, past: int = L - L // 4,
                  jack_bias: float = 0.0,
                  inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """Choose the lanes of every row with a lane choice once more, left to right.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place and returned
    frames    [n_rows * r, n_mels] tensor on the model's device; beat_len(row0) -> b
    For each such row, in time order: a window that starts `past` rows earlier (as far
    as the song allows) in which the row's free cells are MASK, the rows before it are
    as this pass left them, and every later row with a lane choice has its free cells
    MASK too. So the model sees the lanes chosen so far and where the later notes are
    not (their empty rows, holds and fixed chords), but not the lanes sampling gave
    the later taps, which were drawn with little context. The row's n lanes are then
    chosen as in refine_lanes (_lane_sets at the temperature). Rhythm, chord sizes and
    holds stay; with release_gap, taps keep out of the cells just after a release.
    One forward pass per row; pattern_probe.py's "past+rhythm" context measures how
    well the model chooses lanes this way on human charts.
    """
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    todo = lane_choice_rows(song, n_cells, release_gap)
    waiting = np.zeros(song.shape, dtype=bool)          # free cells of rows not chosen yet
    for row, free, _ in todo:
        waiting[row, free] = True
    for row, free, n in todo:
        w0 = int(np.clip(row - past, 0, len(song) - L))
        x = song[w0:w0 + L].astype(np.int64).copy()
        x[waiting[w0:w0 + L]] = MASK
        ref_fill(frames, song, w0, w0 + L, fpc)         # the reference: the lanes as they are now
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        p = probs[row - w0]
        t = unit_temperature(song, row, temperature, inner_temperature, unit)
        chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], t, rng,
                            jack_bonus(song, row, jack_bias))
        song[row, free] = EMPTY
        song[row, list(chosen)] = TAP
        waiting[row] = False
    return song


def refine_lanes(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                 n_cells: int, *, sweeps: int = 2, temperature: float = 0.5, stride: int = 8,
                 rng: np.random.Generator | None = None, release_gap: int = 0,
                 jack_bias: float = 0.0,
                 inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """Re-choose which lanes the taps of each row use; rhythm, chord sizes and holds stay.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place and returned
    frames    [n_rows * r, n_mels] tensor on the model's device; beat_len(row0) -> b
    Windows of L rows at a stride of L / 2; each window re-chooses the rows of its
    middle half (the first and last window also their outer quarter), so every row
    is decided with context on both sides. Within a window, one pass per residue
    class of the row index mod stride: those rows' free cells (TAP or EMPTY) become
    MASK and the rest of the chart stays visible; rows that far apart barely
    constrain each other. Changing a TAP into EMPTY or back never breaks the hold
    grammar, so holds are left exactly as they are; with release_gap, a tap is not
    moved into the cells just after a release in its lane (clean_holds' rule).
    """
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    half, quarter = L // 2, L // 4
    for _ in range(sweeps):
        w0 = 0
        while True:
            last = w0 + L >= n_cells
            lo = 0 if w0 == 0 else w0 + quarter
            hi = min(w0 + L, n_cells) if last else w0 + 3 * quarter
            for j in rng.permutation(stride):
                todo = []
                for row in range(lo + (j - lo) % stride, hi, stride):
                    free, n = _free_lanes(song, row, release_gap)
                    if 0 < n < len(free):
                        todo.append((row, free, n))
                if not todo:
                    continue
                x = song[w0:w0 + L].astype(np.int64).copy()
                for row, free, _ in todo:
                    x[row - w0, free] = MASK
                ref_fill(frames, song, w0, w0 + L, fpc)
                probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
                for row, free, n in todo:
                    p = probs[row - w0]
                    t = unit_temperature(song, row, temperature, inner_temperature, unit)
                    chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], t, rng,
                                        jack_bonus(song, row, jack_bias))
                    song[row, free] = EMPTY
                    song[row, list(chosen)] = TAP
            if last:
                break
            w0 += half
    return song


def forward_lanes_k(model, songs: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                    n_cells: int, *, temperature: float = 0.5,
                    rng: np.random.Generator | None = None, release_gap: int = 0,
                    past: int = L - L // 4, jack_bias: float = 0.0,
                    inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """forward_lanes for k versions of one song at once (choose_lanes).

    songs     [k, n_rows, K]: the same rhythm, chord sizes and holds (they start as copies),
              changed in place and returned. They have the same rows to choose, so each
              row's k windows go through the model in one pass; every version draws its
              own lanes (the one rng in turn), so the versions part as they go.
    """
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    k = len(songs)
    todo = lane_choice_rows(songs[0], n_cells, release_gap)
    waiting = np.zeros(songs[0].shape, dtype=bool)
    for row, free, _ in todo:
        waiting[row, free] = True
    for row, free, n in todo:
        w0 = int(np.clip(row - past, 0, songs.shape[1] - L))
        xs = songs[:, w0:w0 + L].astype(np.int64).copy()
        xs[:, waiting[w0:w0 + L]] = MASK
        probs = denoiser_probs_batch(model, xs, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        for i in range(k):
            p = probs[i, row - w0]
            t = unit_temperature(songs[i], row, temperature, inner_temperature, unit)
            chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], t, rng,
                                jack_bonus(songs[i], row, jack_bias))
            songs[i, row, free] = EMPTY
            songs[i, row, list(chosen)] = TAP
        waiting[row] = False
    return songs


def refine_lanes_k(model, songs: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                   n_cells: int, *, sweeps: int = 2, temperature: float = 0.5, stride: int = 8,
                   rng: np.random.Generator | None = None, release_gap: int = 0,
                   jack_bias: float = 0.0,
                   inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """refine_lanes for k versions of one song at once (as forward_lanes_k): the rows a pass
    re-chooses are the same in every version (taps and holds stay), their k windows one
    forward pass, each version's lanes its own draw."""
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    half, quarter = L // 2, L // 4
    for _ in range(sweeps):
        w0 = 0
        while True:
            last = w0 + L >= n_cells
            lo = 0 if w0 == 0 else w0 + quarter
            hi = min(w0 + L, n_cells) if last else w0 + 3 * quarter
            for j in rng.permutation(stride):
                todo = []
                for row in range(lo + (j - lo) % stride, hi, stride):
                    free, n = _free_lanes(songs[0], row, release_gap)
                    if 0 < n < len(free):
                        todo.append((row, free, n))
                if not todo:
                    continue
                xs = songs[:, w0:w0 + L].astype(np.int64).copy()
                for row, free, _ in todo:
                    xs[:, row - w0, free] = MASK
                probs = denoiser_probs_batch(model, xs, frames[w0 * fpc:(w0 + L) * fpc], s,
                                             beat_len(w0))
                for i in range(len(songs)):
                    for row, free, n in todo:
                        p = probs[i, row - w0]
                        t = unit_temperature(songs[i], row, temperature, inner_temperature, unit)
                        chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], t, rng,
                                            jack_bonus(songs[i], row, jack_bias))
                        songs[i, row, free] = EMPTY
                        songs[i, row, list(chosen)] = TAP
            if last:
                break
            w0 += half
    return songs


def refine_rows(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len, lo: int,
                hi: int, *, sweeps: int = 2, temperature: float = 0.5, stride: int = 8,
                rng: np.random.Generator | None = None, release_gap: int = 0,
                jack_bias: float = 0.0,
                inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """refine_lanes on the rows lo..hi-1 alone (choose_lanes' seams): in one window of L rows
    centred on them (as far as the song allows), those rows' lanes are chosen again per
    residue class mod stride with the rest of the chart visible, `sweeps` times. Rhythm,
    chord sizes and holds stay. Changes song in place and returns it."""
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    w0 = int(np.clip((lo + hi) // 2 - L // 2, 0, len(song) - L))
    lo, hi = max(lo, w0), min(hi, w0 + L)
    for _ in range(sweeps):
        for j in rng.permutation(stride):
            todo = []
            for row in range(lo + (j - lo) % stride, hi, stride):
                free, n = _free_lanes(song, row, release_gap)
                if 0 < n < len(free):
                    todo.append((row, free, n))
            if not todo:
                continue
            x = song[w0:w0 + L].astype(np.int64).copy()
            for row, free, _ in todo:
                x[row - w0, free] = MASK
            probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
            for row, free, n in todo:
                p = probs[row - w0]
                t = unit_temperature(song, row, temperature, inner_temperature, unit)
                chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], t, rng,
                                    jack_bonus(song, row, jack_bias))
                song[row, free] = EMPTY
                song[row, list(chosen)] = TAP
    return song


LANE_SEAM = 2 * D               # choose_lanes: rows on each side of a seam chosen again


def lane_spans(n_cells: int) -> list[tuple[int, int]]:
    """(start, end) of the spans choose_lanes keeps one version of the lanes for: they begin
    at row 0 and at half a window past every window start of a judge (L/2, L/2 + L, ...),
    so the seams between versions lie in the middle of the 8-bar windows a judge scores. A
    span is chosen by the window of L rows from its start."""
    bounds = [0, *range(L // 2, n_cells, L), n_cells]
    return [(a, b) for a, b in pairwise(bounds) if b > a]


def choose_lanes(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                 n_cells: int, select, k: int, *, lanes: str = "forward", refine: int = 2,
                 temperature: float = 0.5, forward_temperature: float | None = None,
                 rng: np.random.Generator | None = None, release_gap: int = 0,
                 jack_bias: float = 0.0, seam: int = LANE_SEAM,
                 inner_temperature: float | None = None, unit: int = D) -> np.ndarray:
    """The lane passes on k versions of the song at once, the song then put together from
    the versions a judge likes (generate_song's and relane_song's lane_select).

    The versions start as copies of song: forward_lanes_k if lanes == "forward" (at
    forward_temperature, default temperature), refine_lanes_k `refine` sweeps, so they share
    the rhythm, chord sizes and holds and each has lanes of its own, drawn as the plain
    passes draw them. Each span of lane_spans keeps the version whose window
    select(cands, mel, b) scores lowest (a [k] array; cands are the k windows of L rows
    from the span's start). Where the versions on the two sides of a seam differ, the
    rows within `seam` of it are chosen again with both sides visible (refine_rows,
    max(refine, 1) sweeps), so no lane pattern breaks there; the seams lie mid-window,
    where a judge scoring the chart would see what is left of them. Changes song in
    place and returns it; STATS lane_select_windows, lane_select_gain (as select_gain)
    and lane_seams.
    """
    rng = rng or np.random.default_rng()
    r = model.config.frames_per_cell
    songs = np.repeat(song[None], k, axis=0)
    if lanes == "forward":
        forward_lanes_k(model, songs, frames, s, beat_len, n_cells, rng=rng,
                        release_gap=release_gap, jack_bias=jack_bias,
                        temperature=temperature if forward_temperature is None
                        else forward_temperature, inner_temperature=inner_temperature,
                        unit=unit)
    if refine:
        refine_lanes_k(model, songs, frames, s, beat_len, n_cells, sweeps=refine,
                       temperature=temperature, rng=rng, release_gap=release_gap,
                       jack_bias=jack_bias, inner_temperature=inner_temperature, unit=unit)
    kept = []
    for a, b in lane_spans(n_cells):
        scores = np.asarray(select([songs[i, a:a + L] for i in range(k)],
                                   frames[a * r:(a + L) * r], beat_len(a)), dtype=np.float64)
        best = int(np.argmin(scores))
        STATS["lane_select_windows"] += 1
        STATS["lane_select_gain"] += float(scores.mean() - scores[best])
        song[a:b] = songs[best, a:b]
        kept.append((a, best))
    for (_, left), (a, right) in pairwise(kept):
        if left != right:
            STATS["lane_seams"] += 1
            refine_rows(model, song, frames, s, beat_len, max(0, a - seam),
                        min(n_cells, a + seam), sweeps=max(1, refine), temperature=temperature,
                        rng=rng, release_gap=release_gap, jack_bias=jack_bias,
                        inner_temperature=inner_temperature, unit=unit)
    return song


def relane_song(model, tokens: np.ndarray, mel: np.ndarray, s: float, timing_points,
                cell_offset: int, n_cells: int, *, lanes: str = "forward", refine: int = 2,
                lane_temperature: float = 0.5, forward_temperature: float | None = None,
                jack_bias: float = 0.0, release_gap: int | None = None, seed: int = 0,
                genre: int | None = None, mapper: int | None = None, stats=None,
                style_guidance: float = 0.0, lane_guidance: float | None = None,
                select=None, select_k: int = 1, inner_temperature: float | None = None,
                unit: int = D) -> np.ndarray:
    """generate_song's lane passes once more on a chart drawn with them, before its later
    passes ([n_chunks, L, K] tokens, e.g. an evaluate.py charts.npz of a run without them):
    forward_lanes if lanes == "forward" (at forward_temperature, default lane_temperature),
    refine_lanes `refine` sweeps at lane_temperature, with lane_guidance (default
    style_guidance) towards the style / stats. forward_lanes chooses the lanes of every
    row with a choice from the rhythm, chord sizes and holds alone (the lanes the chart
    had never enter), so the chart gets lanes as its run would have drawn them; with
    select and select_k > 1 they are chosen as generate_song's lane_select (choose_lanes).
    release_gap: default hold_rules(s)'s, as generate_song's. inner_temperature and unit:
    the onset rows after the first of each unit at inner_temperature (unit_temperature), in
    every lane pass. A new array."""
    lane_model = None
    if lane_guidance is not None and lane_guidance != style_guidance:
        lane_model = Styled(model, genre, mapper, lane_guidance, stats=stats)
    if genre is not None or mapper is not None or style_guidance or stats is not None:
        model = Styled(model, genre, mapper, style_guidance, stats=stats)
    lane_model = lane_model or model
    song = np.concatenate([np.asarray(tokens, dtype=np.int64).reshape(-1, K),
                           np.full((L, K), PAD, dtype=np.int64)])
    frames, _ = _song_frames(model, mel, len(song))
    beat_len = _beat_len_fn(timing_points, cell_offset)
    release_gap = hold_rules(s)[1] if release_gap is None else release_gap
    rng = np.random.default_rng([seed, 1])            # not post_song's stream for this seed
    if select is not None and select_k > 1 and (lanes == "forward" or refine):
        choose_lanes(lane_model, song, frames, s, beat_len, n_cells, select, select_k,
                     lanes=lanes, refine=refine, temperature=lane_temperature,
                     forward_temperature=forward_temperature, rng=rng,
                     release_gap=release_gap, jack_bias=jack_bias,
                     inner_temperature=inner_temperature, unit=unit)
    else:
        if lanes == "forward":
            forward_lanes(lane_model, song, frames, s, beat_len, n_cells, rng=rng,
                          release_gap=release_gap, jack_bias=jack_bias,
                          temperature=lane_temperature if forward_temperature is None
                          else forward_temperature, inner_temperature=inner_temperature,
                          unit=unit)
        if refine:
            refine_lanes(lane_model, song, frames, s, beat_len, n_cells, sweeps=refine,
                         temperature=lane_temperature, rng=rng, release_gap=release_gap,
                         jack_bias=jack_bias, inner_temperature=inner_temperature, unit=unit)
    return song[:-L].reshape(np.shape(tokens)).astype(np.int8)


HOLD_REACH = L // 4             # refine_holds looks at most 8 beats past an onset


def _hold_groups(song: np.ndarray, n_cells: int, min_hold: int, release_gap: int):
    """refine_holds' order: windows as in refine_lanes (each deciding the onsets in its
    middle half), one lane at a time, every other onset of it. Yields (w0, lane, todo),
    todo = [(onset row, limit, candidate release rows)], built from the song as it is
    when the group comes up."""
    half, quarter = L // 2, L // 4
    w0 = 0
    while True:
        last = w0 + L >= n_cells
        lo = 0 if w0 == 0 else w0 + quarter
        hi = min(w0 + L, n_cells) if last else w0 + 3 * quarter
        for k in range(K):
            col = song[:, k]
            onset_rows = np.flatnonzero(np.isin(col[:n_cells], (TAP, HOLD_START)))
            for parity in (0, 1):
                todo = []
                for i, r in enumerate(onset_rows):
                    if not lo <= r < hi or i % 2 != parity:
                        continue
                    nxt = onset_rows[i + 1] if i + 1 < len(onset_rows) else n_cells
                    limit = min(nxt, r + HOLD_REACH, n_cells, w0 + L)
                    if col[r] == HOLD_START and np.any(col[r + 1:limit] == HOLD_BODY) \
                            and not np.any(col[r + 1:limit] == HOLD_END):
                        continue                    # a long note reaching past the limit stays
                    top = limit - 1 - (release_gap if limit == nxt < n_cells else 0)
                    todo.append((int(r), int(limit), np.arange(r + max(min_hold, 1), top + 1)))
                if todo:
                    yield w0, k, todo
        if last:
            break
        w0 += half


def refine_holds(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                 n_cells: int, *, temperature: float = 1.0, release_temperature: float = 0.5,
                 min_hold: int = 3, release_gap: int = 2, hold_bias: float = 0.0,
                 hold_share: float | None = None, only_more: bool = False,
                 rng: np.random.Generator | None = None) -> int:
    """Decide again, for every onset, tap or long note and where it is released, with the
    rest of the chart in view; onsets never move. Returns how many onsets changed.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place
    For one lane at a time, every other onset of the lane has its cells MASK from the
    onset up to the next onset in the lane (at most HOLD_REACH cells); everything else,
    the other lanes included, stays visible (_hold_groups). Two questions, one forward
    pass each:
      1. tap or long note: p(START) against p(TAP) on the onset cell (+ hold_bias, at
         temperature);
      2. for the long notes, with START now visible and the rest still MASK: the release
         at e with probability p(END at e) (at release_temperature, 0: the likeliest),
         over the e with e - onset >= min_hold and release_gap empty cells before the
         next onset (clean_holds' rules); none left: a tap.
    hold_share: instead of 1, the long notes go to the round(hold_share * onsets)
    onsets with the highest p(START) / (p(START) + p(TAP)) in a first sweep: as many
    long notes as asked, where the model expects them most (human charts pick a long-note
    style per chart: 7% have none and 10% have more than 47%; the sampler gives every
    song about 15%, 2026-10-04).
    only_more (with a hold_share): the long notes there stay as they are and only taps
    become long notes, the taps with the highest p(START) / (p(START) + p(TAP)) (asked as
    above, the long notes visible), as many as the share asks beyond those already there,
    none if there are as many, none shorter than the guidelines ask of the grade: a chart
    with too few long notes gets more, where the model expects them most, and the rest
    stays as sampled. With the chart stats the model follows the long-note share asked for
    up to about 0.2 and falls short above it (0.43 asked, 0.30 in the default's charts; 0.71
    asked, 0.33: 240 val songs, 2026-10-12).
    A long note has one release, so p(END at e) is the model's distribution of where it
    ends. Scoring whole paths instead (sum log p(BODY) ... log p(END) against sum log
    p(EMPTY)) charged every body cell for the model's doubt whether there is a long note
    at all, and cut long notes by 40% on 8 val songs (2026-10-04).
    """
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    changed = 0

    def pick(logit: np.ndarray, temp: float) -> int:
        if temp <= 0:
            return int(np.argmax(logit))
        w = np.exp((logit - logit.max()) / temp)
        return int(rng.choice(len(logit), p=w / w.sum()))

    def masked(w0: int, k: int, todo: list) -> np.ndarray:
        x = song[w0:w0 + L].astype(np.int64).copy()
        for r, limit, _ in todo:
            x[r - w0:limit - w0, k] = MASK
        return x

    if only_more:
        if hold_share is None:
            raise ValueError("only_more needs a hold_share")
        return _more_holds(model, song, frames, s, beat_len, n_cells, hold_share=hold_share,
                           min_hold=min_hold, release_gap=release_gap, masked=masked, pick=pick,
                           release_temperature=release_temperature)
    chosen = None
    if hold_share is not None:
        p_hold = {}
        for w0, k, todo in _hold_groups(song, n_cells, min_hold, release_gap):
            probs = denoiser_probs(model, masked(w0, k, todo),
                                   frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
            for r, _, ends in todo:
                if len(ends):
                    p = probs[r - w0, k]
                    p_hold[(r, k)] = p[HOLD_START] / (p[HOLD_START] + p[TAP] + 1e-12)
        want = int(np.rint(hold_share * np.isin(song[:n_cells], (TAP, HOLD_START)).sum()))
        chosen = set(sorted(p_hold, key=p_hold.get, reverse=True)[:max(want, 0)])

    for w0, k, todo in _hold_groups(song, n_cells, min_hold, release_gap):
        mel = frames[w0 * fpc:(w0 + L) * fpc]
        x = masked(w0, k, todo)
        if chosen is not None:
            held = [len(ends) > 0 and (r, k) in chosen for r, _, ends in todo]
        else:
            probs = denoiser_probs(model, x, mel, s, beat_len(w0))
            held = []
            for r, _, ends in todo:
                p = probs[r - w0, k]
                logit = np.log(np.array([p[TAP], p[HOLD_START] * np.exp(min(hold_bias, 20.0))])
                               + 1e-12)
                held.append(len(ends) > 0 and pick(logit, temperature) == 1)
        if any(held):
            for (r, _, _), h in zip(todo, held, strict=True):
                if h:
                    x[r - w0, k] = HOLD_START
            probs = denoiser_probs(model, x, mel, s, beat_len(w0))
        for (r, limit, ends), h in zip(todo, held, strict=True):
            new = np.full(limit - r, EMPTY, dtype=np.int64)
            if h:
                e = int(ends[pick(np.log(probs[ends - w0, k, HOLD_END] + 1e-12),
                                  release_temperature)])
                new[0], new[1:e - r], new[e - r] = HOLD_START, HOLD_BODY, HOLD_END
            else:
                new[0] = TAP
            if not np.array_equal(song[r:limit, k], new):
                song[r:limit, k] = new
                changed += 1
    STATS["changed_holds"] += changed
    return changed


def _more_holds(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                n_cells: int, *, hold_share: float, min_hold: int, release_gap: int, masked,
                pick, release_temperature: float) -> int:
    """refine_holds(only_more=True): taps made long notes up to hold_share of the onsets, each
    at least the guidelines' shortest long note for the grade (playability.LN_MIN_BEATS, at
    180 BPM: Easy 1 beat, Normal 1/2, Hard 1/4) as well as min_hold, and none held through a
    row that holds the grade's chord cap already (playability.chord_cap, note starts and long
    notes held counting: Easy and Normal 2, Hard 3), so the long notes added put no row over
    it; the cap pass cuts taps only (run_space, 2026-10-12: without this rule rows over the
    cap in Easy 0.001 -> 0.013, human 0.005)."""
    fpc = model.config.frames_per_cell
    onsets = np.isin(song[:n_cells], (TAP, HOLD_START))
    want = int(np.rint(hold_share * onsets.sum())) - int((song[:n_cells] == HOLD_START).sum())
    if want <= 0:
        return 0
    floor = LN_MIN_BEATS.get(grade_of(s), 0.0) * BEAT_180        # ms
    cap = chord_cap(s)

    def taps(w0: int, k: int, todo: list) -> list:
        cells = max(min_hold, int(np.ceil(floor * D / beat_len(w0) - 1e-6)))
        out = []
        for r, limit, ends in todo:
            ends = ends[ends >= r + cells]
            if cap is not None and len(ends):
                rows = song[r + 1:limit]                       # lane k is empty there
                full = np.flatnonzero(np.isin(rows, (TAP, HOLD_START, HOLD_BODY)).sum(axis=1)
                                      >= cap)
                if len(full):                                  # held through rows before it
                    ends = ends[ends <= r + 1 + full[0]]
            if song[r, k] == TAP and len(ends):
                out.append((r, limit, ends))
        return out

    p_hold = {}
    for w0, k, todo in _hold_groups(song, n_cells, min_hold, release_gap):
        mine = taps(w0, k, todo)
        if not mine:
            continue
        probs = denoiser_probs(model, masked(w0, k, mine), frames[w0 * fpc:(w0 + L) * fpc], s,
                               beat_len(w0))
        for r, _, _ in mine:
            p = probs[r - w0, k]
            p_hold[(r, k)] = p[HOLD_START] / (p[HOLD_START] + p[TAP] + 1e-12)
    chosen = set(sorted(p_hold, key=p_hold.get, reverse=True)[:want])
    changed = 0
    for w0, k, todo in _hold_groups(song, n_cells, min_hold, release_gap):
        mine = [t for t in taps(w0, k, todo) if (t[0], k) in chosen]
        if not mine:
            continue
        x = masked(w0, k, mine)
        for r, _, _ in mine:
            x[r - w0, k] = HOLD_START
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        for r, limit, ends in mine:
            e = int(ends[pick(np.log(probs[ends - w0, k, HOLD_END] + 1e-12), release_temperature)])
            new = np.full(limit - r, EMPTY, dtype=np.int64)
            new[0], new[1:e - r], new[e - r] = HOLD_START, HOLD_BODY, HOLD_END
            song[r:limit, k] = new
            changed += 1
    STATS["changed_holds"] += changed
    STATS["more_holds"] += changed
    return changed


LOUD_CLIP = 3.0                 # loudness z-scores beyond this count as this


LOUD_SIDES = ("quiet", "both")


def loudness_bias(mel: np.ndarray, n_cells: int, n_rows: int, loud_bias: float,
                  side: str = "quiet") -> np.ndarray:
    """[n_rows] log bias on EMPTY per row: -loud_bias * the loudness z-score of the row's
    bar (mean of the song-standardized log-Mel over the bar, standardized over the song's
    bars, clipped at LOUD_CLIP), 0 past n_cells. Human charts thin out more in quiet bars
    than the sampler does (EXPERIMENTS 2026-10-04: in the quietest bars, z < -1.5, the
    sampled charts have 17% more notes than the human ones; structure.dynamics' slope
    0.20 against 0.22): loud_bias > 0 puts fewer notes in quiet bars. side "quiet": only
    there (z < 0; louder bars keep their bias 0); "both": also more notes in loud bars,
    which already have more than the human charts and raised the SR by 0.09 at 0.1
    (EXPERIMENTS 2026-10-05)."""
    if side not in LOUD_SIDES:
        raise ValueError(f"unknown loudness side {side!r}")
    out = np.zeros(n_rows)
    n_bars = n_cells // BAR
    if loud_bias == 0 or n_bars < 2:
        return out
    frames = np.asarray(_audio(mel), dtype=np.float64)[:n_bars * BAR * 4]
    loud = frames.reshape(n_bars, BAR * 4, -1).mean(axis=(1, 2))
    z = np.clip((loud - loud.mean()) / (loud.std() + 1e-9), -LOUD_CLIP, LOUD_CLIP)
    if side == "quiet":
        z = np.minimum(z, 0.0)
    out[:n_bars * BAR] = np.repeat(-loud_bias * z, BAR)
    if n_cells > n_bars * BAR:                   # the part bar at the end: as the last bar
        out[n_bars * BAR:n_cells] = -loud_bias * z[-1]
    return out


def onset_strength(mel: np.ndarray, n_rows: int) -> np.ndarray:
    """[n_rows] the audio's onset strength per token row: spectral flux (the positive
    differences of the song-standardized log-Mel between frames, summed over bands), the
    largest over the row's frames, then the larger of the row and the next one (audio
    onsets peak about 18 ms after the note times, DECISIONS 2026-09-27); 0 past the audio."""
    fpc = 4
    x = np.asarray(_audio(mel), dtype=np.float64)
    m = min(n_rows, len(x) // fpc)
    out = np.zeros(n_rows)
    if m < 2:
        return out
    x = x[:m * fpc]
    d = np.maximum(np.diff(x, axis=0, prepend=x[:1]), 0.0).sum(axis=1)
    f = d.reshape(m, fpc).max(axis=1)
    out[:m] = np.maximum(f, np.append(f[1:], f[-1]))
    return out


ONSET_FULL = 0.1                # onset_gate: rows at or below this flux quantile get all of it


def onset_gate(mel: np.ndarray, n_cells: int, n_rows: int, beta: float) -> np.ndarray:
    """[n_rows] log penalty on starting a note (TAP, HOLD_START) per row from the audio's
    onset strength (onset_strength), ranked within the song: 0 for rows at or above the
    median, rising to beta at the ONSET_FULL quantile and below (silence included); 0 past
    n_cells. On 40 val songs (EXPERIMENTS 2026-10-06, quiet sections) the sampled onsets
    that miss the human rhythm by more than a cell lie below the song's median onset
    strength 62% of the time (in its bottom quarter 31%), the human onsets 26% (9%): the
    penalty takes notes away where the music gives them nothing to land on, more off the
    rhythm than on it. It applies to starts only: as an EMPTY bias it also cut the bodies
    of long notes, which sit on weak onsets by nature (long-note share -38% at 1, 10-06)."""
    out = np.zeros(n_rows)
    if beta == 0 or n_cells < 2:
        return out
    f = onset_strength(mel, n_cells)
    q = np.searchsorted(np.sort(f), f, side="left") / len(f)   # share of rows strictly weaker
    out[:n_cells] = beta * np.clip((0.5 - q) / (0.5 - ONSET_FULL), 0.0, 1.0)
    return out


# The gate by SR. Humans start more of their notes on weak onsets the harder the chart:
# of their onset rows below the song's median onset strength, Easy 5.5%, Normal 8.8%, Hard
# 15.7%, Insane 24.4%, Expert 28.7% (240 val songs, 2026-10-08): streams run through the
# weak onsets. The gate at 1 matches them up to Normal (5.5%, 8.7%) and cuts too much above
# (Insane 18.9%, Expert 22.3%), where the charts lose notes and SR (-0.27, -0.62) and their
# streams break. taper (lo, hi, floor): the gate at full strength up to SR lo, falling
# linearly to floor at hi and above; (2.7, 5.0, 0.35) is the guess the per-grade shares give
# when the share moves linearly with the gate's strength between 0 and 1.
GATE_TAPER = (2.7, 5.0, 0.35)


def parse_taper(text: str | None):
    """"LO,HI,FLOOR" -> (lo, hi, floor) for taper_factor; None, "", "off" or "0" -> None."""
    if text is None or text.strip().lower() in ("", "off", "0", "none"):
        return None
    try:
        lo, hi, floor = (float(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"onset taper {text!r}: LO,HI,FLOOR") from None
    if not (lo < hi and 0 <= floor <= 1):
        raise ValueError(f"onset taper {text!r}: LO < HI and 0 <= FLOOR <= 1")
    return lo, hi, floor


def taper_factor(s: float, taper) -> float:
    """The onset gate's strength factor at target SR s for taper = (lo, hi, floor), or 1."""
    if taper is None:
        return 1.0
    lo, hi, floor = taper
    return float(np.clip((hi - s) / (hi - lo), floor, 1.0))


# Stream holes. In the sampled charts an evenly spaced stream misses a note more often than in
# human ones (bars of 8+ onset rows evenly spaced: 28% against 41% per song, 2026-10-08; a
# stream of 8+ single notes ends at a missing note 28% of the time against 12.5%, 2026-10-03).
HOLE_GAPS = (3, 4, 6, 12)       # stream spacings in cells: 1/4, 1/3, 1/2, 1 beat


def stream_holes(song: np.ndarray, n_cells: int) -> list[int]:
    """Rows h before n_cells without a note start where a stream misses exactly one: for a
    gap g of HOLE_GAPS (the first that fits), note starts at h - 2g, h - g, h + g and h + 2g
    and none on the other rows from h - 2g to h + 2g."""
    on = np.isin(song[:n_cells], (TAP, HOLD_START)).any(axis=1)
    holes = []
    for h in np.flatnonzero(~on):
        for g in HOLE_GAPS:
            if h - 2 * g < 0 or h + 2 * g >= n_cells:
                continue
            span = on[h - 2 * g:h + 2 * g + 1]
            want = np.zeros(4 * g + 1, dtype=bool)
            want[[0, g, 3 * g, 4 * g]] = True
            if np.array_equal(span, want):
                holes.append(int(h))
                break
    return holes


def fill_holes(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
               n_cells: int, *, threshold: float, release_gap: int = 0) -> int:
    """Fill the stream holes (stream_holes) the model wants filled; returns how many.

    For each hole, the row's free lanes (EMPTY, not too soon after a release) MASK and the
    rest of the chart around it in view (a window centred on the row): if the row starts a
    note with probability at least threshold (1 - the product over the masked lanes of
    1 - p(TAP) - p(HOLD_START)), a tap goes in the masked lane with the highest p(TAP).
    A tap in an EMPTY cell keeps the grammar.
    """
    fpc = model.config.frames_per_cell
    filled = 0
    for h in stream_holes(song, n_cells):
        free = [k for k in _free_lanes(song, h, release_gap)[0] if song[h, k] == EMPTY]
        if not free:
            continue
        w0 = int(np.clip(h - L // 2, 0, len(song) - L))
        x = song[w0:w0 + L].astype(np.int64).copy()
        x[h - w0, free] = MASK
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        p = probs[h - w0, free]
        if 1.0 - float(np.prod(1.0 - p[:, TAP] - p[:, HOLD_START])) < threshold:
            continue
        song[h, free[int(np.argmax(p[:, TAP]))]] = TAP
        filled += 1
    STATS["filled_holes"] += filled
    return filled


# Bar copies. Human charts repeat whole bars where the music repeats; on the 240 val
# charts (EXPERIMENTS 2026-10-03) 17% of the bars with 4+ onsets copy an earlier bar,
# as it is or mirrored, and the source is the earlier bar whose audio is most similar
# 71% of the time, among the 3 most similar 85%; when that bar's similarity is 0.9 or
# more, 36% of bars copy it, below 0.5 3%. The model's own charts copy 1.4% of bars.
# Of the busy human bars (4+ onset rows), the nearest earlier copy is 1-2 bars back for
# 3.4%, 3-8 for 5.9%, 9 or more for 7.6%: a whole bar comes back from a section before,
# while the next bar changes its lanes (structure.phrase_repeats). copy_bars from the
# nearest bars made 8.5% / 3.8% / 2.2% (2026-10-11): min_lag keeps the near ones out.
COPY_TOP = 3                    # sources: the most similar earlier bars ...
COPY_MIN_SIM = 0.5              # ... with at least this audio cosine (ssm_audio)
COPY_MIN_ONSETS = 4             # a source bar has at least this many onset rows
COPY_DENSITY = 0.15             # a copy keeps the bar's onset count within 15% (or 1)


def _closed_bar(song: np.ndarray, r0: int) -> bool:
    """True if no long note crosses either edge of the bar that starts at row r0."""
    return not (np.isin(song[r0], (HOLD_BODY, HOLD_END)).any()
                or np.isin(song[r0 + BAR - 1], (HOLD_START, HOLD_BODY)).any())


def onset_count_logp(p_onset: np.ndarray) -> np.ndarray:
    """[rows, K] onset probability per cell -> [rows, K + 1] log P(the row has n onsets),
    the lanes taken as independent (as the model's cells are, given the context)."""
    dist = np.zeros((len(p_onset), p_onset.shape[1] + 1))
    dist[:, 0] = 1.0
    for k in range(p_onset.shape[1]):
        q = p_onset[:, k:k + 1]
        dist = dist * (1 - q) + np.pad(dist[:, :-1], ((0, 0), (1, 0))) * q
    return np.log(dist + 1e-12)


def copy_bars(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
              n_cells: int, s_audio: np.ndarray, *, copy_bias: float,
              top: int = COPY_TOP, min_sim: float = COPY_MIN_SIM, mirror: bool = True,
              min_lag: int = 1) -> int:
    """Offer every bar a copy of an earlier bar with similar audio; returns how many it took.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place
    s_audio   [n_bars, n_bars] audio similarity of the song's bars (structure.ssm_audio)
    Bars in time order. Sources: the top bars at least min_lag before it by audio
    similarity, at least min_sim, with COPY_MIN_ONSETS onset rows and an onset count within
    COPY_DENSITY of the bar's own; the whole bar is copied (rhythm, lanes and long notes),
    as it is or mirrored (lane k <-> 3 - k). One forward pass with the bar MASK and the rest
    of the chart around it (a window centred on it) gives p(cell) for the bar's cells. The
    rhythm decides: a version scores, row by row, log P(that many onsets in the row)
    (onset_count_logp), the bar as it is too, and the first source in order of audio
    similarity whose score + copy_bias reaches the bar's own replaces it (copy_bias in nats
    per bar: how much worse a copy may fit the music and still be taken). Between a source
    as it is and mirrored, sum log p over the cells picks (the lanes at the bar's edges).
    Taking the best-scoring source instead, or scoring cell by cell, preferred sparse copies
    (10 val songs, 2026-10-03: -5% to -12% notes): with the bar MASK the model spreads a
    sure note over the lanes, and the likeliest version is the one without the uncertain
    notes. Bars with a long note across an edge neither copy nor are copied, so the grammar
    holds; run clean_holds afterwards for the release gap at the edges. A copied bar can be
    copied again.
    """
    fpc = model.config.frames_per_cell
    n_bars = min(n_cells // BAR, len(s_audio))
    rows, lanes = np.arange(BAR), np.arange(K)
    copied = 0

    def counts(version: np.ndarray) -> np.ndarray:
        return np.isin(version, (TAP, HOLD_START)).sum(axis=1)

    for b in range(max(min_lag, 1), n_bars):
        r0 = b * BAR
        if not _closed_bar(song, r0):
            continue
        current = song[r0:r0 + BAR].copy()
        n_now = int(counts(current).sum())
        sources: list[np.ndarray] = []
        sims = s_audio[b, :b - max(min_lag, 1) + 1]
        for a in np.argsort(-sims, kind="stable")[:top]:
            a0 = int(a) * BAR
            src = song[a0:a0 + BAR].copy()
            if sims[a] >= min_sim and _closed_bar(song, a0) \
                    and np.isin(src, (TAP, HOLD_START)).any(axis=1).sum() >= COPY_MIN_ONSETS \
                    and abs(int(counts(src).sum()) - n_now) <= max(1, COPY_DENSITY * n_now) \
                    and not np.array_equal(src, current):
                sources.append(src)
        if not sources:
            continue
        w0 = int(np.clip(r0 - (L - BAR) // 2, 0, len(song) - L))
        x = song[w0:w0 + L].astype(np.int64).copy()
        x[r0 - w0:r0 - w0 + BAR] = MASK
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        bar = probs[r0 - w0:r0 - w0 + BAR]
        logp = onset_count_logp(bar[..., TAP] + bar[..., HOLD_START])
        cell_logp = np.log(bar + 1e-12)
        own = float(logp[rows, counts(current)].sum())
        for src in sources:
            if float(logp[rows, counts(src)].sum()) + copy_bias < own:
                continue
            versions = [src, src[:, ::-1]] if mirror else [src]
            fit = [float(cell_logp[rows[:, None], lanes[None, :], v].sum()) for v in versions]
            song[r0:r0 + BAR] = versions[int(np.argmax(fit))]
            copied += 1
            break
    STATS["copied_bars"] += copied
    return copied


def bar_probs(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
              r0: int) -> np.ndarray:
    """p(x0) [BAR, K, 5] for the bar that starts at row r0, with the bar MASK and the rest
    of the chart around it (a window centred on it, as copy_bars); song as copy_bars."""
    fpc = model.config.frames_per_cell
    w0 = int(np.clip(r0 - (L - BAR) // 2, 0, len(song) - L))
    x = song[w0:w0 + L].astype(np.int64).copy()
    x[r0 - w0:r0 - w0 + BAR] = MASK
    probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
    return probs[r0 - w0:r0 - w0 + BAR]


# Bars left empty. Human charts leave 0.85% of the bars inside a song without a note (240
# val songs, 2026-10-07); the sampled charts fill 77% of those (the onset gate included).
# The audio does not find them: those bars are quiet in the middle (loudness z -1.3) but
# spread wide, and humans fill 94% of the bars at z < -2. A whole empty bar is a joint
# choice of 192 cells, which cell-by-cell sampling seldom makes even where each cell is
# unlikely to hold a note, the way it seldom kept a lane pattern (EXPERIMENTS 2026-10-02):
# so ask the model about the whole bar, with the rest of the chart in view.


def longest_empty_run(song: np.ndarray, lo: int, hi: int) -> int:
    """Rows in the longest run of rows with nothing at all (every cell EMPTY) that overlaps
    rows lo..hi-1; PAD ends a run."""
    empty = (song == EMPTY).all(axis=1)
    best, r = 0, lo
    while r < hi:
        if not empty[r]:
            r += 1
            continue
        a, b = r, r
        while a > 0 and empty[a - 1]:
            a -= 1
        while b < len(song) and empty[b]:
            b += 1
        best, r = max(best, b - a), b
    return best


def rest_bars(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
              n_cells: int, *, threshold: float, max_run: float | None = None) -> int:
    """Leave empty the bars where the model expects almost no notes; returns how many.

    For every whole bar with a note start, in time order, bar_probs with the bar MASK
    gives the expected number of note starts in it, the sum of p(TAP) + p(HOLD_START) over
    its cells; below threshold the bar's taps and the long notes that start in it (to
    their ends) are taken out. Long notes that started before the bar are kept. Taking
    notes out keeps the grammar and the release gaps, so no clean_holds is needed.
    max_run (beats): a bar is not cleared when that would leave a stretch with nothing at
    all of max_run beats or more around it (longest_empty_run): emptied bars do not join
    into the long empty stretches the pilot found (13 of 18 fatal ones began in the draw,
    the pass lengthened them; EXPERIMENTS 2026-11-14 (2)).
    """
    cleared = 0
    for b in range(n_cells // BAR):
        r0 = b * BAR
        starts = np.isin(song[r0:r0 + BAR], (TAP, HOLD_START))
        if not starts.any():
            continue
        p = bar_probs(model, song, frames, s, beat_len, r0)
        if float((p[..., TAP] + p[..., HOLD_START]).sum()) >= threshold:
            continue
        taken = []
        for row, k in zip(*np.nonzero(starts), strict=True):
            r = r0 + int(row)
            e = r + 1
            if song[r, k] == HOLD_START:
                while e < len(song) and song[e, k] == HOLD_BODY:
                    e += 1
                if e < len(song) and song[e, k] == HOLD_END:
                    e += 1
            taken.append((r, e, int(k), song[r:e, k].copy()))
            song[r:e, k] = EMPTY
        if max_run is not None and longest_empty_run(song, r0, r0 + BAR) >= max_run * D:
            for r, e, k, old in taken:                  # the bar goes back as it was
                song[r:e, k] = old
            STATS["rest_bars_kept"] += 1
            continue
        cleared += 1
    STATS["rest_bars"] += cleared
    return cleared


# Beat answers. Human charts take the rhythm of a beat again in the next one 25-28% of the
# time (busy beat pairs: 3,000 train charts and the 240 val charts, 2026-11-14), and of those
# (alternations aside) answer with the mirror 10.7-11.7%, an exact repeat 3.4-4.9% (the same
# rhythm anywhere else in the song: 6.1% mirrored); the system's charts take the rhythm
# again half as often (12-15%), though the model knows the mirror (mirror_probe: top-1 77%
# at the first row where a human chart mirrors). The random order draws neighbouring beats
# without each other, and a beat's rhythm is a joint choice of 48 cells; drawing them in
# order did worse (block order, run_1122).
ANSWER_MIN_ONSETS = 3           # the beat answered has at least this many onset rows


def _closed_rows(song: np.ndarray, r0: int, n: int) -> bool:
    """True if no long note crosses either edge of rows r0..r0+n-1."""
    return not (np.isin(song[r0], (HOLD_BODY, HOLD_END)).any()
                or np.isin(song[r0 + n - 1], (HOLD_START, HOLD_BODY)).any())


def answer_beats(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                 n_cells: int, *, bias: float, unit: int = D, lanes: str = "draw",
                 lane_model=None, temperature: float = 1.0,
                 rng: np.random.Generator | None = None, release_gap: int = 0) -> int:
    """Offer every unit (unit rows: D a beat) the rhythm of the unit just before it; returns
    how many took it.

    Units in time order from the second. The one before needs ANSWER_MIN_ONSETS onset rows,
    and no long note may cross the edges of either; a unit whose rhythm is already the one
    before's (the same onset count on every row) is left, and so is one whose onset count
    is more than COPY_DENSITY (or 1) off it. One forward pass with the unit MASK and the
    chart around it (a window centred on it) scores both rhythms row by row, log P(that many
    onsets in the row) (onset_count_logp, as copy_bars); the earlier unit's comes in when
    its score + bias reaches the unit's own (bias in nats a unit), long notes inside it too.
    Its lanes: lanes "copy" as they were or mirrored (lane k <-> 3 - k), the one sum log p
    over the cells picks; "draw" chosen again by refine_rows at temperature with the chart
    around in view, lane_model's (the model decides between the mirror, the repeat and the
    rest). Run clean_holds afterwards for the release gap.
    """
    if lanes not in ("copy", "draw"):
        raise ValueError(f"unknown lanes {lanes!r}")
    rng = rng or np.random.default_rng()
    fpc = model.config.frames_per_cell
    rows, lane_idx = np.arange(unit), np.arange(K)
    answered = 0

    def counts(version: np.ndarray) -> np.ndarray:
        return np.isin(version, (TAP, HOLD_START)).sum(axis=1)

    for u in range(1, n_cells // unit):
        r0, p0 = u * unit, (u - 1) * unit
        prev, cur = song[p0:r0], song[r0:r0 + unit]
        c_prev, c_cur = counts(prev), counts(cur)
        if (c_prev > 0).sum() < ANSWER_MIN_ONSETS or np.array_equal(c_prev, c_cur):
            continue
        n_now = int(c_cur.sum())
        if abs(int(c_prev.sum()) - n_now) > max(1, COPY_DENSITY * n_now) \
                or not (_closed_rows(song, p0, unit) and _closed_rows(song, r0, unit)):
            continue
        w0 = int(np.clip(r0 - (L - unit) // 2, 0, len(song) - L))
        x = song[w0:w0 + L].astype(np.int64).copy()
        x[r0 - w0:r0 - w0 + unit] = MASK
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        part = probs[r0 - w0:r0 - w0 + unit]
        logp = onset_count_logp(part[..., TAP] + part[..., HOLD_START])
        if float(logp[rows, c_prev].sum()) + bias < float(logp[rows, c_cur].sum()):
            continue
        versions = [prev.copy(), prev[:, ::-1].copy()]
        cell_logp = np.log(part + 1e-12)
        fit = [float(cell_logp[rows[:, None], lane_idx[None, :], v].sum()) for v in versions]
        song[r0:r0 + unit] = versions[int(np.argmax(fit))]
        if lanes == "draw":
            refine_rows(lane_model or model, song, frames, s, beat_len, r0, r0 + unit,
                        temperature=temperature, rng=rng, release_gap=release_gap)
        answered += 1
    STATS["answered_beats"] += answered
    return answered


# Bars with one or two notes. Human charts in Easy leave 13% of the bars inside a song with one
# or two onset rows (per song; of the single rows 84% on the downbeat, and in runs: the bars
# around them hold 1.2 rows), the default's 7%; Normal 3.8% against 2.7% (240 val songs,
# 2026-10-12): the "space" low levels need, at any loudness. The audio hardly tells those
# bars (AUC 0.55-0.6 for loudness and onsets); the model does, with the bar MASK and its
# own chart around: AUC 0.77 in Easy, 0.86 in Normal (15 val songs).
LIGHT_BELOW = 2.7               # thin_bars: only charts under this SR (Easy, Normal)
LIGHT_SIM = 0.5                 # thin_bars: look-alikes, at this audio cosine (as the
                                # stretches that come back, structure.SECTION_SIM; at 0.8 few
                                # are found: 15 val songs, 10-12)


def light_rows(p_onset: np.ndarray) -> np.ndarray:
    """[rows, K] onset probability per cell -> [rows + 1] P(the bar has n onset rows), the
    cells taken as independent (as onset_count_logp)."""
    q = 1.0 - np.prod(1.0 - p_onset, axis=1)            # P(the row has a note start)
    dist = np.zeros(len(q) + 1)
    dist[0] = 1.0
    for v in q:
        dist = dist * (1 - v) + np.concatenate([[0.0], dist[:-1]]) * v
    return dist


def thin_bars(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
              n_cells: int, *, threshold: float, below: float = LIGHT_BELOW,
              s_audio: np.ndarray | None = None, sim: float = LIGHT_SIM) -> int:
    """Thin the bars where the model expects one or two onset rows; returns how many.

    Only in charts under SR below. For every bar with 3+ onset rows, in time order,
    bar_probs with the bar MASK and the chart around it gives each row's chance of a note
    start (1 - the product over the lanes of 1 - p(TAP) - p(HOLD_START)) and from those the
    chance that the bar has one or two onset rows (light_rows); above threshold the bar
    keeps as many of its onset rows as is likelier, one or two, those the model likes most,
    and the notes that start on its other rows go (long notes to their ends; long notes
    from before the bar stay). A bar thinned is the chart around the bars after it, so
    light bars may follow each other, as in the human charts. Taking notes out keeps the
    grammar and the release gaps.
    s_audio (the bars' audio similarity, structure.ssm_audio): the bars that had the thinned
    bar's onset rows and sound like it (cosine sim or more), earlier or later, are thinned
    alike, keeping the same rows, so a bar and its repeats stay the same (thinned on its own,
    a bar's repeats kept theirs: in Easy, of the pairs of bars of a stretch that comes back
    with a light bar in them, 14% have the same rhythm, human 31%; run_space, 2026-10-12).
    """
    if s >= below:
        return 0
    n_bars = n_cells // BAR
    first = [frozenset(np.flatnonzero(np.isin(song[b * BAR:(b + 1) * BAR], (TAP, HOLD_START))
                                      .any(axis=1)).tolist()) for b in range(n_bars)]
    done = np.zeros(n_bars, dtype=bool)

    def thin(b: int, keep) -> None:
        r0 = b * BAR
        starts = np.isin(song[r0:r0 + BAR], (TAP, HOLD_START))
        for row in np.flatnonzero(starts.any(axis=1)):
            if row in keep:
                continue
            for k in np.flatnonzero(starts[row]):
                r = r0 + int(row)
                e = r + 1
                if song[r, k] == HOLD_START:
                    while e < len(song) and song[e, k] == HOLD_BODY:
                        e += 1
                    if e < len(song) and song[e, k] == HOLD_END:
                        e += 1
                song[r:e, k] = EMPTY
        done[b] = True

    thinned = 0
    for b in range(n_bars):
        r0 = b * BAR
        on_rows = np.flatnonzero(np.isin(song[r0:r0 + BAR], (TAP, HOLD_START)).any(axis=1))
        if done[b] or len(on_rows) < 3:
            continue
        p = bar_probs(model, song, frames, s, beat_len, r0)
        p_onset = p[..., TAP] + p[..., HOLD_START]
        dist = light_rows(p_onset)
        if float(dist[1] + dist[2]) <= threshold:
            continue
        q = 1.0 - np.prod(1.0 - p_onset, axis=1)
        keep = set(on_rows[np.argsort(-q[on_rows], kind="stable")
                           [:1 if dist[1] >= dist[2] else 2]].tolist())
        thin(b, keep)
        thinned += 1
        if s_audio is None or first[b] != frozenset(on_rows.tolist()):
            continue
        for c in range(min(n_bars, len(s_audio))):
            if c != b and not done[c] and first[c] == first[b] and s_audio[b, c] >= sim:
                now = np.isin(song[c * BAR:(c + 1) * BAR], (TAP, HOLD_START)).any(axis=1)
                if frozenset(np.flatnonzero(now).tolist()) == first[c]:
                    thin(c, keep)
                    thinned += 1
    STATS["thinned_bars"] += thinned
    return thinned


# Notes where no mapper puts one. Of the default's onset rows 13.8% are on positions none of
# the set's other charts (same audio and timing) uses, the human charts' 5.1% (173 val songs,
# evaluation.metrics.new_positions, 2026-10-15): half where another difficulty holds a long
# note, half on sounds or beats no mapper picked; "it locks in less" in the playtest of 10-12.
# Asked again with the row MASK and the chart around it, the model doubts them: p(the row
# starts a note) 0.59 on average against 0.91 for the rows others use (AUC 0.83, 28 songs);
# below 0.3 it would take out 6.2 rows per 100 onset rows, three quarters of them on such
# positions (of the human charts' own rows 2.6, 43%). Random-order sampling decides many
# rows with little of the chart in view; this asks again with all of it.
RECHECK_GROUP = 8               # recheck_notes: rows this many apart are asked together (as
                                # refine_lanes); each window centred on the rows it answers
RECHECK_STRIDE = 4 * BAR        # recheck_notes: windows every 4 bars, each answering its middle


@torch.no_grad()
def _probs_batch(model, xs: list[np.ndarray], frames: torch.Tensor, s: float,
                 b: float) -> np.ndarray:
    """denoiser_probs for several windows on the same frames: [len(xs), L, K, 5]."""
    STATS["passes"] += len(xs) * (2 if getattr(model, "guidance", 0) else 1)
    device = frames.device
    was_training = model.training
    model.eval()
    n = len(xs)
    logits = model(torch.as_tensor(np.stack(xs), dtype=torch.long, device=device),
                   frames[None].expand(n, -1, -1),
                   torch.full((n,), float(s), dtype=torch.float32, device=device),
                   torch.full((n,), float(b), dtype=torch.float32, device=device))
    model.train(was_training)
    if logits.shape[0] != n:                            # a model that ignores the batch
        logits = logits.expand(n, *logits.shape[1:])
    return torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)


def row_onset_probs(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                    n_cells: int) -> dict[int, tuple[float, np.ndarray]]:
    """{row: (p, p(TAP) of its free lanes)} for every row before n_cells without a long-note
    start and with a free cell (EMPTY or TAP): the row's free cells MASK and the chart around
    it in view, p = 1 - the product over them of 1 - p(TAP) - p(HOLD_START), the chance the
    row starts a note. Rows RECHECK_GROUP apart are masked together; windows of L rows every
    RECHECK_STRIDE answer the rows in their middle (the first and last also their edges)."""
    fpc = model.config.frames_per_cell
    free = {}
    for r in range(n_cells):
        if (song[r] == HOLD_START).any():
            continue
        lanes = np.flatnonzero((song[r] == EMPTY) | (song[r] == TAP))
        if len(lanes):
            free[r] = lanes
    out: dict[int, tuple[float, np.ndarray]] = {}
    w0 = 0
    while w0 < n_cells:
        lo = 0 if w0 == 0 else w0 + (L - RECHECK_STRIDE) // 2
        hi = w0 + (L + RECHECK_STRIDE) // 2
        if hi >= n_cells:
            hi = n_cells
        xs, groups = [], []
        for j in range(RECHECK_GROUP):
            rows = [r for r in range(lo + (j - lo) % RECHECK_GROUP, hi, RECHECK_GROUP)
                    if r in free]
            if not rows:
                continue
            x = song[w0:w0 + L].astype(np.int64).copy()
            for r in rows:
                x[r - w0, free[r]] = MASK
            xs.append(x)
            groups.append(rows)
        if xs:
            probs = _probs_batch(model, xs, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
            for g, rows in enumerate(groups):
                for r in rows:
                    p = probs[g, r - w0, free[r]]
                    on = 1.0 - float(np.prod(1.0 - p[:, TAP] - p[:, HOLD_START]))
                    tap = np.zeros(K)
                    tap[free[r]] = p[:, TAP]
                    out[r] = (on, tap)
        if hi >= n_cells:
            break
        w0 += RECHECK_STRIDE
    return out


def recheck_notes(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                n_cells: int, *, threshold: float, add: float | None = None,
                release_gap: int = 0) -> tuple[int, int]:
    """Take the taps off the rows the model doubts; with add, put a tap on the empty rows it
    wants. Returns (rows emptied, rows filled).

    row_onset_probs asks every row without a long-note start once, the chart as it is: a row
    with taps whose p is below threshold loses them; with add, an empty row (no note start)
    above add gets one tap in the free lane (EMPTY, not too soon after a release) with the
    highest p(TAP), as fill_holes does. Long notes stay. Taking taps out or putting one in
    an EMPTY cell keeps the grammar."""
    asked = row_onset_probs(model, song, frames, s, beat_len, n_cells)
    out = filled = 0
    for r, (p, tap) in asked.items():
        taps = song[r] == TAP
        if taps.any():
            if p < threshold:
                song[r, taps] = EMPTY
                out += 1
        elif add is not None and p > add:
            lanes = [k for k in _free_lanes(song, r, release_gap)[0] if song[r, k] == EMPTY]
            if lanes:
                song[r, lanes[int(np.argmax(tap[lanes]))]] = TAP
                filled += 1
    STATS["recheck_out"] += out
    STATS["recheck_in"] += filled
    return out, filled


# Rhythm carried over. Human charts give a bar the rhythm (onset rows) of the bar before 27%
# of the time, of the bar 2 earlier 31%, 4 earlier 29%, 8 earlier 23%; the sampled charts
# about half as often (14 / 15 / 12 / 9%; structure.phrase_repeats, 240 val songs,
# 2026-10-10): "the same pattern does not go on for long" in the playtest of 10-07. When
# they repeat the bar before, humans change its lanes 94% of the time. A bar's rhythm is a
# joint choice of 48 rows, like a rest (rest_bars), so ask the model about the whole bar.
CARRY_LAGS = (1, 2, 4, 8)       # carry_rhythm: the earlier bars a bar may take its rhythm from


def _tap_bar(cells: np.ndarray) -> bool:
    """True if the cells hold taps only: no long note starts, runs or ends in them."""
    return bool(np.isin(cells, (EMPTY, TAP)).all())


def _place_rhythm(song: np.ndarray, r0: int, counts: np.ndarray, src: np.ndarray,
                  release_gap: int) -> bool:
    """The bar at row r0 gets counts[i] taps on its row i, in the lanes the source bar src
    used where they are free (not just after a release in the lane), then in the other free
    lanes; EMPTY elsewhere. False, and the bar as it was, if a row has too few free lanes."""
    old = song[r0:r0 + BAR].copy()
    song[r0:r0 + BAR] = EMPTY
    for i in np.flatnonzero(counts):
        row = r0 + int(i)
        free = [k for k in range(K) if not _after_release(song, row, k, release_gap)]
        if len(free) < counts[i]:
            song[r0:r0 + BAR] = old
            return False
        lanes = [k for k in free if src[i, k] == TAP] + [k for k in free if src[i, k] != TAP]
        song[row, lanes[:counts[i]]] = TAP
    return True


def _relane_bar(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len, r0: int, *,
                temperature: float, rng: np.random.Generator, release_gap: int = 0,
                stride: int = 8) -> None:
    """refine_lanes for the bar at row r0 alone: its rows of each residue class mod stride
    get their free cells MASK, with the rest of the chart in view (a window centred on the
    bar), and their lanes chosen again (_lane_sets); one forward pass per class."""
    fpc = model.config.frames_per_cell
    w0 = int(np.clip(r0 - (L - BAR) // 2, 0, len(song) - L))
    for j in rng.permutation(stride):
        todo = []
        for row in range(r0 + int(j), r0 + BAR, stride):
            free, n = _free_lanes(song, row, release_gap)
            if 0 < n < len(free):
                todo.append((row, free, n))
        if not todo:
            continue
        x = song[w0:w0 + L].astype(np.int64).copy()
        for row, free, _ in todo:
            x[row - w0, free] = MASK
        probs = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        for row, free, n in todo:
            p = probs[row - w0]
            chosen = _lane_sets(free, n, p[:, TAP], p[:, EMPTY], temperature, rng)
            song[row, free] = EMPTY
            song[row, list(chosen)] = TAP


def _bar_notes(song: np.ndarray, r0: int, n_rows: int = BAR) -> list[tuple[int, int, int]]:
    """(row from r0, lane, length in cells: 0 for a tap) of each note that starts in the
    n_rows rows from r0 (a bar); a long note's length runs to its end, past them if it goes
    on."""
    notes = []
    for i, k in zip(*np.nonzero(np.isin(song[r0:r0 + n_rows], (TAP, HOLD_START))), strict=True):
        r, n = r0 + int(i), 0
        if song[r, k] == HOLD_START:
            e = r + 1
            while e < len(song) and song[e, k] == HOLD_BODY:
                e += 1
            n = e - r if e < len(song) and song[e, k] == HOLD_END else e - r - 1  # open: to
        notes.append((int(i), int(k), n))                                       # its body
    return notes


def _clear_notes(song: np.ndarray, r0: int, notes) -> None:
    for i, k, n in notes:
        song[r0 + i:r0 + i + n + 1, k] = EMPTY


def _fits(song: np.ndarray, r: int, k: int, n: int, release_gap: int) -> bool:
    """True if a note from row r to r + n (a tap: n = 0) can go in lane k: its cells EMPTY,
    not too soon after a release in the lane, and no press too soon after its own release."""
    if r + n >= len(song) or (song[r:r + n + 1, k] != EMPTY).any() \
            or _after_release(song, r, k, release_gap):
        return False
    return not (n and release_gap > 0
                and np.isin(song[r + n + 1:r + n + 1 + release_gap, k], (TAP, HOLD_START)).any())


def _put(song: np.ndarray, r: int, k: int, n: int) -> None:
    if n == 0:
        song[r, k] = TAP
    else:
        song[r, k], song[r + 1:r + n, k], song[r + n, k] = HOLD_START, HOLD_BODY, HOLD_END


_PERMUTATIONS = list(permutations(range(K)))
_MIRROR = np.array([int(f"{m:04b}"[::-1], 2) for m in range(1 << K)])   # lane k <-> K-1-k


def _place_notes(song: np.ndarray, r0: int, n_rows: int, notes, perms, cell_logp: np.ndarray, *,
                 temperature: float, rng: np.random.Generator, release_gap: int) -> bool:
    """The notes (row from r0, lane, length) go into the n_rows rows from r0 in place of the
    notes that started there, their lanes mapped by one of perms (lane k -> perm[k]): of the
    perms under which every note fits (_fits; long notes that came in from before stay, and
    so does everything after the rows), the model's choice, sum log p over the rows' cells
    (cell_logp [n_rows, K, 5]), sampled at the temperature (0: the best). False, and the
    song as it was, if none fits."""
    old = _bar_notes(song, r0, n_rows)
    end = r0 + n_rows + max([n for _, _, n in [*notes, *old]] + [0]) + release_gap + 1
    saved = song[r0:end].copy()
    _clear_notes(song, r0, old)
    cleared = song[r0:end].copy()
    rows, lanes = np.arange(n_rows)[:, None], np.arange(K)[None, :]
    options, scores = [], []
    for perm in perms:
        fits = True
        for i, k, n in sorted(notes):
            if not _fits(song, r0 + i, perm[k], n, release_gap):
                fits = False
                break
            _put(song, r0 + i, perm[k], n)
        if fits:
            scores.append(float(cell_logp[rows, lanes, song[r0:r0 + n_rows]].sum()))
            options.append(song[r0:end].copy())
        song[r0:end] = cleared
    if not options:
        song[r0:end] = saved
        return False
    score = np.array(scores)
    pick = int(np.argmax(score))
    if temperature > 0:
        w = np.exp((score - score.max()) / temperature)
        pick = int(rng.choice(len(score), p=w / w.sum()))
    song[r0:end] = options[pick]
    return True


def _place_pattern(song: np.ndarray, r0: int, notes, cell_logp: np.ndarray, *,
                   temperature: float, rng: np.random.Generator, release_gap: int) -> bool:
    """The notes (row in the bar, lane, length) of a source bar, long notes included, go into
    the bar at row r0 in place of the notes that started there, their lanes permuted: of the
    24 lane permutations under which every note fits (_place_notes), the model's choice. The
    pattern keeps its rhythm, long notes and shape; the lanes move as a whole, and they do
    move: a permutation that leaves every row's lanes as in the source, or mirrored, is not
    taken (humans change the lanes of a repeated long-note rhythm 96% of the time; exact
    copies are copy_bars' work). False, and the song as it was, if no permutation fits."""
    masks = np.zeros(BAR, dtype=np.int64)
    for i, k, _ in notes:
        masks[i] |= 1 << k
    mirrored = _MIRROR[masks]
    perms = []
    for perm in _PERMUTATIONS:
        moved = np.zeros(BAR, dtype=np.int64)
        for i, k, _ in notes:
            moved[i] |= 1 << perm[k]
        if not (np.array_equal(moved, masks) or np.array_equal(moved, mirrored)):
            perms.append(perm)
    return _place_notes(song, r0, BAR, notes, perms, cell_logp, temperature=temperature,
                        rng=rng, release_gap=release_gap)


def carry_rhythm(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                 n_cells: int, s_audio: np.ndarray | None, *, bias: float, lane_model=None,
                 lags=CARRY_LAGS, temperature: float = 0.5,
                 rng: np.random.Generator | None = None, release_gap: int = 0,
                 keep_notes: bool = False, holds: float | None = None,
                 keep_rows: bool = False) -> int:
    """Let a bar take over the rhythm of an earlier bar when the model likes it as well;
    returns how many bars did.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place
    s_audio   [n_bars, n_bars] audio similarity of the song's bars (None: order by lag)
    Bars in time order; a bar and its sources hold taps only (_tap_bar) and COPY_MIN_ONSETS+
    onset rows. Sources: the bars lags earlier whose onset rows differ from the bar's and
    whose note count is within COPY_DENSITY of its own. With the bar MASK and the chart
    around it (bar_probs), a rhythm scores log P(that many onsets) row by row
    (onset_count_logp), as in copy_bars; the first source in order of audio similarity
    (then lag) whose score + bias reaches the bar's own, and whose chords fit the free
    lanes (_place_rhythm), gives the bar its rhythm (the rows and their chord sizes) and,
    to start from, its lanes; then the bar's lanes are chosen again with
    the chart in view (_relane_bar, lane_model at the temperature), so the rhythm goes on
    and the lanes move, as in human charts. A carried bar can pass its rhythm on.
    keep_notes  sources with fewer notes than the bar are left out: the masked-bar score
                likes sparser rhythms, and in dense charts that cost SR (240 val songs,
                2026-10-11: the carry at 0 -0.023, with keep_notes -0.002)
    keep_rows   sources with fewer onset rows than the bar are left out too: the score sums
                log P(onset count) row by row, so it likes the notes in fewer rows, and the
                carried bars had more chords (with keep_notes, chord rows 0.32 -> 0.38 of the
                onset rows, 2026-10-11)
    holds       the bias for bars that start long notes (None: they stay as they are): they
                take part too, from sources that start long notes; the source's notes, long
                notes as they are, replace those that started in the bar, under the lane
                permutation the model likes (_place_pattern; scored with the bar's own long
                notes taken out). The long-note bars take sources more readily than the bars
                of taps: 240 val songs, 2026-10-11, the bar before repeated 0.18 / 0.21 / 0.24
                of the time at -2 / -1 / 0 (human 0.235), 0.15 at -1 with keep_notes
    """
    rng = rng or np.random.default_rng()
    lane_model = lane_model or model
    rows = np.arange(BAR)
    carried = carried_ln = 0
    for b in range(1, n_cells // BAR):
        r0 = b * BAR
        cells = song[r0:r0 + BAR]
        tap_bar = _tap_bar(cells)
        if not tap_bar and not (holds is not None and (cells == HOLD_START).any()):
            continue
        now = np.isin(cells, (TAP, HOLD_START)).sum(axis=1)
        if (now > 0).sum() < COPY_MIN_ONSETS:
            continue
        sources = []
        for lag in lags:
            a0 = (b - lag) * BAR
            if a0 < 0:
                continue
            src = song[a0:a0 + BAR]
            if not (_tap_bar(src) if tap_bar else (src == HOLD_START).any()):
                continue
            c = np.isin(src, (TAP, HOLD_START)).sum(axis=1)
            if (c > 0).sum() < COPY_MIN_ONSETS or np.array_equal(c > 0, now > 0) \
                    or abs(int(c.sum()) - int(now.sum())) > max(1, COPY_DENSITY * now.sum()) \
                    or (keep_notes and c.sum() < now.sum()) \
                    or (keep_rows and (c > 0).sum() < (now > 0).sum()):
                continue
            sim = float(s_audio[b, b - lag]) if s_audio is not None and b < len(s_audio) else 0.0
            sources.append((-sim, lag, c, src.copy() if tap_bar else _bar_notes(song, a0)))
        if not sources:
            continue
        context = song
        if not tap_bar:                         # the bar's long notes do not show past it
            context = song.copy()
            _clear_notes(context, r0, _bar_notes(song, r0))
        p = bar_probs(model, context, frames, s, beat_len, r0)
        logp = onset_count_logp(p[..., TAP] + p[..., HOLD_START])
        own = float(logp[rows, now].sum())
        for _, _, c, src in sorted(sources, key=lambda t: (t[0], t[1])):
            if float(logp[rows, c].sum()) + (bias if tap_bar else holds) < own:
                continue
            if tap_bar:
                if not _place_rhythm(song, r0, c, src, release_gap):
                    continue
                _relane_bar(lane_model, song, frames, s, beat_len, r0,
                            temperature=temperature, rng=rng, release_gap=release_gap)
            elif _place_pattern(song, r0, src, np.log(p + 1e-12), temperature=temperature,
                                rng=rng, release_gap=release_gap):
                carried_ln += 1
            else:
                continue
            carried += 1
            break
    STATS["carried_bars"] += carried
    STATS["carried_ln_bars"] += carried_ln
    return carried


# Sections that come back. Where the music of 4+ bars comes back 8+ bars later
# (structure.section_runs), human charts give those bars the rhythm they had there in 55% of
# them (the very notes, lanes as they were or mirrored, in 24%), the sampled charts in 19%
# (7%), the carry and copies included (section_repeats, per song); per stretch humans bring
# back most of it or none (37% of the stretches 75%+ of their bars, 27% none), the sampled
# charts seldom much (5% 75%+). A bar at a time the earlier bar seldom qualifies as a copy or
# carry source: the two onset counts differ by more than 15% half the time, and a long note
# crosses a stretch's edges in more than half of them (240 val songs, 2026-10-11). So a
# stretch is decided as a whole.
SECTION_MAX = 16                # copy_sections: stretches are decided in pieces of at most
                                # this many bars (and at most their lag)


def copy_sections(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                  n_cells: int, s_audio: np.ndarray | None, *, bias: float,
                  keep_notes: bool = False, back: bool = False, new_lanes: bool = False,
                  lane_model=None, temperature: float = 0.5,
                  rng: np.random.Generator | None = None, sim: float = SECTION_SIM,
                  min_bars: int = SECTION_BARS, min_lag: int = SECTION_LAG,
                  release_gap: int = 0, density: float = COPY_DENSITY) -> int:
    """A stretch where the music comes back takes the notes it had where the music was
    before, as a whole; returns how many bars did (either way, with back).

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place
    s_audio   [n_bars, n_bars] audio similarity of the song's bars (structure.ssm_audio)
    Stretches: structure.section_runs (sim, min_bars, min_lag), in time order, in pieces of
    at most SECTION_MAX bars and at most the lag, so a piece's earlier bars all come before
    it (a piece may take the piece before it, just copied); a last piece under min_bars is
    left as it is. A piece's bars take the notes that start in the bars lag before, long
    notes with their lengths, in the same lanes or mirrored (lane k <-> 3 - k) for the whole
    piece, whichever the model likes (sum log p over the cells) of the two that fit
    (_place_notes: long notes coming in stay, and so do the notes after the piece). The two
    must have as many notes within COPY_DENSITY (or one a bar), as copy_bars asks of a bar:
    the score likes sparse rhythms, and in the smoke check of 10-11 an empty stretch scored
    3 nats a bar over a full one. The rhythm decides, bar by bar as in copy_bars and
    carry_rhythm: with the bar MASK and the chart around it (the bar's own long notes taken
    out, so their tails do not show), log P(that many onsets) row by row
    (onset_count_logp), the earlier bar's rhythm against the bar's own; the piece is taken
    if the sum over its bars + bias * its bars reaches 0 (bias in nats per bar, as
    copy_bias). One forward pass per bar of a piece that fits.
    keep_notes  not from a piece with fewer notes in all than the piece has
    back        where the piece has more notes than the bars lag before, those bars take
                its notes instead (the same checks, the earlier bars scored), so the two
                agree with no notes lost (implies keep_notes): of the bars of pieces that
                keep_notes left out, humans repeat the rhythm in 55%, as often as in all
                the stretches' bars (40 val songs, 2026-10-12). Bars a piece taken wrote or
                read are not written backwards again, so an earlier copy stays a copy
    density     the two may differ by this share of the piece's notes (COPY_DENSITY; inf:
                any, as generate_system's --unify asks of a song's choruses)
    new_lanes   the bars of taps of a piece taken get their lanes chosen again afterwards, the
                rhythm and chord sizes kept, as the carry's (_relane_bar, lane_model at the
                temperature): humans bring back a section's rhythm in half its bars, its
                lanes too in a fifth. Not adopted: the lanes came out as they were (2026-10-12)
    """
    if s_audio is None:
        return 0
    rng = rng or np.random.default_rng()
    lane_model = lane_model or model
    n_bars = min(n_cells // BAR, len(s_audio))
    rows = np.arange(BAR)
    versions = (tuple(range(K)), tuple(range(K - 1, -1, -1)))     # as they are, mirrored
    locked = np.zeros(n_bars, dtype=bool)       # bars a piece taken wrote or read
    copied = backwards = 0
    for t0, length, lag in section_runs(s_audio[:n_bars, :n_bars], sim=sim,
                                        min_bars=min_bars, min_lag=min_lag):
        size = min(SECTION_MAX, lag)
        for p0 in range(t0, t0 + length, size):
            m = min(size, t0 + length - p0)
            r0, a0 = p0 * BAR, (p0 - lag) * BAR
            if m < min_bars or np.array_equal(song[r0:r0 + m * BAR], song[a0:a0 + m * BAR]):
                continue
            own = np.isin(song[r0:r0 + m * BAR], (TAP, HOLD_START)).sum(axis=1)
            new = np.isin(song[a0:a0 + m * BAR], (TAP, HOLD_START)).sum(axis=1)
            dst, src = r0, a0
            if back and own.sum() > new.sum():
                if locked[p0 - lag:p0 - lag + m].any():
                    continue
                dst, src, own, new = a0, r0, new, own
            limit = np.inf if np.isinf(density) else max(m, density * own.sum())
            if abs(int(new.sum()) - int(own.sum())) > limit \
                    or (keep_notes and new.sum() < own.sum()):
                continue
            notes = _bar_notes(song, src, m * BAR)
            if not _place_notes(song.copy(), dst, m * BAR, notes, versions,
                                np.zeros((m * BAR, K, N_CLASSES)), temperature=0.0, rng=None,
                                release_gap=release_gap):
                continue                                # neither way fits: no passes spent
            gain, cell_logp = 0.0, []
            for j in range(m):
                b0, js = dst + j * BAR, slice(j * BAR, (j + 1) * BAR)
                context = song.copy()
                _clear_notes(context, b0, _bar_notes(song, b0))
                p = bar_probs(model, context, frames, s, beat_len, b0)
                logp = onset_count_logp(p[..., TAP] + p[..., HOLD_START])
                gain += float(logp[rows, new[js]].sum() - logp[rows, own[js]].sum())
                cell_logp.append(np.log(p + 1e-12))
            if gain + bias * m >= 0 and _place_notes(
                    song, dst, m * BAR, notes, versions, np.concatenate(cell_logp),
                    temperature=0.0, rng=None, release_gap=release_gap):
                copied += m
                backwards += m if dst == a0 else 0
                locked[p0:p0 + m] = locked[p0 - lag:p0 - lag + m] = True
                for j in range(m) if new_lanes else ():
                    if _tap_bar(song[dst + j * BAR:dst + (j + 1) * BAR]):
                        _relane_bar(lane_model, song, frames, s, beat_len, dst + j * BAR,
                                    temperature=temperature, rng=rng, release_gap=release_gap)
    STATS["section_bars"] += copied
    STATS["section_back"] += backwards
    return copied


# Bars that sound the same. Of the bar pairs whose audio is nearly the same (ssm_audio cosine
# 0.8 or more, both with 4+ onset rows), human charts give 62% the same rhythm and only 8.6%
# note counts more than a quarter apart; the default of 10-12 29% and 18.8% (per song, 240
# val songs). "It just feels wrong when playing if you use different amounts of notes for the
# same sounds" (the osu!mania mapping guide). The carry looks 1, 2, 4 and 8 bars back, the
# copies 8+ back at the 3 most alike, both within 15% of the bar's note count, the sections
# at stretches of 4+ bars: a bar that sounds like others elsewhere often shares no rhythm
# with any of them (10-12, `alike_counts.py`, `alike_consensus.py`).
ALIKE_SIM = 0.8                 # align_alike: bars this alike in sound (ssm_audio) ...
ALIKE_TOL = 0.25                # ... sources within this share of their median note count


def align_alike(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                n_cells: int, s_audio: np.ndarray | None, *, bias: float, lane_model=None,
                temperature: float = 0.5, rng: np.random.Generator | None = None,
                release_gap: int = 0, sim: float = ALIKE_SIM, tol: float = ALIKE_TOL,
                keep_notes: bool = False) -> int:
    """A bar that sounds like others but shares the rhythm of none of them takes the rhythm
    of one of them; returns how many bars did.

    song      [n_rows, K] tokens of the whole song (no MASK), changed in place
    s_audio   [n_bars, n_bars] audio similarity of the song's bars (structure.ssm_audio)
    Bars in time order. A bar with COPY_MIN_ONSETS+ onset rows and other such bars at audio
    cosine sim or more (its group, earlier or later), none of which has its onset rows
    already (so a copy stays a copy): its sources are the bars of the group whose note count
    is within tol (of the larger) of the group's median count, bar included, the most alike
    first, of its kind as in carry_rhythm (bars of taps from bars of taps, bars that start
    long notes from such bars; keep_notes: none with fewer notes).
    Scored as the carry (the bar MASK, log P(that many onsets) row by row): the first source
    whose score + bias reaches the bar's own gives the bar its rhythm, the lanes then chosen
    again (_relane_bar, lane_model at the temperature), or, in a bar with long notes, its
    notes with the lanes permuted (_place_pattern). A bar so aligned shares a rhythm, so the
    bars after it that sound like it may take it or keep theirs."""
    if s_audio is None:
        return 0
    rng = rng or np.random.default_rng()
    lane_model = lane_model or model
    n_bars = min(n_cells // BAR, len(s_audio))
    rows = np.arange(BAR)
    aligned = 0
    for b in range(n_bars):
        bars = np.isin(song[:n_bars * BAR], (TAP, HOLD_START)).reshape(n_bars, BAR, K).sum(axis=2)
        count, busy = bars.sum(axis=1), (bars > 0).sum(axis=1) >= COPY_MIN_ONSETS
        if not busy[b]:
            continue
        group = np.flatnonzero((s_audio[b, :n_bars] >= sim) & busy)
        group = group[group != b]
        if not len(group):
            continue
        if any(np.array_equal(bars[c] > 0, bars[b] > 0) for c in group):
            continue
        med = float(np.median(np.append(count[group], count[b])))
        r0 = b * BAR
        cells = song[r0:r0 + BAR]
        tap_bar = _tap_bar(cells)
        if not tap_bar and not (cells == HOLD_START).any():
            continue
        sources = [c for c in group if abs(count[c] - med) <= tol * max(med, count[c])
                   and not (keep_notes and count[c] < count[b])
                   and (_tap_bar(song[c * BAR:(c + 1) * BAR]) if tap_bar
                        else (song[c * BAR:(c + 1) * BAR] == HOLD_START).any())]
        if not sources:
            continue
        context = song
        if not tap_bar:                         # the bar's long notes do not show past it
            context = song.copy()
            _clear_notes(context, r0, _bar_notes(song, r0))
        p = bar_probs(model, context, frames, s, beat_len, r0)
        logp = onset_count_logp(p[..., TAP] + p[..., HOLD_START])
        own = float(logp[rows, bars[b]].sum())
        for c in sorted(sources, key=lambda c: (-s_audio[b, c], abs(c - b))):
            if float(logp[rows, bars[c]].sum()) + bias < own:
                continue
            a0 = c * BAR
            if tap_bar:
                if not _place_rhythm(song, r0, bars[c], song[a0:a0 + BAR].copy(), release_gap):
                    continue
                _relane_bar(lane_model, song, frames, s, beat_len, r0,
                            temperature=temperature, rng=rng, release_gap=release_gap)
            elif not _place_pattern(song, r0, _bar_notes(song, a0), np.log(p + 1e-12),
                                    temperature=temperature, rng=rng, release_gap=release_gap):
                continue
            aligned += 1
            break
    STATS["aligned_bars"] += aligned
    return aligned


# Long notes among taps. Of the long notes human charts start, 48% are in bars where at least
# half the starts are long notes and 19% in bars where under a quarter are; the sampled
# charts 34% and 29% (structure.ln_placement, 240 val songs, 2026-10-10), and their long
# notes are shorter (0.75 against 1.00 beats): a short long note dropped into a run of taps,
# "long notes mixed with taps unlike a human" and "too fond of holding while tapping" in the
# playtest of 10-07.
TIDY_SHARE = 0.25               # tidy_holds: bars where under this share ...
TIDY_MIN = 4                    # ... of at least this many note starts are long notes


def tidy_holds(song: np.ndarray, n_cells: int, *, max_beats: float) -> int:
    """Long notes among taps become taps; returns how many.

    In every whole bar with TIDY_MIN+ note starts of which under TIDY_SHARE are long notes,
    each long note that starts there and lasts less than max_beats beats becomes a tap at
    its start (its body and end EMPTY). Taking cells out keeps the grammar and the release
    gaps; onsets stay, so the rhythm and F1 do too."""
    changed = 0
    for b in range(n_cells // BAR):
        r0 = b * BAR
        cells = song[r0:r0 + BAR]
        n = int(np.isin(cells, (TAP, HOLD_START)).sum())
        long_rows, long_lanes = np.nonzero(cells == HOLD_START)
        if n < TIDY_MIN or not len(long_rows) or len(long_rows) >= TIDY_SHARE * n:
            continue
        for i, k in zip(long_rows.tolist(), long_lanes.tolist(), strict=True):
            r = r0 + i
            e = r + 1
            while e < len(song) and song[e, k] == HOLD_BODY:
                e += 1
            if e < len(song) and song[e, k] == HOLD_END and e - r < max_beats * D:
                song[r, k] = TAP
                song[r + 1:e + 1, k] = EMPTY
                changed += 1
    STATS["tidied_holds"] += changed
    return changed



# Short long notes where the chart is busy (2026-11-17 (2)). In the human charts of the first
# 120 val songs at SR 3.5+, a song whose chart is mostly taps (under 2% of its busy notes a
# short long note followed in its lane by another) has 0.6% of them; the system 3.1%, a
# quarter of those songs 5% or more (the hold bias and the passes: the raw draw 1.1%). The
# human chart's hold share tells such songs (under 0.15: 78% of them, none of the songs whose
# charts use short long notes so).
DENSE_LEN = D // 2         # cells: the longest long note dense_taps turns into a tap
DENSE_ONSETS = 4.0         # onsets a beat (taps and heads, a beat either side) that make busy


def _hold_end(song: np.ndarray, r: int, k: int) -> int | None:
    """The row of the HOLD_END of the long note whose head is (r, k); None if it has none."""
    e = r + 1
    while e < len(song) and song[e, k] == HOLD_BODY:
        e += 1
    return e if e < len(song) and song[e, k] == HOLD_END else None


def dense_taps(song: np.ndarray, n_cells: int, *, max_len: int = DENSE_LEN,
               density: float = DENSE_ONSETS, repeats: bool = False) -> int:
    """Short long notes where the chart is busy become taps; returns how many. A long note of
    at most max_len cells whose head has density+ onsets a beat around it (taps and long-note
    heads, chords counted, within a beat either side) becomes a tap at its head, its body and
    end EMPTY. repeats (2026-11-17 (3)): only those next to another such long note in their
    lane (the lane's onset before or after, within a beat head to head), a lone one stays.
    Onsets stay, so the rhythm does too."""
    on = np.isin(song[:n_cells], (TAP, HOLD_START))
    busy = np.convolve(on.sum(axis=1), np.ones(2 * D + 1), mode="same") / 2.0 >= density
    todo = []
    for k in range(song.shape[1]):
        rows = np.flatnonzero(on[:, k])
        short = np.zeros(len(rows), dtype=bool)
        for i, r in enumerate(rows.tolist()):
            if song[r, k] == HOLD_START:
                e = _hold_end(song, r, k)
                short[i] = e is not None and e - r <= max_len
        near = np.zeros(len(rows), dtype=bool)
        if repeats and len(rows) > 1:
            pair = short[:-1] & short[1:] & (np.diff(rows) <= D)
            near[:-1] |= pair
            near[1:] |= pair
        keep = short & busy[rows] & (near if repeats else True)
        todo += [(r, k) for r in rows[keep].tolist()]
    for r, k in todo:
        e = _hold_end(song, r, k)
        song[r, k] = TAP
        song[r + 1:e + 1, k] = EMPTY
    STATS["dense_taps"] += len(todo)
    return len(todo)


# 2026-11-18 (1): what the blind play of 11/17 heard that the passes can reach. On the first
# 120 val songs: the system's long notes are released on another lane's onset 60% of the time
# (human 71%), its hold share is over the human chart's (0.271 against 0.225; Mirai Puzzle
# 0.29 against 0.14) since hold-up only raises it, and its chord share follows the human
# chart's only roughly (correlation 0.70 across songs; zeke 0.35 against 0.12, Mirai Puzzle
# 0.22 against 0.45).
def _hold_spans(song: np.ndarray, n_cells: int) -> list[tuple[int, int, int]]:
    """(lane, head row, release row) of each long note starting before n_cells."""
    out = []
    for k in range(song.shape[1]):
        for h in np.flatnonzero(song[:n_cells, k] == HOLD_START).tolist():
            e = _hold_end(song, h, k)
            if e is not None:
                out.append((k, h, e))
    return out


def hold_down(song: np.ndarray, n_cells: int, target: float, *, tol: float = 0.02) -> int:
    """Long notes over the song's target share become taps; returns how many. While the
    long notes are more than target + tol of the onsets (taps and long-note heads), the
    long note released on no other lane's onset, then the shortest, becomes a tap at its
    head (the onsets stay), down to the target."""
    onset = np.isin(song[:n_cells], (TAP, HOLD_START))
    n_on = int(onset.sum())
    spans = _hold_spans(song, n_cells)
    if not n_on or len(spans) <= (target + tol) * n_on:
        return 0
    others = lambda k, e: e < n_cells and bool(np.delete(onset[e], k).any())
    order = sorted(spans, key=lambda x: (others(x[0], x[2]), x[2] - x[1], x[1]))
    n_hold, changed = len(spans), 0
    for k, h, e in order:
        if n_hold <= target * n_on:
            break
        song[h, k] = TAP
        song[h + 1:e + 1, k] = EMPTY
        n_hold -= 1
        changed += 1
    STATS["held_down"] += changed
    return changed


def snap_releases(song: np.ndarray, n_cells: int, *, max_shift: int = 3, min_hold: int = 3,
                  release_gap: int = 0) -> int:
    """A long note released where no other lane has an onset is released instead on the
    nearest row within max_shift cells that has one (let go as the next note comes), if
    its lane is free up to there, the note stays min_hold cells or more and the lane's next
    press stays more than release_gap cells after; returns how many moved. Onsets stay."""
    onset = np.isin(song[:n_cells], (TAP, HOLD_START))
    moved = 0
    for k, h, e in _hold_spans(song, n_cells):
        if e < n_cells and np.delete(onset[e], k).any():
            continue
        nxt = np.flatnonzero(np.isin(song[e + 1:, k], (TAP, HOLD_START)))
        nxt = e + 1 + int(nxt[0]) if len(nxt) else len(song)
        for r in sorted(range(e - max_shift, e + max_shift + 1), key=lambda r: (abs(r - e), r)):
            if r == e or r >= n_cells or r - h < max(min_hold, 1) \
                    or not np.delete(onset[r], k).any():
                continue
            if r > e and ((song[e + 1:r + 1, k] != EMPTY).any() or nxt - r <= release_gap):
                continue
            if r > e:
                song[e:r, k] = HOLD_BODY
            else:
                song[r + 1:e + 1, k] = EMPTY
            song[r, k] = HOLD_END
            moved += 1
            break
    STATS["releases_snapped"] += moved
    return moved


def _position_weight(cell: np.ndarray) -> np.ndarray:
    """3 on a bar's downbeat, 2 on a beat, 1 on a half beat, 0 elsewhere."""
    return np.where(cell % BAR == 0, 3, np.where(cell % D == 0, 2, np.where(cell % (D // 2) == 0,
                                                                              1, 0)))


def chord_share_to(song: np.ndarray, n_cells: int, target: float, strength: np.ndarray,
                   times: np.ndarray, cell_offset: int, *, tol: float = 0.05,
                   release_gap: int = 0, max_beats: float = 0.25, step: float = 1.0,
                   temperature: float | None = None, rng=None) -> int:
    """The share of onset rows with 2+ notes brought to the song's target when it is off by
    more than tol; returns how many rows changed. A row's weight: its place (_position_weight:
    downbeat, beat, half beat) plus the z of its onset strength over the onset rows. Over:
    the weakest chords lose taps (the one whose lane has the nearest other note first; long
    note starts stay) until one note is left. Under: the strongest single notes get a tap,
    in the mirrored lane (3 - lane) if it makes no jack within max_beats (at 180 BPM; as
    strong_chords' STRONG_JACK_BEATS), else
    in the lane that is freest (_jack_free_lane). The rows with notes stay.
    step (2026-11-19 (1)): only that part of the way to the target; temperature: the rows
    taken in an order drawn by their weight (Gumbel: weight / temperature plus noise, from
    rng) rather than strictly by it, so the chords do not all end up on the strongest rows."""
    onset = np.isin(song[:n_cells], (TAP, HOLD_START))
    size = onset.sum(axis=1)
    rows = np.flatnonzero(size)
    if len(rows) < 20:
        return 0
    z = (strength[:n_cells] - strength[rows].mean()) / (strength[rows].std() + 1e-9)
    weight = _position_weight(np.arange(n_cells) - cell_offset) + z
    n_chord = int((size[rows] >= 2).sum())
    share = n_chord / len(rows)
    changed = 0
    if temperature is not None:                       # an order drawn by weight, not ranked
        noise = (rng if rng is not None else np.random.default_rng(0)).gumbel(size=n_cells)
        key = weight / max(temperature, 1e-6)
        down = lambda r: key[r] - noise[r]            # noqa: E731  the weakest likely first
        up = lambda r: -key[r] - noise[r]             # noqa: E731  the strongest likely first
    else:
        down = lambda r: (weight[r], r)               # noqa: E731
        up = lambda r: (-weight[r], r)                # noqa: E731
    if share > target + tol:
        target = share + step * (target - share)
        for r in sorted(rows[size[rows] >= 2].tolist(), key=down):
            if n_chord <= target * len(rows):
                break
            taps = np.flatnonzero(song[r] == TAP).tolist()
            taps.sort(key=lambda k: (_nearest_other(onset, times, r, k), k))
            while size[r] >= 2 and taps:
                k = taps.pop(0)
                song[r, k], onset[r, k] = EMPTY, False
                size[r] -= 1
            if size[r] == 1:
                n_chord -= 1
                changed += 1
        STATS["chords_thinned"] += changed
    elif share < target - tol:
        target = share + step * (target - share)
        limit = max_beats * BEAT_180 + 1e-6
        for q in sorted(rows[size[rows] == 1].tolist(), key=up):
            if n_chord >= target * len(rows):
                break
            k = int(np.flatnonzero(onset[q])[0])
            to = None
            j = song.shape[1] - 1 - k
            if song[q, j] == EMPTY and _fits(song, q, j, 0, release_gap) \
                    and _nearest_other(onset, times, q, j) > limit:
                to = j
            if to is None:
                to = _jack_free_lane(song, onset, times, q, k, limit, release_gap)
            if to is None:
                continue
            song[q, to], onset[q, to] = TAP, True
            size[q] = 2
            n_chord += 1
            changed += 1
        STATS["chords_added"] += changed
    return changed

# Chords over the guidelines' cap. The ranking criteria ask Easy and Normal 4K charts for at
# most 2 notes at a time and Hard for 3, long notes held counting (src/evaluation/playability).
# Human charts mostly keep to it (240 val songs, 2026-10-11, rows over the cap per song: Easy
# 0.5%, Normal 2.8%, Hard 1.0%); the sampled charts pass it twice as often in Easy (0.9%) and
# as often elsewhere (2.7%, 0.7%). A triple in an Easy chart is what players call a 무리배치.


def cap_chords(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
               n_cells: int, *, cap: int, other_hand_double: bool = False) -> int:
    """Rows over cap (playability.over_cap: note starts plus long notes held) keep the taps
    the model likes most; returns how many rows changed. With the row's taps MASK and the
    chart around it (a window centred on the row), p(TAP) per lane; long notes, starting or
    held, stay, and of the taps the likeliest are kept, as many as fit under cap. A row its
    long notes alone put over cap is left as it is. Taking taps out keeps the grammar."""
    fpc = model.config.frames_per_cell
    changed = 0
    over = np.flatnonzero(over_cap(song[:n_cells], cap, other_hand_double))
    for row in over:
        taps = np.flatnonzero(song[row] == TAP)
        if not len(taps):
            continue
        w0 = int(np.clip(row - L // 2, 0, len(song) - L))
        x = song[w0:w0 + L].astype(np.int64).copy()
        x[row - w0, taps] = MASK
        p = denoiser_probs(model, x, frames[w0 * fpc:(w0 + L) * fpc], s, beat_len(w0))
        order = taps[np.argsort(-p[row - w0, taps, TAP], kind="stable")]
        for keep in range(len(order) - 1, -1, -1):
            trial = song[row].copy()
            trial[order[keep:]] = EMPTY
            if not over_cap(trial[None], cap, other_hand_double)[0]:
                song[row] = trial
                changed += 1
                break
    STATS["capped_rows"] += changed
    return changed


CAP_BELOW = 2.0                 # guideline_cap: by default only charts under this SR (Easy):
                                # there the sampled charts pass the cap twice as often as
                                # humans, and capping cost F1 0.001 with the SR nearer the
                                # target; in Normal F1 0.005 for rows humans pass the cap as
                                # often, in Hard the SR further under it (240 val songs,
                                # 2026-10-12)


def guideline_cap(model, song: np.ndarray, frames: torch.Tensor, s: float, beat_len,
                  n_cells: int, below: float = CAP_BELOW) -> int:
    """cap_chords with the cap of the target SR's grade (playability.chord_cap; none from
    Insane up) where the SR s is under below; returns how many rows changed."""
    cap = chord_cap(s) if s < below else None
    if cap is None:
        return 0
    return cap_chords(model, song, frames, s, beat_len, n_cells, cap=cap,
                      other_hand_double=grade_of(s) == "Normal")


# Jacks inside chords. Players blame jacks "where they do not belong" and chords that make
# minijacks in streams (the ranking criteria keep chords out of the middle of 1/8 streams in
# 4K Insane for that reason). Of the human charts' jacks within 1/4 beat (at 180 BPM) in Hard,
# 70% are two single notes 1/4 beat apart; the sampled charts have five times as many there
# (1.4 times from Insane up), 87% with a chord at one end and half of them 1/6 beat apart,
# which humans hardly use (240 val songs, 2026-10-11: from Insane up, 6% of the human charts'
# fast jacks are 1/6 beat apart, 17% of the sampled charts').
UNTANGLE_BEATS = 1 / 6          # untangle_jacks: a lane taken again within this many beats
                                # at 180 BPM (56 ms) ...
UNTANGLE_GRADES = {"Easy": 0.25, "Normal": 0.25, "Hard": 0.25, "Insane": 1 / 6}
                                # ... or, by the target SR's grade, the guidelines' 1/4 beat
                                # up to Hard, 1/6 in Insane and none from Expert up: there
                                # the sampled charts' fast jacks were 3.6 times the human
                                # rate in Hard, mostly 1/4 beat apart, which 1/6 beat left;
                                # from Expert up taking the taps out cost 0.14 SR where the SR
                                # is short already, and chord jacks are a style of their own
                                # (240 val songs, 2026-10-12)


UNTANGLE_INSANE = {**UNTANGLE_GRADES, "Insane": 0.25}
                                # untangle_window(insane=True): 1/4 beat in Insane too, where
                                # moving the taps brought the fast jacks from 0.73 to 0.50 per
                                # 100 notes (human 0.39) for SR -0.013 (run_wide, 2026-10-12)
UNTANGLE_WIDE = {**UNTANGLE_INSANE, "Expert": 1 / 6}
                                # untangle_window(wide=True): 1/4 beat in Insane too, 1/6 in
                                # Expert. The default's fast jacks were 0.73 per 100 notes in
                                # Insane against the human 0.39, two thirds with a chord; in
                                # Expert 18% of them 1/6 beat apart (0.5 per 100 notes against
                                # the human 0.02; 240 val songs, 2026-10-12)
UNTANGLE_KEEP = ("Insane", "Expert")    # ... where, wide or insane, a tap with no free lane
                                # stays: taking them out cost Insane 0.022 SR on 9 smoke songs
                                # (10-12), where the SR is under the target already. In Expert
                                # the moves cost SR -0.037 for 15 taps a song (run_wide): the
                                # jacks carry the SR there, and humans keep 1.8 per 100 notes


def untangle_window(s: float, wide: bool = False, insane: bool = False) -> float | None:
    """untangle_jacks' max_beats for the target SR s by UNTANGLE_GRADES, or UNTANGLE_WIDE,
    or UNTANGLE_INSANE (None: none)."""
    table = UNTANGLE_WIDE if wide else UNTANGLE_INSANE if insane else UNTANGLE_GRADES
    return table.get(grade_of(s))


def _jack_free_lane(song: np.ndarray, onset: np.ndarray, times: np.ndarray, row: int,
                    lane: int, limit: float, release_gap: int) -> int | None:
    """Another lane where a tap at row makes no jack within limit ms (no note start there
    that close before or after, the cell EMPTY and not too soon after a release): of those,
    the one whose nearest note is furthest away, the lowest lane on a tie (None: none)."""
    best, best_gap = None, -1.0
    for j in range(song.shape[1]):
        if j == lane or song[row, j] != EMPTY or not _fits(song, row, j, 0, release_gap):
            continue
        rows = np.flatnonzero(onset[:, j])
        before, after = rows[rows < row], rows[rows > row]
        gap = min(times[row] - times[before[-1]] if len(before) else np.inf,
                  times[after[0]] - times[row] if len(after) else np.inf)
        if gap > limit and gap > best_gap:
            best, best_gap = j, gap
    return best


def untangle_jacks(song: np.ndarray, n_cells: int, times: np.ndarray, *,
                   max_beats: float = UNTANGLE_BEATS, move: bool = False,
                   release_gap: int = 0, keep: bool = False) -> int:
    """A note that takes its lane again within max_beats (at 180 BPM: BEAT_180) of the note
    before in that lane, where one of the two rows starts 2+ notes: the tap of the chord goes
    (of the later row if both are chords; a long note start stays); returns how many went.
    move: it goes to another lane of its row where it makes no such jack (_jack_free_lane)
    if there is one, so the chord and the notes stay, and only otherwise out; keep (with
    move): otherwise it stays.
    times [n_cells] ms of each row. Taking taps out or into an EMPTY cell that fits keeps
    the grammar."""
    limit = max_beats * BEAT_180 + 1e-6
    onset = np.isin(song[:n_cells], (TAP, HOLD_START))
    size = onset.sum(axis=1)
    removed = moved = 0
    for k in range(song.shape[1]):
        rows = np.flatnonzero(onset[:, k])
        if len(rows) < 2:
            continue
        prev = rows[0]
        for cur in rows[1:]:
            if times[cur] - times[prev] > limit or max(size[prev], size[cur]) < 2:
                prev = cur
                continue
            if size[cur] >= 2 and song[cur, k] == TAP:
                row = cur
            elif size[prev] >= 2 and song[prev, k] == TAP:
                row = prev
            else:
                prev = cur
                continue
            to = _jack_free_lane(song, onset, times, row, k, limit, release_gap) if move else None
            if to is None and move and keep:
                prev = cur
                continue
            song[row, k], onset[row, k] = EMPTY, False
            if to is None:
                size[row] -= 1
                removed += 1
            else:
                song[row, to], onset[row, to] = TAP, True
                moved += 1
            if row != cur:
                prev = cur                                  # else prev stays the lane's last
    STATS["untangled"] += removed + moved
    STATS["untangle_moved"] += moved
    return removed + moved


# Chords on the strong sounds. Human charts put a chord on the strongest onset row of a beat
# that has a chord and a single note 82% of the time, the default of 10-12 79%; under the
# chords the onsets are 0.75 z stronger than under single notes, against the human 0.83 (the
# raw samples 0.80: the carry and the copies bring chords where the sound they came from was
# strong). Moving a chord's tap to a single-note row of the same beat whose onset is a z of 1
# stronger brought the difference to the human level with 12 taps a song moved and the notes
# and chords as many (240 val songs, a simulation without the model, `chord_sim.py`). Done
# after the carry and before the copies, the copies keep it: on the whole default pipeline
# from the raw samples (11 val songs, 10-12), after the rests it moved 12 taps a song and
# raised the difference by 0.077 but took 0.036 off section_copy; right after the carry
# 0.067, with section_copy as it was and the bars that sound alike more alike.
STRONG_JACK_BEATS = 0.25        # strong_chords: no note in the new lane within 1/4 beat (180 BPM)


def _nearest_other(onset: np.ndarray, times: np.ndarray, row: int, lane: int) -> float:
    """ms from row to the nearest other note start in the lane (inf: none)."""
    other = np.flatnonzero(onset[:, lane])
    other = other[other != row]
    return float(np.abs(times[other] - times[row]).min()) if len(other) else np.inf


def strong_chords(song: np.ndarray, n_cells: int, strength: np.ndarray, times: np.ndarray,
                  cell_offset: int, *, delta: float, release_gap: int = 0,
                  max_beats: float = STRONG_JACK_BEATS) -> int:
    """In each beat, a chord whose onset is weaker than a single note's of the same beat by
    delta or more (z of the onset strength over the chart's onset rows; the weakest chords
    first) gives one of its taps to the strongest such row, in a lane free there with no
    note start within max_beats (at 180 BPM) in it (_jack_free_lane); the tap that goes is the
    one whose lane has the nearest other note. Long note starts stay; the notes and chord
    count stay. Returns how many taps moved.
    strength [n_cells] onset strength per row (onset_strength); times [n_cells] ms per row;
    row r is beat (r - cell_offset) // D. Moving a tap to an EMPTY cell that fits keeps the
    grammar."""
    onset = np.isin(song[:n_cells], (TAP, HOLD_START))
    size = onset.sum(axis=1)
    rows = np.flatnonzero(size)
    if len(rows) < 20:
        return 0
    z = (strength[:n_cells] - strength[rows].mean()) / (strength[rows].std() + 1e-9)
    limit = max_beats * BEAT_180 + 1e-6
    beat = (np.arange(n_cells) - cell_offset) // D
    moved = 0
    for b in np.unique(beat[rows]):
        in_beat = rows[beat[rows] == b]
        for r in in_beat[np.argsort(z[in_beat], kind="stable")]:
            taps = np.flatnonzero(song[r] == TAP)
            if size[r] < 2 or not len(taps):
                continue
            singles = [q for q in in_beat if size[q] == 1 and z[q] - z[r] >= delta]
            if not singles:
                continue
            q = max(singles, key=lambda q: (z[q], -q))
            k = min(taps.tolist(), key=lambda k: (_nearest_other(onset, times, r, k), k))
            song[r, k], onset[r, k] = EMPTY, False
            to = _jack_free_lane(song, onset, times, q, -1, limit, release_gap)
            if to is None:
                song[r, k], onset[r, k] = TAP, True
                continue
            song[q, to], onset[q, to] = TAP, True
            size[r] -= 1
            size[q] += 1
            moved += 1
    STATS["strong_moved"] += moved
    return moved


LANE_PASSES = ("sampled", "forward")


def sample_windows(model, x: np.ndarray, mel: torch.Tensor, s: float, b: float, k: int, *,
                   steps: int = 32, order: str = "random",
                   rng: np.random.Generator | None = None, left_closed: bool = True,
                   right_closed: bool = True, temperature: float = 1.0,
                   hold_bias: float = 0.0, empty_bias: float = 0.0, spread: bool = False,
                   row_empty_bias: np.ndarray | None = None,
                   row_onset_bias: np.ndarray | None = None,
                   schedule: str = "linear") -> list[np.ndarray]:
    """k draws of sample_window for one window (generate_song's select). For the random order
    the k windows go through the denoiser together, one forward pass of k a step (the GPU is
    mostly idle at one window); every draw opens its own cells with the same rng, so the k
    differ. Other orders, spread or steps 0: k calls of sample_window."""
    rng = rng or np.random.default_rng()
    if k <= 1 or order != "random" or steps <= 0 or spread:
        return [sample_window(model, x, mel, s, b, steps=steps, order=order, rng=rng,
                              left_closed=left_closed, right_closed=right_closed,
                              temperature=temperature, hold_bias=hold_bias,
                              empty_bias=empty_bias, spread=spread,
                              row_empty_bias=row_empty_bias, row_onset_bias=row_onset_bias,
                              schedule=schedule) for _ in range(max(1, k))]
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")
    xs = np.repeat(np.array(x, dtype=np.int64)[None], k, axis=0)
    weight = _class_weight(hold_bias, empty_bias)
    for t in range(steps, 0, -1):
        todos = [np.argwhere(xi == MASK) for xi in xs]
        if not any(len(td) for td in todos):
            break
        probs = denoiser_probs_batch(model, xs, mel, s, b)
        for i, todo in enumerate(todos):
            if not len(todo):
                continue
            if t == 1:
                pick = todo
            else:
                share = 1.0 / t if schedule == "linear" else open_share(t, steps, schedule)
                chosen = rng.random(len(todo)) < share
                if schedule != "linear" and not chosen.any():
                    chosen[int(rng.integers(len(todo)))] = True
                pick = todo[chosen]
            _open_cells(xs[i], pick, probs[i], rng, left_closed, right_closed, weight,
                        row_empty_bias, row_onset_bias)
    return list(xs)


def _song_frames(model, mel: np.ndarray, n_rows: int,
                 n_cells_for_ssm: int = 0) -> tuple[torch.Tensor, np.ndarray | None]:
    """(frames for n_rows token rows on the model's device, padded with silence past the
    audio; the bars' audio similarity over the first n_cells_for_ssm cells, or None)."""
    device = next(model.parameters()).device
    frames = np.asarray(mel, dtype=np.float32)
    n_audio = len(frames)
    need = n_rows * model.config.frames_per_cell
    if len(frames) < need:                                          # past the audio: silence
        fill = frames.min() if frames.size else 0.0
        frames = np.concatenate([frames, np.full((need - len(frames), frames.shape[1]), fill,
                                                 dtype=np.float32)])
    n_bars = n_cells_for_ssm // BAR
    s_audio = ssm_audio(_audio(frames), n_bars) if n_bars >= 2 else None
    if frames.shape[1] > N_SOUND:                                   # the reference: ref_fill's
        frames = frames.copy()
        frames[:, N_SOUND + STRUCT_CH:] = 0.0
        frames[n_audio:, N_SOUND:] = 0.0                            # past the audio: no place
    return torch.as_tensor(frames[:need], device=device), s_audio


N_SOUND = 144                    # the mix's bands and the stems': what the audio measures read


def _audio(mel):
    """The sound's channels of a song's frames (the mix, the stems): a model with the
    structure and reference channels after them (src/data/structure_input.py) has its loudness,
    onsets and bar similarity measured on the sound alone, as a model without them."""
    return mel[:, :N_SOUND] if mel.shape[1] > N_SOUND else mel


def ref_fill(frames: torch.Tensor, song: np.ndarray, lo: int, hi: int, r: int = 4) -> None:
    """For a model with reference channels: the frames of the token rows [lo, hi) get, in place,
    what the song has now where their music was heard before (structure_input.ref_rows; the lag
    is in the structure channels). A model without them: nothing."""
    if frames.shape[1] <= N_SOUND or hi <= lo:
        return
    struct = frames[lo * r:hi * r:r, N_SOUND:N_SOUND + STRUCT_CH].cpu().numpy()
    ref = ref_rows(song, lag_rows(struct), lo, hi)
    frames[lo * r:hi * r, N_SOUND + STRUCT_CH:] = torch.as_tensor(
        np.repeat(ref, r, axis=0), device=frames.device)


def _row_times(timing_points, cell_offset: int, n_rows: int) -> np.ndarray:
    """[n_rows] ms of each token row (row r is BeatGrid cell r - cell_offset)."""
    return from_timing_points(timing_points).time_from_cell(np.arange(n_rows) - cell_offset, D)


def _beat_len_fn(timing_points, cell_offset: int):
    """row0 -> mean beat length (ms) of the window starting at token row row0 (the b input)."""
    grid = from_timing_points(timing_points)

    def beat_len(row0: int) -> float:
        start = row0 - cell_offset
        return (grid.time_from_cell(start + L, D) - grid.time_from_cell(start, D)) / BEATS_PER_CHUNK
    return beat_len


# Mirrored bars (2026-11-19 (1)). Of the bar pairs 1, 2 and 4 bars apart with the same onset
# rows, the human charts of the 240 val songs copy the earlier bar's lanes mirrored (lane k ->
# 3 - k) exactly in 4.4%, 6.0% and 6.8%, the system in 2.1%, 2.5% and 2.8%; near (75%+ of the
# notes) 12-14% against 9-10%. The same lanes again are as often in both (3-7%).
MIRROR_SHARE = {4: 0.068, 2: 0.060, 1: 0.044}      # lag in bars: the human charts' exact share
# Counted again on the onsets (2026-11-19 (1)): mirrored 3.4 / 4.9 / 6.2% at lags 1 / 2 / 4 (the
# count above not reproduced; --mirror-shares), and the same lanes again 2.8 / 3.5 / 6.4% against
# the system's 2.6 / 2.9 / 2.9%: REPEAT_SHARE, only at lag 4 (2026-11-20 (2)).
REPEAT_SHARE = {4: 0.064}


def _bar_closed(song: np.ndarray, a: int) -> bool:
    """No long note crosses the edges of the bar that starts at row a."""
    edges = [a, a + BAR] if a + BAR < len(song) else [a]
    return not np.isin(song[edges], (HOLD_BODY, HOLD_END)).any()


def _near(a: np.ndarray, b: np.ndarray) -> float:
    """Of b's onsets, the share a has at the same row and lane."""
    oa, ob = np.isin(a, (TAP, HOLD_START)), np.isin(b, (TAP, HOLD_START))
    return float((oa & ob).sum() / max(1, ob.sum()))


def mirror_bars(song: np.ndarray, n_cells: int, s_audio: np.ndarray | None = None, *,
                shares: dict | None = None, rng=None, flip: bool = True,
                changed: set | None = None, sources: set | None = None) -> int:
    """Bars that repeat an earlier bar's rhythm made its mirror (lane k -> 3 - k), as often
    as the human charts do it; returns how many bars changed. For each lag (bars apart, 4
    first), of the pairs with the same onset rows (3+ of them) the share already mirrored is
    brought up to shares[lag] (MIRROR_SHARE): the later bar takes the earlier bar's tokens
    mirrored, both bars holding their long notes inside, the pairs whose audio is most alike
    first (s_audio [n_bars, n_bars], else in an order drawn from rng), a pair already near
    (75%+) the same or mirrored left as it is, a bar changed once and a bar copied from
    not changed. The rhythm stays; the
    chords and long notes of the later bar become the earlier bar's. flip=False: the same bar
    again instead of its mirror (shares REPEAT_SHARE by default; STATS bars_repeated); changed
    and sources: the bars already changed and copied from, shared between calls (and added to)."""
    shares = (MIRROR_SHARE if flip else REPEAT_SHARE) if shares is None else shares
    rng = rng if rng is not None else np.random.default_rng(0)
    on = np.isin(song[:n_cells], (TAP, HOLD_START)).any(axis=1)
    n_bars = n_cells // BAR
    bar = lambda b: song[b * BAR:(b + 1) * BAR]          # noqa: E731
    rows = [on[b * BAR:(b + 1) * BAR] for b in range(n_bars)]
    changed = set() if changed is None else changed   # bars mirrored (or repeated)
    sources = set() if sources is None else sources   # bars copied from: they stay
    n_before = len(changed)
    for lag in sorted(shares, reverse=True):
        pairs, exact, total = [], 0, 0
        for b in range(lag, n_bars):
            if rows[b].sum() < 3 or not np.array_equal(rows[b], rows[b - lag]):
                continue
            total += 1
            src, dst = bar(b - lag), bar(b)
            if np.array_equal(src[:, ::-1] if flip else src, dst):
                exact += 1
            elif max(_near(src, dst), _near(src[:, ::-1], dst)) < 0.75:
                pairs.append(b)
        want = int(round(shares[lag] * total)) - exact
        todo = [b for b in pairs if _bar_closed(song, b * BAR)
                and _bar_closed(song, (b - lag) * BAR)]
        if want <= 0 or not todo:
            continue
        if s_audio is not None and len(s_audio) >= n_bars:
            todo.sort(key=lambda b: (-float(s_audio[b, b - lag]), b))
        else:
            todo = [todo[i] for i in rng.permutation(len(todo))]
        for b in todo:
            if want <= 0:
                break
            if b in changed or b in sources or b - lag in changed:
                continue
            song[b * BAR:(b + 1) * BAR] = (bar(b - lag)[:, ::-1] if flip else bar(b - lag)).copy()
            changed.add(b)
            sources.add(b - lag)
            want -= 1
    n = len(changed) - n_before
    STATS["bars_mirrored" if flip else "bars_repeated"] += n
    return n


def post_song(model, tokens: np.ndarray, mel: np.ndarray, s: float, timing_points,
              cell_offset: int, n_cells: int, *, holds: bool = False,
              hold_share: float | None = None, hold_up: bool = False,
              copy_bias: float | None = None, min_hold: int | None = None,
              release_gap: int | None = None, seed: int = 0, genre: int | None = None,
              mapper: int | None = None, stats=None, rest: float | None = None,
              holes: float | None = None, carry: float | None = None,
              ln_tidy: float | None = None, lane_guidance: float | None = None,
              lane_temperature: float = 0.5, release_temperature: float = 0.5,
              copy_min_lag: int = 1, carry_keep: bool = False,
              carry_holds: float | None = None, carry_rows: bool = False,
              sections: float | None = None, section_keep: bool = False,
              section_back: bool = False, section_lanes: bool = False,
              chord_cap: float | None = None, untangle: bool = False,
              untangle_move: bool = False, untangle_grades: bool = False,
              alike: float | None = None, alike_keep: float | bool | None = None,
              strong: float | None = None, light: float | None = None,
              light_alike: bool = False, untangle_wide: bool = False,
              untangle_insane: bool = False, recheck: float | None = None,
              recheck_add: float | None = None, rest_max_run: float | None = None,
              answer: float | None = None, answer_unit: int = 1,
              answer_lanes: str = "draw", dense: float | None = None,
              dense_repeats: bool = False, chord_share: float | None = None,
              hold_down_to: bool = False, snap: int | None = None, mirror: bool = False,
              chord_step: float = 1.0, chord_temperature: float | None = None,
              mirror_shares: dict | None = None, repeat: bool = False) -> np.ndarray:
    """The passes after the lane passes on a finished chart ([n_chunks, L, K] tokens as
    generate_song returns them, e.g. from evaluate.py's charts.npz), in generate_song's
    order: refine_holds (holds=True or a hold_share; hold_up: its only_more; the releases
    at release_temperature), carry_rhythm
    (carry: the bias; its lanes with lane_guidance at lane_temperature; carry_keep,
    carry_rows, carry_holds: its keep_notes, keep_rows and bias for bars with long notes),
    strong_chords (strong: the z difference), copy_sections (sections: the bias;
    section_keep, section_back, section_lanes: its keep_notes, back and new_lanes),
    copy_bars (copy_bias, sources at least copy_min_lag bars back), clean_holds,
    align_alike (alike: the bias; alike_keep: its keep_notes in charts at that SR or more,
    True in all; its lanes as the carry's), answer_beats (answer: the bias; answer_unit
    beats a unit; answer_lanes its lanes, drawn at lane_temperature with lane_guidance),
    tidy_holds (ln_tidy: the longest long note in beats it turns into a tap), dense_taps
    (dense: where hold_share, the song's target, is under it; dense_repeats: its repeats),
    mirror_bars (mirror: right after the copies and answers, at mirror_shares; repeat: first
    the same bar again 4 bars later, mirror_bars with flip off), and after the chord cap
    chord_share_to (chord_share: the song's target; chord_step, chord_temperature), hold_down
    (hold_down_to: down to hold_share) and snap_releases (snap: max shift in cells), fill_holes
    (holes: the threshold), rest_bars (rest: the threshold; rest_max_run: its max_run),
    thin_bars (light: the threshold; light_alike: its look-alikes thinned
    alike), recheck_notes (recheck: the threshold below which a row's taps go;
    recheck_add: the one above which an empty row gets a tap), untangle_jacks (untangle;
    untangle_move: its move; untangle_grades: the window
    by the SR s, untangle_window; untangle_wide, untangle_insane: its wide and Insane
    tables), guideline_cap (chord_cap:
    below that SR; with lane_guidance); a new array."""
    base = model
    if genre is not None or mapper is not None or stats is not None:
        model = Styled(base, genre, mapper, stats=stats)
    lane_model = model if lane_guidance is None else Styled(base, genre, mapper, lane_guidance,
                                                            stats=stats)
    song = np.concatenate([np.asarray(tokens, dtype=np.int64).reshape(-1, K),
                           np.full((L, K), PAD, dtype=np.int64)])
    frames, s_audio = _song_frames(model, mel, len(song), n_cells if copy_bias is not None
                                   or carry is not None or sections is not None
                                   or alike is not None or light_alike else 0)
    ref_fill(frames, song, 0, len(song), base.config.frames_per_cell)
    beat_len = _beat_len_fn(timing_points, cell_offset)
    auto_hold, auto_gap = hold_rules(s)
    min_hold = auto_hold if min_hold is None else min_hold
    release_gap = auto_gap if release_gap is None else release_gap
    rng = np.random.default_rng(seed)
    if holds or hold_share is not None:
        refine_holds(model, song, frames, s, beat_len, n_cells, min_hold=min_hold,
                     release_gap=release_gap, hold_share=hold_share, only_more=hold_up,
                     release_temperature=release_temperature, rng=rng)
    if carry is not None:
        carry_rhythm(model, song, frames, s, beat_len, n_cells, s_audio, bias=carry,
                     lane_model=lane_model, temperature=lane_temperature, rng=rng,
                     release_gap=release_gap, keep_notes=carry_keep, holds=carry_holds,
                     keep_rows=carry_rows)
    _strong(song, n_cells, mel, timing_points, cell_offset, strong, release_gap)
    if sections is not None:
        copy_sections(model, song, frames, s, beat_len, n_cells, s_audio, bias=sections,
                      keep_notes=section_keep, back=section_back, new_lanes=section_lanes,
                      lane_model=lane_model, temperature=lane_temperature, rng=rng,
                      release_gap=release_gap)
    if copy_bias is not None and s_audio is not None \
            and copy_bars(model, song, frames, s, beat_len, n_cells, s_audio,
                          copy_bias=copy_bias, min_lag=copy_min_lag) \
            and (min_hold > 0 or release_gap > 0):
        clean_holds(song, min_hold=min_hold, release_gap=release_gap)
    if alike is not None:
        align_alike(model, song, frames, s, beat_len, n_cells, s_audio, bias=alike,
                    lane_model=lane_model, temperature=lane_temperature, rng=rng,
                    release_gap=release_gap, keep_notes=_from_sr(alike_keep, s))
    if answer is not None and answer_beats(model, song, frames, s, beat_len, n_cells,
                                           bias=answer, unit=answer_unit * D,
                                           lanes=answer_lanes, lane_model=lane_model,
                                           temperature=lane_temperature, rng=rng,
                                           release_gap=release_gap) \
            and (min_hold > 0 or release_gap > 0):
        clean_holds(song, min_hold=min_hold, release_gap=release_gap)
    copied: tuple[set, set] = (set(), set())         # the bars changed and copied from
    if repeat:
        mirror_bars(song, n_cells, s_audio, rng=rng, flip=False, changed=copied[0],
                    sources=copied[1])
    if mirror:
        mirror_bars(song, n_cells, s_audio, shares=mirror_shares, rng=rng, changed=copied[0],
                    sources=copied[1])
    if ln_tidy is not None:
        tidy_holds(song, n_cells, max_beats=ln_tidy)
    if dense is not None and hold_share is not None and hold_share < dense:
        dense_taps(song, n_cells, repeats=dense_repeats)
    if holes is not None:
        fill_holes(model, song, frames, s, beat_len, n_cells, threshold=holes,
                   release_gap=release_gap)
    if rest is not None:
        rest_bars(model, song, frames, s, beat_len, n_cells, threshold=rest,
                  max_run=rest_max_run)
    if light is not None:
        thin_bars(model, song, frames, s, beat_len, n_cells, threshold=light,
                  s_audio=s_audio if light_alike else None)
    if recheck is not None:
        recheck_notes(model, song, frames, s, beat_len, n_cells, threshold=recheck,
                      add=recheck_add, release_gap=release_gap)
    _untangle(song, n_cells, s, timing_points, cell_offset, untangle, untangle_move,
              untangle_grades, release_gap, untangle_wide, untangle_insane)
    if chord_cap is not None:
        guideline_cap(lane_model, song, frames, s, beat_len, n_cells, below=chord_cap)
    if chord_share is not None:
        chord_share_to(song, n_cells, chord_share, onset_strength(mel, n_cells),
                       _row_times(timing_points, cell_offset, n_cells), cell_offset,
                       release_gap=release_gap, step=chord_step,
                       temperature=chord_temperature, rng=rng)
    if hold_down_to and hold_share is not None:
        hold_down(song, n_cells, hold_share)
    if snap is not None:
        snap_releases(song, n_cells, max_shift=snap, min_hold=max(min_hold, 1),
                      release_gap=release_gap)
    return song[:-L].reshape(np.shape(tokens)).astype(np.int8)


def _from_sr(value: float | bool | None, s: float) -> bool:
    """A setting on from an SR up: True everywhere, False or None nowhere, a number in the
    charts at that SR or more."""
    if value is None or isinstance(value, bool):
        return bool(value)
    return s >= float(value)


def _strong(song: np.ndarray, n_cells: int, mel: np.ndarray, timing_points, cell_offset: int,
            delta: float | None, release_gap: int) -> int:
    """strong_chords as post_song and generate_song ask for it (delta None: none)."""
    if delta is None:
        return 0
    return strong_chords(song, n_cells, onset_strength(mel, n_cells),
                         _row_times(timing_points, cell_offset, n_cells), cell_offset,
                         delta=delta, release_gap=release_gap)


def _untangle(song: np.ndarray, n_cells: int, s: float, timing_points, cell_offset: int,
              untangle: bool, move: bool, grades: bool, release_gap: int,
              wide: bool = False, insane: bool = False) -> int:
    """untangle_jacks as post_song and generate_song ask for it (untangle off: none)."""
    window = untangle_window(s, wide, insane) if grades else UNTANGLE_BEATS
    if not untangle or window is None:
        return 0
    return untangle_jacks(song, n_cells, _row_times(timing_points, cell_offset, n_cells),
                          max_beats=window, move=move, release_gap=release_gap,
                          keep=(wide or insane) and grade_of(s) in UNTANGLE_KEEP)


def generate_song(model, mel: np.ndarray, s: float, timing_points, cell_offset: int,
                  n_cells: int, *, steps: int = 32, order: str = "random",
                  mode: str = "continue", prefix_cells: int = 2 * BAR,
                  seed: int = 0, temperature: float = 1.0, refine: int = 0,
                  lane_temperature: float = 0.5, hold_bias: float = 0.0,
                  min_hold: int | None = None, release_gap: int | None = None,
                  lanes: str = "sampled", spread: bool = False,
                  empty_bias: float = 0.0, forward_temperature: float | None = None,
                  jack_bias: float = 0.0, copy_bias: float | None = None,
                  genre: int | None = None, mapper: int | None = None,
                  style_guidance: float = 0.0, holds: bool = False,
                  hold_share: float | None = None, hold_up: bool = False,
                  loud_bias: float = 0.0,
                  loud_side: str = "quiet", stats=None,
                  lane_guidance: float | None = None, onset_bias: float = 0.0,
                  onset_taper=None, rest: float | None = None,
                  holes: float | None = None, carry: float | None = None,
                  ln_tidy: float | None = None, copy_min_lag: int = 1, carry_keep: bool = False,
                  carry_holds: float | None = None, carry_rows: bool = False,
                  sections: float | None = None, section_keep: bool = False,
                  section_back: bool = False, section_lanes: bool = False,
                  chord_cap: float | None = None, untangle: bool = False,
                  untangle_move: bool = False, untangle_grades: bool = False,
                  alike: float | None = None, alike_keep: float | bool | None = None,
                  strong: float | None = None, light: float | None = None,
                  light_alike: bool = False, untangle_wide: bool = False,
                  untangle_insane: bool = False, recheck: float | None = None,
                  recheck_add: float | None = None, schedule: str = "linear",
                  select=None, select_k: int = 1, lane_select=None,
                  lane_select_k: int = 1, release_temperature: float = 0.5) -> np.ndarray:
    """Chart tokens for a whole song: [n_chunks, L, K] int8, rows >= n_cells are PAD.

    mel           [n_frames, n_mels] frames of the whole song on the token grid
                  (frame 4r + j belongs to token row r): mel.MelStore.chart(...)
    s             target SR, the same for every window
    timing_points, cell_offset
                  the song's timing and token origin; b is computed per window from them
    n_cells       non-PAD rows (how far the song goes)
    steps, order, temperature, spread, hold_bias, empty_bias, schedule
                  per window, see sample_window (steps 0 = one cell per forward pass)
    lanes         "forward": after sampling, forward_lanes re-chooses every row's lanes
                  left to right with the rhythm known, at forward_temperature (None:
                  lane_temperature)
    refine        sweeps of refine_lanes after that (0 = none), at lane_temperature
    jack_bias     both lane passes: log-score bonus for repeating the lanes of the onset
                  row just before (at most a beat): the model picks jacks at a fifth of
                  the human rate (EXPERIMENTS 2026-10-03)
    holds         refine_holds after the lane passes: tap or long note, and the release,
                  decided again with the whole chart in view; hold_share (implies holds):
                  that share of the onsets become long notes, where the model expects them;
                  hold_up: only taps become long notes, up to that share (only_more);
                  release_temperature: refine_holds' for the releases (0: the likeliest)
    copy_bias     copy_bars after that with this bias in nats per bar (None: no copies);
                  the audio similarity of bars comes from mel; sources at least
                  copy_min_lag bars back
    loud_bias     while sampling, log bias on EMPTY of -loud_bias * the bar's loudness
                  z-score (loudness_bias): fewer notes where the music is quiet; loud_side
                  "quiet" (only there) or "both" (also more where it is loud)
    onset_bias    while sampling, log penalty of up to onset_bias on starting a note on the
                  rows where the audio's onset strength is below the song's median
                  (onset_gate): fewer notes where nothing in the music starts
    genre, mapper style indices (style.encode) for a model trained with --style; None =
                  no label. style_guidance w > 0: classifier-free guidance towards the
                  style and stats (diffusion.Styled), two forward passes for every one
    stats         chart-stat buckets (chartstats.encode: long-note share, jack rate, trill
                  rate) for a model trained with --chart-stats; None = none given, which
                  is what that model samples when no one chooses
    lane_guidance the lane passes' own guidance weight towards the style and stats (None:
                  style_guidance). The lane passes ask with the rest of the chart in view,
                  where the context outweighs the stats; the long notes are already decided
                  by then, so guidance there moves the lanes (jacks, trills) without
                  overshooting the long-note share (EXPERIMENTS 2026-10-06)
    onset_taper   (lo, hi, floor): the gate's strength falls with the target SR (taper_factor,
                  GATE_TAPER); None: onset_bias at every SR
    carry         carry_rhythm with this bias after refine_holds (None: none): a bar takes
                  the rhythm of an earlier bar (1, 2, 4 or 8 before) the model likes as well,
                  its lanes chosen again by the lane passes' model; carry_keep: no source
                  with fewer notes; carry_rows: nor with fewer onset rows; carry_holds: bars
                  with long notes too, at this bias
    sections      copy_sections with this bias after the carry (None: none): a stretch whose
                  music comes back from 8+ bars before takes the notes it had there, as a
                  whole, when the model likes their rhythm as well; section_keep: not from a
                  stretch with fewer notes; section_back: either way, the stretch with
                  fewer notes taking the other's; section_lanes: its bars of taps get new
                  lanes
    ln_tidy       tidy_holds after the copies (None: none): in bars of taps, long notes
                  shorter than this many beats become taps
    holes         fill_holes with this threshold before rest_bars (None: none)
    rest          rest_bars with this threshold (None: none): a bar whose expected
                  note starts, asked with the bar MASK and the chart around it, fall
                  below it is left empty
    alike         align_alike with this bias after the copies (None: none): a bar that sounds
                  like others but shares the rhythm of none takes the rhythm of one of them
                  near their median note count, its lanes chosen again; alike_keep: not from
                  one with fewer notes, in charts at that SR or more (True: in all)
    light         thin_bars with this threshold after rest_bars (None: none): in charts
                  under SR 2.7 a bar the model, asked about the whole bar, expects to hold one
                  or two onset rows with more than this chance keeps its likeliest one or two;
                  light_alike: the bars that had its rhythm and sound like it go alike
    recheck       recheck_notes with this threshold after thin_bars (None: none): every row
                  without a long-note start is asked again with its free cells MASK and the
                  chart around it in view; a row with taps whose chance of starting a note is
                  below recheck loses them; recheck_add: an empty row above it gets a tap
    strong        strong_chords with this z difference after the carry (None: none): a
                  chord gives a tap to a single note of its beat on a stronger onset, so
                  the copies after it take chords on the strong sounds
    untangle      untangle_jacks after rest_bars: a chord's tap that takes its lane again
                  within 1/6 beat (at 180 BPM) of a note there goes; untangle_move: to a
                  lane where it makes no jack, if there is one; untangle_grades: within
                  the grade's window instead (untangle_window: 1/4 beat to Hard, 1/6 in
                  Insane, none from Expert up; untangle_insane: 1/4 in Insane, the taps
                  there moved only; untangle_wide: that and 1/6 in Expert, moved only)
    chord_cap     guideline_cap last, where s is under this SR (None: none; 2: Easy, 4: Easy
                  to Hard): rows over the ranking criteria's chord cap keep the taps the
                  lane passes' model likes most
    min_hold, release_gap
                  clean_holds after sampling; None = by the target SR (hold_rules),
                  0, 0 = keep the holds as sampled
    select, select_k
                  every window is drawn select_k times (sample_windows) and the draw with
                  the lowest select(cands, mel, b) is kept (src/models/select.py: a judge
                  that held the song out); STATS select_gain adds the mean minus the lowest
                  score of each window. None or select_k 1: one draw, as without
    lane_select, lane_select_k
                  the lane passes draw lane_select_k versions of the lanes together and
                  the song keeps, span by span, the one lane_select(cands, mel, b) likes
                  (choose_lanes: its seams are chosen again). None or 1: one set of
                  lanes, as without
    Order of work: sample, clean_holds, forward_lanes, refine_lanes, refine_holds,
    carry_rhythm, strong_chords, copy_sections, copy_bars, clean_holds again if a bar was
    copied, align_alike, tidy_holds, fill_holes, rest_bars, thin_bars, recheck_notes,
    untangle_jacks, guideline_cap.
    Decode the result with tokenizer.make_metas(timing_points, cell_offset, n_chunks, s).
    """
    if mode not in ("continue", "independent"):
        raise ValueError(f"unknown mode {mode!r}")
    if lanes not in LANE_PASSES:
        raise ValueError(f"unknown lanes {lanes!r}")
    lane_model = None
    if lane_guidance is not None and lane_guidance != style_guidance:
        lane_model = Styled(model, genre, mapper, lane_guidance, stats=stats)
    if genre is not None or mapper is not None or style_guidance or stats is not None:
        model = Styled(model, genre, mapper, style_guidance, stats=stats)
    lane_model = lane_model or model
    r = model.config.frames_per_cell
    n_chunks = -(-n_cells // L)
    song = np.full(((n_chunks + 1) * L, K), PAD, dtype=np.int64)   # +1 chunk for overhang
    song[:n_cells] = MASK
    frames, s_audio = _song_frames(model, mel, len(song), n_cells if copy_bias is not None
                                   or carry is not None or sections is not None
                                   or alike is not None or light_alike else 0)
    beat_len = _beat_len_fn(timing_points, cell_offset)
    rng = np.random.default_rng(seed)
    row_bias = loudness_bias(mel, n_cells, len(song), loud_bias, loud_side) if loud_bias else None
    row_onset = onset_gate(mel, n_cells, len(song), onset_bias * taper_factor(s, onset_taper)) \
        if onset_bias else None

    def fill(row0: int, left_closed: bool, right_closed: bool) -> None:
        kw = {"steps": steps, "order": order, "rng": rng, "left_closed": left_closed,
              "right_closed": right_closed, "temperature": temperature,
              "hold_bias": hold_bias, "empty_bias": empty_bias, "spread": spread,
              "row_empty_bias": None if row_bias is None else row_bias[row0:row0 + L],
              "row_onset_bias": None if row_onset is None else row_onset[row0:row0 + L],
              "schedule": schedule}
        ref_fill(frames, song, row0, row0 + L, r)
        window_mel = frames[row0 * r:(row0 + L) * r]
        if select is None or select_k <= 1:
            song[row0:row0 + L] = sample_window(model, song[row0:row0 + L], window_mel, s,
                                                beat_len(row0), **kw)
            return
        cands = sample_windows(model, song[row0:row0 + L], window_mel, s, beat_len(row0),
                               select_k, **kw)
        scores = np.asarray(select(cands, window_mel, beat_len(row0)), dtype=np.float64)
        best = int(np.argmin(scores))
        STATS["select_windows"] += 1
        STATS["select_gain"] += float(scores.mean() - scores[best])
        song[row0:row0 + L] = cands[best]

    if mode == "independent":
        for c in range(n_chunks):
            fill(c * L, left_closed=True, right_closed=True)
    else:
        stride = L - prefix_cells
        row0 = 0
        while True:
            last = row0 + L >= n_cells
            fill(row0, left_closed=True, right_closed=last)   # left edge: song start or fixed prefix
            if last:
                break
            row0 += stride
    ref_fill(frames, song, 0, len(song), r)
    auto_hold, auto_gap = hold_rules(s)
    min_hold = auto_hold if min_hold is None else min_hold
    release_gap = auto_gap if release_gap is None else release_gap
    if min_hold > 0 or release_gap > 0:
        clean_holds(song, min_hold=min_hold, release_gap=release_gap)
    if lane_select is not None and lane_select_k > 1 and (lanes == "forward" or refine):
        choose_lanes(lane_model, song, frames, s, beat_len, n_cells, lane_select,
                     lane_select_k, lanes=lanes, refine=refine, temperature=lane_temperature,
                     forward_temperature=forward_temperature, rng=rng,
                     release_gap=release_gap, jack_bias=jack_bias)
    else:
        if lanes == "forward":
            forward_lanes(lane_model, song, frames, s, beat_len, n_cells, rng=rng,
                          release_gap=release_gap,
                          jack_bias=jack_bias,
                          temperature=lane_temperature if forward_temperature is None
                          else forward_temperature)
        if refine:
            refine_lanes(lane_model, song, frames, s, beat_len, n_cells, sweeps=refine,
                         temperature=lane_temperature, rng=rng, release_gap=release_gap,
                         jack_bias=jack_bias)
    if holds or hold_share is not None:
        refine_holds(model, song, frames, s, beat_len, n_cells, min_hold=min_hold,
                     release_gap=release_gap, hold_share=hold_share, only_more=hold_up,
                     release_temperature=release_temperature, rng=rng)
    if carry is not None:
        carry_rhythm(model, song, frames, s, beat_len, n_cells, s_audio, bias=carry,
                     lane_model=lane_model, temperature=lane_temperature, rng=rng,
                     release_gap=release_gap, keep_notes=carry_keep, holds=carry_holds,
                     keep_rows=carry_rows)
    _strong(song, n_cells, mel, timing_points, cell_offset, strong, release_gap)
    if sections is not None:
        copy_sections(model, song, frames, s, beat_len, n_cells, s_audio, bias=sections,
                      keep_notes=section_keep, back=section_back, new_lanes=section_lanes,
                      lane_model=lane_model, temperature=lane_temperature, rng=rng,
                      release_gap=release_gap)
    copied = copy_bias is not None and s_audio is not None \
        and copy_bars(model, song, frames, s, beat_len, n_cells, s_audio, copy_bias=copy_bias,
                      min_lag=copy_min_lag)
    if copied and (min_hold > 0 or release_gap > 0):
        clean_holds(song, min_hold=min_hold, release_gap=release_gap)
    if alike is not None:
        align_alike(model, song, frames, s, beat_len, n_cells, s_audio, bias=alike,
                    lane_model=lane_model, temperature=lane_temperature, rng=rng,
                    release_gap=release_gap, keep_notes=_from_sr(alike_keep, s))
    if ln_tidy is not None:
        tidy_holds(song, n_cells, max_beats=ln_tidy)
    if holes is not None:
        fill_holes(model, song, frames, s, beat_len, n_cells, threshold=holes,
                   release_gap=release_gap)
    if rest is not None:
        rest_bars(model, song, frames, s, beat_len, n_cells, threshold=rest)
    if light is not None:
        thin_bars(model, song, frames, s, beat_len, n_cells, threshold=light,
                  s_audio=s_audio if light_alike else None)
    if recheck is not None:
        recheck_notes(model, song, frames, s, beat_len, n_cells, threshold=recheck,
                      add=recheck_add, release_gap=release_gap)
    _untangle(song, n_cells, s, timing_points, cell_offset, untangle, untangle_move,
              untangle_grades, release_gap, untangle_wide, untangle_insane)
    if chord_cap is not None:
        guideline_cap(lane_model, song, frames, s, beat_len, n_cells, below=chord_cap)
    return song[:n_chunks * L].reshape(n_chunks, L, K).astype(np.int8)
