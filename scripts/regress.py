"""The regression sheet: every complaint a player has made of the charts, as one table, a run
(or several) against the human charts of the same songs. A candidate system is read against a
base run: a row is flagged when the candidate is further from the human value than the base by
more than the tolerance (a tenth of the human value, 0.01 at least).

    python scripts/regress.py BASE_RUN [CANDIDATE_RUN ...] --out sheet.md [--limit 120]

The runs are evaluate.py's (per_song.csv, charts.npz); the songs are those every run has. numpy
only (no model). The rows, and the complaint each stands for:
    per_song.csv's columns (the run's against human_*): the kinds of lane motion, chords, long
        notes (share, length, short ones, releases on a note), sections and bars that come back,
        fast jacks, light and rest bars, weak onsets, new_onsets
    across songs: the correlation with the human chart's value and the spread, for the stair and
        trill shares, the long notes' length and the chord share (10/12, 11/18: every song the
        same mix)
    empty stretches: songs with 8+ beats empty, and with them where the human chart has a note
        a beat or more (11/14: "a bugged AI")
    the longest run of onsets in one lane, the songs' p90 (10/12: "lasers")
    fast moves (1/4 beat or less), a 1,000: a one-hand chord to the other hand's, a split chord
        to a split chord, a hand to the other, jacks (10/12 jump trills; 11/29 폭타)
    the loudest 20% bars' notes over the median bar (11/29: the drops easy)
    bars of 3+ onsets mostly off the beat, SR under 2 (11/27); onsets finer than the 1/4 grid
    onsets on a stem's onset: vocals, drums (11/28: follow the vocals)
    beats with a note on them, chord rows, rows of 3+ notes (11/30: a note on every beat, too
        many 3- and 4-note chords, on new songs); rows in a run of 4+ and 8+ chords one
        after another, a beat or less apart (11/30: a long stretch of nothing but chords)
    long notes: the head and the release on a sound (11/17, 11/29: no context)
    distinct one-beat patterns a 100 beats (11/29: monotonous)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.beat_grid import from_timing_points

K, D, BAR, FAST = 4, 12, 48, 3
TAP, HS, HB, HE = 1, 2, 3, 4
COLUMNS = ("move_stair move_trill move_jack move_leap motion_pred chord_share lone_chord "
           "chord_strength hold_share hold_beats short_holds release_on_onset section_rhythm "
           "section_copy rhythm_rep1 lane_rep1 fast_jacks light_bars rest_bars weak_onsets "
           "new_onsets").split()
ACROSS = "move_stair move_trill hold_beats chord_share".split()


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def zflux(x: np.ndarray) -> np.ndarray:
    f = np.r_[0, np.maximum(np.diff(np.asarray(x, dtype=np.float32), axis=0), 0).sum(1)]
    return (f - f.mean()) / (f.std() + 1e-9)


class Song:
    """A song's grid and audio features (the cache's), for the token measures."""

    def __init__(self, cache: Path, key: str, audio_id: str | None):
        z = np.load(cache / "tokens" / f"{key}.npz")
        self.n, self.off = int(z["n_cells"]), int(z["cell_offset"])
        self.human = z["tokens"].reshape(-1, K)[:self.n]
        self.grid = from_timing_points([(float(t), float(b)) for t, b in z["timing_points"]])
        self.nb = self.n // BAR
        self.loud = self.peak = None
        mel_path = cache / "logmel" / f"{audio_id}.npy"
        if audio_id is None or not mel_path.exists():
            return
        meta = json.loads((cache / "logmel" / f"{audio_id}.json").read_text())
        self.fps = meta["mel_rate"] / meta["hop"]
        mel = np.load(mel_path, mmap_mode="r")
        edges = np.asarray(self.grid.time_from_cell(np.arange(self.nb + 1) * BAR - self.off, D))
        fr = np.clip((edges / 1000 * self.fps).astype(int), 0, len(mel))
        self.loud = np.array([np.asarray(mel[a:b], dtype=np.float32).mean() if b > a else -14.0
                              for a, b in zip(fr[:-1], fr[1:])])
        stems = cache / "stems" / f"{audio_id}.npy"
        if stems.exists():
            st = np.load(stems, mmap_mode="r")
            zs = np.stack([zflux(st[:, 16 * i:16 * i + 16]) for i in range(4)], 1)
            pad = np.pad(zs, ((3, 3), (0, 0)), constant_values=-9)
            self.peak = np.lib.stride_tricks.sliding_window_view(pad, 7, axis=0).max(-1)

    def frames(self, rows: np.ndarray) -> np.ndarray:
        ms = np.asarray(self.grid.time_from_cell(np.asarray(rows) - self.off, D))
        return np.clip((ms / 1000 * self.fps).round().astype(int), 0, len(self.peak) - 1)


def measure(t: np.ndarray, s: Song, sr: float) -> dict[str, float]:
    """The token measures of one chart (sums and counts, pooled later, or per-song values)."""
    on = np.isin(t, (TAP, HS))
    rows = np.flatnonzero(on.any(1))
    m: dict[str, float] = {}
    if len(rows) < 8:
        return m
    # empty stretches inside the human chart's span, in beats
    h_on = np.isin(s.human, (TAP, HS)).any(1)
    h_rows = np.flatnonzero(h_on)
    inside = rows[(rows >= h_rows[0]) & (rows <= h_rows[-1])]
    edges = np.r_[h_rows[0], inside, h_rows[-1]]
    gaps = np.diff(edges)
    m["gap8"] = float((gaps >= 8 * D).any())
    fatal = False
    for a, g in zip(edges[:-1], gaps):
        if g >= 8 * D and h_on[a + 1:a + g].sum() >= g / D:
            fatal = True
    m["gap8_fatal"] = float(fatal)
    # the longest run of onsets in one lane with no onset elsewhere between
    lane_of = [np.flatnonzero(on[r]) for r in rows]
    best = run = 1
    for a, b in zip(lane_of[:-1], lane_of[1:]):
        run = run + 1 if len(a) == 1 and len(b) == 1 and a[0] == b[0] else 1
        best = max(best, run)
    m["laser"] = best
    # fast moves
    gap = np.diff(rows)
    fast = np.flatnonzero(gap <= FAST)
    left, right = on[rows][:, :2], on[rows][:, 2:]
    cnt = on[rows].sum(1)
    onehand = left.any(1) != right.any(1)
    m["n_fast"] = len(fast)
    a, b = fast, fast + 1
    two = (cnt[a] == 2) & (cnt[b] == 2)
    m["n_swap"] = int((two & onehand[a] & onehand[b] & (left.any(1)[a] != left.any(1)[b])).sum())
    m["n_split"] = int((two & ~onehand[a] & ~onehand[b]).sum())
    m["n_other_hand"] = int((onehand[a] & onehand[b] & (left.any(1)[a] != left.any(1)[b])).sum())
    m["n_jack"] = int((on[rows][a] & on[rows][b]).any(1).sum())
    # drops, off-beat bars, finer onsets, variety
    pos = rows % D
    m["n_on"] = len(rows)
    m["n_chord"], m["n_chord3"] = int((cnt >= 2).sum()), int((cnt >= 3).sum())
    run = np.ones(len(rows), dtype=int)          # the chord run a row is in, its length
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or cnt[i] < 2 or cnt[i - 1] < 2 or gap[i - 1] > D:
            run[start:i] = i - start if cnt[start] >= 2 else 0
            start = i
    m["n_run4"], m["n_run8"] = int((run >= 4).sum()), int((run >= 8).sum())
    m["n_beats"] = int((rows[-1] - rows[0]) // D + 1)
    m["n_beats_hit"] = len(set((rows[pos == 0] // D).tolist()))
    m["n_finer"] = int((~np.isin(pos, (0, 3, 6, 9, 4, 8))).sum())
    bar = rows[rows < s.nb * BAR] // BAR
    tot = np.bincount(bar, minlength=s.nb)
    beat = np.bincount(bar[pos[:len(bar)] == 0], minlength=s.nb)
    if sr < 2:
        m["n_bars3"] = int((tot >= 3).sum())
        m["n_offbars"] = int(((tot >= 3) & (beat * 2 < tot)).sum())
    beats = on[:(len(t) // D) * D].reshape(-1, D * K)
    used = beats[beats.any(1)]
    m["distinct"] = 100 * len({x.tobytes() for x in used}) / len(used)
    if s.loud is not None and s.nb >= 16:
        notes = on.sum(1)[:s.nb * BAR].reshape(s.nb, BAR).sum(1)
        med = np.median(notes[notes > 0])
        m["drop"] = notes[s.loud >= np.percentile(s.loud, 80)].mean() / med
    if s.peak is not None:
        has = s.peak[s.frames(rows)] > 1.5
        m["n_vocal"], m["n_drum"] = int(has[:, 3].sum()), int(has[:, 0].sum())
        m["n_stem_on"] = len(rows)
        heads, ends = [], []
        for r, k in np.argwhere(t == HS):
            e = r + 1
            while e < len(t) and t[e, k] == HB:
                e += 1
            if e < len(t) and t[e, k] == HE:
                heads.append(r)
                ends.append(e)
        if heads:
            m["n_ln"] = len(heads)
            m["n_ln_head"] = int((s.peak[s.frames(heads)].max(1) > 1.5).sum())
            m["n_ln_release"] = int((s.peak[s.frames(ends)].max(1) > 1.5).sum())
    return m


POOLED = [("fast: one-hand chord -> the other hand's / 1,000", "n_swap", "n_fast", 1000),
          ("fast: split chord -> split chord / 1,000", "n_split", "n_fast", 1000),
          ("fast: a hand to the other / 1,000", "n_other_hand", "n_fast", 1000),
          ("fast: jacks / 1,000", "n_jack", "n_fast", 1000),
          ("onsets finer than the 1/4 grid", "n_finer", "n_on", 1),
          ("beats with a note on them", "n_beats_hit", "n_beats", 1),
          ("chord rows", "n_chord", "n_on", 1),
          ("rows of 3+ notes", "n_chord3", "n_on", 1),
          ("rows in a run of 4+ chords", "n_run4", "n_on", 1),
          ("rows in a run of 8+ chords", "n_run8", "n_on", 1),
          ("SR < 2: bars of 3+ onsets mostly off the beat", "n_offbars", "n_bars3", 1),
          ("onsets on a vocal onset", "n_vocal", "n_stem_on", 1),
          ("onsets on a drum onset", "n_drum", "n_stem_on", 1),
          ("long notes: the head on a sound", "n_ln_head", "n_ln", 1),
          ("long notes: the release on a sound", "n_ln_release", "n_ln", 1)]
MEANS = [("songs with 8+ beats empty", "gap8"), ("songs with a fatal empty stretch", "gap8_fatal"),
         ("the loudest 20% bars' notes / the median bar", "drop"),
         ("distinct one-beat patterns / 100 beats", "distinct")]


def sheet(runs: list[Path], cache: Path, limit: int | None) -> tuple[list[str], list[list]]:
    """(column names, rows [label, human, run values...])."""
    per = [{r["key"]: r for r in csv.DictReader(open(p / "per_song.csv"))} for p in runs]
    keys = [k for k in per[0] if all(k in q for q in per[1:])][:limit]
    charts = [np.load(p / "charts.npz") for p in runs]
    aid = {r["key"]: r["audio_id"] for r in csv.DictReader(open(cache / "logmel" / "index.csv"))}
    out: list[list] = [["songs", len(keys)] + [len(keys)] * len(runs)]
    for c in COLUMNS:
        if "human_" + c not in per[0][keys[0]]:
            continue
        h = np.nanmean([_f(per[0][k]["human_" + c]) for k in keys])
        out.append([c, h] + [np.nanmean([_f(q[k].get(c)) for k in keys]) for q in per])
    for c in ("sr_error", "f1@50"):
        out.append([c, None] + [np.nanmean([_f(q[k].get(c)) for k in keys]) for q in per])
    for c in ACROSS:
        h = np.array([_f(per[0][k]["human_" + c]) for k in keys])
        vals, spread = [], []
        for q in per:
            v = np.array([_f(q[k].get(c)) for k in keys])
            ok = ~(np.isnan(h) | np.isnan(v))
            vals.append(float(np.corrcoef(h[ok], v[ok])[0, 1]))
            spread.append(float(v[ok].std()))
        out.append([f"{c}: correlation with the human chart's across songs", 1.0] + vals)
        out.append([f"{c}: spread across songs", float(np.nanstd(h))] + spread)
    acc = [[] for _ in range(len(runs) + 1)]
    for k in keys:
        s = Song(cache, k, aid.get(k))
        sr = _f(per[0][k]["sr_target"])
        acc[0].append(measure(s.human, s, sr))
        for i, c in enumerate(charts):
            acc[i + 1].append(measure(c[k].reshape(-1, K)[:s.n], s, sr))

    def pooled(ms, num, den, scale):
        d = sum(m.get(den, 0) for m in ms)
        return scale * sum(m.get(num, 0) for m in ms) / d if d else float("nan")

    for label, key in MEANS:
        out.append([label] + [float(np.nanmean([m.get(key, np.nan) for m in ms])) for ms in acc])
    out.append(["the longest one-lane run of onsets, the songs' p90"]
               + [float(np.nanpercentile([m.get("laser", np.nan) for m in ms], 90)) for ms in acc])
    for label, num, den, scale in POOLED:
        out.append([label] + [pooled(ms, num, den, scale) for ms in acc])
    return ["human"] + [p.name[-28:] for p in runs], out


def flags(row: list, tol_rel: float = 0.1, tol_abs: float = 0.01) -> list[str]:
    """For each candidate (the runs after the first): 'worse', 'better' or ''."""
    label, human, base, *cands = row
    if label == "songs":
        return [""] * len(cands)
    out = []
    for c in cands:
        if human is None:                       # sr_error (lower is better), f1 (higher)
            d = (c - base) if label == "sr_error" else (base - c)
            tol = max(tol_abs, tol_rel * abs(base))
        else:
            d = abs(c - human) - abs(base - human)
            tol = max(tol_abs, tol_rel * abs(human))
        out.append("worse" if d > tol else "better" if d < -tol else "")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+", help="the base run, then the candidates")
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--limit", type=int, default=None, help="the first N songs")
    ap.add_argument("--names", nargs="*", default=None, help="a name a run")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cols, rows = sheet(a.runs, a.cache, a.limit)
    if a.names:
        cols = ["human"] + list(a.names)
    n_c = len(a.runs) - 1
    fmt = lambda v: "" if v is None else f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}"
    lines = ["| | " + " | ".join(cols) + (" | against the base |" if n_c else " |"),
             "|---" * (len(cols) + 1 + (1 if n_c else 0)) + "|"]
    worse = 0
    for row in rows:
        fl = flags(row) if n_c else []
        worse += fl.count("worse")
        tail = (" | " + ", ".join(f or "-" for f in fl)) if n_c else ""
        lines.append(f"| {row[0]} | " + " | ".join(fmt(v) for v in row[1:]) + tail + " |")
    if n_c:
        lines += ["", f"rows worse than the base: {worse}"]
    text = "\n".join(lines) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
