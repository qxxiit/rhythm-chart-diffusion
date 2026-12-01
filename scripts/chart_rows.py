"""Val songs drawn by scripts/generate_system.py (as a new song is: run_1153.sh) against the
human chart and the system's chart of the same songs: beats with a note on them, chord rows,
rows of 3+ notes, rows in a run of 4+ chords, notes. Which of the generator's own steps, if any,
makes a new song's chart denser than the system's on val.

    python scripts/chart_rows.py --songs outputs/gen_val_1153/songs.tsv \
        --root outputs/gen_val_1153 --configs full nounify bare --system RUN --out table.md

songs.tsv: key, the human .osu, the audio, the SR (tab-separated). A config's chart of a song is
ROOT/CONFIG/KEY/*.osu. Every chart is read from its .osu (the system's from RUN/charts.npz).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.chart_parser import parse_osu
from src.data.tokenizer import D, HOLD_START, K, TAP, encode

NAMES = ("beats with a note", "chord rows", "rows of 3+", "rows in a run of 4+ chords", "notes")


def rows_of(flat: np.ndarray) -> np.ndarray | None:
    """[5] NAMES' values of one chart's tokens [rows, K]; None under 8 onset rows."""
    on = np.isin(flat, (TAP, HOLD_START))
    rows = np.flatnonzero(on.any(axis=1))
    if len(rows) < 8:
        return None
    cnt, gap = on[rows].sum(axis=1), np.diff(rows)
    run = np.zeros(len(rows), dtype=int)
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or cnt[i] < 2 or cnt[i - 1] < 2 or gap[i - 1] > D:
            run[start:i] = i - start if cnt[start] >= 2 else 0
            start = i
    beats = len(set((rows[rows % D == 0] // D).tolist())) / ((rows[-1] - rows[0]) // D + 1)
    return np.array([beats, (cnt >= 2).mean(), (cnt >= 3).mean(), (run >= 4).mean(),
                     float(on.sum())])


def osu_rows(path: Path) -> np.ndarray | None:
    tokens, _, _ = encode(parse_osu(path))
    return rows_of(tokens.reshape(-1, K))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--songs", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--system", type=Path, default=None, help="a run of evaluate.py")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    songs = [ln.split("\t") for ln in a.songs.read_text().splitlines() if ln.strip()]
    system = np.load(a.system / "charts.npz") if a.system else None
    cols = ["human"] + (["the system on val"] if system is not None else []) + a.configs
    per: dict[str, list] = {c: [] for c in cols}
    for key, osu, _, _ in songs:
        got = {"human": osu_rows(Path(osu))}
        if system is not None:
            got["the system on val"] = rows_of(system[key].reshape(-1, K)) if key in system else None
        for c in a.configs:
            found = sorted((a.root / c / key).glob("*.osu"))
            got[c] = osu_rows(found[0]) if found else None
        if all(v is not None for v in got.values()):          # the songs every column has
            for c in cols:
                per[c].append(got[c])
    n = len(per["human"])
    lines = [f"{n} of {len(songs)} songs (those every column has); means over songs", "",
             "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for j, name in enumerate(NAMES):
        vals = [np.mean([v[j] for v in per[c]]) if n else float("nan") for c in cols]
        lines.append(f"| {name} | " + " | ".join(f"{v:,.0f}" if name == "notes" else f"{v:.3f}"
                                                 for v in vals) + " |")
    h = np.array([v[0] for v in per["human"]])
    if n >= 3:
        lines.append("| beats with a note: correlation with the human chart's | | "
                     + " | ".join(f"{np.corrcoef(h, [v[0] for v in per[c]])[0, 1]:.2f}"
                                  for c in cols[1:]) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
