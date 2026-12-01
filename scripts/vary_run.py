"""A run's charts with hands.vary_chords on them (the chord's size in a run of chords follows
the sound), as a run directory scripts/regress.py reads: is the pass, made for new songs, nearer
the human charts on val?

    python scripts/vary_run.py RUN --out outputs/vary_1152/m4_d75 --min-len 4 --depth 0.75

The sound's strength at a row is the cached log-Mel's flux (generate_system.onset_strength's on
the cache). per_song.csv is copied as it is: its columns are the run's, not the new charts'; the
sheet's rows measured from the tokens (from the empty stretches down) are the new charts'.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.regress import BAR, D, K, Song
from src.models.hands import vary_chords


def strength(s: Song, cache: Path, audio_id: str) -> np.ndarray:
    mel = np.asarray(np.load(cache / "logmel" / f"{audio_id}.npy", mmap_mode="r"), dtype=np.float32)
    flux = np.r_[0.0, np.maximum(np.diff(mel, axis=0), 0).sum(axis=1)]
    ms = np.asarray(s.grid.time_from_cell(np.arange(s.n) - s.off, D))
    return flux[np.clip((ms / 1000 * s.fps).round().astype(int), 0, len(flux) - 1)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--depth", type=float, default=0.75)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"{a.out} is there", file=sys.stderr)
        return 2
    aid = {r["key"]: r["audio_id"] for r in csv.DictReader(open(a.cache / "logmel" / "index.csv"))}
    charts = np.load(a.run / "charts.npz")
    out, taken, notes = {}, 0, 0
    for k in charts.files:
        s = Song(a.cache, k, aid.get(k))
        t = charts[k].copy()
        if s.loud is not None:
            flat = t.reshape(-1, K)
            notes += int(np.isin(flat[:s.n], (1, 2)).sum())
            taken += vary_chords(flat, s.n, strength(s, a.cache, aid[k]), a.min_len, a.depth)
        out[k] = t
    a.out.mkdir(parents=True)
    np.savez_compressed(a.out / "charts.npz", **out)
    shutil.copy(a.run / "per_song.csv", a.out / "per_song.csv")
    print(f"{len(out)} charts, {taken} of {notes} notes taken out ({taken / max(notes, 1):.1%}) "
          f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
