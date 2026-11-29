"""data/cache/struct/{chart key}.npy: each chart's structure channels, a line a bar
(src/data/structure_input.bar_features, [n_bars, 12] float32), for train.py --struct and every
script that reads a model trained with it (mel.MelStore(struct=True)).

    python scripts/structure_cache.py [--workers 4] [--limit N]

From the mix's log-Mel on the chart's grid (data/cache/logmel, norm "song"), so the same values
a new song gets from its audio (generate_system). Charts with a file already are skipped.
numpy only. About 18,000 charts: ~15 min with 4 workers.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cache import read_manifest
from src.data.mel import MelStore
from src.data.structure_input import bar_features
from src.data.tokenizer import BAR

_STORE = None
_CACHE = None


def _init(cache: str) -> None:
    global _STORE, _CACHE
    _CACHE = Path(cache)
    _STORE = MelStore(_CACHE)


def _one(key: str) -> str:
    out = _CACHE / "struct" / f"{key}.npy"
    try:
        z = np.load(_CACHE / "tokens" / f"{key}.npz")
        n_cells = int(z["n_cells"])
        tps = [(float(t), float(b)) for t, b in z["timing_points"]]
        frames = _STORE.chart(key, tps, int(z["cell_offset"]), (n_cells // BAR) * BAR)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, bar_features(frames, n_cells))
        tmp.replace(out)
        return ""
    except Exception as e:                                # a chart's failure is reported, not fatal
        return f"{key}: {type(e).__name__}: {e}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    (a.cache / "struct").mkdir(parents=True, exist_ok=True)
    store = MelStore(a.cache)
    keys = [r["key"] for r in read_manifest(a.manifest)
            if r.get("drop", "") == "" and store.has(r["key"])
            and (a.cache / "tokens" / f"{r['key']}.npz").exists()
            and not (a.cache / "struct" / f"{r['key']}.npy").exists()][:a.limit]
    print(f"{len(keys)} charts to do")
    failed = 0
    with Pool(a.workers, initializer=_init, initargs=(str(a.cache),)) as pool:
        for i, msg in enumerate(pool.imap_unordered(_one, keys, chunksize=16), 1):
            if msg:
                failed += 1
                print(msg, file=sys.stderr)
            if i % 2000 == 0:
                print(f"{i}/{len(keys)}", flush=True)
    print(f"done: {len(keys) - failed} written, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
