"""A blind pack of two systems' charts of the same songs, to play: per song one beatmap set
with the difficulties X and Y (the two runs in a random order) and Human (the human chart, a
reference). The key is a text file to open after playing; the answer sheet has a line a chart.

    python scripts/xy_pack.py --runs RUN_A RUN_B --names full-v4 ps-v1 --keys-file songs.txt \
        --tag 1130 --out outputs/ps1_try_1130

The runs are evaluate.py's (charts.npz); the songs are --keys-file's chart keys (e.g.
playtest_pack.py --single --list-songs), in every run. Writes --out/<tag>-NN <artist> -
<title>.osz, 답변지.txt, key_open_after_playing.txt and <out name>.zip of the sets and the
sheet (the key stays out of the zip).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.playtest_pack import CREATOR, find_audio, read_manifest, safe
from src.data.chart_parser import _kv, _split_sections
from src.data.chart_writer import write_osu
from src.data.tokenizer import decode, make_metas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs=2, required=True)
    ap.add_argument("--names", nargs=2, required=True)
    ap.add_argument("--keys-file", type=Path, required=True)
    ap.add_argument("--tag", default="XY")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    charts = [np.load(p / "charts.npz") for p in a.runs]
    keys = a.keys_file.read_text().split()
    rows = {r["key"]: r for r in read_manifest(a.manifest)}
    missing = [k for k in keys if k not in rows or any(k not in c.files for c in charts)]
    if missing:
        print(f"not in the manifest or a run: {missing}", file=sys.stderr)
        return 2
    songs = sorted((rows[k] for k in keys), key=lambda r: float(r["sr"]))
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([a.seed, 11])
    key_lines, sheet, sets = [], ["곡 | 채보 | 한 줄 (좋았던 곳, 어색했던 곳) | 더 사람 같은 쪽 (X/Y)"], []
    for i, row in enumerate(songs, 1):
        song = f"{a.tag}-{i:02d}"
        text = (a.root / row["path"]).read_text(encoding="utf-8-sig", errors="replace")
        sec = _split_sections(text)
        meta, diff = _kv(sec.get("Metadata", [])), _kv(sec.get("Difficulty", []))
        od = float(diff.get("OverallDifficulty", 8) or 8)
        hp = float(diff.get("HPDrainRate", 8) or 8)
        title, artist = f"{song} {meta.get('Title', '')}".strip(), meta.get("Artist", "")
        rel = find_audio((row, a.root))[1]
        if rel is None:
            print(f"{song}: no audio file for {row['path']}, skipped", file=sys.stderr)
            continue
        audio = Path(rel).name
        z = np.load(a.cache / "tokens" / f"{row['key']}.npz")
        tps = [(float(t), float(bl)) for t, bl in z["timing_points"]]
        offset, sr = int(z["cell_offset"]), float(row["sr"])
        order = rng.permutation(2)
        versions = [("X", charts[order[0]][row["key"]]), ("Y", charts[order[1]][row["key"]]),
                    ("Human", z["tokens"])]
        osz = a.out / f"{song} {safe(artist)} - {safe(meta.get('Title', ''))}.osz"
        with zipfile.ZipFile(osz, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(a.root / rel, audio)
            for label, tokens in versions:
                chart = decode(tokens, make_metas(tps, offset, len(tokens), sr))
                chart.audio_filename = audio
                tmp = a.out / ".tmp.osu"
                write_osu(tmp, chart, title=title, artist=artist, version=label,
                          creator=CREATOR, od=od, hp=hp)
                zf.write(tmp, f"{safe(artist)} - {safe(title)} ({CREATOR}) [{label}].osu")
                tmp.unlink()
        sets.append(osz)
        key_lines.append(f"{song}  X = {a.names[order[0]]}, Y = {a.names[order[1]]}  "
                         f"(SR {sr:.2f}, {meta.get('Title', '')})")
        sheet += [f"{song} (SR {sr:.2f}) | X | | ", f"{song} | Y | | "]
        print(f"{song}  s={sr:.2f}")
    (a.out / "key_open_after_playing.txt").write_text("\n".join(key_lines) + "\n", encoding="utf-8")
    (a.out / "답변지.txt").write_text(
        "곡마다 X, Y 를 치고 (Human 은 참고용 사람 채보) 한 줄씩. 다 친 뒤에 key 파일을 여세요.\n\n"
        + "\n".join(sheet) + "\n", encoding="utf-8")
    with zipfile.ZipFile(a.out / f"{a.out.name}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sets + [a.out / "답변지.txt"]:
            zf.write(f, f.name)
    print(f"{len(sets)} songs -> {a.out / (a.out.name + '.zip')}; the key: "
          f"{a.out / 'key_open_after_playing.txt'} (open after playing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
