"""Swap one song of a --single playtest pack (scripts/playtest_pack.py --single --versions 2)
for another by a rule fixed beforehand, and cut the pack into 8-song packs.

    python scripts/playtest_swap.py list --pack outputs/playtest_main2 --song 1209-S02 \
        --out outputs/playtest_main3                    # -> swap_songs.txt (3 candidates)
    CKPT=... SONGS=outputs/playtest_main3/swap_songs.txt OUT=... sh scripts/system.sh test 0
    python scripts/playtest_swap.py build --pack outputs/playtest_main2 --song 1209-S02 \
        --new 1209-S17 --from-run RUN --out outputs/playtest_main3

The rule (DECISIONS 2026-12-11): a song is left out of the playtest when either of its two
charts, the human one or the model's, uses its most used lane more than LIMIT (1.5) times as
often as its least used one. On the test split 0.7% of the human charts and 3.2% of the frozen
system's are over it; in the pack of 12-09 one chart of one song is. The measure does not look
at which chart is whose. The song that takes its place: of the songs the pack's own filters
allow (the split, the SR range, the length, the long notes' share: playtest_pack.pick_songs,
the same seed, so the same chart of every song) and that are not in the pack, the one nearest
in SR to the song taken out whose two charts pass. `list` writes the nearest candidates whose
human chart passes; `build` takes the first whose model chart passes too.

The new song takes the old one's place: its number is --new, each version gets the chart of
the source the old song had there, and it sits in the same 8-song pack. Everything else of the
pack is copied as it is. Nothing of answers.csv (the key) is printed. Writes --out only.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from scripts.playtest_pack import CREATOR, pick_songs, safe
from scripts.preprocess_data import find_audio
from src.data.cache import read_manifest
from src.data.chart_parser import _kv, _split_sections
from src.data.chart_writer import write_osu
from src.data.tokenizer import HOLD_START, TAP, K, decode, make_metas

LIMIT = 1.5
HALF_A = ("S01", "S03", "S06", "S11", "S13", "S14", "S15", "S16")   # the 8-song packs of 12-11
README8 = """블라인드 플레이 테스트, 한 곡에 채보 하나 (rhythm-chart-diffusion)

곡마다 채보가 하나씩 있습니다. 사람이 만든 채보일 수도, AI 채보일 수도 있습니다.

1. .osz 파일을 osu!(lazer) 창에 끌어다 놓거나 더블클릭해서 가져옵니다.
   osu! stable: Songs 폴더에 넣고 곡 선택 화면에서 F5.
   (osu! 는 가져온 .osz 를 지우므로, 이 폴더는 압축을 푼 상태로 따로 남겨 두세요.)
2. 곡 선택 화면에서 모드를 osu!mania 로 바꾸고, 설정에서 4키 키 배치를 편한 대로 맞춥니다.
3. 곡마다 채보를 한 번 이상 플레이합니다 (모드 · 배속 변경 없이, 순서는 상관없음).
   못 깨는 곡은 자동재생(Auto 모드)으로 보고 판단해도 됩니다.
4. 다 쳤으면 안내 메일에 있는 "답 제출 폼" 에서 답을 냅니다 (약 5분).
   - 받은 팩: 이 폴더의 이름입니다 ({name}).
   - 곡마다 0 (확실히 AI) ~ 10 (확실히 사람) 을 고릅니다. 5 는 "전혀 모르겠다" 입니다.
   - 자동재생으로 본 곡, 원래 채보를 알던 곡은 그 곡 아래에 체크합니다.
   - 왜 그렇게 봤는지 한 줄 적어 주시면 가장 큰 도움이 됩니다.
5. 답을 내기 전에는 다른 참가자와 답을 맞춰 보지 말아 주세요.

사람 채보도 AI 와 같은 격자(1/12 비트)로 옮기고 히트사운드 · 배속 변화 · 배경을
지웠습니다. 겉모양으로는 구별되지 않게 하려는 것이니, 채보 내용으로만 판단해 주세요.

곡 8개, 음악 길이를 모두 합치면 약 {minutes}분입니다.
"""


def imbalance(tokens: np.ndarray) -> float:
    """The most used lane's onsets over the least used lane's (tokens [rows, K] or flat)."""
    lanes = np.isin(tokens.reshape(-1, K), (TAP, HOLD_START)).sum(axis=0)
    return float(lanes.max() / max(lanes.min(), 1))


def osz_imbalance(osz: Path) -> float:
    """The same of a pack's .osz, from its hit objects' columns."""
    with zipfile.ZipFile(osz) as z:
        name = next(n for n in z.namelist() if n.endswith(".osu"))
        text = z.read(name).decode("utf-8-sig", errors="replace")
    lanes = np.zeros(K, dtype=int)
    for line in text.split("[HitObjects]")[1].strip().splitlines():
        f = line.split(",")
        if len(f) >= 5:
            lanes[min(int(int(f[0]) * K / 512), K - 1)] += 1
    return float(lanes.max() / max(lanes.min(), 1))


def read_key(pack: Path) -> list[dict]:
    with open(pack / "answers.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def candidates(a, key: list[dict]) -> tuple[dict, list[dict]]:
    """(the manifest row of the song taken out, the songs that may take its place nearest in
    SR first, their human chart within LIMIT)."""
    rows = [r for r in read_manifest(a.manifest) if r["sr"] and r.get("drop", "") == ""
            and (a.cache / "tokens" / f"{r['key']}.npz").exists()]
    pool = [r for r in rows if r["split"] == a.split]
    one = pick_songs(pool, 10 ** 9, a.seed, a.sr_range, a.max_seconds, a.max_hold_share, a.cache)
    by_key = {r["key"]: r for r in one}
    packed = {r["key"] for r in key}
    if not packed <= set(by_key):
        raise SystemExit("the pack's songs are not what the filters give: check --seed, "
                         "--sr-range, --max-seconds, --max-hold-share")
    old = by_key[next(r["key"] for r in key if r["song"] == a.song)]
    rest = [r for r in one if r["key"] not in packed]
    rest.sort(key=lambda r: (abs(float(r["sr"]) - float(old["sr"])), r["key"]))
    ok = [r for r in rest
          if imbalance(np.load(a.cache / "tokens" / f"{r['key']}.npz")["tokens"]) <= LIMIT]
    return old, ok


def cmd_list(a) -> int:
    key = read_key(a.pack)
    old, ok = candidates(a, key)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "swap_songs.txt").write_text("".join(r["key"] + "\n" for r in ok[:a.n]))
    near = ", ".join(f"{float(r['sr']):.2f}" for r in ok[:a.n])
    print(f"{a.song} (SR {float(old['sr']):.2f}) out; {len(ok)} songs could take its place, the "
          f"{min(a.n, len(ok))} nearest in SR ({near}) -> {a.out / 'swap_songs.txt'}")
    return 0 if ok else 2


def seconds_of(row: dict) -> float:
    return float(row["duration_s"]) if row.get("duration_s") else 0.0


def cmd_build(a) -> int:
    key = read_key(a.pack)
    old_rows = [r for r in key if r["song"] == a.song]
    if len(old_rows) != 2:
        raise SystemExit(f"{a.song} is not a song of {a.pack / 'answers.csv'} with two versions")
    if (a.out / "answers.csv").exists():
        raise SystemExit(f"{a.out / 'answers.csv'} is there: the pack was built")
    over = sum(osz_imbalance(p) > LIMIT for v in (1, 2)
               for p in (a.pack / f"pack_v{v}").glob("*.osz") if not p.name.startswith(a.song))
    print(f"charts of the other songs over the limit ({LIMIT}): {over}")
    if over:
        raise SystemExit("another song is over the limit too: the rule takes it out as well")
    run = np.load(a.from_run / "charts.npz")
    wanted = (a.out / "swap_songs.txt").read_text().split()
    by_key = {r["key"]: r for r in read_manifest(a.manifest)}
    new = None
    for k in wanted:
        if k in run.files and imbalance(run[k]) <= LIMIT:
            new = by_key[k]
            break
        print(f"candidate {wanted.index(k) + 1}: the model's chart is over the limit or not drawn")
    if new is None:
        raise SystemExit("no candidate passes: list more (--n) and draw them")
    ai_source = next(r["source"] for r in key if r["source"] != "human")
    try:
        from src.evaluation.sr import star_rating
    except ImportError:
        star_rating = None

    text = (a.root / new["path"]).read_text(encoding="utf-8-sig", errors="replace")
    sec = _split_sections(text)
    meta, diff = _kv(sec.get("Metadata", [])), _kv(sec.get("Difficulty", []))
    od = float(diff.get("OverallDifficulty", 8) or 8)
    hp = float(diff.get("HPDrainRate", 8) or 8)
    title, artist = f"{a.new} {meta.get('Title', '')}".strip(), meta.get("Artist", "")
    rel = find_audio((new, a.root))[1]
    if rel is None:
        raise SystemExit(f"no audio file for {new['path']}")
    audio = Path(rel).name
    z = np.load(a.cache / "tokens" / f"{new['key']}.npz")
    tps = [(float(t), float(bl)) for t, bl in z["timing_points"]]
    offset, sr = int(z["cell_offset"]), float(new["sr"])
    ai = run[new["key"]]
    charts = {"human": decode(z["tokens"], make_metas(tps, offset, len(z["tokens"]), sr)),
              ai_source: decode(ai, make_metas(tps, offset, len(ai), sr))}
    answers = [r for r in key if r["song"] != a.song]
    name = f"{a.new} {safe(artist)} - {safe(meta.get('Title', ''))}.osz"
    for v in (1, 2):
        src, dst = a.pack / f"pack_v{v}", a.out / f"pack_v{v}"
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.glob("*.osz")):
            if not p.name.startswith(a.song):
                shutil.copy(p, dst / p.name)
        source = next(r["source"] for r in old_rows if int(r["version"]) == v)
        chart = charts["human" if source == "human" else ai_source]
        chart.audio_filename = audio
        tmp = a.out / ".tmp.osu"
        write_osu(tmp, chart, title=title, artist=artist, version="chart", creator=CREATOR,
                  od=od, hp=hp)
        with zipfile.ZipFile(dst / name, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(a.root / rel, audio)
            zf.write(tmp, f"{safe(artist)} - {safe(title)} ({CREATOR}) [chart].osu")
        tmp.unlink()
        answers.append({**{f: "" for f in key[0]}, "song": a.new, "version": v,
                        "title": meta.get("Title", ""), "artist": artist, "key": new["key"],
                        "path": new["path"], "sr_target": sr, "source": source,
                        "notes": len(chart.notes),
                        "sr": round(star_rating(chart), 2) if star_rating else ""})
    with open(a.out / "answers.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader()
        w.writerows(answers)

    # the 8-song packs: the halves of 12-11, the new song in the old one's place
    length = {r["song"]: seconds_of(by_key[r["key"]]) for r in answers}
    songs = sorted(length)
    halves = {"a": [s for s in songs if s[-3:] in HALF_A],
              "b": [s for s in songs if s[-3:] not in HALF_A]}
    assert len(halves["a"]) == len(halves["b"]) == 8, halves
    for v in (1, 2):
        for h, half in halves.items():
            pack = f"playtest8_v{v}{h}"
            d = a.out / f"pack8_v{v}{h}"
            d.mkdir(parents=True, exist_ok=True)
            for s in half:
                (osz,) = (a.out / f"pack_v{v}").glob(f"{s} *.osz")
                shutil.copy(osz, d / osz.name)
            minutes = max(1, round(sum(length[s] for s in half) / 60))
            (d / "README.txt").write_text(README8.format(name=pack, minutes=minutes),
                                          encoding="utf-8")
            with zipfile.ZipFile(a.out / f"{pack}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(d.iterdir()):
                    zf.write(p, f"{pack}/{p.name}")
            print(f"{pack}.zip: {len(half)} songs, about {minutes} min of music")
    print(f"{a.song} -> {a.new}: {meta.get('Title', '')} (SR {sr:.2f}); in the packs "
          f"playtest8_v1b and playtest8_v2b. answers in {a.out / 'answers.csv'} (keep it)")
    print(f"for the answer form: '{a.new[-3:]} · {meta.get('Title', '')}'")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["list", "build"])
    ap.add_argument("--pack", type=Path, required=True, help="the pack as it is (answers.csv, pack_v1/2)")
    ap.add_argument("--song", required=True, help="the song taken out, as answers.csv names it")
    ap.add_argument("--new", default=None, help="build: the number the new song gets")
    ap.add_argument("--from-run", type=Path, default=None, help="build: the run with the candidates' charts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3, help="list: how many candidates")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sr-range", type=float, nargs=2, default=(1.5, 4.5))
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--max-hold-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    a = ap.parse_args(argv)
    if a.cmd == "list":
        return cmd_list(a)
    if not a.new or not a.from_run:
        ap.error("build takes --new and --from-run")
    return cmd_build(a)


if __name__ == "__main__":
    raise SystemExit(main())
