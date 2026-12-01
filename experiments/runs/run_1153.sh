#!/bin/sh
# 12/1 night (~50 min): where a new song's chart gets a note on every beat and chords on six
# rows of ten (0.94, 0.57-0.60 at SR 4; run_1152: not the sampled stats). 9 val songs of SR
# 3.5-4.5 drawn by generate_system.py as a new song is (ps-v1; the song's audio and its human
# chart's red lines and SR), three ways: as it is (full), without unify_sections (nounify),
# without that and the hands' passes (hand_swap, drop_chords, thin_chords: bare). Against the
# human chart and ps-v1's system's chart of the same songs (scripts/chart_rows.py). Why and the
# predictions: EXPERIMENTS 2026-12-01 (2). Writes under outputs/gen_val_1153 only.
#   list   the 9 songs (songs.tsv)
#   gen    (~45 min) the three ways, 3 at a time
#   table  results_1153.md
# All: for p in list gen table; do sh experiments/runs/run_1153.sh $p; done
set -e
PHASE=${1:-list}
G=outputs/gen_val_1153
D=outputs/run_1105
[ -f outputs/sys_ps1_nc/val_n120.path ] || { echo "no outputs/sys_ps1_nc/val_n120.path"; exit 2; }
base=$(cat outputs/sys_ps1_nc/val_n120.path)
TAB=$(printf '\t')

case $PHASE in
list)
    mkdir -p $G
    [ -f $G/songs.tsv ] && { echo "the list is there"; exit 0; }
    python - "$base" $G/songs.tsv <<'PY'
import csv, sys
from pathlib import Path
from src.data.chart_parser import _kv, _split_sections
out = []
for r in csv.DictReader(open(Path(sys.argv[1]) / "per_song.csv")):
    sr = float(r["sr_target"])
    osu = Path("data/raw") / r["path"]
    if not 3.5 <= sr <= 4.5 or not osu.exists():
        continue
    text = osu.read_text(encoding="utf-8-sig", errors="replace")
    audio = osu.parent / _kv(_split_sections(text).get("General", [])).get("AudioFilename", "").strip()
    if audio.is_file() and "\t" not in str(osu) + str(audio):
        out.append(f"{r['key']}\t{osu}\t{audio}\t{sr:.2f}")
    if len(out) == 9:
        break
Path(sys.argv[2]).write_text("\n".join(out) + "\n")
print(f"{len(out)} songs -> {sys.argv[2]}")
PY
    ;;
gen)
    n=0
    for cfg in full nounify bare; do
        case $cfg in
            full) flags="" ;;
            nounify) flags="--no-unify" ;;
            bare) flags="--no-unify --no-hands" ;;
        esac
        while IFS="$TAB" read -r key osu audio sr; do
            o=$G/$cfg/$key
            ls "$o"/*.osz > /dev/null 2>&1 && continue
            mkdir -p "$o"
            n=$((n + 1))
            python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --audio "$audio" \
                --timing "$osu" --sr "$sr" --out "$o" $flags > "$G/${cfg}_$key.log" 2>&1 < /dev/null &
            [ $((n % 3)) -eq 0 ] && wait
        done < $G/songs.tsv
        wait
    done
    grep -l -E "Error|Traceback" $G/*.log || echo "no errors in the logs"
    ;;
table)
    python scripts/chart_rows.py --songs $G/songs.tsv --root $G --configs full nounify bare \
        --system "$base" --out $D/results_1153.md
    ;;
*)
    echo "phases: list gen table"; exit 2
    ;;
esac
