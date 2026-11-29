#!/bin/sh
# 11/29 night (~7 h): the first night of the week the freeze moved by (DECISIONS 2026-11-29).
# (1) The regression sheet (scripts/regress.py) of the system as it is: the base every candidate
# of the week is read against. (2) Does pat-v2 follow its pattern stats when guided harder? The
# human chart's stats with the stair share and the long notes' length set low (0.05, 0.5 beats)
# and high (0.35, 2 beats), 15 songs each, lane guidance 2 (the system's) and 4. (3) A model with
# the stems and the six chart stats from its first step, ps-v1: full-v4's recipe (60k steps, lr
# 3e-4, warmup 1000, row masks 0.5, the stats dropped 15% of the time for guidance), stems-v2's
# audio (--stems) and pat-v2's stats. (4) Its raw draw on the first 120 val songs (one draw a
# window, no choice, bias or pass) and the same probe, read by the sheet against full-v4's and
# pat-v2's raw draws (run_1126's raw4, run_1133's rawp2). The judges are tomorrow's. Why and the
# predictions: EXPERIMENTS 2026-11-29 (2). Writes under outputs/ only, nothing is deleted.
#   sheet   (~1 min) results_1145_sheet.md: the system (val 240) against the human charts
#   probe   (~50 min) pat-v2, low and high, lane guidance 2 and 4
#   train   (~3 h 40 min) outputs/ps-v1
#   draw    (~2 h) ps-v1's raw draw (120 songs), its probe low and high
#   table   (~1 min) results_1145*.md
# All: for p in sheet probe train draw table; do sh experiments/runs/run_1145.sh $p; done
set -ex
PHASE=${1:-sheet}
SHARDS=${SHARDS:-3}
G2=outputs/pat-v2/best.pt
G=outputs/ps-v1/best.pt
D=outputs/run_1105
CS=data/chart_stats_v2.csv
NAMES=hold_share,move_jack,move_trill,move_stair,hold_beats,chord_share
RAW="--schedule cosine --lanes forward --refine 2 --sample-seed 0"
EV="python scripts/evaluate.py --per-song --lane-temp 1"
LO=oracle,stair=0.05,lnlen=0.5
HI=oracle,stair=0.35,lnlen=2

sharded() {              # NAME FLAGS...: SHARDS processes, merged; the run's path in $D/NAME.path
    name=$1
    shift
    [ -f $D/$name.path ] && { echo "$name is there"; return; }
    k=0
    while [ $k -lt $SHARDS ]; do
        $EV "$@" --shard $k/$SHARDS > $D/${name}_shard$k.log 2>&1 &
        k=$((k + 1))
    done
    wait
    run=$(sed -n 's/^run //p' $D/${name}_shard0.log | head -n 1)
    [ -n "$run" ] || { echo "no run line in $D/${name}_shard0.log"; exit 2; }
    python scripts/merge_shards.py "$run"
    echo "$run" > $D/$name.path
}

case $PHASE in
sheet)
    [ -f $D/mbh.path ] || { echo "no $D/mbh.path (run_1134: the system on val)"; exit 2; }
    python scripts/regress.py "$(cat $D/mbh.path)" --names "the system" \
        --out $D/results_1145_sheet.md
    ;;
probe)
    [ -f $G2 ] || { echo "no $G2: no probe"; exit 0; }
    for g in 2 4; do
        sharded p2_lo_g$g --ckpt $G2 $RAW --n 15 --lane-guidance $g --stats $LO
        sharded p2_hi_g$g --ckpt $G2 $RAW --n 15 --lane-guidance $g --stats $HI
    done
    ;;
train)
    [ -f $G ] && { echo "$G is there: not trained again"; exit 0; }
    python scripts/train.py --stems --chart-stats $CS --stats-names $NAMES --row-mask 0.5 \
        --steps 60000 --lr 3e-4 --warmup 1000 --val-every 2000 --run ps-v1 > $D/ps1_train.log 2>&1
    ;;
draw)
    [ -f $G ] || { echo "no $G: nothing to do"; exit 0; }
    sharded rawps --ckpt $G $RAW --n 120 --lane-guidance 2 --stats oracle
    sharded ps_lo_g2 --ckpt $G $RAW --n 15 --lane-guidance 2 --stats $LO
    sharded ps_hi_g2 --ckpt $G $RAW --n 15 --lane-guidance 2 --stats $HI
    ;;
table)
    for r in full-v4 stems-v2 pat-v2 ps-v1; do
        [ -f outputs/$r/val.csv ] && printf '%s ' $r && tail -n 1 outputs/$r/val.csv
    done | tee $D/results_1145_val.txt
    runs=""; names=""
    for m in raw4 rawp2 rawps; do
        [ -f $D/$m.path ] && runs="$runs $(cat $D/$m.path)" && names="$names $m"
    done
    [ -n "$runs" ] && python scripts/regress.py $runs --names $names --limit 120 \
        --out $D/results_1145_raw.md
    python - $D <<'EOF2' | tee $D/results_1145_probe.md
import csv, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1])
print("| model, lane guidance | stats set | move_stair in | out | hold_beats in | out | move_trill out | hold_share out | sr_error |")
print("|---|---|---|---|---|---|---|---|---|")
for name, label in [("p2_lo_g2", "pat-v2, 2"), ("p2_hi_g2", "pat-v2, 2"), ("p2_lo_g4", "pat-v2, 4"),
                    ("p2_hi_g4", "pat-v2, 4"), ("ps_lo_g2", "ps-v1, 2"), ("ps_hi_g2", "ps-v1, 2")]:
    f = D / f"{name}.path"
    if not f.exists():
        continue
    rows = list(csv.DictReader(open(Path(f.read_text().strip()) / "per_song.csv")))
    m = lambda c: np.nanmean([float(r.get(c) or "nan") for r in rows])
    print(f"| {label} | {'low' if '_lo_' in name else 'high'} | {m('stat_move_stair'):.3f} | "
          f"{m('move_stair'):.3f} | {m('stat_hold_beats'):.3f} | {m('hold_beats'):.3f} | "
          f"{m('move_trill'):.3f} | {m('hold_share'):.3f} | {m('sr_error'):.3f} |")
EOF2
    ;;
*)
    echo "phases: sheet probe train draw table"; exit 2
    ;;
esac
