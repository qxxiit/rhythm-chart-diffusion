#!/bin/sh
# 11/30 night (~7 h): ps-v1 goes on, and a model that knows the song's structure. The user played
# the blind pack (run_1147: 6 val songs, the system drawn with ps-v1 against the system) and found
# ps-v1 much the better: the long notes with the music, the patterns, the quiet parts steadier;
# the sheet had dropped it on its raw draw. So (1) the system drawn with ps-v1 (no hold bias,
# sel_holds choosing, every pass) on the first 120 val songs, read by the judges of both trunks
# (full-v4's s1_*, ps-v1's p1_*; full and taps), the diagnostics' judge and the sheet against the
# system (run_1134's mbh). (2) ps-v2: ps-v1's recipe with the structure and reference channels
# (train.py --struct, src/data/structure_input.py): where a bar is in the song (place, loudness
# against the song and the bars before and after, how new, how much heard before) and the chart
# of the bars its music came from; the user, 11/30: the model should know what is a chorus, the
# bar before a drop, an outro. Its cache first (scripts/structure_cache.py), a 20-step smoke run,
# then 60k steps. Its draws are tomorrow's. Why and the predictions: EXPERIMENTS 2026-11-30 (2).
# Writes under outputs/ and data/cache/struct only, nothing is deleted.
#   struct  (~15 min) data/cache/struct
#   sys     (~1 h 30 min) the system with ps-v1 (outputs/sys_ps1)
#   judges  (~1 h 20 min) six judges, the diagnostics' judge
#   table   (~1 min) results_1148*.md
#   train   (~3 h 45 min) outputs/ps-v2
# All: for p in struct sys judges table train; do sh experiments/runs/run_1148.sh $p; done
set -ex
PHASE=${1:-struct}
P4=outputs/full-v4/best.pt
P1=outputs/ps-v1/best.pt
D=outputs/run_1105
J=outputs/judge
CS=data/chart_stats_v2.csv
NAMES=hold_share,move_jack,move_trill,move_stair,hold_beats,chord_share
JUDGE="python scripts/judge.py --seed 1 --sr view --epochs 2 --eval-epochs --limit 120"
[ -f $D/mbh.path ] || { echo "no $D/mbh.path (run_1134: the system on val)"; exit 2; }

case $PHASE in
struct)
    python scripts/structure_cache.py --workers 4
    ;;
sys)
    [ -f outputs/sys_ps1/val_n120.path ] && { echo "ps-v1's system is there"; exit 0; }
    CKPT=$P1 OUT=outputs/sys_ps1 DRAWX="--hold-bias 0" sh scripts/system.sh val 120
    ;;
judges)
    f=outputs/sys_ps1/val_n120.path
    [ -f $f ] || { echo "no $f"; exit 2; }
    ps=$(cat $f); sys=$(cat $D/mbh.path)
    [ -f $J/s1_ps1/summary.json ] || $JUDGE --ckpt $P4 --ai $ps --name s1_ps1
    [ -f $J/s1_ps1_taps/summary.json ] || $JUDGE --ckpt $P4 --ai $ps --view taps --name s1_ps1_taps
    [ -f $J/p1_mbh/summary.json ] || $JUDGE --ckpt $P1 --ai $sys --name p1_mbh
    [ -f $J/p1_ps1/summary.json ] || $JUDGE --ckpt $P1 --ai $ps --name p1_ps1
    [ -f $J/p1_mbh_taps/summary.json ] || $JUDGE --ckpt $P1 --ai $sys --view taps --name p1_mbh_taps
    [ -f $J/p1_ps1_taps/summary.json ] || $JUDGE --ckpt $P1 --ai $ps --view taps --name p1_ps1_taps
    python scripts/diag_judge.py $sys $ps --out $D/diag_judge_1148.md || true
    ;;
table)
    f=outputs/sys_ps1/val_n120.path
    [ -f $f ] || { echo "no $f"; exit 2; }
    python scripts/regress.py "$(cat $D/mbh.path)" "$(cat $f)" --names system ps-v1 --limit 120 \
        --out $D/results_1148_sheet.md
    for pair in "s1_mbh s1_ps1 full4" "s1_mbh_taps s1_ps1_taps taps4" "p1_mbh p1_ps1 full1" \
                "p1_mbh_taps p1_ps1_taps taps1"; do
        set -- $pair
        [ -f $J/$1/summary.json ] && [ -f $J/$2/summary.json ] \
            && python scripts/judge_table.py $J/$1 $J/$2 --out $D/results_1148_$3.md
    done
    ;;
train)
    [ -f outputs/ps-v2/best.pt ] && { echo "ps-v2 is there: not trained again"; exit 0; }
    TRAIN="python scripts/train.py --stems --struct --chart-stats $CS --stats-names $NAMES --row-mask 0.5"
    $TRAIN --steps 20 --warmup 2 --val-every 10 --run ps2_smoke > $D/ps2_smoke.log 2>&1 \
        || { echo "the smoke run failed: see $D/ps2_smoke.log"; tail -n 5 $D/ps2_smoke.log; exit 2; }
    $TRAIN --steps 60000 --lr 3e-4 --warmup 1000 --val-every 2000 --run ps-v2 \
        > $D/ps2_train.log 2>&1
    tail -n 1 outputs/ps-v2/val.csv
    ;;
*)
    echo "phases: struct sys judges table train"; exit 2
    ;;
esac
