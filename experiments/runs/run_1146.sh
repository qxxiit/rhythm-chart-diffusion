#!/bin/sh
# 11/30 day (~5 h 30 min): two settings of the system's draw on the first 120 val songs, read
# against the system (run_1134's mbh, its judges s1_mbh and s1_mbh_taps). (1) No loud bias
# (--loud-bias 0): the quiet bars are where the system is unsteady (the notes against the human
# chart's 0.45-1.31 over the songs' 10-90% in quiet intros, 0.85-1.17 elsewhere; bars the human
# plays left empty 3.8-4.3% against 0.3%), and the bias empties quiet bars (run_1126). (2) 256
# steps a window for 128 (the 11-07 sweep on 60 songs: F's judge 0.888 against 0.900). Each the
# whole system (scripts/system.sh with DRAWX), a full and a taps judge (full-v4's trunk, seed 1,
# 120 songs, as s1_mbh), and the regression sheet. Why and the predictions: EXPERIMENTS
# 2026-11-30 (1). Writes under outputs/ only, nothing is deleted.
#   q0      (~1 h 30 min) the system with --loud-bias 0 (outputs/sys_q0)
#   s256    (~2 h 50 min) the system with --steps 256 (outputs/sys_s256)
#   judges  (~50 min) four judges
#   table   (~1 min) results_1146*.md
# All: for p in q0 s256 judges table; do sh experiments/runs/run_1146.sh $p; done
set -ex
PHASE=${1:-q0}
P=outputs/full-v4/best.pt
D=outputs/run_1105
J=outputs/judge
JUDGE="python scripts/judge.py --ckpt $P --seed 1 --sr view --epochs 2 --eval-epochs --limit 120"
[ -f $D/mbh.path ] || { echo "no $D/mbh.path (run_1134: the system on val)"; exit 2; }

case $PHASE in
q0)
    [ -f outputs/sys_q0/val_n120.path ] && { echo "q0 is there"; exit 0; }
    OUT=outputs/sys_q0 DRAWX="--loud-bias 0" sh scripts/system.sh val 120
    ;;
s256)
    [ -f outputs/sys_s256/val_n120.path ] && { echo "s256 is there"; exit 0; }
    OUT=outputs/sys_s256 DRAWX="--steps 256" sh scripts/system.sh val 120
    ;;
judges)
    for m in q0 s256; do
        f=outputs/sys_$m/val_n120.path
        [ -f $f ] || continue
        [ -f $J/s1_$m/summary.json ] || $JUDGE --ai "$(cat $f)" --name s1_$m
        [ -f $J/s1_${m}_taps/summary.json ] || $JUDGE --ai "$(cat $f)" --view taps --name s1_${m}_taps
    done
    ;;
table)
    runs="$(cat $D/mbh.path)"; names="system"
    for m in q0 s256; do
        f=outputs/sys_$m/val_n120.path
        [ -f $f ] || continue
        runs="$runs $(cat $f)"; names="$names $m"
        [ -f $J/s1_$m/summary.json ] && python scripts/judge_table.py $J/s1_mbh $J/s1_$m \
            --out $D/results_1146_${m}_full.md
        [ -f $J/s1_${m}_taps/summary.json ] && python scripts/judge_table.py $J/s1_mbh_taps \
            $J/s1_${m}_taps --out $D/results_1146_${m}_taps.md
    done
    python scripts/regress.py $runs --names $names --limit 120 --out $D/results_1146_sheet.md
    ;;
*)
    echo "phases: q0 s256 judges table"; exit 2
    ;;
esac
