#!/bin/sh
# 12/1 night (~50 min): the two things the user found on new songs' charts that 0140 did not move.
# (1) A note on every beat: on val the system leaves the beats empty the human chart does (ps-v1's
# system, per-song correlation 0.95), and val has the human chart's own stats where a new song
# takes a train chart's drawn at random. The same 40 val songs with the stats drawn so
# (--stats sample): do the beats with a note and the chord rows go up, and does the system still
# follow the song? (2) A long stretch of nothing but chords: how much of a human chart is in a
# run of 4+ / 8+ chords, and hands.vary_chords (the weak sounds' chords made smaller) on ps-v1's
# system's charts, at two lengths and two depths, on the sheet. Why and the predictions:
# EXPERIMENTS 2026-12-01 (1). Writes under outputs/ only, nothing is deleted.
#   sample  (~45 min) ps-v1's system, 40 val songs, the stats sampled (outputs/sys_ps1_samp)
#   chords  (~3 min) outputs/vary_1152/*: sys_ps1's charts through vary_chords
#   table   (~3 min) results_1152_sample.md, results_1152_chords.md
# All: for p in sample chords table; do sh experiments/runs/run_1152.sh $p; done
set -ex
PHASE=${1:-sample}
P1=outputs/ps-v1/best.pt
D=outputs/run_1105
V=outputs/vary_1152
ST="--stats sample --stats-csv data/chart_stats_v2.csv"
[ -f outputs/sys_ps1_nc/val_n120.path ] || { echo "no outputs/sys_ps1_nc/val_n120.path"; exit 2; }
base=$(cat outputs/sys_ps1_nc/val_n120.path)

case $PHASE in
sample)
    [ -f outputs/sys_ps1_samp/val_n40.path ] && { echo "the sampled stats' run is there"; exit 0; }
    CKPT=$P1 OUT=outputs/sys_ps1_samp DRAWX="--hold-bias 0 $ST" CHORDS="--chord-cap 2" \
        EXTRA="$ST" sh scripts/system.sh val 40
    ;;
chords)
    mkdir -p $V
    for c in "4 0.75" "4 0.4" "8 0.75" "8 0.4"; do
        set -- $c
        o=$V/m$1_d$(echo $2 | tr -d .)
        [ -d $o ] || python scripts/vary_run.py "$base" --out $o --min-len $1 --depth $2
    done
    ;;
table)
    [ -f outputs/sys_ps1_samp/val_n40.path ] && python scripts/regress.py "$base" \
        "$(cat outputs/sys_ps1_samp/val_n40.path)" --names oracle sampled \
        --out $D/results_1152_sample.md
    python scripts/regress.py "$base" $V/m4_d075 $V/m4_d04 $V/m8_d075 $V/m8_d04 \
        --names ps1 m4_d075 m4_d04 m8_d075 m8_d04 --out $D/results_1152_chords.md
    ;;
*)
    echo "phases: sample chords table"; exit 2
    ;;
esac
