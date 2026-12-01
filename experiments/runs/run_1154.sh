#!/bin/sh
# 12/2 (~15 min): is generate_system.py the same from run to run now (run_1153: the same song
# and seed, three processes at a time, notes differing by up to 19%; the stems' separation
# shifted the audio by a random offset, seeded now). One val song of run_1153's list drawn three
# times with ps-v1: twice one after the other (a, b), once with another draw running beside it
# (c, d: the same song twice at once). The .osu files compared. EXPERIMENTS 2026-12-02 (1).
# Writes under outputs/gen_val_1154 only.
set -e
G=outputs/gen_val_1154
S=outputs/gen_val_1153/songs.tsv
[ -f $S ] || { echo "no $S (run_1153 list)"; exit 2; }
TAB=$(printf '\t')
IFS="$TAB" read -r key osu audio sr < $S
mkdir -p $G
gen() {
    [ -d $G/$1 ] && return 0
    python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --audio "$audio" \
        --timing "$osu" --sr "$sr" --out $G/$1 > $G/$1.log 2>&1 < /dev/null
}
gen a
gen b
gen c &
gen d &
wait
for x in b c d; do
    if cmp -s $G/a/*.osu $G/$x/*.osu; then
        echo "a and $x: the same chart"
    else
        echo "a and $x: differ ($(grep -c , $G/a/*.osu) and $(grep -c , $G/$x/*.osu) lines with a comma)"
    fi
done | tee outputs/run_1105/results_1154.md
