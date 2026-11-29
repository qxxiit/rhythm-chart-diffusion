#!/bin/sh
# 11/30 (~20 min): a blind pack of the system drawn with ps-v1 against the system (full-v4), to
# play. ps-v1 was dropped by the sheet on its raw draw (EXPERIMENTS 2026-11-29 (2): six rows
# worse, the stems unused); the user: a sheet is not a chart that plays well, so play it. 6 val
# songs (at most 2 min, SR 1.5-4.5, long notes at most 30% of the human chart's onsets, as the
# main playtest's), each as one set with X, Y (the two systems in a random order) and Human.
# ps-v1 through scripts/system.sh as it is (the choosing judge sel_holds, every pass), without
# the hold bias (its raw draw has the human charts' long-note share already, 0.239 against
# 0.225; full-v4's 0.159 is what the bias was set for). full-v4's charts are run_1134's (mbh).
# Not an experiment with a judge: the user's lines decide whether ps-v1 goes on. Writes under
# outputs/ only, nothing is deleted.
#   songs   (seconds) outputs/ps1_try_1130/songs.txt
#   system  (~15 min) the system with ps-v1 on them (outputs/system_ps1)
#   pack    (seconds) outputs/ps1_try_1130/ps1_try_1130.zip, key_open_after_playing.txt
# All: for p in songs system pack; do sh experiments/runs/run_1147.sh $p; done
set -ex
PHASE=${1:-songs}
O=outputs/ps1_try_1130
S=outputs/system_ps1
D=outputs/run_1105

case $PHASE in
songs)
    [ -f $O/songs.txt ] && { echo "$O/songs.txt is there"; exit 0; }
    mkdir -p $O
    python scripts/playtest_pack.py --single --split val --songs 6 --sr-range 1.5 4.5 \
        --max-seconds 120 --max-hold-share 0.3 --seed 1130 --list-songs $O/songs.txt
    ;;
system)
    [ -f $S/val_n0.path ] && { echo "ps-v1's charts are there"; exit 0; }
    CKPT=outputs/ps-v1/best.pt OUT=$S SONGS=$O/songs.txt DRAWX="--hold-bias 0" \
        sh scripts/system.sh val 0
    ;;
pack)
    python scripts/xy_pack.py --runs "$(cat $D/mbh.path)" "$(cat $S/val_n0.path)" \
        --names full-v4 ps-v1 --keys-file $O/songs.txt --tag 1130 --out $O
    ;;
*)
    echo "phases: songs system pack"; exit 2
    ;;
esac
