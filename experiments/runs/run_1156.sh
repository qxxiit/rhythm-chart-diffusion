#!/bin/sh
# 12/11 (~20 min): one song of the main playtest's pack swapped by a rule, and the pack cut into
# four 8-song packs (a player plays one; the answers go into a form). No change to the system:
# the new song's chart is the frozen system's (ps-v1, run_1155's flags). The rule, why, and what
# the report has to say: DECISIONS 2026-12-11, EXPERIMENTS 2026-12-11 (1). answers.csv is the
# key: nothing of it is printed. Writes outputs/playtest_main3 and outputs/system_playtest_swap.
#   list    (seconds) the three nearest candidates -> outputs/playtest_main3/swap_songs.txt
#   draw    (~15 min) the frozen system on them
#   build   (~1 min) pack_v1/, pack_v2/, answers.csv, playtest8_v1a.zip ... v2b.zip
# All: for p in list draw build; do sh experiments/runs/run_1156.sh $p; done
set -e
PHASE=${1:-list}
OLD=outputs/playtest_main2
NEW=outputs/playtest_main3
S=outputs/system_playtest_swap
SONG=1209-S02
PICK="--pack $OLD --song $SONG --out $NEW"

case $PHASE in
list)
    [ -f $NEW/swap_songs.txt ] && { echo "the candidates are listed"; exit 0; }
    python scripts/playtest_swap.py list $PICK
    ;;
draw)
    [ -f $S/test_n0.path ] && { echo "the candidates are drawn"; exit 0; }
    CKPT=outputs/ps-v1/best.pt DRAWX="--hold-bias 0" CHORDS="--chord-cap 2" OUT=$S \
        SONGS=$NEW/swap_songs.txt sh scripts/system.sh test 0
    ;;
build)
    python scripts/playtest_swap.py build $PICK --new 1209-S17 --from-run "$(cat $S/test_n0.path)"
    ls -l $NEW/playtest8_*.zip
    ;;
*)
    echo "phases: list draw build"; exit 2
    ;;
esac
