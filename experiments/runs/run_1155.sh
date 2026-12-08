#!/bin/sh
# 12/8 night (~8 h): the freeze. The final table on the test split again with the system drawn
# by ps-v1 (M=1, the default; M=2: ps-v2) in place of full-v4: scripts/system.sh with the ps
# models' flags (no hold bias, no strong_chords: DECISIONS 2026-11-30), every test song (281).
# Judges as run_1143's (seed 1, the SR as shown, 2 epochs, all the songs), with full-v4's trunk
# and with ps-v1's, on the new system and (ps-v1's trunk) on run_1143's, since a judge leans to
# its trunk's model (2026-11-30 (2)). run_1143's controls scored again. Then the main playtest's
# pack again from the new system: the same 16 songs as outputs/playtest_main, into
# outputs/playtest_main2. Aggregate only: the playtest's songs are among the 281, and
# answers.csv is the key. The test split is read a second time here; the report says so.
# Why and the predictions: EXPERIMENTS 2026-12-08 (1). Writes under outputs/ only.
#   system   (~4 h) OUT=outputs/system_test_psM
#   judges   (~3 h) six judges
#   table    (~5 min) results_1155*.md
#   pack     (~20 min) outputs/playtest_main2/playtest_pack_v1.zip, _v2.zip
# All: for p in system judges table pack; do sh experiments/runs/run_1155.sh $p; done
set -ex
PHASE=${1:-system}
M=${M:-1}
PS=outputs/ps-v$M/best.pt
P4=outputs/full-v4/best.pt
P1=outputs/ps-v1/best.pt
D=outputs/run_1105
J=outputs/judge
S=outputs/system_test_ps$M
OLD=outputs/system_test
C=outputs/corrupt/test_1143
PK=outputs/playtest_main2
SP=outputs/system_playtest_ps$M
JS="python scripts/judge.py --ckpt $P4 --seed 1 --sr view --epochs 2 --eval-epochs"
JP="python scripts/judge.py --ckpt $P1 --seed 1 --sr view --epochs 2 --eval-epochs"
sys_ps() {              # system.sh as the ps models run it
    CKPT=$PS DRAWX="--hold-bias 0" CHORDS="--chord-cap 2" "$@"
}

case $PHASE in
system)
    [ -f $S/test_n0.path ] && { echo "the system's test charts are there"; exit 0; }
    sys_ps env OUT=$S sh scripts/system.sh test 0
    ;;
judges)
    [ -f $S/test_n0.path ] || { echo "no $S/test_n0.path"; exit 2; }
    new=$(cat $S/test_n0.path)
    old=$(cat $OLD/test_n0.path)
    runs=$(ls -d $C/runs/* 2>/dev/null || true)
    score=""
    [ -n "$runs" ] && score="--score $runs"
    t=t2ps$M
    [ -f $J/${t}_s/summary.json ] || $JS --ai $new $score --name ${t}_s
    [ -f $J/${t}_s_taps/summary.json ] || $JS --ai $new --view taps $score --name ${t}_s_taps
    [ -f $J/${t}_p/summary.json ] || $JP --ai $new $score --name ${t}_p
    [ -f $J/${t}_p_taps/summary.json ] || $JP --ai $new --view taps $score --name ${t}_p_taps
    [ -f $J/t1_sys_p/summary.json ] || $JP --ai $old --name t1_sys_p
    [ -f $J/t1_sys_p_taps/summary.json ] || $JP --ai $old --view taps --name t1_sys_p_taps
    ;;
table)
    new=$(cat $S/test_n0.path)
    old=$(cat $OLD/test_n0.path)
    t=t2ps$M
    python scripts/results_table.py $old $new --judge $J/t1_sys $J/t1_sys_taps $J/${t}_s \
        $J/${t}_s_taps --out $D/results_1155.md
    python scripts/judge_table.py $J/t1_sys $J/${t}_s --out $D/results_1155_s.md
    python scripts/judge_table.py $J/t1_sys_taps $J/${t}_s_taps --out $D/results_1155_s_taps.md
    python scripts/judge_table.py $J/t1_sys_p $J/${t}_p --out $D/results_1155_p.md
    python scripts/judge_table.py $J/t1_sys_p_taps $J/${t}_p_taps --out $D/results_1155_p_taps.md
    python scripts/regress.py $old $new --names full-v4 ps-v$M --out $D/results_1155_sheet.md
    python scripts/diag_judge.py $old $new --out $D/diag_judge_1155.md || true
    ;;
pack)
    [ -f outputs/playtest_main/songs.txt ] || { echo "no outputs/playtest_main/songs.txt"; exit 2; }
    mkdir -p $PK
    [ -f $PK/songs_main2.txt ] || cp outputs/playtest_main/songs.txt $PK/songs_main2.txt
    [ -f $SP/test_n0.path ] || sys_ps env OUT=$SP SONGS=$PK/songs_main2.txt sh scripts/system.sh test 0
    [ -f $PK/answers.csv ] || python scripts/playtest_pack.py --single --split test \
        --from-run "$(cat $SP/test_n0.path)" --keys $(cat $PK/songs_main2.txt) --versions 2 \
        --tag 1209 --out $PK
    for v in 1 2; do
        echo "pack_v$v: $(ls $PK/pack_v$v/*.osz | wc -l) .osz"
        ls -l $PK/playtest_pack_v$v.zip
    done
    echo "songs listed: $(wc -l < $PK/songs_main2.txt); key rows: $(($(wc -l < $PK/answers.csv) - 1))"
    ;;
*)
    echo "phases: system judges table pack"; exit 2
    ;;
esac
