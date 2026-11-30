#!/bin/sh
# 11/30 night (~4 h 30 min): ps-v2 with its reference following the lane pass (sampler: ref_fill
# inside forward_lanes and refine_lanes; run_1149: its draw took a little of its reference's
# rhythm and none of its lanes, the lanes being drawn after the windows against a reference from
# before), and whether a target SR over what the music carries makes the every-beat, chord-heavy
# charts the user found on new songs. Both ps models without strong_chords from here (run_1149's
# nc) and without the hold bias. Why and the predictions: EXPERIMENTS 2026-11-30 (4).
#   pack    (~10 min) outputs/ps2b_try_1201: ps-v1 against ps-v2 as it draws now, the 6 songs of
#           ps2_try_1201 (that pack was drawn before the change: play this one)
#   so1     (~35 min) ps-v1's system on 40 val songs asked for the human chart's SR + 1
#   sys     (~1 h 30 min) ps-v2's system (outputs/sys_ps2b)
#   passes  (~15 min) the same without the copy passes (copy_bars, copy_sections): sys_ps2b_nocopy
#   judges  (~1 h 40 min) both by full-v4's and ps-v1's trunks, full and taps
#   refcheck (~3 min) does ps-v2 read its reference (validation CE with it at zero)
#   table   (~2 min) results_1151*.md
# All: for p in pack so1 sys passes judges table; do sh experiments/runs/run_1151.sh $p; done
set -ex
PHASE=${1:-pack}
P4=outputs/full-v4/best.pt
P1=outputs/ps-v1/best.pt
P2=outputs/ps-v2/best.pt
D=outputs/run_1105
J=outputs/judge
O=outputs/ps2b_try_1201
NC="--chord-cap 2"
NOCOPY="--carry-rhythm 0 --carry-keep --carry-holds 1 --alike 2 --alike-keep 4"
JUDGE="python scripts/judge.py --seed 1 --sr view --epochs 2 --eval-epochs --limit 120"

case $PHASE in
pack)
    [ -f $O/ps2b_try_1201.zip ] && { echo "the pack is there"; exit 0; }
    mkdir -p $O
    cp outputs/ps2_try_1201/songs.txt $O/songs_1201b.txt
    for m in 1 2; do
        [ -f outputs/try1201b_ps$m/val_n0.path ] || CKPT=outputs/ps-v$m/best.pt \
            OUT=outputs/try1201b_ps$m SONGS=$O/songs_1201b.txt DRAWX="--hold-bias 0" \
            CHORDS="$NC" sh scripts/system.sh val 0
    done
    python scripts/xy_pack.py --runs "$(cat outputs/try1201b_ps1/val_n0.path)" \
        "$(cat outputs/try1201b_ps2/val_n0.path)" --names ps-v1 ps-v2 \
        --keys-file $O/songs_1201b.txt --tag 1201b --seed 12012 --out $O
    ;;
so1)
    [ -f outputs/sys_ps1_so1/val_n40.path ] && { echo "SR + 1 is there"; exit 0; }
    f=outputs/sys_ps1_so1/val_n40_draw.path          # the passes take the SR itself
    if [ -f $f ]; then
        CKPT=$P1 OUT=outputs/sys_ps1_so1 FROM="$(cat $f)" CHORDS="$NC" sh scripts/system.sh val 40
    else
        CKPT=$P1 OUT=outputs/sys_ps1_so1 DRAWX="--hold-bias 0 --sr-offset 1" CHORDS="$NC" \
            sh scripts/system.sh val 40
    fi
    ;;
sys)
    [ -f outputs/sys_ps2b/val_n120.path ] && { echo "ps-v2's system is there"; exit 0; }
    f=outputs/sys_ps2b/val_n120_draw.path            # the draw's directory has run_1149's name:
    if [ -f $f ]; then                               # that one renamed _before0138, this merged
        CKPT=$P2 OUT=outputs/sys_ps2b FROM="$(cat $f)" CHORDS="$NC" sh scripts/system.sh val 120
    else
        CKPT=$P2 OUT=outputs/sys_ps2b DRAWX="--hold-bias 0" CHORDS="$NC" sh scripts/system.sh val 120
    fi
    ;;
passes)
    draw=outputs/sys_ps2b/val_n120_draw.path
    [ -f $draw ] || { echo "no $draw"; exit 2; }
    [ -f outputs/sys_ps2b_nocopy/val_n120.path ] || CKPT=$P2 OUT=outputs/sys_ps2b_nocopy \
        FROM="$(cat $draw)" CHORDS="$NC" REUSE="$NOCOPY" sh scripts/system.sh val 120
    ;;
judges)
    for m in ps2b ps2b_nocopy; do
        f=outputs/sys_$m/val_n120.path
        [ -f $f ] || continue
        r=$(cat $f)
        [ -f $J/p1_${m}_taps/summary.json ] || $JUDGE --ckpt $P1 --ai $r --view taps --name p1_${m}_taps
        [ -f $J/s1_${m}_taps/summary.json ] || $JUDGE --ckpt $P4 --ai $r --view taps --name s1_${m}_taps
        [ -f $J/p1_$m/summary.json ] || $JUDGE --ckpt $P1 --ai $r --name p1_$m
        [ -f $J/s1_$m/summary.json ] || $JUDGE --ckpt $P4 --ai $r --name s1_$m
    done
    ;;
refcheck)
    python scripts/ref_check.py --ckpt $P2 --out $D/results_1151_refcheck.md
    ;;
table)
    runs="$(cat $D/mbh.path)"; names="system"
    for m in ps1_nc ps2 ps2b ps2b_nocopy; do
        f=outputs/sys_$m/val_n120.path
        [ -f $f ] && runs="$runs $(cat $f)" && names="$names $m"
    done
    python scripts/regress.py $runs --names $names --limit 120 --out $D/results_1151_sheet.md
    [ -f outputs/sys_ps2b/val_n120_draw.path ] && python scripts/regress.py \
        "$(cat outputs/sys_ps2/val_n120_draw.path)" "$(cat outputs/sys_ps2b/val_n120_draw.path)" \
        --names "ps2 draw" "ps2b draw" --limit 120 --out $D/results_1151_draws.md
    [ -f outputs/sys_ps1_so1/val_n40.path ] && python scripts/regress.py \
        "$(cat outputs/sys_ps1/val_n120.path)" "$(cat outputs/sys_ps1_so1/val_n40.path)" \
        --names "ps1" "ps1 SR+1" --limit 40 --out $D/results_1151_so1.md
    for v in "" _taps; do
        for t in s1 p1; do
            set -- $J/${t}_ps1$v $J/${t}_ps2$v $J/${t}_ps2b$v $J/${t}_ps2b_nocopy$v
            ok=""
            for d in "$@"; do [ -f $d/summary.json ] && ok="$ok $d"; done
            [ -n "$ok" ] && python scripts/judge_table.py $ok --out $D/results_1151_${t}$v.md
        done
    done
    ;;
*)
    echo "phases: pack so1 sys passes refcheck judges table"; exit 2
    ;;
esac
