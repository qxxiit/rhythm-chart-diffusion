#!/bin/sh
# 11/30 evening (~4 h 30 min): ps-v2, the model with the song's structure and a reference chart
# (val_ce 0.06677 against ps-v1's 0.07295, -8.5%: run_1148), drawn. First what the user can
# play: a blind pack of the system drawn with ps-v1 against the same with ps-v2 (6 val songs, as
# run_1147's with another seed) and the songs in inputs/ drawn with ps-v2 and with ps-v1. Then
# ps-v2's system on the first 120 val songs with the judges of full-v4's and ps-v1's trunks, and
# ps-v1's two rows the sheet warned of (run_1148: songs with a fatal empty stretch 10.8% against
# the system's 5.8%, chords on the strongest sounds 0.885 against the human 0.774) with the
# passes behind them left out, on ps-v1's draw: no strong_chords (nc), no rest_bars (nr), neither
# (ncnr). Both models without the hold bias, sel_holds choosing, the passes as the system's.
# Why and the predictions: EXPERIMENTS 2026-11-30 (3). Writes under outputs/ only.
#   pack    (~10 min) outputs/ps2_try_1201/ps2_try_1201.zip (the key beside it, not in the zip)
#   songs   (~50 min) outputs/generated_system_ps2/, outputs/generated_system_ps1/
#   sys     (~1 h 30 min) ps-v2's system (outputs/sys_ps2)
#   passes  (~40 min) ps-v1's draw with the candidate passes (outputs/sys_ps1_nc, _nr, _ncnr)
#   judges  (~50 min) ps-v2's system by four judges
#   table   (~2 min) results_1149*.md
# All: for p in pack songs sys passes judges table; do sh experiments/runs/run_1149.sh $p; done
set -ex
PHASE=${1:-pack}
P4=outputs/full-v4/best.pt
P1=outputs/ps-v1/best.pt
P2=outputs/ps-v2/best.pt
D=outputs/run_1105
J=outputs/judge
O=outputs/ps2_try_1201
JUDGE="python scripts/judge.py --seed 1 --sr view --epochs 2 --eval-epochs --limit 120"
NR="--light 0.5 --light-alike --fill-holes 0.5"
[ -f $P2 ] || { echo "no $P2 (run_1148's train)"; exit 2; }

case $PHASE in
pack)
    [ -f $O/ps2_try_1201.zip ] && { echo "the pack is there"; exit 0; }
    mkdir -p $O
    [ -f $O/songs.txt ] || python scripts/playtest_pack.py --single --split val --songs 6 \
        --sr-range 1.5 4.5 --max-seconds 120 --max-hold-share 0.3 --seed 1201 \
        --list-songs $O/songs.txt
    for m in 1 2; do
        [ -f outputs/try_ps$m/val_n0.path ] || CKPT=outputs/ps-v$m/best.pt OUT=outputs/try_ps$m \
            SONGS=$O/songs.txt DRAWX="--hold-bias 0" sh scripts/system.sh val 0
    done
    python scripts/xy_pack.py --runs "$(cat outputs/try_ps1/val_n0.path)" \
        "$(cat outputs/try_ps2/val_n0.path)" --names ps-v1 ps-v2 --keys-file $O/songs.txt \
        --tag 1201 --seed 1201 --out $O
    ;;
songs)
    for m in 2 1; do
        G=outputs/generated_system_ps$m
        mkdir -p $G
        n=0
        for f in inputs/*.mp3; do
            stem=$(basename "$f" .mp3)
            ls "$G/$stem"/*.osz > /dev/null 2>&1 && continue
            n=$((n + 1))
            python scripts/generate_system.py --ckpt outputs/ps-v$m/best.pt --audio "$f" \
                --sr 1.3 2.0 3.0 4.0 --out "$G/$stem" > "$D/ps${m}_song_$n.log" 2>&1 &
            [ $((n % 3)) -eq 0 ] && wait
        done
        wait
        for i in $(seq 1 $n); do
            grep -E "timing guessed|warning|s=|Error|error" "$D/ps${m}_song_$i.log" || true
        done
        ls -l $G/*/*.osz || true
    done
    ;;
sys)
    [ -f outputs/sys_ps2/val_n120.path ] && { echo "ps-v2's system is there"; exit 0; }
    CKPT=$P2 OUT=outputs/sys_ps2 DRAWX="--hold-bias 0" sh scripts/system.sh val 120
    ;;
passes)
    draw=outputs/sys_ps1/val_n120_draw.path
    [ -f $draw ] || { echo "no $draw (run_1148)"; exit 2; }
    [ -f outputs/sys_ps1_nc/val_n120.path ] || CKPT=$P1 OUT=outputs/sys_ps1_nc \
        FROM="$(cat $draw)" CHORDS="--chord-cap 2" sh scripts/system.sh val 120
    [ -f outputs/sys_ps1_nr/val_n120.path ] || CKPT=$P1 OUT=outputs/sys_ps1_nr \
        FROM="$(cat $draw)" RESTS="$NR" sh scripts/system.sh val 120
    [ -f outputs/sys_ps1_ncnr/val_n120.path ] || CKPT=$P1 OUT=outputs/sys_ps1_ncnr \
        FROM="$(cat $draw)" CHORDS="--chord-cap 2" RESTS="$NR" sh scripts/system.sh val 120
    ;;
judges)
    f=outputs/sys_ps2/val_n120.path
    [ -f $f ] || { echo "no $f"; exit 2; }
    ps=$(cat $f)
    [ -f $J/s1_ps2/summary.json ] || $JUDGE --ckpt $P4 --ai $ps --name s1_ps2
    [ -f $J/p1_ps2/summary.json ] || $JUDGE --ckpt $P1 --ai $ps --name p1_ps2
    [ -f $J/s1_ps2_taps/summary.json ] || $JUDGE --ckpt $P4 --ai $ps --view taps --name s1_ps2_taps
    [ -f $J/p1_ps2_taps/summary.json ] || $JUDGE --ckpt $P1 --ai $ps --view taps --name p1_ps2_taps
    ;;
table)
    runs="$(cat $D/mbh.path)"; names="system"
    for m in ps1 ps2 ps1_nc ps1_nr ps1_ncnr; do
        f=outputs/sys_$m/val_n120.path
        [ -f $f ] && runs="$runs $(cat $f)" && names="$names $m"
    done
    python scripts/regress.py $runs --names $names --limit 120 --out $D/results_1149_sheet.md
    if [ -f outputs/sys_ps2/val_n120_draw.path ]; then                 # before the passes
        python scripts/regress.py "$(cat outputs/sys_ps1/val_n120_draw.path)" \
            "$(cat outputs/sys_ps2/val_n120_draw.path)" --names "ps1 draw" "ps2 draw" \
            --limit 120 --out $D/results_1149_draws.md
    fi
    for pair in "s1_ps1 s1_ps2 full4" "s1_ps1_taps s1_ps2_taps taps4" "p1_ps1 p1_ps2 full1" \
                "p1_ps1_taps p1_ps2_taps taps1"; do
        set -- $pair
        [ -f $J/$1/summary.json ] && [ -f $J/$2/summary.json ] \
            && python scripts/judge_table.py $J/$1 $J/$2 --out $D/results_1149_$3.md
    done
    ;;
*)
    echo "phases: pack songs sys passes judges table"; exit 2
    ;;
esac
