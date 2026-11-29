"""Generate charts for held-out songs and score them against the human charts (§4.11).

    python scripts/evaluate.py --ckpt outputs/<run>/best.pt --split val --n 50
    python scripts/evaluate.py --ckpt ... --mode independent --order confidence --steps 64
    python scripts/evaluate.py --ckpt ... --per-song --n 0 --order noisy --temperature 2
    python scripts/evaluate.py --ckpt ... --per-song --n 0 --lanes forward --refine 2
    python scripts/evaluate.py --ckpt ... --per-song --n 20 --steps 0     # the ceiling
    python scripts/evaluate.py --ckpt ... --per-song --n 0 --lanes forward --refine 2 --copy-bias 4
    python scripts/evaluate.py --ckpt outputs/full-v2/best.pt --per-song --n 0 --lanes forward \
        --refine 2 --style oracle                  # each chart's own genre and mapper
    python scripts/evaluate.py --ckpt ... --per-song --n 0 --copy-bias 0 \
        --from-charts outputs/full-v1/eval_val_songs_continue_random_T128_fwd_ref2t0.5
    python scripts/evaluate.py --ckpt outputs/full-v4/best.pt --per-song --n 0 --lanes forward \
        --refine 2 --stats oracle                  # each chart's own long-note/jack/trill rate
    python scripts/evaluate.py --ckpt outputs/full-v4/best.pt --per-song --n 0 --stats oracle \
        --from-charts outputs/full-v4/eval_... --rest 1     # leave the expected rests empty
    python scripts/evaluate.py --ckpt outputs/full-v4/best.pt --per-song --n 0 --stats oracle \
        --lane-guidance 2 --from-charts outputs/full-v4/eval_... --carry-rhythm 0 --ln-tidy 1

--per-song takes one chart per song (audio_key, a seeded random difficulty), so the
N rows are N different songs; without it the first N charts of the split are
scored, which are a handful of songs at several difficulties. --n 0 = all.
--seed picks the charts and seeds the sampler; --sample-seed reseeds only the
sampler, so the same charts are generated again with other random draws (a
replicate: how far two runs of one setting differ by chance).
summary.json also holds 95% bootstrap intervals over the rows (ci95_*) for the
main numbers. Compare runs song by song with scripts/compare_runs.py.

For each chart (see --per-song) with SR, tokens and mel, generate at the
human chart's SR with the song's real timing, then score:
    f1@20 / f1@50         onsets, same lane, greedy matching (metrics.onset_f1)
    f1@50_any_lane        lanes ignored
    violation_rate        grammar violations per position (0 for the constrained sampler)
    sr_gen, sr_error      local SR of the generated chart, |sr_gen - s| (s = API SR)
    sr_error_vs_local     |sr_gen - local SR of the human chart|: the same calculator on
                          both sides, in case rosu-pp and the API disagree (check_sr.py)
    density_ratio         generated onsets / human onsets
    rho_all/in/cross/far  structure (structure.py), human_rho_* for the human chart
    coverage, run_length, breaks_per_100, motion_pred
                          pattern clarity (patterns.py), human_* likewise; coverage_p1 /
                          _p2 / _p3plus split coverage into jacks, trills and longer motifs
                          (whether lane passes overdo one kind); move_stair / _trill /
                          _jack / _leap, chord_share: the kinds of lane motion
    hold_share, hold_beats, short_holds, quick_regrab
                          long notes (holds.py), human_* likewise
    grade, bpm            for splitting results by SR grade and tempo (§4.11-4)
    lone_chord, bar_rhythm_repeat, bar_lane_repeat
                          chords that cut single-note streams, and bars that repeat an
                          earlier bar's rhythm / also its lanes (patterns.py)
    passes, seconds       forward passes and wall time spent on the song (the cost)
    copied_bars           with --copy-bias: bars the copy pass replaced (sampler.copy_bars)
    changed_holds         with --refine-holds: onsets whose tap / long note changed
    ln_f1                 of the onsets both charts have, how well the generated chart's
                          long notes match the human chart's (holds.ln_agreement)
    loud_slope, light_bars
                          how density follows loudness, and the light bars (structure.dynamics)
    off_rhythm_quiet, off_rhythm_rest, empty_bar_fill
                          onset rows off the human rhythm in quiet / other bars, and the
                          human chart's empty bars that the generated chart fills
                          (structure.quiet_rhythm)
    rest_bars, ln_bars, steady_bars
                          bars without a note start, long-note bars, unbroken streams
                          (structure.bar_kinds), human_* likewise
    rhythm_rep1/2/4/8/16, lane_rep1
                          bars with the rhythm of the bar 1 .. 16 before, and of those 1
                          before, also its lanes (structure.phrase_repeats), human_* likewise
    tap_rep1, ln_rep1     rhythm_rep1 over the bars of taps / bars starting 2+ long notes
    copy_near/mid/far     bars whose nearest earlier copy (lanes too) is 1-2, 3-8, 9+ bars
                          back (structure.phrase_repeats), human_* likewise
    section_rhythm, section_copy
                          where the music of 4+ bars comes back 8+ bars later, the bars with
                          the rhythm / also the lanes they had there (structure.section_repeats),
                          human_* likewise
    alike_rhythm, alike_counts_off
                          of the pairs of bars that sound nearly the same, those with the same
                          rhythm / with note counts a quarter apart (structure.alike_repeats),
                          human_* likewise
    chord_over, fast_jacks, anchor_over, ln_short, release_close, run_over
                          the ranking criteria's 4K guidelines for the chart's grade (chords
                          over the cap, jacks within 1/4 beat, anchors too long, long notes
                          too short, releases too close, at the guidelines' 180 BPM; runs of
                          1/2 notes in Easy, 1/4 in Normal past 5, in the song's beats;
                          playability.guideline_checks), human_* likewise
    chord_strength        how much stronger the audio onsets under chords are than under
                          single notes (playability.chord_strength), human_* likewise
    ln_sections, ln_scattered
                          long notes in bars of long notes / among taps
                          (structure.ln_placement), human_* likewise
    carried_bars          with --carry-rhythm: bars that took an earlier bar's rhythm
    carried_ln_bars       with --carry-holds: of those, bars with long notes
    section_bars          with --copy-sections: bars of stretches that took the notes of where
                          their music was before (sampler.copy_sections)
    section_back          with --section-back: of those, earlier bars that took the notes of
                          the later stretch
    capped_rows           with --chord-cap: rows whose chords were cut to the guideline's cap
                          (sampler.guideline_cap)
    untangled             with --untangle: chord taps taken out of jacks within 1/6 beat, or
                          the grade's window (sampler.untangle_jacks)
    untangle_moved        with --untangle-move: of those, taps moved to a lane with no jack
    aligned_bars          with --alike: bars that took the rhythm of a bar that sounds like
                          them (sampler.align_alike)
    more_holds            with --hold-up: taps made long notes, up to the share asked
                          (sampler.refine_holds only_more)
    thinned_bars          with --light: bars thinned to one or two onset rows
                          (sampler.thin_bars)
    strong_moved          with --strong-chords: chord taps moved to a single note of the beat
                          on a stronger onset (sampler.strong_chords)
    tidied_holds          with --ln-tidy: long notes among taps made taps (sampler.tidy_holds)
    rest_bars_cleared     with --rest: bars the rest pass left empty (sampler.rest_bars)
    holes_filled          with --fill-holes: stream holes the pass filled (sampler.fill_holes)
    weak_onsets           onset rows on weak audio onsets (below the song's median onset
                          strength), human_* likewise
    genre, mapper_known   the song's genre (data/style.csv, if there) and, for a model with
                          style inputs, whether the chart's mapper is in its vocab
--from-charts DIR scores the charts an earlier run saved (charts.npz) instead of
sampling, after the passes asked for (sampler.post_song: --refine-holds, --carry-rhythm,
--strong-chords, --copy-sections, --copy-bias, --alike, --ln-tidy, --fill-holes, --rest,
--untangle, --chord-cap, in that order): minutes instead of hours. With
--lane-select-judge the lane passes (--lanes forward, --refine) first draw the lanes of the
saved charts again, --lane-select-k versions chosen by the judge (sampler.relane_song; the
saved charts must be a run's before its later passes; tag _lsel<k><name>); with --relane they
draw them again once, at --lane-temp / --forward-temp / --lane-guidance (tag _rl...), to try
lane settings without drawing the songs again. The first line names the run's directory
("run DIR", without _shardKofN: what scripts/merge_shards.py takes).

--reuse R: a run grown to more songs (--n) without drawing the ones it has again. R must have
this run's settings (its directory this run's name); its songs take R's charts and cost columns
as they are (neither drawn nor passed), the others are drawn as a run of all of them would
draw them (the seeds go by the song's place in the list), and the shards balance only the
songs drawn.
Use the same --per-song / --n / --seed as that run; the sampler options are ignored
(--lane-guidance and --lane-temp choose the carried bars' lanes), and passes / seconds
are those of the passes run here. Writes to
DIR_hr_rc<bias>[k][r][h<bias>]_sc<z>_cs<bias>[k][b][n]_cp<bias>[l<lag>]_al<bias>[k]_lt<beats>_fh<p>
_rb<n>_uj[m][g]_cc<sr> (the parts asked for),
then the stats tag and, with --carry-rhythm, _lg<weight>.
--style oracle (a model trained with --style) generates every chart with the genre
and mapper of the human chart it is scored against, --style none without labels;
--style-guidance W adds classifier-free guidance towards that style and / or the chart
stats (logits c + W (c - u), u without either; twice the passes).
--stats (a model trained with --chart-stats): oracle generates every chart with the
long-note share, jack and trill rate of the human chart it is scored against; sample
with those of a random train chart within 0.3 SR (data/chart_stats.csv; seeded by
--seed and the song, so every run picks the same); "ln=0.3,jack=0.05" with these for
every song (names left out get none); none (default) with none. Columns stat_<name>
hold the values asked for, stat_key the train chart they came from.
and the tokenizer's own ceiling: the same F1 for decode(encode(human)).
Writes <ckpt dir>/eval_<split>_<mode>_<order>_T<steps>/per_song.csv, summary.json and
charts.npz (the generated tokens by chart key, so new metrics need no new sampling).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.data import chartstats
from src.data.beat_grid import from_timing_points
from src.data.cache import read_manifest
from src.data.chart_parser import parse_osu
from src.data.mel import N_MELS, open_mel, store_for
from src.data.style import GENRES, encode, read_style
from src.data.tokenizer import HOLD_START, TAP, D, K, L, decode, make_metas
from src.evaluation.holds import hold_stats, ln_agreement
from src.evaluation.metrics import new_positions, onset_f1, violation_rate
from src.evaluation.patterns import summarize
from src.evaluation.playability import chord_strength, guideline_checks
from src.evaluation.sr import ROSU_VERSION, star_rating, star_rating_file
from src.evaluation.structure import (
    BAR,
    alike_repeats,
    bar_kinds,
    dynamics,
    ln_placement,
    phrase_repeats,
    quiet_rhythm,
    section_repeats,
    ssm_audio,
    structure_scores,
)
from src.models.diffusion import checkpoint_n_mels, load_denoiser, pick_device
from src.models.sampler import (
    LANE_PASSES,
    LOUD_SIDES,
    ORDERS,
    SCHEDULES,
    STATS,
    generate_song,
    onset_strength,
    post_song,
    relane_song,
    steps_name,
)
from src.models.select import WindowJudge, combined_scorer

GRADES = [("Easy", 0.0, 2.0), ("Normal", 2.0, 2.7), ("Hard", 2.7, 4.0),
          ("Insane", 4.0, 5.3), ("Expert", 5.3, 6.5), ("Expert+", 6.5, float("inf"))]
PATTERN_KEYS = ("coverage", "coverage_chance", "coverage_p1", "coverage_p2", "coverage_p3plus",
                "run_length", "breaks_per_100", "motion_pred",
                "move_stair", "move_trill", "move_jack", "move_leap", "chord_share",
                "lone_chord", "bar_rhythm_repeat", "bar_lane_repeat")


def weak_onsets(tokens: np.ndarray, strength: np.ndarray, n_cells: int) -> float:
    """Of the chart's onset rows, the share whose audio onset strength (sampler.onset_strength)
    is below the song's median: humans start more notes there the harder the chart."""
    rows = np.isin(np.asarray(tokens).reshape(-1, K)[:n_cells], (TAP, HOLD_START)).any(axis=1)
    if not rows.any():
        return float("nan")
    return float(np.mean(strength[:n_cells][rows] < np.median(strength[:n_cells])))


def shard_of(rows: list[dict], cache: Path, n: int, sr_min: float | None = None,
             skip: frozenset = frozenset()) -> list[int]:
    """Each song's shard for --shard K/N: the longest song first, each to the shard with the
    fewest rows so far (a song's time goes with its length; 11-08, shards by index ended 15
    minutes apart), ties by index; a song --sr-min leaves out, or one in `skip` (--reuse), weighs
    nothing. Every process finds the same from the cache, and the seeds stay the full run's."""
    sizes = []
    for r in rows:
        if (sr_min is not None and float(r["sr"]) < sr_min) or r["key"] in skip:
            sizes.append(0)
            continue
        with np.load(cache / "tokens" / f"{r['key']}.npz") as z:
            sizes.append(int(z["n_cells"]))
    load, out = [0] * n, [0] * len(rows)
    for i in sorted(range(len(rows)), key=lambda i: (-sizes[i], i)):
        k = min(range(n), key=lambda s: (load[s], s))
        out[i] = k
        load[k] += sizes[i]
    return out


def row_times(timing_points, cell_offset: int, n_cells: int) -> np.ndarray:
    """[n_cells] ms of each token row (row r is BeatGrid cell r - cell_offset)."""
    return from_timing_points(timing_points).time_from_cell(np.arange(n_cells) - cell_offset, D)


def onset_times(tokens: np.ndarray, times: np.ndarray) -> np.ndarray:
    """ms of the chart's onset rows (tap or long-note start), times being [n_cells] row times."""
    rows = np.isin(np.asarray(tokens).reshape(-1, K)[:len(times)], (TAP, HOLD_START)).any(axis=1)
    return times[rows]


def set_onset_times(keys, cache: Path) -> np.ndarray:
    """Onset times (ms) of the given charts, each on its own grid (a mapset's other charts:
    same audio, the times comparable even where their timing points differ)."""
    out = []
    for k in keys:
        zo = np.load(cache / "tokens" / f"{k}.npz")
        tps = [(float(t), float(bl)) for t, bl in zo["timing_points"]]
        out.append(onset_times(zo["tokens"], row_times(tps, int(zo["cell_offset"]),
                                                       int(zo["n_cells"]))))
    return np.concatenate(out) if out else np.zeros(0)


def structure_and_patterns(gen_tokens, human_tokens, mel, n_cells: int, far_k: int,
                           times: np.ndarray | None = None, grade: str | None = None) -> dict:
    """The structure, pattern, long-note and playability columns of one song, the generated
    chart's and (human_*) the human chart's; the guideline checks need the rows' times and
    the chart's grade."""
    row = {}
    strength = onset_strength(mel, n_cells)
    s_audio = ssm_audio(mel, n_cells // BAR) if n_cells // BAR >= 2 else np.ones((1, 1))
    for who, tokens in (("", gen_tokens), ("human_", human_tokens)):
        flat = tokens.reshape(-1, tokens.shape[-1])[:n_cells]
        s = structure_scores(flat, mel, n_cells, far_k=far_k)
        row.update({f"{who}rho_{k}": s[f"rho_{k}"] for k in ("all", "in", "cross", "far")})
        p = summarize(flat, chance_seeds=3)
        row.update({f"{who}{k}": p[k] for k in PATTERN_KEYS})
        row.update({f"{who}{k}": v for k, v in hold_stats(flat).items()})
        row.update({f"{who}{k}": v for k, v in dynamics(flat, mel, n_cells).items()})
        row.update({f"{who}{k}": v for k, v in bar_kinds(flat, n_cells).items()})
        row.update({f"{who}{k}": v for k, v in phrase_repeats(flat, n_cells).items()})
        row.update({f"{who}{k}": v for k, v in section_repeats(flat, s_audio, n_cells).items()})
        row.update({f"{who}{k}": v for k, v in alike_repeats(flat, s_audio, n_cells).items()})
        if times is not None and grade is not None:
            row.update({f"{who}{k}": v for k, v in guideline_checks(flat, times, grade).items()})
        row[f"{who}chord_strength"] = chord_strength(flat, strength)
        row.update({f"{who}{k}": v for k, v in ln_placement(flat, n_cells).items()})
        row[f"{who}weak_onsets"] = weak_onsets(flat, strength, n_cells)
    row.update(ln_agreement(gen_tokens.reshape(-1, gen_tokens.shape[-1])[:n_cells],
                            human_tokens.reshape(-1, human_tokens.shape[-1])[:n_cells]))
    row.update(quiet_rhythm(gen_tokens, human_tokens, mel, n_cells))
    return row


def score(gen, ref, back, tokens, sr: float, sr_gen: float, sr_human: float) -> dict:
    row = {}
    for tol in (20, 50):
        row[f"f1@{tol}"] = onset_f1(gen, ref, tol)["f1"]
    row["f1@50_any_lane"] = onset_f1(gen, ref, 50, lanes=False)["f1"]
    p = onset_f1(gen, ref, 50)
    row["precision@50"], row["recall@50"] = p["precision"], p["recall"]
    row["ceiling_f1@20"] = onset_f1(back, ref, 20)["f1"]
    row["violation_rate"] = violation_rate(tokens)
    row["sr_target"], row["sr_gen"], row["sr_human_local"] = sr, sr_gen, sr_human
    row["sr_error"] = abs(sr_gen - sr)
    row["sr_error_vs_local"] = abs(sr_gen - sr_human)
    row["density_ratio"] = len(gen.notes) / max(len(ref.notes), 1)
    return row


NOT_NUMERIC = ("key", "path", "grade", "genre", "mapper_known", "stat_key", "_index")
CI_KEYS = ("f1@20", "f1@50", "f1@50_any_lane", "precision@50", "recall@50", "density_ratio",
           "motion_pred", "hold_share",
           "sr_error", "rho_all", "rho_in", "coverage", "new_onsets")


def pick_per_song(rows: list[dict], seed: int) -> list[dict]:
    """One chart per audio_key, a seeded random difficulty, in manifest order of songs."""
    by_song: dict[str, list[dict]] = {}
    for r in rows:
        by_song.setdefault(r["audio_key"], []).append(r)
    rng = np.random.default_rng(seed)
    return [charts[int(rng.integers(len(charts)))] for charts in by_song.values()]


def nan_mean(values) -> float:
    """Mean of the values that are not NaN, to 4 places; NaN (without a warning) if none."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    return round(float(v.mean()), 4) if len(v) else float("nan")


def bootstrap_ci(values, n: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile interval of the mean, resampling rows (NaN rows left out)."""
    v = np.asarray([x for x in values if x == x], dtype=np.float64)
    if len(v) < 2:
        return [float("nan"), float("nan")]
    means = np.random.default_rng(seed).choice(v, size=(n, len(v))).mean(axis=1)
    return [round(float(q), 4) for q in np.percentile(means, [2.5, 97.5])]


def make_parser() -> argparse.ArgumentParser:
    """evaluate.py's options (scripts/generate_system.py reads the system's from it too)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=50, help="charts (songs with --per-song); 0 = all")
    ap.add_argument("--per-song", action="store_true", help="one chart per song")
    ap.add_argument("--steps", type=int, default=128,   # DECISIONS 2026-09-29
                    help="forward passes per window; 0 = one cell per pass (the ceiling of "
                         "parallel sampling, about 10x the passes of 128)")
    ap.add_argument("--order", choices=list(ORDERS), default="random")
    ap.add_argument("--schedule", choices=list(SCHEDULES), default="linear",
                    help="cells opened per step (sampler.open_share): linear 1/t; "
                         "cosine few while little is in view, more later")
    ap.add_argument("--spread", action="store_true",
                    help="cells opened together come from different beats (block: rows)")
    ap.add_argument("--temperature", type=float, default=1.0, help="--order noisy")
    ap.add_argument("--refine", type=int, default=0,
                    help="sweeps of lane refinement after sampling (sampler.refine_lanes)")
    ap.add_argument("--lanes", choices=list(LANE_PASSES), default="sampled",
                    help="forward: after sampling, choose every row's lanes again left to "
                         "right with the rhythm known (sampler.forward_lanes), before --refine")
    ap.add_argument("--lane-temp", type=float, default=0.5,
                    help="--lanes forward / --refine: temperature of the lane choice "
                         "(0 = most likely lanes)")
    ap.add_argument("--hold-bias", type=float, default=0.0,
                    help="log-scale bias on starting long notes; -1 roughly a third as many "
                         "start, -inf none (sampler.sample_window)")
    ap.add_argument("--forward-temp", type=float, default=None,
                    help="--lanes forward: its own lane temperature (default: --lane-temp)")
    ap.add_argument("--jack-bias", type=float, default=0.0,
                    help="lane passes: log-score bonus for repeating the previous onset's lanes")
    ap.add_argument("--copy-bias", type=float, default=None,
                    help="after the lane passes, copy earlier bars with similar audio when the "
                         "model scores the copy within this many nats of the bar "
                         "(sampler.copy_bars); default: no copies")
    ap.add_argument("--copy-min-lag", type=int, default=1,
                    help="--copy-bias: copy only bars at least this many bars back (tag "
                         "_cp<bias>l<N>; 1 = any earlier bar)")
    ap.add_argument("--empty-bias", type=float, default=0.0,
                    help="log-scale bias on EMPTY while sampling: > 0 fewer notes, < 0 more")
    ap.add_argument("--loud-bias", type=float, default=0.0,
                    help="EMPTY bias of -X times each bar's loudness z-score while sampling: "
                         "fewer notes in quiet bars (sampler.loudness_bias)")
    ap.add_argument("--onset-bias", type=float, default=0.0,
                    help="log penalty of up to X on starting a note on the rows where the "
                         "audio's onset strength is below the song's median, while sampling "
                         "(sampler.onset_gate; tag _og)")
    ap.add_argument("--loud-side", choices=list(LOUD_SIDES), default="quiet",
                    help="--loud-bias: quiet bars only (default), or both: also more notes in "
                         "loud bars (the 10-04 runs, tag _lb; quiet is _lbq)")
    ap.add_argument("--refine-holds", action="store_true",
                    help="after the lane passes, decide tap or long note and the release "
                         "again with the whole chart in view (sampler.refine_holds)")
    ap.add_argument("--hold-share", default=None,
                    help="with --refine-holds: this share of the onsets become long notes, or "
                         "'oracle' for the human chart's share")
    ap.add_argument("--hold-up", action="store_true",
                    help="--hold-share: the long notes there stay and only taps become long "
                         "notes, up to the share (sampler.refine_holds only_more; tag _hu "
                         "instead of _hr)")
    ap.add_argument("--min-hold", type=int, default=None,
                    help="long notes shorter than this many cells (1/12 beat) become taps; "
                         "0 = keep; default by SR (sampler.HOLD_RULES)")
    ap.add_argument("--release-temp", type=float, default=None,
                    help="--refine-holds / --hold-share: temperature of the releases' choice "
                         "(default 0.5, as before; 0: the likeliest); tag rt<x> after the "
                         "long notes' tag")
    ap.add_argument("--release-gap", type=int, default=None,
                    help="empty cells required between a release and the next onset in its lane; "
                         "0 = keep; default by SR (sampler.HOLD_RULES)")
    ap.add_argument("--onset-taper", default=None,
                    help="LO,HI,FLOOR: the onset gate at full strength up to SR LO, falling to "
                         "FLOOR at HI and above (sampler.taper_factor, EXPERIMENTS 2026-10-08)")
    ap.add_argument("--fill-holes", type=float, default=None,
                    help="fill the rows where an even stream misses one note when the model, "
                         "with the row masked, starts a note there with at least this "
                         "probability (sampler.fill_holes); also on --from-charts")
    ap.add_argument("--carry-rhythm", type=float, default=None,
                    help="after the lane passes, a bar takes the rhythm of the bar 1, 2, 4 or 8 "
                         "before when the model, with the bar masked, scores it within this many "
                         "nats of its own; its lanes chosen again (sampler.carry_rhythm, tag _rc); "
                         "also on --from-charts")
    ap.add_argument("--carry-keep", action="store_true",
                    help="--carry-rhythm: no source with fewer notes than the bar (tag k)")
    ap.add_argument("--carry-rows", action="store_true",
                    help="--carry-rhythm: no source with fewer onset rows than the bar (tag r)")
    ap.add_argument("--carry-holds", type=float, default=None,
                    help="--carry-rhythm: bars that start long notes too, at this bias, their "
                         "lanes permuted as a whole (tag h<bias>)")
    ap.add_argument("--copy-sections", type=float, default=None,
                    help="after the carry, a stretch of 4+ bars whose music comes back from 8+ "
                         "bars before takes the notes it had there, as a whole, when the model "
                         "scores their rhythm within this many nats a bar of its own "
                         "(sampler.copy_sections, tag _cs); also on --from-charts")
    ap.add_argument("--section-keep", action="store_true",
                    help="--copy-sections: not from a stretch with fewer notes (tag k)")
    ap.add_argument("--section-back", action="store_true",
                    help="--copy-sections: either way, the stretch with fewer notes taking the "
                         "other's (tag b; implies --section-keep)")
    ap.add_argument("--section-lanes", action="store_true",
                    help="--copy-sections: the bars of taps of a stretch taken get new lanes, "
                         "the rhythm kept, as the carry's (tag n)")
    ap.add_argument("--untangle", action="store_true",
                    help="near the end, a chord's tap that takes its lane again within 1/6 beat "
                         "(at 180 BPM) of a note there goes (sampler.untangle_jacks, tag _uj); "
                         "also on --from-charts")
    ap.add_argument("--alike", type=float, default=None,
                    help="after the copies, a bar that sounds like others (audio cosine 0.8+) but "
                         "shares the rhythm of none takes the rhythm of one of them near their "
                         "median note count when the model scores it within this many nats "
                         "(sampler.align_alike, tag _al); also on --from-charts")
    ap.add_argument("--alike-keep", type=float, nargs="?", const=0.0, default=None,
                    help="--alike: not from a bar with fewer notes, in the charts at this SR "
                         "or more (alone: in all; tag k, k<SR>)")
    ap.add_argument("--strong-chords", type=float, default=None,
                    help="after the carry, a chord gives a tap to a single note of its beat on "
                         "an onset this many z stronger (sampler.strong_chords, tag _sc); also "
                         "on --from-charts")
    ap.add_argument("--untangle-move", action="store_true",
                    help="--untangle: the tap moves to a lane of its row where it makes no jack, "
                         "if there is one (tag m)")
    ap.add_argument("--untangle-grades", action="store_true",
                    help="--untangle: within the grade's window instead, 1/4 beat to Hard, 1/6 in "
                         "Insane, none from Expert up (sampler.untangle_window, tag g)")
    ap.add_argument("--untangle-wide", action="store_true",
                    help="--untangle-grades: 1/4 beat in Insane too and 1/6 in Expert, the taps "
                         "there moved only (sampler.UNTANGLE_WIDE, tag w)")
    ap.add_argument("--untangle-insane", action="store_true",
                    help="--untangle-grades: 1/4 beat in Insane too, the taps there moved only "
                         "(sampler.UNTANGLE_INSANE, tag i)")
    ap.add_argument("--chord-cap", type=float, default=None,
                    help="last, in charts under this SR (2: Easy; 4: Easy to Hard) rows over the "
                         "ranking criteria's chord cap keep the taps the model likes most "
                         "(sampler.guideline_cap, tag _cc<sr>); also on --from-charts")
    ap.add_argument("--ln-tidy", type=float, default=None,
                    help="in bars of taps, long notes shorter than this many beats become taps "
                         "(sampler.tidy_holds, tag _lt); also on --from-charts")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="only shard K of N, the songs shared out by length (shard_of), so N "
                         "processes share the GPU and end together (the seeds stay the full "
                         "run's, so the charts match it); the directory gets _shardKofN, and "
                         "scripts/merge_shards.py makes the run")
    ap.add_argument("--keys-file", type=Path, default=None,
                    help="only these charts (keys, one per line or space-separated; e.g. "
                         "playtest_pack.py --list-songs); tag _k<file name>")
    ap.add_argument("--sr-min", type=float, default=None,
                    help="only the charts at this SR or above (the seeds stay those of the "
                         "full run, so the charts match it)")
    ap.add_argument("--rest", type=float, default=None,
                    help="rest_bars last: leave empty the bars where the model, with the bar "
                         "masked, expects fewer note starts than this (EXPERIMENTS 2026-10-07 "
                         "night); also on --from-charts")
    ap.add_argument("--rest-max-run", type=float, default=None,
                    help="--rest never leaves a stretch with nothing at all of this many beats "
                         "or more around a bar it clears (sampler.rest_bars max_run); "
                         "--from-charts only")
    ap.add_argument("--dense-taps", type=float, default=None,
                    help="after tidy_holds, in songs whose --hold-share target is under this, "
                         "long notes of half a beat or less where the chart has 4+ onsets a "
                         "beat become taps (sampler.dense_taps); --from-charts only (tag dt<x>)")
    ap.add_argument("--dense-repeats", action="store_true",
                    help="--dense-taps: only the short long notes next to another in their lane "
                         "within a beat (sampler.dense_taps repeats; tag dt<x>r)")
    ap.add_argument("--chord-share", default=None,
                    help="last of the passes on saved charts: the share of onset rows with 2+ "
                         "notes brought to this (oracle: the human chart's) when off by more "
                         "than 0.05, the weakest chords thinned or the strongest single notes "
                         "given a mirrored tap (sampler.chord_share_to; tag ch<x>)")
    ap.add_argument("--chord-share-step", type=float, default=1.0,
                    help="--chord-share: only this part of the way to the target (tag s<x>)")
    ap.add_argument("--chord-share-temp", type=float, default=None,
                    help="--chord-share: the rows taken in an order drawn by their weight at "
                         "this temperature rather than strictly by it (tag t<x>)")
    ap.add_argument("--mirror-bars", action="store_true",
                    help="after the copies, bars that repeat the rhythm of the bar 1, 2 or 4 "
                         "before made its mirror as often as the human charts do it "
                         "(sampler.mirror_bars; --from-charts only; tag mb)")
    ap.add_argument("--mirror-shares", default=None, metavar="S1,S2,S4",
                    help="--mirror-bars: the shares to bring the mirrors up to at lags 1, 2 and "
                         "4 bars (sampler.MIRROR_SHARE by default; tag after mb)")
    ap.add_argument("--repeat-bars", action="store_true",
                    help="before the mirrors, bars that repeat the rhythm of the bar 4 before "
                         "made the same bar again as often as the human charts do it "
                         "(sampler.mirror_bars with flip off, REPEAT_SHARE; --from-charts only; "
                         "tag rp)")
    ap.add_argument("--hold-down", action="store_true",
                    help="after it, long notes over the --hold-share target become taps, those "
                         "released on no other lane's onset and the shortest first "
                         "(sampler.hold_down; tag hd)")
    ap.add_argument("--snap-releases", type=int, default=None, metavar="CELLS",
                    help="last, a release where no other lane has an onset moves to the "
                         "nearest row within CELLS that has one (sampler.snap_releases; tag sn<n>)")
    ap.add_argument("--answer", type=float, default=None,
                    help="answer_beats after align_alike: every beat offered the rhythm of the "
                         "one before it, taken when its score + this bias (nats a beat) "
                         "reaches its own; --from-charts only")
    ap.add_argument("--answer-unit", type=int, default=1, help="--answer: beats a unit")
    ap.add_argument("--answer-lanes", choices=("draw", "copy"), default="draw",
                    help="--answer: the lanes drawn again by the model (refine_rows at "
                         "--lane-temp) or copied as they were or mirrored")
    ap.add_argument("--light", type=float, default=None,
                    help="after rest_bars, in charts under SR 2.7 a bar the model, with the bar "
                         "masked, expects to hold one or two onset rows with more than this "
                         "chance keeps its likeliest one or two (sampler.thin_bars, tag _li); "
                         "also on --from-charts")
    ap.add_argument("--recheck", type=float, default=None,
                    help="after the light bars, every row without a long-note start is asked "
                         "again with its free cells MASK and the chart around it; a row with "
                         "taps below this chance of starting a note loses them "
                         "(sampler.recheck_notes)")
    ap.add_argument("--recheck-add", type=float, default=None,
                    help="--recheck: an empty row above this chance gets a tap")
    ap.add_argument("--light-alike", action="store_true",
                    help="--light: the bars that had a thinned bar's rhythm and sound like it "
                         "are thinned alike (tag a)")
    ap.add_argument("--sr-offset", type=float, default=0.0,
                    help="sample at the target SR + this (the onset gate leaves the charts "
                         "0.14 SR under the target, EXPERIMENTS 2026-10-07); scored against "
                         "the target")
    ap.add_argument("--mode", choices=["continue", "independent"], default="continue")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=None,
                    help="sampler seed only (default: --seed); the charts stay those of --seed")
    ap.add_argument("--select-judge", type=Path, nargs="+", default=None,
                    help="judge.py --save-models runs: every window is drawn --select-k times "
                         "and the draw the song's held-out fold judge finds most human is kept "
                         "(src/models/select.py; tag _sel<k><name>); with several, their scores "
                         "each over its gap, summed (combined_scorer; tag _sel<k><a>+<b>)")
    ap.add_argument("--select-k", type=int, default=4, help="draws a window (--select-judge)")
    ap.add_argument("--select-draws", type=int, default=2,
                    help="random lane draws the rhythm view's judge averages over")
    ap.add_argument("--lane-select-judge", type=Path, default=None,
                    help="a judge.py --save-models run (full view): the lane passes draw "
                         "--lane-select-k versions of the lanes and every span keeps the one "
                         "the song's held-out fold judge finds most human, the seams drawn "
                         "again (sampler.choose_lanes; tag _lsel<k><name>); with --from-charts "
                         "on the saved charts' rhythm and holds")
    ap.add_argument("--lane-select-k", type=int, default=4,
                    help="versions of the lanes (--lane-select-judge)")
    ap.add_argument("--reuse", type=Path, default=None,
                    help="a run of these settings (its directory this run's name) whose songs keep "
                         "its charts as they are: a run grown to more songs without drawing those "
                         "again")
    ap.add_argument("--lane-inner-temp", type=float, default=None,
                    help="--relane: the onset rows after the first of each --lane-unit at this "
                         "lane temperature, the first at --lane-temp / --forward-temp "
                         "(sampler.unit_temperature; tag i<x>u<cells>)")
    ap.add_argument("--lane-unit", type=int, default=D,
                    help="--lane-inner-temp: cells a unit (12 = a beat)")
    ap.add_argument("--relane", action="store_true",
                    help="--from-charts: the lane passes (--lanes forward, --refine) draw the "
                         "saved charts' lanes again at --lane-temp, --forward-temp and "
                         "--lane-guidance before the other passes (sampler.relane_song; tag "
                         "_rl...)")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--fake-mel", action="store_true", help="the plumbing-only mel (train.py --fake-mel)")
    ap.add_argument("--far-k", type=int, default=8,
                    help="bar distance for rho_far; fix it from scripts/human_baselines.py")
    ap.add_argument("--style", choices=["none", "oracle"], default="none",
                    help="oracle: generate with the human chart's genre and mapper (a model "
                         "trained with --style); none: without labels")
    ap.add_argument("--style-csv", type=Path, default=Path("data/style.csv"),
                    help="genre and mapper per chart (scripts/build_style.py)")
    ap.add_argument("--style-guidance", type=float, default=0.0,
                    help="--style oracle: classifier-free guidance weight (0 = none)")
    ap.add_argument("--lane-guidance", type=float, default=None,
                    help="the lane passes' own guidance weight towards the style / chart stats "
                         "(default: --style-guidance); long notes are decided before them")
    ap.add_argument("--stats", default="none",
                    help="chart stats for a model trained with --chart-stats: none, oracle, "
                         "sample, or values like ln=0.3,jack=0.05,trill=0.15; oracle,NAME=V,... "
                         "the human chart's with those set")
    ap.add_argument("--stats-csv", type=Path, default=Path("data/chart_stats.csv"),
                    help="--stats sample: the charts to draw from (build_chart_stats.py)")
    ap.add_argument("--from-charts", type=Path, default=None,
                    help="score the charts.npz of this earlier run (after --copy-bias, if "
                         "given) instead of sampling")
    ap.add_argument("--device", default="auto")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = make_parser()
    a = ap.parse_args(argv)

    store = open_mel(a.cache, fake=a.fake_mel, **store_for(checkpoint_n_mels(a.ckpt)))
    rows = [r for r in read_manifest(a.manifest) if r["split"] == a.split and r["sr"]
            and r.get("drop", "") == ""
            and (a.cache / "tokens" / f"{r['key']}.npz").exists()
            and store.has(r["key"])]
    by_set: dict[str, list[str]] = {}                    # the other charts of each mapset
    for m in read_manifest(a.manifest):
        if (a.cache / "tokens" / f"{m['key']}.npz").exists():
            by_set.setdefault(m["set_id"], []).append(m["key"])
    if a.keys_file is not None:                  # these charts only (a playtest's songs)
        wanted = {k.strip() for k in a.keys_file.read_text().split() if k.strip()}
        found = {r["key"] for r in rows if r["key"] in wanted}
        if found != wanted:
            print(f"{a.keys_file}: {len(wanted - found)} of {len(wanted)} keys not {a.split} charts "
                  f"with SR, tokens and mel: {sorted(wanted - found)[:5]}", file=sys.stderr)
            return 2
        rows = [r for r in rows if r["key"] in wanted]
    if a.per_song:
        rows = pick_per_song(rows, a.seed)
    if a.n:
        rows = rows[:a.n]
    if not rows:
        print(f"no {a.split} songs with SR, tokens and mel", file=sys.stderr)
        return 2
    model = load_denoiser(a.ckpt, pick_device(a.device))
    selectors = []
    if a.select_judge is not None:
        if a.from_charts is not None:
            print("--select-judge chooses while drawing: not with --from-charts", file=sys.stderr)
            return 2
        selectors = [WindowJudge(p, next(model.parameters()).device) for p in a.select_judge]
    lane_selector = None
    if a.lane_inner_temp is not None and (not a.relane or a.lane_select_judge is not None):
        print("--lane-inner-temp is a --relane setting (no --lane-select-judge): give "
              "--from-charts R --relane",
              file=sys.stderr)
        return 2
    if a.lane_unit < 1:
        print("--lane-unit is 1 or more cells", file=sys.stderr)
        return 2
    if a.relane and a.from_charts is None:
        print("--relane draws a saved run's lanes again: give --from-charts", file=sys.stderr)
        return 2
    if (a.lane_select_judge is not None or a.relane) and a.lanes != "forward" and not a.refine:
        print("--lane-select-judge and --relane run the lane passes: give --lanes forward "
              "and / or --refine", file=sys.stderr)
        return 2
    if a.lane_select_judge is not None:
        lane_selector = WindowJudge(a.lane_select_judge, next(model.parameters()).device)
    labels = read_style(a.style_csv) if a.style_csv.exists() else {}
    vocab = getattr(model, "style", None)
    if a.style == "oracle" and (vocab is None or not labels):
        print("--style oracle needs a model trained with --style and --style-csv",
              file=sys.stderr)
        return 2
    if (a.style_guidance or a.lane_guidance) and a.style == "none" and a.stats == "none":
        print("--style-guidance guides towards a style or chart stats: use it with --style "
              "oracle or --stats", file=sys.stderr)
        return 2
    spec = getattr(model, "chart_stats", None)
    fixed_stats, table = None, None
    if a.stats != "none":
        if spec is None:
            print("--stats needs a model trained with --chart-stats", file=sys.stderr)
            return 2
        if a.stats == "sample":
            if not a.stats_csv.exists():
                print(f"--stats sample: no {a.stats_csv} (scripts/build_chart_stats.py)",
                      file=sys.stderr)
                return 2
            table = chartstats.read_stats(a.stats_csv)
        elif a.stats != "oracle":
            try:
                fixed_stats = chartstats.parse(a.stats.removeprefix("oracle,"))
            except ValueError as e:
                print(e, file=sys.stderr)
                return 2
    stats_tag = "" if a.stats == "none" else "_st-" + "".join(
        ch for ch in a.stats.replace("=", "").replace(",", "") if ch.isalnum() or ch in ".-")
    order = a.order if a.order != "noisy" else f"noisy{a.temperature:g}"
    tag = f"{a.split}{'_songs' if a.per_song else ''}_{a.mode}_{order}_T{steps_name(a.steps)}"
    if a.spread:
        tag += "_spread"
    if a.schedule != "linear":
        tag += f"_{a.schedule}"
    fwd_temp = a.lane_temp if a.forward_temp is None else a.forward_temp
    if a.lanes == "forward":
        tag += "_fwd" + ("" if a.refine and fwd_temp == a.lane_temp else f"t{fwd_temp:g}")
    if a.refine:
        tag += f"_ref{a.refine}t{a.lane_temp:g}"
    if a.hold_bias:
        tag += f"_hb{a.hold_bias:g}"
    if a.empty_bias:
        tag += f"_eb{a.empty_bias:g}"
    if a.jack_bias:
        tag += f"_jb{a.jack_bias:g}"
    if a.loud_bias:
        tag += f"_lb{'q' if a.loud_side == 'quiet' else ''}{a.loud_bias:g}"
    taper = None
    if a.onset_taper is not None:
        try:
            taper = tuple(float(v) for v in a.onset_taper.split(","))
            assert len(taper) == 3 and taper[0] < taper[1] and 0 <= taper[2] <= 1
        except (ValueError, AssertionError):
            print("--onset-taper LO,HI,FLOOR with LO < HI and 0 <= FLOOR <= 1", file=sys.stderr)
            return 2
    if a.onset_bias:
        tag += f"_og{a.onset_bias:g}"           # 10-06 night's _ob runs: the EMPTY-bias form
        if taper is not None:
            tag += "_ot" + "-".join(f"{v:g}" for v in taper)
    if a.hold_up and a.hold_share is None:
        print("--hold-up needs --hold-share", file=sys.stderr)
        return 2
    hold_tag = "" if not (a.refine_holds or a.hold_share is not None) else (
        "_hu" if a.hold_up else "_hr") + (f"-{a.hold_share}" if a.hold_share is not None else "")
    if a.release_temp is not None:
        if not hold_tag:
            print("--release-temp is refine_holds': give --refine-holds or --hold-share",
                  file=sys.stderr)
            return 2
        hold_tag += f"rt{a.release_temp:g}"
    tag += hold_tag
    carry_tag = "" if a.carry_rhythm is None else f"_rc{a.carry_rhythm:g}" + (
        "k" if a.carry_keep else "") + ("r" if a.carry_rows else "") + (
        f"h{a.carry_holds:g}" if a.carry_holds is not None else "")
    tag += carry_tag
    strong_tag = "" if a.strong_chords is None else f"_sc{a.strong_chords:g}"
    tag += strong_tag
    section_tag = "" if a.copy_sections is None else f"_cs{a.copy_sections:g}" + (
        "k" if a.section_keep else "") + ("b" if a.section_back else "") + (
        "n" if a.section_lanes else "")
    tag += section_tag
    alike_tag = "" if a.alike is None else f"_al{a.alike:g}" + (
        "" if a.alike_keep is None else "k" + (f"{a.alike_keep:g}" if a.alike_keep else ""))
    end_tag = ("_uj" + ("m" if a.untangle_move else "") + ("g" if a.untangle_grades else "")
               + ("w" if a.untangle_wide else "") + ("i" if a.untangle_insane else "")
               if a.untangle else "") + (
        f"_cc{a.chord_cap:g}" if a.chord_cap is not None else "")
    if a.copy_bias is not None:
        tag += f"_cp{a.copy_bias:g}" + (f"l{a.copy_min_lag}" if a.copy_min_lag > 1 else "")
    tag += alike_tag
    if a.ln_tidy is not None:
        tag += f"_lt{a.ln_tidy:g}"
    if a.fill_holes is not None:
        tag += f"_fh{a.fill_holes:g}"
    if a.rest is not None:
        tag += f"_rb{a.rest:g}"
    light_tag = "" if a.light is None else f"_li{a.light:g}" + ("a" if a.light_alike else "")
    answer_tag = "" if a.answer is None else \
        f"_ab{a.answer:g}u{a.answer_unit}{a.answer_lanes[0]}"
    if (a.answer is not None or a.rest_max_run is not None) and a.from_charts is None:
        print("--answer and --rest-max-run are passes on saved charts: give --from-charts",
              file=sys.stderr)
        return 2
    if a.dense_taps is not None and (a.from_charts is None or a.hold_share is None):
        print("--dense-taps is a pass on saved charts by the songs' --hold-share: give "
              "--from-charts and --hold-share", file=sys.stderr)
        return 2
    if (a.chord_share is not None or a.hold_down or a.snap_releases is not None
            or a.mirror_bars or a.repeat_bars) and a.from_charts is None:
        print("--chord-share, --hold-down, --snap-releases, --mirror-bars and --repeat-bars are "
              "passes on saved charts: give --from-charts", file=sys.stderr)
        return 2
    mirror_shares = None
    if a.mirror_shares is not None:
        try:
            mirror_shares = dict(zip((1, 2, 4), map(float, a.mirror_shares.split(",")), strict=True))
        except ValueError:
            mirror_shares = None
        if not a.mirror_bars or mirror_shares is None \
                or not all(0 <= v <= 1 for v in mirror_shares.values()):
            print("--mirror-shares: three shares in [0, 1] (lags 1, 2, 4), with --mirror-bars",
                  file=sys.stderr)
            return 2
    if (a.chord_share_step != 1.0 or a.chord_share_temp is not None) and a.chord_share is None:
        print("--chord-share-step and --chord-share-temp need --chord-share", file=sys.stderr)
        return 2
    if not 0.0 < a.chord_share_step <= 1.0 or (a.chord_share_temp is not None
                                               and a.chord_share_temp <= 0):
        print("--chord-share-step is in (0, 1], --chord-share-temp above 0", file=sys.stderr)
        return 2
    if a.hold_down and a.hold_share is None:
        print("--hold-down needs --hold-share (its target)", file=sys.stderr)
        return 2
    if a.chord_share not in (None, "oracle"):
        try:
            assert 0.0 <= float(a.chord_share) <= 1.0
        except (ValueError, AssertionError):
            print(f"--chord-share {a.chord_share}: oracle or a share in [0, 1]", file=sys.stderr)
            return 2
    if a.snap_releases is not None and a.snap_releases < 1:
        print("--snap-releases is 1 or more cells", file=sys.stderr)
        return 2
    if a.dense_repeats and a.dense_taps is None:
        print("--dense-repeats needs --dense-taps", file=sys.stderr)
        return 2
    if a.rest_max_run is not None and a.rest is None:
        print("--rest-max-run needs --rest", file=sys.stderr)
        return 2
    tag += light_tag
    if a.recheck_add is not None and a.recheck is None:
        print("--recheck-add needs --recheck", file=sys.stderr)
        return 2
    recheck_tag = "" if a.recheck is None else f"_rk{a.recheck:g}" + (
        f"a{a.recheck_add:g}" if a.recheck_add is not None else "")
    tag += recheck_tag
    tag += end_tag
    if a.sr_offset:
        tag += f"_so{a.sr_offset:g}"
    if a.style == "oracle":
        tag += "_style" + (f"_sg{a.style_guidance:g}" if a.style_guidance else "")
    tag += stats_tag
    if a.style_guidance and a.style != "oracle":
        tag += f"_sg{a.style_guidance:g}"
    if a.lane_guidance is not None:
        tag += f"_lg{a.lane_guidance:g}"
    if a.min_hold is not None or a.release_gap is not None:
        tag += f"_mh{a.min_hold if a.min_hold is not None else 'a'}" \
               f"rg{a.release_gap if a.release_gap is not None else 'a'}"
    if a.select_judge is not None:
        tag += f"_sel{a.select_k}" + "+".join(p.name for p in a.select_judge)
    lane_tag = f"_lsel{a.lane_select_k}{a.lane_select_judge.name}" \
        if a.lane_select_judge is not None else ""
    tag += lane_tag
    relane_tag = "_rl" + ("f" if a.lanes == "forward" else "") + (
        f"r{a.refine}" if a.refine else "") + f"t{a.lane_temp:g}" + (
        f"ft{a.forward_temp:g}" if a.forward_temp is not None else "") + (
        f"g{a.lane_guidance:g}" if a.lane_guidance is not None else "") + (
        f"i{a.lane_inner_temp:g}u{a.lane_unit}" if a.lane_inner_temp is not None else "") \
        if a.relane and a.lane_select_judge is None else ""
    sample_seed = a.seed if a.sample_seed is None else a.sample_seed
    release_temp = 0.5 if a.release_temp is None else a.release_temp
    if a.sample_seed is not None:
        tag += f"_s{a.sample_seed}"
    if a.sr_min is not None:
        tag += f"_min{a.sr_min:g}"
    if a.keys_file is not None:
        tag += f"_k{a.keys_file.stem}"
    out_dir = a.ckpt.parent / f"eval_{tag}"
    saved = None
    if a.from_charts is not None:
        if a.sr_offset:
            print("--sr-offset changes the sampling: not with --from-charts", file=sys.stderr)
            return 2
        saved = np.load(a.from_charts / "charts.npz")
        missing = [r["key"] for r in rows if r["key"] not in saved.files
                   and (a.sr_min is None or float(r["sr"]) >= a.sr_min)]
        if missing:
            print(f"{a.from_charts}: no saved chart for {len(missing)} of the {len(rows)} charts "
                  "(use that run's --per-song / --n / --seed)", file=sys.stderr)
            return 2
        suffix = lane_tag + relane_tag + hold_tag + carry_tag + strong_tag + section_tag + (
            f"_cp{a.copy_bias:g}" + (f"l{a.copy_min_lag}" if a.copy_min_lag > 1 else "")
            if a.copy_bias is not None else "") + alike_tag + answer_tag + (
            f"_lt{a.ln_tidy:g}" if a.ln_tidy is not None else "") + (
            f"_dt{a.dense_taps:g}" + ("r" if a.dense_repeats else "")
            if a.dense_taps is not None else "") + (
            f"_fh{a.fill_holes:g}" if a.fill_holes is not None else "") + (
            f"_rb{a.rest:g}" + (f"m{a.rest_max_run:g}" if a.rest_max_run is not None else "")
            if a.rest is not None else "") + light_tag + recheck_tag + (
            end_tag) + (
            f"_ch{a.chord_share}" if a.chord_share == "oracle"
            else f"_ch{float(a.chord_share):g}" if a.chord_share is not None else "") + (
            f"s{a.chord_share_step:g}" if a.chord_share is not None
            and a.chord_share_step != 1.0 else "") + (
            f"t{a.chord_share_temp:g}" if a.chord_share is not None
            and a.chord_share_temp is not None else "") + (
            "_rp" if a.repeat_bars else "") + (
            "_mb" if a.mirror_bars else "") + (
            "s" + "-".join(f"{100 * mirror_shares[g]:g}" for g in (1, 2, 4))
            if mirror_shares is not None else "") + (
            "_hd" if a.hold_down else "") + (
            f"_sn{a.snap_releases}" if a.snap_releases is not None else "") + stats_tag + (
            f"_lg{a.lane_guidance:g}" if a.carry_rhythm is not None
            and a.lane_guidance is not None else "")          # the carried bars' lanes
        out_dir = a.from_charts.parent / (a.from_charts.name + (suffix or "_rescored"))
    print(f"run {out_dir}", flush=True)
    reused, reused_rows = {}, {}
    if a.reuse is not None:
        if a.reuse.resolve().name != out_dir.name:
            print(f"--reuse {a.reuse}: not this run's settings (this run is {out_dir.name})",
                  file=sys.stderr)
            return 2
        with np.load(a.reuse / "charts.npz") as z:
            reused = {k: z[k] for k in z.files}
        with open(a.reuse / "per_song.csv", newline="", encoding="utf-8") as f:
            reused_rows = {r["key"]: r for r in csv.DictReader(f)}
        reused = {k: v for k, v in reused.items() if k in reused_rows}
        print(f"reused {sum(r['key'] in reused for r in rows)} of {len(rows)} songs from "
              f"{a.reuse}", flush=True)
    shard = None
    if a.shard is not None:
        try:
            shard = tuple(int(x) for x in a.shard.split("/"))
            assert len(shard) == 2 and 0 <= shard[0] < shard[1]
        except (ValueError, AssertionError):
            print(f"--shard {a.shard}: K/N with 0 <= K < N", file=sys.stderr)
            return 2
        out_dir = out_dir.with_name(out_dir.name + f"_shard{shard[0]}of{shard[1]}")
        assigned = shard_of(rows, a.cache, shard[1], a.sr_min, frozenset(reused))
    out_dir.mkdir(parents=True, exist_ok=True)

    results, charts = [], {}
    for i, r in enumerate(rows):
        if shard is not None and assigned[i] != shard[0]:
            continue
        if a.sr_min is not None and float(r["sr"]) < a.sr_min:
            continue
        z = np.load(a.cache / "tokens" / f"{r['key']}.npz")
        tps = [(float(t), float(bl)) for t, bl in z["timing_points"]]
        offset, n_cells, sr = int(z["cell_offset"]), int(z["n_cells"]), float(r["sr"])
        mel = store.chart(r["key"], tps, offset, (len(z["tokens"]) + 1) * L)   # + overhang
        label = labels.get(r["key"], {})
        style = {}
        if vocab is not None:
            g, m = encode(vocab, label.get("genre_id"), label.get("mapper_id"))
            if a.style == "oracle":
                style = {"genre": g, "mapper": m, "style_guidance": a.style_guidance}
        if not style and a.stats != "none" and a.style_guidance:
            style = {"style_guidance": a.style_guidance}           # guidance towards the stats
        passes0, copies0, t0 = STATS["passes"], STATS["copied_bars"], time.perf_counter()
        sel0, gain0 = STATS["select_windows"], STATS["select_gain"]
        select = None
        if selectors and r["key"] not in reused:          # the SR each judge was trained with
            human_sr = star_rating_file(a.root / r["path"]) \
                if any(j.meta["sr"] == "human" for j in selectors) else None
            scorers = [j.scorer(r["key"], human_sr if j.meta["sr"] == "human" else sr,
                                draws=a.select_draws, seed=sample_seed + i) for j in selectors]
            if all(sc is not None for sc in scorers):
                select = combined_scorer(scorers, [float(j.meta["gap"]) for j in selectors])
        lsel0, lgain0, seams0 = (STATS["lane_select_windows"], STATS["lane_select_gain"],
                                 STATS["lane_seams"])
        lane_select = None
        if lane_selector is not None and r["key"] not in reused:
            ref_sr = star_rating_file(a.root / r["path"]) \
                if lane_selector.meta["sr"] == "human" else sr
            lane_select = lane_selector.scorer(r["key"], ref_sr, draws=1, seed=sample_seed + i)
        holds0, rests0, fills0 = STATS["changed_holds"], STATS["rest_bars"], STATS["filled_holes"]
        rests_kept0, answers0 = STATS["rest_bars_kept"], STATS["answered_beats"]
        dense0 = STATS["dense_taps"]
        late0 = {k: STATS[k] for k in ("chords_thinned", "chords_added", "held_down",
                                       "releases_snapped", "bars_mirrored",
                                       "bars_repeated")}
        carried0, tidied0 = STATS["carried_bars"], STATS["tidied_holds"]
        carried_ln0, sections0 = STATS["carried_ln_bars"], STATS["section_bars"]
        capped0, untangled0 = STATS["capped_rows"], STATS["untangled"]
        back0, moved0 = STATS["section_back"], STATS["untangle_moved"]
        aligned0, strong0 = STATS["aligned_bars"], STATS["strong_moved"]
        more0, thinned0 = STATS["more_holds"], STATS["thinned_bars"]
        out0, in0 = STATS["recheck_out"], STATS["recheck_in"]
        chords = None
        if a.chord_share == "oracle":
            ref = np.isin(z["tokens"].reshape(-1, K)[:n_cells], (TAP, HOLD_START)).sum(axis=1)
            chords = float((ref[ref > 0] >= 2).mean()) if (ref > 0).any() else 0.0
        elif a.chord_share is not None:
            chords = float(a.chord_share)
        share = None
        if a.hold_share == "oracle":
            share = hold_stats(z["tokens"].reshape(-1, K)[:n_cells])["hold_share"]
            share = 0.0 if not np.isfinite(share) else share
        elif a.hold_share is not None:
            share = float(a.hold_share)
        wanted, stat_key = {}, ""
        if a.stats == "oracle" or a.stats.startswith("oracle,"):
            wanted = chartstats.chart_stats(z["tokens"].reshape(-1, K)[:n_cells])
            wanted.update(fixed_stats or {})          # oracle,NAME=V: those set
        elif a.stats == "sample":
            stat_key, wanted = chartstats.sample(table, sr, np.random.default_rng([a.seed, i]))
        elif fixed_stats is not None:
            wanted = fixed_stats
        buckets = chartstats.encode(spec, wanted) if a.stats != "none" else None
        if r["key"] in reused:
            tokens = reused[r["key"]]
        elif saved is not None:
            tokens = saved[r["key"]]
            if lane_selector is not None or a.relane:
                tokens = relane_song(model, tokens, mel, sr, tps, offset, n_cells,
                                     lanes=a.lanes, refine=a.refine,
                                     lane_temperature=a.lane_temp,
                                     forward_temperature=a.forward_temp,
                                     jack_bias=a.jack_bias, release_gap=a.release_gap,
                                     seed=sample_seed + i, stats=buckets,
                                     lane_guidance=a.lane_guidance, select=lane_select,
                                     select_k=a.lane_select_k if lane_select else 1,
                                     inner_temperature=a.lane_inner_temp, unit=a.lane_unit,
                                     **style)
            if a.copy_bias is not None or a.refine_holds or share is not None \
                    or a.rest is not None or a.fill_holes is not None \
                    or a.carry_rhythm is not None or a.ln_tidy is not None \
                    or a.copy_sections is not None or a.chord_cap is not None \
                    or a.untangle or a.alike is not None or a.strong_chords is not None \
                    or a.light is not None or a.recheck is not None \
                    or a.answer is not None or a.dense_taps is not None \
                    or chords is not None or a.hold_down or a.snap_releases is not None \
                    or a.mirror_bars or a.repeat_bars:
                tokens = post_song(model, tokens, mel, sr, tps, offset, n_cells,
                                   rest_max_run=a.rest_max_run, answer=a.answer,
                                   dense=a.dense_taps, dense_repeats=a.dense_repeats,
                                   chord_share=chords, hold_down_to=a.hold_down,
                                   snap=a.snap_releases, mirror=a.mirror_bars,
                                   mirror_shares=mirror_shares, repeat=a.repeat_bars,
                                   chord_step=a.chord_share_step,
                                   chord_temperature=a.chord_share_temp,
                                   answer_unit=a.answer_unit, answer_lanes=a.answer_lanes,
                                   holds=a.refine_holds, hold_share=share, hold_up=a.hold_up,
                                   copy_bias=a.copy_bias, light=a.light,
                                   recheck=a.recheck, recheck_add=a.recheck_add,
                                   light_alike=a.light_alike, untangle_wide=a.untangle_wide,
                                   untangle_insane=a.untangle_insane,
                                   copy_min_lag=a.copy_min_lag,
                                   min_hold=a.min_hold, release_gap=a.release_gap,
                                   seed=sample_seed + i, stats=buckets, rest=a.rest,
                                   holes=a.fill_holes, carry=a.carry_rhythm, ln_tidy=a.ln_tidy,
                                   carry_keep=a.carry_keep, carry_holds=a.carry_holds,
                                   carry_rows=a.carry_rows, sections=a.copy_sections,
                                   section_keep=a.section_keep, section_back=a.section_back,
                                   section_lanes=a.section_lanes, chord_cap=a.chord_cap,
                                   untangle=a.untangle, untangle_move=a.untangle_move,
                                   untangle_grades=a.untangle_grades, alike=a.alike,
                                   alike_keep=a.alike_keep, strong=a.strong_chords,
                                   lane_guidance=a.lane_guidance, lane_temperature=a.lane_temp,
                                   release_temperature=release_temp,
                                   **{k: v for k, v in style.items() if k != "style_guidance"})
        else:
            tokens = generate_song(model, mel, sr + a.sr_offset, tps, offset, n_cells,
                                   steps=a.steps,
                                   order=a.order, schedule=a.schedule, mode=a.mode,
                                   seed=sample_seed + i,
                                   temperature=a.temperature, refine=a.refine,
                                   lane_temperature=a.lane_temp,
                                   hold_bias=a.hold_bias, min_hold=a.min_hold,
                                   release_gap=a.release_gap, lanes=a.lanes, spread=a.spread,
                                   empty_bias=a.empty_bias, forward_temperature=a.forward_temp,
                                   jack_bias=a.jack_bias, copy_bias=a.copy_bias,
                                   copy_min_lag=a.copy_min_lag,
                                   holds=a.refine_holds, hold_share=share, hold_up=a.hold_up,
                                   release_temperature=release_temp,
                                   light=a.light, light_alike=a.light_alike,
                                   recheck=a.recheck, recheck_add=a.recheck_add,
                                   untangle_wide=a.untangle_wide,
                                   untangle_insane=a.untangle_insane,
                                   loud_bias=a.loud_bias, loud_side=a.loud_side,
                                   stats=buckets,
                                   onset_bias=a.onset_bias, onset_taper=taper, rest=a.rest,
                                   holes=a.fill_holes, carry=a.carry_rhythm, ln_tidy=a.ln_tidy,
                                   carry_keep=a.carry_keep, carry_holds=a.carry_holds,
                                   carry_rows=a.carry_rows, sections=a.copy_sections,
                                   section_keep=a.section_keep, section_back=a.section_back,
                                   section_lanes=a.section_lanes, chord_cap=a.chord_cap,
                                   untangle=a.untangle, untangle_move=a.untangle_move,
                                   untangle_grades=a.untangle_grades, alike=a.alike,
                                   alike_keep=a.alike_keep, strong=a.strong_chords,
                                   lane_guidance=a.lane_guidance,
                                   select=select, select_k=a.select_k if select else 1,
                                   lane_select=lane_select,
                                   lane_select_k=a.lane_select_k if lane_select else 1,
                                   **style)
        cost = {"passes": STATS["passes"] - passes0,
                "seconds": round(time.perf_counter() - t0, 2)}
        if selectors:
            n_sel = STATS["select_windows"] - sel0
            cost["select_windows"] = n_sel
            cost["select_gain"] = round((STATS["select_gain"] - gain0) / n_sel, 4) \
                if n_sel else float("nan")
        if lane_selector is not None:
            n_sel = STATS["lane_select_windows"] - lsel0
            cost["lane_select_windows"] = n_sel
            cost["lane_select_gain"] = round((STATS["lane_select_gain"] - lgain0) / n_sel, 4) \
                if n_sel else float("nan")
            cost["lane_seams"] = STATS["lane_seams"] - seams0
        if a.copy_bias is not None:
            cost["copied_bars"] = STATS["copied_bars"] - copies0
        if a.refine_holds or share is not None:
            cost["changed_holds"] = STATS["changed_holds"] - holds0
        if a.rest is not None:
            cost["rest_bars_cleared"] = STATS["rest_bars"] - rests0
            if a.rest_max_run is not None:
                cost["rest_bars_kept"] = STATS["rest_bars_kept"] - rests_kept0
        if a.answer is not None:
            cost["answered_beats"] = STATS["answered_beats"] - answers0
        if a.dense_taps is not None:
            cost["dense_taps"] = STATS["dense_taps"] - dense0
        if chords is not None:
            cost["chords_thinned"] = STATS["chords_thinned"] - late0["chords_thinned"]
            cost["chords_added"] = STATS["chords_added"] - late0["chords_added"]
        if a.hold_down:
            cost["held_down"] = STATS["held_down"] - late0["held_down"]
        if a.snap_releases is not None:
            cost["releases_snapped"] = STATS["releases_snapped"] - late0["releases_snapped"]
        if a.mirror_bars:
            cost["bars_mirrored"] = STATS["bars_mirrored"] - late0["bars_mirrored"]
        if a.repeat_bars:
            cost["bars_repeated"] = STATS["bars_repeated"] - late0["bars_repeated"]
        if a.fill_holes is not None:
            cost["holes_filled"] = STATS["filled_holes"] - fills0
        if a.carry_rhythm is not None:
            cost["carried_bars"] = STATS["carried_bars"] - carried0
        if a.carry_rhythm is not None and a.carry_holds is not None:
            cost["carried_ln_bars"] = STATS["carried_ln_bars"] - carried_ln0
        if a.copy_sections is not None:
            cost["section_bars"] = STATS["section_bars"] - sections0
        if a.copy_sections is not None and a.section_back:
            cost["section_back"] = STATS["section_back"] - back0
        if a.chord_cap is not None:
            cost["capped_rows"] = STATS["capped_rows"] - capped0
        if a.untangle:
            cost["untangled"] = STATS["untangled"] - untangled0
        if a.untangle and a.untangle_move:
            cost["untangle_moved"] = STATS["untangle_moved"] - moved0
        if a.alike is not None:
            cost["aligned_bars"] = STATS["aligned_bars"] - aligned0
        if a.strong_chords is not None:
            cost["strong_moved"] = STATS["strong_moved"] - strong0
        if a.hold_up:
            cost["more_holds"] = STATS["more_holds"] - more0
        if a.light is not None:
            cost["thinned_bars"] = STATS["thinned_bars"] - thinned0
        if a.recheck is not None:
            cost["recheck_out"] = STATS["recheck_out"] - out0
        if a.recheck_add is not None:
            cost["recheck_in"] = STATS["recheck_in"] - in0
        if a.ln_tidy is not None:
            cost["tidied_holds"] = STATS["tidied_holds"] - tidied0
        if r["key"] in reused:                       # its cost as the reused run had it
            old = reused_rows[r["key"]]
            cost = {k: float(old[k]) if old.get(k, "") not in ("", "nan") else float("nan")
                    for k in cost}
        charts[r["key"]] = tokens
        metas = make_metas(tps, offset, len(tokens), sr)
        gen = decode(tokens, metas)
        back = decode(z["tokens"], metas)
        ref_path = a.root / r["path"]
        ref = parse_osu(ref_path)
        gen.audio_filename = back.audio_filename = ref.audio_filename
        onset_rows = np.flatnonzero(np.isin(z["tokens"].reshape(-1, K), (TAP, HOLD_START))
                                    .any(axis=1))
        beats = (onset_rows[-1] - onset_rows[0]) / 12 if len(onset_rows) > 1 else 0.0
        times = [n.time_ms for n in ref.notes]
        seconds = (max(times) - min(times)) / 1000 if times else 0.0
        grade = next(g for g, lo, hi in GRADES if lo <= sr < hi)
        row = {"key": r["key"], "path": r["path"],
               "grade": grade,
               "genre": GENRES.get(label.get("genre_id"), ""),
               "mapper_known": "" if vocab is None or not label.get("mapper_id")
               else int(label["mapper_id"] in vocab["mappers"]),
               "bpm": round(60 * beats / seconds, 2) if seconds > 0 else float("nan"),
               **score(gen, ref, back, tokens, sr, star_rating(gen), star_rating_file(ref_path)),
               **structure_and_patterns(tokens, z["tokens"], mel, n_cells, a.far_k,
                                        row_times(tps, offset, n_cells), grade), **cost}
        mates = [k for k in by_set.get(r["set_id"], []) if k != r["key"]]
        ref_t, t_rows = set_onset_times(mates, a.cache), row_times(tps, offset, n_cells)
        row["set_charts"] = len(mates)
        row["new_onsets"] = new_positions(onset_times(tokens, t_rows), ref_t)
        row["human_new_onsets"] = new_positions(onset_times(z["tokens"], t_rows), ref_t)
        if a.stats != "none":
            row.update({f"stat_{n}": wanted.get(n, float("nan"))
                        for n in (spec["names"] if spec else chartstats.NAMES)})
            row["stat_key"] = stat_key
        if shard is not None:
            row["_index"] = i                     # merge_shards.py puts the rows back in order
        results.append(row)
        gain = f"  select gain {cost['select_gain']:.3f}" if "select_gain" in cost else ""
        if "lane_select_gain" in cost:
            gain += f"  lane gain {cost['lane_select_gain']:.3f}"
        print(f"[{i + 1}/{len(rows)}] f1@50 {row['f1@50']:.3f}  sr {row['sr_gen']:.2f} "
              f"(target {sr:.2f})  {cost['seconds']:.0f} s{gain}  {r['path']}", flush=True)

    np.savez_compressed(out_dir / "charts.npz", **charts)
    with open(out_dir / "per_song.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    numeric = [k for k in results[0] if k not in NOT_NUMERIC]
    summary = {"songs": len(results), "distinct_songs": len({r["audio_key"] for r in rows}),
               "per_song": a.per_song, "split": a.split, "mode": a.mode, "order": a.order,
               "temperature": a.temperature if a.order == "noisy" else None,
               "steps": a.steps, "schedule": a.schedule, "spread": a.spread,
               "select_judge": (str(a.select_judge[0]) if len(a.select_judge) == 1
                                else [str(p) for p in a.select_judge])
               if a.select_judge else None,
               "select_k": a.select_k if a.select_judge else None,
               "lane_select_judge": str(a.lane_select_judge) if a.lane_select_judge else None,
               "lane_select_k": a.lane_select_k if a.lane_select_judge else None,
               "lanes": a.lanes, "refine": a.refine,
               "hold_bias": a.hold_bias, "empty_bias": a.empty_bias, "jack_bias": a.jack_bias,
               "copy_bias": a.copy_bias, "copy_min_lag": a.copy_min_lag,
               "style": a.style, "style_guidance": a.style_guidance,
               "refine_holds": a.refine_holds, "hold_share": a.hold_share, "hold_up": a.hold_up,
               "loud_bias": a.loud_bias, "loud_side": a.loud_side if a.loud_bias else None,
               "onset_bias": a.onset_bias, "onset_taper": a.onset_taper, "rest": a.rest,
               "rest_max_run": a.rest_max_run, "answer": a.answer, "dense_taps": a.dense_taps,
               "dense_repeats": a.dense_repeats, "chord_share": a.chord_share,
               "hold_down": a.hold_down, "snap_releases": a.snap_releases,
               "chord_share_step": a.chord_share_step, "chord_share_temp": a.chord_share_temp,
               "mirror_bars": a.mirror_bars, "mirror_shares": a.mirror_shares,
               "repeat_bars": a.repeat_bars,
               "answer_unit": a.answer_unit if a.answer is not None else None,
               "answer_lanes": a.answer_lanes if a.answer is not None else None,
               "fill_holes": a.fill_holes, "sr_offset": a.sr_offset, "sr_min": a.sr_min,
               "carry_rhythm": a.carry_rhythm, "carry_keep": a.carry_keep,
               "carry_rows": a.carry_rows, "carry_holds": a.carry_holds, "ln_tidy": a.ln_tidy,
               "copy_sections": a.copy_sections, "section_keep": a.section_keep,
               "section_back": a.section_back, "section_lanes": a.section_lanes,
               "chord_cap": a.chord_cap, "untangle": a.untangle,
               "untangle_move": a.untangle_move, "untangle_grades": a.untangle_grades,
               "alike": a.alike, "alike_keep": a.alike_keep, "strong_chords": a.strong_chords,
               "light": a.light, "light_alike": a.light_alike,
               "recheck": a.recheck, "recheck_add": a.recheck_add,
               "untangle_wide": a.untangle_wide, "untangle_insane": a.untangle_insane,
               "stats": a.stats, "lane_guidance": a.lane_guidance,
               "from_charts": str(a.from_charts) if a.from_charts else None,
               "min_hold": a.min_hold, "release_gap": a.release_gap,
               "lane_temp": a.lane_temp if a.refine or a.lanes != "sampled" else None,
               "forward_temp": fwd_temp if a.lanes == "forward" else None,
               "seed": a.seed, "sample_seed": sample_seed, "shard": a.shard,
               "far_k": a.far_k, "ckpt": str(a.ckpt),
               "rosu_pp_py": ROSU_VERSION,
               **{f"mean_{k}": nan_mean([x[k] for x in results]) for k in numeric},
               **{f"ci95_{k}": bootstrap_ci([x[k] for x in results], seed=a.seed)
                  for k in CI_KEYS if k in results[0]}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
