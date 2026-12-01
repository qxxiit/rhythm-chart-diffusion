"""The system as decided (scripts/system.sh) on a new song: an audio file and its timing, at
the target SRs, as an .osz to play.

    python scripts/generate_system.py --osz "inputs/arcade/123 Artist - Title.osz" --sr 2.5 3.5 4.5
    python scripts/generate_system.py --audio song.mp3 --timing timed.osu --sr 3.5
    python scripts/generate_system.py --audio song.mp3 --bpm 174 --offset 1234
    python scripts/generate_system.py --audio song.mp3       # the tempo guessed from the audio

--osz takes the audio and the red lines of a beatmap set (any mode, any keys: its charts are
not used); --audio with --timing an .osu whose red lines to use, with --bpm and --offset (ms of
the first downbeat) one tempo, or alone one constant tempo guessed from the audio
(scripts/generate.py's estimate_timing, printed: a guess that fails on tempo changes and can
pick half or double time; check it in the osu! editor and pass --bpm / --offset). The two stages of
scripts/system.sh as evaluate.py runs them on a cached song: the draw, every window drawn 4
times and the one the choosing judge (sel_holds) finds most human kept, then the passes. Their
options are read with evaluate.py's own parser from the flags below, so every default is
evaluate.py's; tests/test_generate_system.py checks the flags against system.sh.

A new song has no human chart. The chart stats come from a human train chart of about the
target SR (as evaluate.py --stats sample), drawn again until its long notes are at most
--max-ln of its onsets (players skipped the long-note charts as too hard, 2026-11-23), and the
long-note share the passes aim at (--hold-share oracle in the system) is that chart's, and
by default the long notes over it are made taps (--hold-down, not in the system); the choosing
judge reads the target SR where it read the human chart's. A new song's chart spans the whole
audio, where evaluate.py draws only the human chart's span: so the notes in the near-silent
lead-in and fade-out (the bars quieter than the song's p90 bar minus --quiet) are left out (not in
the system; scripts/trim_quiet.py does it to a set made before), and with the tempo guessed, the
parts of the song whose own tempo is another are named (their notes are off the beat: give red
lines), their quiet bars left without notes. A section that comes back 16+ bars later (a
chorus) takes the chart of the one with more notes (--unify; not in the system either: the user
of two new songs, 11/28, the choruses not the same); from SR 3, runs of split chords swap hands
and the loudest bars take 5% more notes (--hands, src/models/hands.py: the user, 11/29, of the
chord streams and the drops). --ckpt a model that reads the stems (ps-v1) or the structure
channels too (ps-v2): the song's stems are separated here (htdemucs, about 20 s a song) and
its structure read from the audio (song_input), the chart stats taken from chart_stats_v2.csv,
no hold bias. Writes
<out>/<stem>.osz (the audio and one .osu per SR), default outputs/generated_system/<stem>/.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from scripts import evaluate
from scripts.generate import estimate_timing, model_input, red_lines, safe, song_range
from src.data import chartstats
from src.data.audio import SAMPLE_RATE, load_osu
from src.data.beat_grid import from_timing_points
from src.data.chart_parser import _kv, _split_sections
from src.data.chart_writer import write_osu
from src.data.cache import FRAMES_PER_CELL
from src.data.mel import N_MELS, STEM_BANDS, frame_position, log_mel, on_grid, song_stats
from src.data.structure_input import bar_features, struct_frames
from src.data.tokenizer import BAR, D, K, L, decode, grammar_violations, make_metas
from src.models.diffusion import load_denoiser, pick_device
from src.models.judge import stable_hash
from src.models.hands import big_share, drop_chords, hand_swap, thin_chords
from src.models.sampler import (PAD, Styled, _beat_len_fn, _song_frames, copy_sections,
                                generate_song, hold_rules, post_song)
from src.models.select import WindowJudge

# scripts/system.sh (DECISIONS through 2026-11-20): the flags of both stages, of the draw, and
# of the passes (RESTS REUSE HOLDS CHORDS JACKS MIRROR LAST DENSE). --hold-share oracle is
# HOLDS' (the human chart's share): here the sampled chart's share takes its place.
BASE = ["--lane-guidance", "2", "--lane-temp", "1"]
DRAW = ["--lanes", "forward", "--refine", "2", "--loud-bias", "0.1", "--onset-bias", "1",
        "--onset-taper", "2.7,5,0.35", "--schedule", "cosine", "--select-k", "4",
        "--hold-bias", "0.2"]
PASSES = ["--rest", "1", "--light", "0.5", "--light-alike", "--fill-holes", "0.5",
          "--rest-max-run", "8",
          "--carry-rhythm", "0", "--carry-keep", "--carry-holds", "1", "--copy-bias", "0",
          "--copy-min-lag", "8", "--copy-sections", "4", "--section-keep", "--section-back",
          "--alike", "2", "--alike-keep", "4",
          "--hold-up", "--ln-tidy", "0.5",
          "--strong-chords", "1", "--chord-cap", "2",
          "--untangle", "--untangle-move", "--untangle-grades", "--untangle-insane",
          "--mirror-bars", "--mirror-shares", "0.034,0.049,0.062",
          "--snap-releases", "2",
          "--dense-taps", "0.2", "--dense-repeats"]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--osz", type=Path, default=None, help="a beatmap set: its audio and timing")
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--timing", type=Path, default=None, help="with --audio: .osu of the red lines")
    ap.add_argument("--bpm", type=float, default=None, help="with --audio: one tempo")
    ap.add_argument("--offset", type=float, default=None,
                    help="with --bpm: ms of the first downbeat (osu!'s red line)")
    ap.add_argument("--sr", type=float, nargs="+", default=[2.5, 3.5, 4.5])
    ap.add_argument("--ckpt", type=Path, default=Path("outputs/full-v4/best.pt"))
    ap.add_argument("--judge", type=Path, default=Path("outputs/judge/sel_holds"),
                    help="the choosing judge (judge.py --save-models)")
    ap.add_argument("--max-ln", type=float, default=0.3,
                    help="the sampled chart's long notes at most this share of its onsets")
    ap.add_argument("--hold-down", action=argparse.BooleanOptionalAction, default=True,
                    help="long notes over that share made taps (evaluate.py --hold-down; not in "
                         "the system: 11-23's first charts reached 56%% where 28%% was asked)")
    ap.add_argument("--quiet", type=float, default=QUIET,
                    help="the chart spans the bars no quieter than the song's p90 bar minus this "
                         "(log-Mel): the near-silent lead-in and fade-out get no notes; 0: the "
                         "whole audio, as before (not in the system: evaluate.py draws the human "
                         "chart's span)")
    ap.add_argument("--unify", action=argparse.BooleanOptionalAction, default=True,
                    help="a section that comes back 16+ bars later (a chorus) takes the chart of "
                         "the one before it, whole (unify_sections; not in the system)")
    ap.add_argument("--hands", action=argparse.BooleanOptionalAction, default=True,
                    help=f"from SR {HANDS_SR:g}: runs of split chords swap hands (12 34 12 ...) and "
                         f"the loudest 20%% bars take {DROP_GAIN:.0%} more notes, chords on the "
                         "strongest beats (src/models/hands.py; not in the system)")
    ap.add_argument("--stats-csv", type=Path, default=None,
                    help="the train charts' stats to take a chart's from (default: "
                         "data/chart_stats.csv, or chart_stats_v2.csv for a model with the six)")
    ap.add_argument("--hold-bias", type=float, default=None,
                    help="the draw's hold bias (default: the system's 0.2 for an 80-channel "
                         "model, 0 for a model that reads the stems)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--artist", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=None,
                    help="forward passes a window in place of the system's (tests)")
    return ap.parse_args(argv)


def system_options(ckpt: Path, judge: Path, seed: int) -> tuple[argparse.Namespace, argparse.Namespace]:
    """evaluate.py's options at the system's flags: (the draw's, the passes')."""
    common = ["--ckpt", str(ckpt), *BASE, "--stats", "sample", "--seed", str(seed)]
    parser = evaluate.make_parser()
    return (parser.parse_args(common + DRAW + ["--select-judge", str(judge)]),
            parser.parse_args(common + PASSES))


AUDIO_SUFFIXES = (".mp3", ".ogg", ".wav", ".flac", ".m4a")
# The bars a chart spans: no quieter than the song's p90 bar minus this (log-Mel mean). On
# 1,500 train charts the bars at p90 - 8 hold 99.93% of the human onsets (16% of the charts
# have a note or more outside them) and reach a median 1 bar, at p90 4, past the human chart's
# last note (EXPERIMENTS 2026-11-27 (1)).
QUIET = 8.0
TEMPO_WINDOW_S = 30.0
MISFIT_QUIET = 2.0              # misfit_quiet: a part in another tempo's bars this far under p90
UNIFY_LAG = 16                  # unify_sections: sections that come back 16+ bars later (the
                                # system's copy_sections already takes most of the 8-bar ones)
UNIFY_BIAS = 1e9                # nats a bar: no model veto
HANDS_SR = 3.0                  # hands: from this SR (under it the human charts' drops and hands
                                # are as the system's, EXPERIMENTS 2026-11-28 (1), 2026-11-29 (1))
DROP_GAIN = 0.05                # hands: the loudest 20% bars take 5% more notes
GRID_RATIOS = (1 / 2, 2 / 3, 3 / 4, 1.0, 4 / 3, 3 / 2, 2.0)


def bar_loudness(samples: np.ndarray, tps) -> tuple[np.ndarray, np.ndarray]:
    """(bar lines in ms [n_bars + 1], each bar's loudness minus the song's p90 bar's [n_bars]):
    the chart's bars (song_range's rows from a bar line at or before 0 ms, the red lines'),
    each bar's loudness the mean of the whole song's log-Mel (as data/cache/logmel) over it."""
    audio_ms = 1000.0 * len(samples) / SAMPLE_RATE
    cell_offset, n_cells = song_range(tps, audio_ms)
    grid = from_timing_points(tps)
    n_bars = -(-n_cells // BAR)
    edges = np.asarray(grid.time_from_cell(np.arange(n_bars + 1) * BAR - cell_offset, D),
                       dtype=np.float64)
    lm = log_mel(samples)
    frames = np.clip(np.round(frame_position(edges)).astype(int), 0, len(lm))
    loud = np.array([float(lm[a:b].mean()) if b > a else -np.inf
                     for a, b in zip(frames[:-1], frames[1:])])
    return edges, loud - np.percentile(loud[np.isfinite(loud)], 90)


def onset_strength(samples: np.ndarray, tps, cell_offset: int, n_rows: int) -> np.ndarray:
    """[n_rows] the whole song's log-Mel flux (the positive change, summed over the bands) at
    each row's time: how strong a sound starts there."""
    lm = log_mel(samples)
    flux = np.r_[0.0, np.maximum(np.diff(lm, axis=0), 0).sum(axis=1)]
    ms = np.asarray(from_timing_points(tps).time_from_cell(np.arange(n_rows) - cell_offset, D),
                    dtype=np.float64)
    return flux[np.clip(np.round(frame_position(ms)).astype(int), 0, len(flux) - 1)]


def song_input(audio: Path, samples: np.ndarray, tps, cell_offset: int, n_rows: int,
               n_cells: int, n_mels: int, device: str = "auto", separate=None) -> np.ndarray:
    """[n_rows * 4, n_mels] what a model with n_mels audio channels reads of a new song, on its
    token grid: the mix's 80 bands (generate.model_input); for 144, the four stems' features
    after them as data/cache/stems has them (scripts/stems.py: htdemucs on the file at its own
    rate, 16 bands a stem on the mix's frames, standardized over the song); for 165, the
    structure channels of its bars and the reference channels at zero (structure_input: the
    sampler fills them as it draws). separate: stems.demucs_separator's (tests give a fake). The
    separation's random shift is seeded by the audio's length, so a song drawn again reads the
    same stems (run_1153: the same song and seed, notes differing by up to 19% between runs)."""
    mel = model_input(samples, tps, cell_offset, n_rows)
    if n_mels <= N_MELS:
        return mel
    from scripts import stems
    from src.data.audio import decode_osu
    if separate is None:
        dev = pick_device(device).type
        print(f"separating the stems (htdemucs, {dev}) ...", flush=True)
        separate = stems.demucs_separator(dev)[0]
    d = decode_osu(audio)
    random.seed(len(d.samples))      # demucs' apply_model (shifts=1) shifts by random.randint
    parts, rate = separate(d.samples, d.sample_rate)
    feats = stems.stem_features(parts, rate, len(log_mel(samples)))
    mean, std = song_stats(feats)
    grid = from_timing_points(tps)
    times = grid.frame_times(-cell_offset, n_rows, frames_per_cell=FRAMES_PER_CELL)
    wide = [mel, (on_grid(feats.astype(np.float16), times) - mean) / std]
    if n_mels > N_MELS + STEM_BANDS:
        wide.append(struct_frames(bar_features(mel, n_cells), 0, n_rows, FRAMES_PER_CELL))
    out = np.concatenate(wide, axis=1).astype(np.float32)
    if out.shape[1] != n_mels:
        raise ValueError(f"a model with {n_mels} audio channels: {out.shape[1]} can be made")
    return out


def quiet_span(samples: np.ndarray, tps, quiet: float = QUIET) -> tuple[float, float]:
    """(first ms, end ms) of the bars no quieter than the song's p90 bar minus quiet: the
    audio a chart spans, the near-silent lead-in and fade-out left out."""
    edges, rel = bar_loudness(samples, tps)
    ok = np.flatnonzero(rel >= -quiet)
    return float(edges[ok[0]]), float(edges[ok[-1] + 1])


def misfit_quiet(samples: np.ndarray, tps, parts, quiet: float = MISFIT_QUIET
                 ) -> list[tuple[float, float]]:
    """(start ms, end ms) of the bars inside a part in another tempo (tempo_misfits) that are
    quieter than the song's p90 bar minus quiet: an intro or a bridge in its own tempo, whose
    notes the song's grid puts off the beat (FIRE BIRD's first 30 s, 2.5-6 under)."""
    edges, rel = bar_loudness(samples, tps)
    out = []
    for lo, hi, _ in parts:
        for b in np.flatnonzero(rel < -quiet):
            if edges[b] >= 1000 * lo and edges[b + 1] <= 1000 * hi:
                out.append((float(edges[b]), float(edges[b + 1])))
    return sorted(set(out))


def drop_spans(notes, spans) -> list:
    """The notes whose head is in none of the spans [lo, hi) ms."""
    return [n for n in notes if not any(lo <= n.time_ms < hi for lo, hi in spans)]


def unify_sections(model, tokens: np.ndarray, mel, sr: float, tps, cell_offset: int,
                   n_cells: int, stats=None, release_gap: int | None = None
                   ) -> tuple[np.ndarray, int]:
    """The choruses and other sections that come back (structure.section_runs: 4+ bars, 16+
    bars later) take one chart, the one with more notes: sampler.copy_sections with no
    density check and no model veto, the denser of the two copied onto the other (keep and
    back). Returns the bars that took another's notes. Not in the system (its copy_sections
    keeps a stretch's notes when the two differ by more than 15% or the model prefers its own,
    as the human charts do half the time): the user, 11/28, of two new songs' level-3
    charts: the choruses are not the same and their difficulty uneven (공주열차's second
    chorus took the first's rhythm in 5% of its bars, the third the second's in 7%, 10.7
    against 7.5 and 7.7 against 11.5 onset rows a bar). From 12/1 the section that comes back
    takes the chart of the one before it (keep and back off), not the denser of the two: taking
    the denser put a note on more beats and more chords in the whole song (FIRE BIRD at SR 4:
    beats with a note 0.78 -> 0.87, chord rows 0.60 -> 0.67, 9% more notes). The tokens as post_song gives them
    ([n_chunks, L, K]); returns (a new array, the bars that took another's notes). The model
    sees the stats the passes saw (post_song's Styled)."""
    if stats is not None:
        model = Styled(model, None, None, stats=stats)
    if release_gap is None:                     # as post_song: by the SR
        release_gap = hold_rules(sr)[1]
    song = np.concatenate([np.asarray(tokens, dtype=np.int64).reshape(-1, K),
                           np.full((L, K), PAD, dtype=np.int64)])
    frames, s_audio = _song_frames(model, mel, len(song), n_cells)
    bars = copy_sections(model, song, frames, sr, _beat_len_fn(tps, cell_offset), n_cells,
                         s_audio, bias=UNIFY_BIAS, keep_notes=False, back=False,
                         min_lag=UNIFY_LAG, release_gap=release_gap, density=float("inf"))
    return song[:-L].reshape(np.shape(tokens)).astype(np.int8), bars


def keep_span(notes, lo: float, hi: float) -> list:
    """The notes whose head is inside [lo, hi) ms."""
    return [n for n in notes if lo <= n.time_ms < hi]


def tempo_misfits(samples: np.ndarray, bpm: float, window_s: float = TEMPO_WINDOW_S
                  ) -> list[tuple[float, float, float]]:
    """(start s, end s, that part's own tempo) for each part of the song (window_s long, half
    overlapping) whose tempo, guessed on that part alone, is not the song's within 2% at a
    ratio whose beats stay on its grid (1/2, 2/3, 3/4, 1, 4/3, 3/2, 2: a half-time or triplet
    feel, as 공주열차's 116.5 in a 175 song): a guessed single tempo puts that part off the
    beat grid. 2%: a quiet fade-out's own guess strays about 1% (DAY6's last 20 s: 133.5 against
    132)."""
    out = []
    step = int(window_s * SAMPLE_RATE / 2)
    size = int(window_s * SAMPLE_RATE)
    for lo in range(0, max(len(samples) - size // 2, 1), step):
        part = samples[lo:lo + size]
        if len(part) < size // 2:
            break
        own = estimate_timing(part)[0]
        if min(abs(own / (bpm * m) - 1) for m in GRID_RATIOS) > 0.02:
            out.append((lo / SAMPLE_RATE, (lo + len(part)) / SAMPLE_RATE, own))
    return out


def member_name(info: zipfile.ZipInfo) -> str:
    """A zip member's name as its writer meant it: names without the UTF-8 flag come back from
    zipfile as cp437, and beatmap sets made on Japanese systems are often Shift-JIS (cp932;
    11-23: INARI's audio and .osu)."""
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437", errors="replace")
    for encoding in ("utf-8", "cp932"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return info.filename


def find_audio_file(folder: Path, name: str) -> Path | None:
    """The .osu's AudioFilename in its folder: as written, else ignoring case, else the
    folder's only audio file."""
    if name and (folder / name).is_file():
        return folder / name
    files = [f for f in folder.iterdir() if f.is_file()]
    same = [f for f in files if f.name.lower() == name.lower()] if name else []
    if same:
        return same[0]
    audio = [f for f in files if f.suffix.lower() in AUDIO_SUFFIXES]
    return audio[0] if len(audio) == 1 else None


def from_osz(osz: Path, into: Path) -> tuple[Path, Path, dict]:
    """(audio, an .osu with red lines, its metadata) of a beatmap set, unpacked into `into`."""
    root = into.resolve()
    with zipfile.ZipFile(osz) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (into / member_name(info)).resolve()
            if root not in target.parents:              # nothing written outside `into`
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    for osu in sorted(into.rglob("*.osu")):
        sections = _split_sections(osu.read_text(encoding="utf-8-sig", errors="replace"))
        name = _kv(sections.get("General", [])).get("AudioFilename", "").strip()
        audio = find_audio_file(osu.parent, name)
        if audio is not None:
            try:
                red_lines(osu)
            except ValueError:
                continue
            return audio, osu, _kv(sections.get("Metadata", []))
    raise ValueError(f"{osz}: no .osu with red lines and its audio file")


def chord_median(table: dict, sr: float, width: float = 0.3) -> float:
    """The median chord share of the train charts within width of SR sr (nan: no such stat)."""
    v = [r["chord_share"] for r in table.values() if r.get("split") == "train"
         and "chord_share" in r and np.isfinite(r["chord_share"]) and abs(r["sr"] - sr) <= width]
    return float(np.median(v)) if v else float("nan")


def sample_stats(table: dict, sr: float, max_ln: float, seed: int, i: int,
                 song: str = "") -> tuple[str, dict]:
    """A human train chart's stats near SR sr whose long notes are at most max_ln of onsets
    (seeded by the song too, so the songs do not all take the same chart). Its chord share is
    brought down to the median of the train charts at that SR when over it: a chart drawn at
    random can ask for chords on two rows of three (0.63-0.70 for three of six songs at SR 4,
    11/30), which is a style of some songs and not of any song."""
    for t in range(200):
        key, wanted = chartstats.sample(table, sr,
                                        np.random.default_rng([seed, stable_hash(song), i, t]))
        if np.isfinite(wanted.get("hold_share", np.nan)) and wanted["hold_share"] <= max_ln:
            med = chord_median(table, sr)
            if np.isfinite(med) and np.isfinite(wanted.get("chord_share", np.nan)):
                wanted = {**wanted, "chord_share": min(wanted["chord_share"], med)}
            return key, wanted
    raise ValueError(f"no train chart near SR {sr} with long notes at most {max_ln}")


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if (a.osz is None) == (a.audio is None):
        print("give --osz, or --audio (with --timing, or --bpm and --offset, or alone)",
              file=sys.stderr)
        return 2
    if a.osz is not None and (a.timing or a.bpm is not None or a.offset is not None):
        print("--osz has its own timing: no --timing, --bpm or --offset", file=sys.stderr)
        return 2
    if a.timing is not None and (a.bpm is not None or a.offset is not None):
        print("give --timing or --bpm/--offset, not both", file=sys.stderr)
        return 2
    if (a.bpm is None) != (a.offset is None):
        print("give both --bpm and --offset", file=sys.stderr)
        return 2
    if a.bpm is not None and a.bpm <= 0:
        print("--bpm must be positive", file=sys.stderr)
        return 2
    d, p = system_options(a.ckpt, a.judge, a.seed)
    p.hold_down = a.hold_down
    if a.steps is not None:
        d.steps = a.steps
    tmp = None
    meta: dict = {}
    if a.osz is not None:
        tmp = Path(tempfile.mkdtemp(prefix="osz_"))
        try:
            audio, timing, meta = from_osz(a.osz, tmp)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        stem = safe(f"{meta['Artist']} - {meta['Title']}") if meta.get("Title") \
            and meta.get("Artist") else safe(a.osz.stem)
    else:
        audio, timing, stem = a.audio, a.timing, safe(a.audio.stem)
    title = a.title or meta.get("Title") or stem
    artist = a.artist or meta.get("Artist") or "unknown"

    samples, _ = load_osu(audio)
    off_tempo = []
    if timing is not None:
        tps = red_lines(timing)
    elif a.bpm is not None:
        tps = [(a.offset, 60000.0 / a.bpm)]
    else:
        bpm, offset, sharpness = estimate_timing(samples)
        tps = [(round(offset), 60000.0 / bpm)]
        print(f"timing guessed from the audio: --bpm {bpm:.3f} --offset {round(offset)} "
              f"(beat sharpness {sharpness:.2f}{'; weak, check it' if sharpness < 1.5 else ''})."
              " Check it in the osu! editor and pass corrected values if off.")
        misfits = tempo_misfits(samples, bpm)
        for lo, hi, own in misfits:
            print(f"  warning: {lo:.0f}-{hi:.0f} s sounds like {own:.1f} BPM, not {bpm:.1f}: its "
                  "notes will be off the beat. Give the song's real red lines (--osz of a "
                  "beatmap set of it, or --timing) for a tempo that changes.")
        off_tempo = misfit_quiet(samples, tps, misfits)
        if off_tempo:
            print(f"  the quiet bars of those parts get no notes: {len(off_tempo)} bars "
                  f"({off_tempo[0][0] / 1000:.1f}-{off_tempo[-1][1] / 1000:.1f} s)")
    audio_ms = 1000.0 * len(samples) / SAMPLE_RATE
    cell_offset, n_cells = song_range(tps, audio_ms)
    n_rows = (-(-n_cells // L) + 1) * L                     # + overhang chunk
    span = quiet_span(samples, tps, a.quiet) if a.quiet > 0 else (-np.inf, np.inf)
    bar_loud = bar_loudness(samples, tps)[1]
    row_strength = onset_strength(samples, tps, cell_offset, n_rows)
    if a.quiet > 0:
        print(f"notes from {max(span[0], 0) / 1000:.1f} s to {min(span[1], audio_ms) / 1000:.1f} s "
              f"(the bars no quieter than p90 - {a.quiet:g}; --quiet 0: all {audio_ms / 1000:.1f} s)")
    model = load_denoiser(a.ckpt, pick_device(a.device))
    n_mels = model.config.n_mels
    mel = song_input(audio, samples, tps, cell_offset, n_rows, n_cells, n_mels, a.device)
    if a.hold_bias is None:          # full-v4 draws too few long notes (the system's 0.2); the
        d.hold_bias = 0.2 if n_mels <= N_MELS else 0.0      # stems models do not (run_1145)
    else:
        d.hold_bias = a.hold_bias
    out = a.out or Path("outputs/generated_system") / stem
    out.mkdir(parents=True, exist_ok=True)
    audio_name = "audio" + audio.suffix.lower()
    shutil.copyfile(audio, out / audio_name)
    print(f"{title} - {artist}: {audio_ms / 1000:.1f} s, {60000.0 / tps[0][1]:.2f} BPM"
          f"{f' ({len(tps)} red lines)' if len(tps) > 1 else ''}, {n_cells:,} cells")

    spec = getattr(model, "chart_stats", None)
    if spec is None:
        print(f"{a.ckpt} was trained without chart stats", file=sys.stderr)
        return 2
    stats_csv = a.stats_csv or Path("data/chart_stats_v2.csv" if "move_stair" in spec["names"]
                                    else "data/chart_stats.csv")
    table = chartstats.read_stats(stats_csv)
    judge = WindowJudge(a.judge, next(model.parameters()).device)
    taper = tuple(float(v) for v in d.onset_taper.split(","))
    mirror_shares = dict(zip((1, 2, 4), map(float, p.mirror_shares.split(",")), strict=True))
    sample_seed = d.seed if d.sample_seed is None else d.sample_seed
    release_temp = 0.5 if d.release_temp is None else d.release_temp
    written = []
    for i, sr in enumerate(a.sr):
        try:
            stat_key, wanted = sample_stats(table, sr, a.max_ln, a.seed, i, stem)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        buckets = chartstats.encode(spec, wanted)
        share = float(wanted["hold_share"])
        select = judge.scorer(stem, sr, draws=d.select_draws, seed=sample_seed + i)
        # the draw: evaluate.py's generate_song call with the draw's options (no passes)
        tokens = generate_song(model, mel, sr + d.sr_offset, tps, cell_offset, n_cells,
                               steps=d.steps, order=d.order, schedule=d.schedule, mode=d.mode,
                               seed=sample_seed + i, temperature=d.temperature,
                               refine=d.refine, lane_temperature=d.lane_temp,
                               hold_bias=d.hold_bias, min_hold=d.min_hold,
                               release_gap=d.release_gap, lanes=d.lanes, spread=d.spread,
                               empty_bias=d.empty_bias, forward_temperature=d.forward_temp,
                               jack_bias=d.jack_bias, copy_bias=d.copy_bias,
                               copy_min_lag=d.copy_min_lag, holds=d.refine_holds,
                               hold_share=None, hold_up=d.hold_up,
                               release_temperature=release_temp, light=d.light,
                               light_alike=d.light_alike, recheck=d.recheck,
                               recheck_add=d.recheck_add, untangle_wide=d.untangle_wide,
                               untangle_insane=d.untangle_insane, loud_bias=d.loud_bias,
                               loud_side=d.loud_side, stats=buckets, onset_bias=d.onset_bias,
                               onset_taper=taper, rest=d.rest, holes=d.fill_holes,
                               carry=d.carry_rhythm, ln_tidy=d.ln_tidy,
                               carry_keep=d.carry_keep, carry_holds=d.carry_holds,
                               carry_rows=d.carry_rows, sections=d.copy_sections,
                               section_keep=d.section_keep, section_back=d.section_back,
                               section_lanes=d.section_lanes, chord_cap=d.chord_cap,
                               untangle=d.untangle, untangle_move=d.untangle_move,
                               untangle_grades=d.untangle_grades, alike=d.alike,
                               alike_keep=d.alike_keep, strong=d.strong_chords,
                               lane_guidance=d.lane_guidance, select=select,
                               select_k=d.select_k if select else 1)
        # the passes: evaluate.py's post_song call with the passes' options
        tokens = post_song(model, tokens, mel, sr, tps, cell_offset, n_cells,
                           rest_max_run=p.rest_max_run, answer=p.answer,
                           dense=p.dense_taps, dense_repeats=p.dense_repeats,
                           chord_share=None, hold_down_to=p.hold_down,
                           snap=p.snap_releases, mirror=p.mirror_bars,
                           mirror_shares=mirror_shares, repeat=p.repeat_bars,
                           chord_step=p.chord_share_step,
                           chord_temperature=p.chord_share_temp,
                           answer_unit=p.answer_unit, answer_lanes=p.answer_lanes,
                           holds=p.refine_holds, hold_share=share, hold_up=p.hold_up,
                           copy_bias=p.copy_bias, light=p.light,
                           recheck=p.recheck, recheck_add=p.recheck_add,
                           light_alike=p.light_alike, untangle_wide=p.untangle_wide,
                           untangle_insane=p.untangle_insane,
                           copy_min_lag=p.copy_min_lag,
                           min_hold=p.min_hold, release_gap=p.release_gap,
                           seed=sample_seed + i, stats=buckets, rest=p.rest,
                           holes=p.fill_holes, carry=p.carry_rhythm, ln_tidy=p.ln_tidy,
                           carry_keep=p.carry_keep, carry_holds=p.carry_holds,
                           carry_rows=p.carry_rows, sections=p.copy_sections,
                           section_keep=p.section_keep, section_back=p.section_back,
                           section_lanes=p.section_lanes, chord_cap=p.chord_cap,
                           untangle=p.untangle, untangle_move=p.untangle_move,
                           untangle_grades=p.untangle_grades, alike=p.alike,
                           alike_keep=p.alike_keep, strong=p.strong_chords,
                           lane_guidance=p.lane_guidance, lane_temperature=p.lane_temp,
                           release_temperature=release_temp)
        swapped = added = 0
        if a.hands and sr >= HANDS_SR:
            flat = np.asarray(tokens).reshape(-1, K).copy()
            swapped = hand_swap(flat, n_cells)
            added = drop_chords(flat, n_cells, bar_loud, row_strength, DROP_GAIN)
            tokens = flat.reshape(np.shape(tokens))
        unified = 0
        if a.unify:
            tokens, unified = unify_sections(model, tokens, mel, sr, tps, cell_offset, n_cells,
                                             stats=buckets, release_gap=p.release_gap)
        thinned = 0
        if a.hands:
            flat = np.asarray(tokens).reshape(-1, K).copy()
            thinned = thin_chords(flat, n_cells, row_strength, big_share(sr))
            tokens = flat.reshape(np.shape(tokens))
        bad = len(grammar_violations(tokens))
        chart = decode(tokens, make_metas(tps, cell_offset, len(tokens), sr))
        chart.audio_filename = audio_name
        n_drawn = len(chart.notes)
        chart.notes = keep_span(chart.notes, *span)
        n_span = len(chart.notes)
        chart.notes = drop_spans(chart.notes, off_tempo)
        version = f"AI {sr:g}"
        path = out / f"{stem} [{version}].osu"
        write_osu(path, chart, title=title, artist=artist, version=version,
                  creator="rhythm-chart-diffusion", od=8.0, hp=8.0)
        written.append(path)
        lns = sum(n.end_ms is not None for n in chart.notes)
        print(f"  s={sr:g}: {len(chart.notes):,} notes, long notes "
              f"{lns / max(len(chart.notes), 1):.0%} (asked {share:.0%}, train chart "
              f"{stat_key}), grammar violations {bad}"
              f"{f', {n_drawn - n_span} in the quiet lead-in / fade-out left out' if n_drawn > n_span else ''}"
              f"{f', {n_span - len(chart.notes)} in quiet parts in another tempo left out' if n_span > len(chart.notes) else ''}"
              f"{f', {swapped} chord rows swapping hands, {added} notes added in the loudest bars' if swapped or added else ''}"
              f"{f', {unified} bars of sections that come back unified' if unified else ''}"
              f"{f', {thinned} notes out of rows of 3+' if thinned else ''}"
              f" -> {path.name}")
    osz = out / f"{stem}.osz"
    with zipfile.ZipFile(osz, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / audio_name, audio_name)
        for path in written:
            z.write(path, path.name)
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{osz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
