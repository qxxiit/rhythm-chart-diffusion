# Code Architecture

> Map of the `src/` modules and how they fit together.
> Status: ✅ implemented · 🚧 in design · ⚪ not started. Last updated 2026-09-26.

## Overview

```
osu! API ──> [scripts/fetch_metadata.py] ──> beatmapsets.jsonl        ✅
                       │
                       ▼
             [scripts/make_target_list.py] ──> targets.txt            ✅
                       │
                       ▼
             [scripts/download_data.py] ──> *.osz                     ✅
                       │
                       ▼
             [scripts/extract_osz.py] ──> data/raw/{sid}/             ✅
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
audio (.mp3)                      chart (.osu)
       │                               │
       │                    [data/chart_parser.py] ✅
       │                               │
       ▼                               ▼
[data/preprocess.py] 🚧        [data/tokenizer.py] ✅
 mel-spectrogram                  chart tokens
       └───────────────┬───────────────┘
                       ▼
              [data/dataset.py] ⚪
              PyTorch Dataset
                       │
                       ▼
           [training/trainer.py] ⚪
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
[models/transformer.py] ⚪   [models/diffusion.py] ⚪
(Phase 1 baseline)           (Phase 2 main)
          └────────────┬────────────┘
                       ▼
             [evaluation/*.py] ⚪
             F1, mAP, diversity
                       │
                       ▼
             [unity_export/] ⚪
             Unity JSON chart
```

## Module Details

### `src/data/`
- ✅ **`osu_api.py`**: osu! API v2 client (client-credentials auth, beatmapset search with cursor pagination, 429 handling).
- ✅ **`chart_parser.py`**: Parses `.osu` text into `Chart` / `Note` objects — hit objects, timing points, key count, lane derivation, hold notes. See [`DATA_FORMAT.md`](DATA_FORMAT.md).
- ✅ **`tokenizer.py`**: `encode` / `decode` between charts and the `[n_chunks, 384, 4]` token grid (1/12-beat cells re-originated at each red line, vocabulary of 7), `grammar_violations`, and the onset-first collision rule. Full-dataset check: `scripts/validate_tokenizer.py`. See design doc §2.
- ✅ **`chart_writer.py`**: `Chart` → `.osu` that osu! opens as a local mania difficulty.
- ✅ **`cache.py`**: the `data/cache` file layout that the token stage, the mel stage and the Dataset share (no torch).
- ✅ **`dataset.py`**: `ChunkDataset` of (x0, mel, s, b) chunks read from `data/cache`.
- ✅ **`audio.py`**: decodes audio so that sample 0 is where osu! puts 0 ms. mp3 files are decoded without the decoder's own gapless trim and then trimmed by the rule osu!'s BASS follows (read from the LAME / Xing / VBRI tag); checked sample-exact against BASS 2.4.17 on synthetic files, and on real files with `scripts/check_decoder.py --bass`.
- ✅ **`mel.py`**: fixed-hop log-Mel (22,050 Hz, n_fft 512, hop 128, 80 Slaney bands, log(x + 1e-6), frame k centred on sample 128k), one file per audio file in `data/cache/logmel/`, read on each chart's grid at `BeatGrid.frame_times` (4 frames per token cell) and standardized per song and band. `FakeMelStore` serves the plumbing-only mel with `--fake-mel`.

- ✅ **`chartstats.py`**: a chart's style as inputs: long-note share, jack and trill rates (full-v4), and the stair rate, the long notes' length and the chord share (ps-v1), in 8 quantile buckets with a null bucket (`scripts/build_chart_stats.py [--more]`).
- ✅ **`structure_input.py`**: a song's structure per bar and the chart of a section's first time as extra audio channels (ps-v2, not taken; `scripts/structure_cache.py`).

> Data acquisition currently lives in `scripts/` rather than `src/data/`, since each stage is a standalone batch job with its own resume state. Reusable pieces (API client, parser) are in `src/data/`.

### `src/models/`
- ✅ **`diffusion.py`**: D-32 denoiser (Conv1D audio encoder, 6 blocks of self-attention + cross-attention + FFN, SR and tempo embeddings, ~6.87M parameters; with the stems as audio and six chart stats as inputs 6.95M: ps-v1, the frozen system's model), the absorbing forward process and the continuous-time loss. Design doc §4.7-4.10; deliberate differences are listed in the module docstring.
- ✅ **`sampler.py`**: reverse process with grammar-constrained unmasking (random, confidence, or noisy order: confidence ranked with annealed Gumbel noise, MaskGIT's choice temperature) and song generation by continuation or independent chunks (§4.8). Default: random order, T = 128 (DECISIONS 2026-09-29). Also `order="block"` (beats left to right, semi-autoregressive), `steps=0` (one cell per forward pass: no two cells drawn from one prediction), `spread` (cells that open together come from different beats) and `empty_bias` (fewer or more notes). `forward_lanes` (generate_song `lanes="forward"`) chooses the lanes of every tap row once more, left to right, with the lanes before it as chosen and the later lanes hidden but the later empty rows visible; `refine_lanes` (`refine=`) re-chooses them afterwards with the whole rest of the chart visible. Both keep rhythm, chord sizes and holds. `clean_holds` (on by default) turns holds that are short for the target SR into taps and moves releases back from the next press in their lane, by rules taken from human charts (`HOLD_RULES`, `docs/_stats/hold_stats.csv`); `hold_bias` sets how readily holds start (-inf: none).
- ✅ **`judge.py`**: the judge (a classifier two-sample test): the denoiser as trunk on the clean window, a linear score per row, the window's logit their mean; `view_tokens` shows every chart with part of it taken away alike (taps, rhythm, holds). `scripts/judge.py` trains and scores it, 5 folds by song.
- ✅ **`select.py`**: a judge choosing among draws: every window drawn k times and the draw the song's held-out fold judge finds most human kept (`evaluate.py --select-judge J --select-k 4`). The judge that chooses is never the one that scores.
- ✅ **`hands.py`**: passes for new songs, no model: runs of split chords swap hands, the loudest bars take a few more notes, 3- and 4-note chords on weak sounds thinned (`generate_system.py --hands`).
- ⏸ **`transformer.py`**: AR-4 / AR-32 baselines (Yi et al. setting): on hold, generator first (DECISIONS 2026-09-30).

### Training (`scripts/train.py`) ✅
AdamW, warmup + cosine, gradient clipping and accumulation, bf16 autocast on CUDA, validation at fixed mask ratios, `last.pt` / `best.pt`, `--resume`, optional wandb, and `--overfit N` with a rebuild check. `--row-mask p`: a share p of chunks is masked by whole rows (all lanes) instead of cell by cell. `--chart-stats data/chart_stats.csv`: the chart's own long-note share, jack rate and trill rate as inputs (8 train-quantile buckets each, an embedding table per stat summed into the s/b condition, dropped all 0.15 then each 0.15; the edges are saved in the checkpoint as `chart_stats`). Plain `argparse`; the Hydra configs are not used.

### `src/evaluation/`
- ✅ **`metrics.py`**: onset F1 at ±20/±50 ms with lanes on or off (greedy one-to-one matching, closest pairs first) and the grammar violation rate.
- ✅ **`sr.py`**: local star rating with rosu-pp (pinned in `requirements.txt`); `scripts/check_sr.py` measures how closely it tracks the API's SR.
- ✅ **`holds.py`**: long-note share of onsets, mean length, share shorter than 1/4 beat, and re-presses within 2 cells of a release, per chart; `scripts/hold_stats.py` gives the human levels by grade.
- ✅ **`structure.py`**: rho over bar pairs (all / in / cross / far) from bar self-similarity of standardized log-Mel and of the note grid (§4.11-2).
- ✅ **`patterns.py`**: pattern clarity by periodicity (§4.11-2b): runs of repeating lane motifs at one snap, their coverage (and the chance level of the same rhythm), length, and one-note breaks. Parameters are frozen before model output is scored. `motion_pred`: how predictable the lane motion is with no pattern names (share of bits an online context model saves over the same chart with lanes redrawn). `move_shares`: the kinds of lane motion (stairs, trills, jacks, 1-4 leaps, chords).
- ✅ **`oracle.py`**: a chart's notes on new positions (no onset of the mapset's other charts within 5 ms) taken out or moved to the nearest such onset within 1/4 beat, the other charts as the oracle: a ceiling, never a pass (`scripts/set_positions.py`).
- `scripts/human_baselines.py`: human-chart levels of pattern clarity by grade, chart similarity by bar distance (for rho_far's k), human rho.
- ⚪ long-note mAP@tIoU: deferred.

> Evaluation is shared by both models and should be written once, before either is trained, so baseline and diffusion numbers are directly comparable.

### `src/unity_export/` ⚪
- **`chart_to_json.py`**: Converts model output tokens to the team's Unity JSON chart format.

### `src/utils/` ⚪
- **`logging.py`**: wandb wrapper, structured logging.

## Config (Hydra)

Configs live in `configs/`. Composition:

```yaml
# configs/config.yaml (default)
defaults:
  - model: transformer_baseline
  - data: osu_mania_4k
  - training: default
  - _self_
```

```bash
# Override at the command line:
python scripts/train.py model=diffusion training.batch_size=8
```

> Hydra is wired into `configs/` but not yet used by any running script; the data pipeline scripts take plain `argparse` flags. They will be migrated when training begins.

## Entry Points (`scripts/`)

```bash
# Data pipeline — run in this order
python scripts/fetch_metadata.py       # ✅ metadata for all ranked mania sets
python scripts/make_target_list.py     # ✅ filter to sets with 4K difficulties
python scripts/download_data.py        # ✅ fetch .osz (mirror fallback, resumable)
python scripts/extract_osz.py          # ✅ keep 4K .osu + audio, discard the archive
python scripts/build_catalog.py        # ✅ catalog.csv reference table
python scripts/check_osz.py            # ✅ integrity check on downloaded archives

# Model pipeline
python scripts/validate_tokenizer.py   # ✅ tokenizer invariants on every chart
python scripts/build_manifest.py       # ✅ data/manifest.csv: key, split (by audio_key), SR
python scripts/preprocess_data.py      # ✅ token cache
python scripts/preprocess_data.py --mel --splits train val --train-groups 600
                                       # ✅ log-Mel of a 600-song subset + val (drop the flags: all)
python scripts/check_decoder.py        # ✅ audio census (mp3 tags); --bass PATH: compare with osu!'s decoder
python scripts/check_alignment.py      # ✅ notes vs audio onsets, by mp3 tag and on the token grid
python scripts/train.py --overfit 10   # ✅ milestone check; drop --overfit for a full run
python scripts/build_style.py          # ✅ data/style.csv: genre (set) and mapper (beatmap user_id)
                                       #    per chart; train.py --style data/style.csv conditions on them
python scripts/build_chart_stats.py    # ✅ data/chart_stats.csv: long-note share, jack and trill rate per
                                       #    chart; train.py --chart-stats conditions on them (chartstats.py)
python scripts/sample.py --ckpt ... --key ...   # ✅ a dataset song -> .osu, and an .osz with the beatmap's files
python scripts/generate.py --audio X.mp3 --sr 3.5   # ✅ any audio file -> .osz (--bpm/--offset,
                                       #    --timing X.osu, or a constant tempo estimated from the audio)
python scripts/playtest_pack.py --ckpt ...      # ✅ blind packs: human (tokenized) and AI charts as A/B/C;
                                       #    --pairs: human + one AI chart per song (forced choice);
                                       #    --single --from-run R --versions 2: one chart per song
                                       #    (the primary endpoint), a saved run's or the human one
                                       #    --score answers.csv ratings_*.csv summarizes the ratings
python scripts/evaluate.py --ckpt ...  # ✅ F1, violations, SR error, rho, pattern clarity, cost
                                       #    --per-song: one chart per song; ci95_* bootstrap intervals
                                       #    --sample-seed N: same charts, other sampler draws (replicate)
                                       #    --lanes forward [--forward-temp T], --refine N, --order block,
                                       #    --spread, --steps 0, --empty-bias X, --jack-bias X,
                                       #    --copy-bias X (bar copies), --refine-holds / --hold-share
                                       #    X|oracle (long notes again), --loud-bias X [--loud-side both]:
                                       #    sampler options; --style oracle|none (+ --style-guidance W) for
                                       #    a style model; --stats oracle|sample|ln=X,... for a chart-stats
                                       #    model (+ --style-guidance W, --lane-guidance W: guidance in
                                       #    the lane passes only);
                                       #    charts.npz keeps the generated tokens, and
                                       #    --from-charts DIR scores those (after --copy-bias) again
python scripts/rescore.py RUN ...      # ✅ pattern / long-note columns again from a run's charts.npz
python scripts/compare_runs.py REF RUN ...    # ✅ evaluate runs paired over their songs, 95% intervals
                                       #    (--by-grade, --by-genre); per style number, the correlation
                                       #    with the human chart over songs and the spread over songs
python scripts/audio_ablation.py --ckpt ...   # ✅ val CE with the audio replaced (other song, flat, shifted)
python scripts/pattern_probe.py --ckpt ...    # ✅ lane choice of hidden human rows: full, thinned,
                                       #    and the views of the left-to-right passes (past+rhythm, past)
python scripts/hold_stats.py           # ✅ long notes in human charts by grade (share, length, release gaps)
python scripts/human_baselines.py      # ✅ human levels of the §4.11 metrics (train split)
python scripts/check_sr.py             # ✅ local SR vs API SR, and what tokenization moves
python scripts/tempo_density.py        # ✅ tempo vs notes per beat inside each SR grade
python scripts/corrupt_test.py --split val --per-song   # ✅ the metrics against 9 corruptions x 3
                                       #    doses of the human charts (docs/EVALUATION.md);
                                       #    --write-runs: runs for judge.py --score;
                                       #    --other-human: another human chart (the control)
python scripts/judge_vs_diag.py --judge J --run R      # ✅ what of the judge's per-song scores
                                       #    the diagnostics explain (ridge R^2 over 5 folds)
python scripts/results_table.py RUN ... [--judge J ...]  # ✅ the one results table: judge
                                       #    columns, diagnostics as the share inside the human band
                                       #    (--songs-of RUN: every row on that run's songs)
python scripts/merge_shards.py RUN     # ✅ puts evaluate.py --shard K/N runs together (N processes
                                       #    sharing the GPU, the songs shared by length; the charts
                                       #    are the one-process run's)
python scripts/train.py [--init C] --chart-stats data/chart_stats_v2.csv --stats-names N,...
                                       # ✅ more chart stats for a model (build_chart_stats --more:
                                       #    move_stair, hold_beats, chord_share); with --init the
                                       #    new ones at zero (widen_stats)
python scripts/evaluate.py ... --stats oracle,stair=0.35,lnlen=2
                                       # ✅ the human chart's stats with some set (a probe)
python scripts/evaluate.py --from-charts R ... --chord-share oracle [--chord-share-step S]
    [--chord-share-temp T] [--mirror-bars]
                                       # ✅ the chord share part of the way, in a drawn order;
                                       #    bars mirrored where the rhythm repeats (mirror_bars)
python scripts/evaluate.py --from-charts R ... --mirror-bars [--mirror-shares S1,S2,S4]
    [--repeat-bars]                  # ✅ the mirrors' shares at lags 1, 2, 4; the same bar
                                       #    again 4 bars later (mirror_bars, flip off)
python scripts/bar_copies.py RUN ...   # ✅ bars mirrored / the same again, runs and human charts
python scripts/playtest_pack.py --single --split test --songs 16 --max-seconds 120 \
    --max-hold-share 0.3 --list-songs F    # ✅ the songs a pack would take, their keys to F;
                                       #    SONGS=F sh scripts/system.sh test 0 draws only
                                       #    those (evaluate.py --keys-file), then --keys
python scripts/generate_system.py --osz SET.osz --sr 2.5 3.5 4.5
                                       # ✅ the system (system.sh's two stages) on a new song:
                                       #    its audio and red lines; stats of a train chart
python scripts/set_positions.py --run R --mode drop|snap|same --out O
                                       # ✅ R's notes on new positions out or moved,
                                       #    the set's other charts as the oracle (val)
sh scripts/system.sh [SPLIT] [N]      # ✅ the system as decided: the draw chosen by sel_holds,
                                       #    then the passes (outputs/system/SPLIT_nN.path)
python scripts/evaluate.py --from-charts R --hold-share oracle ... --dense-taps T [--dense-repeats]
                                       # ✅ in songs whose hold share target is under T, long
                                       #    notes of half a beat or less where the chart is
                                       #    busy (4+ onsets a beat) become taps (dense_taps)
                                       #    --dense-repeats: only those next to another in their lane
python scripts/evaluate.py --from-charts R --relane ... --lane-inner-temp T [--lane-unit 12]
                                       # ✅ the lanes drawn again, each unit's first onset row at
                                       #    --lane-temp, its later ones at T (unit_temperature)
python scripts/judge.py --ckpt C --ai R [--view taps|rhythm|holds --sr view] [--stop-bounds B,B]
                                       # ✅ the judge (8-bar windows, 5 folds by audio); --view: what
                                       #    of the charts it sees; --stop-bounds: stop once decided;
                                       #    --max-folds K; --eval-epochs: the auc after every epoch
                                       #    (a stems C reads the stems: its trunk judges)
python scripts/judge_table.py J ...    # ✅ judges of one run side by side, also on the songs they
                                       #    all have, each minus the row above (nested views)
python scripts/evaluate.py ... --select-judge J --select-k 4
                                       # ✅ every window drawn k times, the draw the song's
                                       #    held-out fold judge (judge.py --save-models,
                                       #    src/models/select.py) finds most human kept
python scripts/evaluate.py ... --lanes forward --refine 2 --lane-select-judge J
                                       # ✅ 4 versions of the lanes, every span the one the
                                       #    judge finds most human, the seams drawn again
                                       #    (sampler.choose_lanes); with --from-charts on a
                                       #    run's saved charts (sampler.relane_song)
python scripts/evaluate.py ... --select-judge J1 J2      # ✅ windows chosen by judges together
                                       #    (each over its gap, summed)
python scripts/evaluate.py ... --n 240 --reuse R
                                       # ✅ run R grown to more songs, its own kept as they are
python scripts/evaluate.py ... --from-charts R --relane --lane-temp T [--lane-guidance G]
                                       # ✅ a saved run's lanes drawn again at other settings,
                                       #    then the passes given (sampler.relane_song)
python scripts/select_watch.py --logs L --judge J --pids P [--field lane]
                                       # ✅ stops such a drawing after 30 songs when the
                                       #    choice moves little
python scripts/diag_judge.py RUN ...   # ✅ the diagnostics as a judge: a run's charts told
                                       #    from the human ones by all the diagnostics at once
                                       #    (auc, paired, what it leans on); seconds, aggregate only
python scripts/evaluate.py ... --from-charts R --rest 1 --rest-max-run 8 --answer 0
                                       # ✅ the rest pass never leaves 8 empty beats around a
                                       #    bar it clears; every beat offered the rhythm of
                                       #    the one before (sampler.answer_beats)
python scripts/train.py --init C --stems ...   # ✅ C's weights and config, its audio input
                                       #    widened to the stems' 144 channels with zero
                                       #    weights (diffusion.widen_audio); a model reads its
                                       #    first config.n_mels channels (mel.open_mel stems=)
python scripts/regress.py BASE_RUN [CANDIDATE_RUN ...] --out sheet.md
                                       # ✅ the regression sheet: every complaint from play as a
                                       #    row against the human charts; a candidate flagged
                                       #    where it is further from them than the base (a warning)
python scripts/playtest_swap.py list|build ...
                                       # ✅ the main playtest's pack: a song out when either of its
                                       #    charts has a lane imbalance over 1.5, the nearest in SR
                                       #    in; packs of 8 songs (prints nothing of the key)
python scripts/trim_quiet.py SET.osz   # ✅ a generated set's notes in the near-silent lead-in and
                                       #    fade-out taken out (generate_system.py does it itself)
python scripts/stems.py [--shard K/N] [--limit N]
                                       # ✅ htdemucs's 4 stems of every cached audio file as a
                                       #    16-band log-Mel each on the mel cache's frames
                                       #    (data/cache/stems/, val and test first, resumable;
                                       #    demucs from outputs/patches_1108/start_stems_speed.sh)
```

## Known issues

- `download_data.py` decides "already done" from the presence of `data/osz/{sid}.osz`, but `extract_osz.py` deletes archives after extraction — so a rerun re-downloads everything. Should check `data/raw/{sid}` instead. See [`DECISIONS.md`](DECISIONS.md).
- Progress logs are buffered (no `flush()`), so long runs look stalled; check file mtimes rather than the log.
