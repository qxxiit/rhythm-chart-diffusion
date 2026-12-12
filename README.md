# Audio-Conditioned Discrete Diffusion for Rhythm Game Chart Generation

> Discrete diffusion model for generating rhythm-game charts from audio.
> POSTECH UGRP 2026. **Open source** from day one — contributions and feedback welcome.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)](MASTERPLAN.md)

## Overview

Rhythm game charts (note placement data) are normally authored by hand, taking hours to tens of hours per song. This project develops an automatic chart generation system: given an audio file (mp3/wav), the model produces a playable osu!mania 4K chart.

Existing learning-based approaches generate charts token by token (autoregressive) or in a continuous space that is rounded afterwards. We use **masked discrete diffusion** instead: the note grid of an 8-bar window starts fully masked and is filled in over 128 steps, conditioned on the audio (the mix and four separated stems), the target star rating (SR), the tempo and the chart's style. Each window is drawn several times and a judge keeps one draw; passes then act on the whole song.

The question the project is judged by: **can a player tell our chart from the human chart of the same song and difficulty?** ([`docs/EVALUATION.md`](docs/EVALUATION.md)). So far the answer is yes: the frozen system is still told apart (below). The autoregressive baseline (Yi et al., ISMIR 2023) was planned and not run, the generator coming first since Sep 30, so nothing here says that diffusion beats autoregression. A write-up of the whole project: [`docs/paper/paper.pdf`](docs/paper/paper.pdf) (draft; the same text as [`paper.md`](docs/paper/paper.md)); [`MASTERPLAN.md`](MASTERPLAN.md) has the plan and what became of it.

## Status (Dec 2026)

| Phase | Status |
|---|---|
| Phase 0 — Setup & data pipeline | ✅ Complete (Aug 2026) |
| Phase 1 — Problem formulation & baseline | ✅ Formulation, tokenizer, split, audio pipeline, evaluation; the AR baseline not run (on hold since Sep 30) |
| Phase 2 — Discrete diffusion | ✅ D-32 denoiser (6.95M parameters); ps-v1 (the mix and four stems as audio, six chart stats as inputs) is the frozen system's model |
| Phase 3 — Ablation | ✅ Sampler, passes, judges and inputs tried run by run, each prediction written before its result: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). Not run: training without the SR or the tempo, sampling without the grammar |
| Phase 4 — User study | 🟡 System frozen Dec 9; the main blind playtest (30 players, 8 test songs each) Dec 12 – 14 |
| Phase 5 — Paper | 🟡 Draft: [`docs/paper/paper.pdf`](docs/paper/paper.pdf); the final report is due Jan 5, 2027 |

### How close it is

Judges (classifier two-sample tests, `scripts/judge.py`) learn to tell a system's charts from the human charts of the same songs, 8 bars at a time; an AUC of 0.5 means they cannot. On the test split (281 songs, the judges trained on all of them, 95% intervals over songs):

| | full view | taps view (long notes as taps) |
|---|---|---|
| full-v4 alone (one draw a window; no choice, no passes) | 0.922 | 0.876 |
| + every window chosen among 4 draws | 0.855 | 0.777 |
| + the passes: the system of Nov 23 | 0.863 [0.839, 0.884] | 0.776 [0.744, 0.807] |
| **the frozen system (ps-v1, Dec 9)** | 0.866 [0.845, 0.884] | 0.786 [0.759, 0.812] |
| the frozen system, by judges from its own trunk | 0.891 [0.874, 0.908] | 0.827 [0.806, 0.848] |

The charts are not yet indistinguishable. How to read the table (EXPERIMENTS 2026-11-22 to 2026-12-08):

- Choosing among draws is the one stage the judges credit (-0.067). The passes move the diagnostics (sections that come back, long notes) and not the judges.
- A judge's AUC grows with the songs it learned from (0.731 with 60 songs, 0.863 with 281), and a judge favours the model its trunk came from (ps-v1's judges read the Nov 23 system at 0.911). Runs are compared at equal sizes and by both trunks.
- The judges see rhythm, note placement, chords and long notes and are weak on lane patterns, so those are decided by playing. ps-v1 replaced full-v4 by blind play, against the diagnostics.

What is still wrong on test: fast jacks (0.467 of the jacks against the human charts' 0.245), onset rows on positions no other chart of the song uses (0.138 against 0.051), a long empty stretch in 9.6% of the songs, lanes out of balance in 3.2% of the charts (human 0.7%). The test split was read twice (Nov 23 and Dec 9); nothing was chosen on it in between.

The main blind playtest: 16 test songs, 8 a player, one chart a song (the human one or the system's, the player not told which), answered from 0 (surely the model's) to 10 (surely a human's). Its result will stand here.

### The system

`CKPT=outputs/ps-v1/best.pt DRAWX="--hold-bias 0" CHORDS="--chord-cap 2" sh scripts/system.sh test 0` makes the frozen system's charts for a split's songs (DECISIONS 2026-12-08; without the three settings it is the system of Nov 23, full-v4's):

1. **Draw.** ps-v1, each window drawn four times; a judge that sees the long notes (`sel_holds`) keeps the draw it finds most human. Cosine schedule (128 steps), the lanes decided row by row and refined twice, quiet bars thinned, fewer note starts where nothing in the music starts.
2. **Passes on the whole song.** Rhythms carried over and sections that come back copied, bars that sound alike aligned, long notes up to the human chart's share, rests and holes, light bars in Easy and Normal, jacks untangled, the chord cap in Easy, no long empty stretch, in songs whose human chart is mostly taps a short long note repeated in its lane in a busy part made a tap, bars that repeat an earlier bar's rhythm mirrored as often as in the human charts, and long notes let go as the next note comes.

The choosing judge is trained first on a plain cosine draw of the val songs (`python scripts/judge.py --ckpt outputs/full-v4/best.pt --ai <the draw> --view holds --sr human --epochs 2 --save-models --name sel_holds`; `outputs/` is not in git). The run scripts of every experiment are in [`experiments/runs/`](experiments/runs/) with a one-line outcome each.

### Dataset (built Aug 2026)

| | |
|---|---|
| Ranked osu!mania beatmapsets surveyed | 7,363 |
| Sets containing 4K difficulties | 5,882 |
| Sets downloaded | 5,882 (0 failures) |
| **4K charts (`.osu`) parsed** | **18,452** (0 parse failures) |

Collection, extraction, and parsing are fully scripted and reproducible. Raw beatmap data is **not redistributed** — the pipeline downloads from the official API and community mirrors using the beatmapset ID list, so anyone can rebuild the same dataset from scratch.

## Quick Start

### Requirements

- Python ≥ 3.11
- PyTorch ≥ 2.0 (CUDA or MPS)
- ~30 GB free disk space (`.osz` archives are discarded after extracting 4K charts and audio)
- osu! API v2 credentials (`OSU_CLIENT_ID`, `OSU_CLIENT_SECRET`) — register an OAuth application at <https://osu.ppy.sh/home/account/edit>

### Setup

```bash
git clone https://github.com/qxxiit/rhythm-chart-diffusion.git
cd rhythm-chart-diffusion

# Environment (choose one)
conda env create -f environment.yml && conda activate rhythm-chart   # Option A
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt   # Option B

cp .env.example .env    # then fill in OSU_CLIENT_ID / OSU_CLIENT_SECRET

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Building the Dataset

The pipeline runs in four stages; each step is resumable and skips work already done.

```bash
# 1. Fetch metadata for all ranked mania beatmapsets (cursor pagination, resumable)
python scripts/fetch_metadata.py

# 2. Filter to sets containing 4K difficulties -> data/metadata/targets.txt
python scripts/make_target_list.py

# 3. Download .osz archives (mirror fallback, rate limited, logged)
python scripts/download_data.py --output data/osz

# 4. Extract 4K .osu charts + audio only, discard the rest
python scripts/extract_osz.py
python scripts/build_catalog.py       # -> data/metadata/catalog.csv
```

Downloading the full set takes several hours. Run steps 3 and 4 concurrently to keep disk usage flat — `extract_osz.py` removes each archive once its charts are extracted.

### Parsing Charts

```python
from src.data.chart_parser import parse_osu

chart = parse_osu("data/raw/1154776/xxx.osu")
chart.key_count   # 4
chart.bpm         # 202.0
chart.notes       # [Note(time_ms, lane, end_ms), ...]  end_ms set for hold notes
```

### Training and Inference

```bash
python scripts/build_manifest.py        # data/manifest.csv: cache key, split by song, SR
python scripts/preprocess_data.py       # token cache
python scripts/preprocess_data.py --mel # log-Mel per audio file (see docs/ARCHITECTURE.md)
python scripts/stems.py                 # htdemucs's 4 stems per audio file (about 20 h for the whole set)
python scripts/build_chart_stats.py --more --out data/chart_stats_v2.csv
                                        # six stats per chart: long-note share and length, jack, trill
                                        # and stair rates, chord share
python scripts/train.py --stems --chart-stats data/chart_stats_v2.csv \
    --stats-names hold_share,move_jack,move_trill,move_stair,hold_beats,chord_share \
    --row-mask 0.5 --steps 60000 --lr 3e-4 --warmup 1000 --val-every 2000 --run ps-v1
                                        # ~3.5 h on an M-series MacBook (MPS)

python scripts/evaluate.py --ckpt outputs/ps-v1/best.pt --per-song --n 0    # F1, SR error, patterns
python scripts/judge.py --ckpt outputs/ps-v1/best.pt --ai <eval dir>        # the C2ST judge
python scripts/diag_judge.py <eval dir> ...                                 # the diagnostics judge
python scripts/regress.py <base eval dir> <candidate eval dir> --out sheet.md   # the regression sheet
sh scripts/system.sh val 120            # the system on 120 val songs (the frozen one's settings: above)
python scripts/playtest_pack.py --single --from-run <eval dir> ...          # a blind playtest pack
```

full-v4, the model of the Nov 23 system, is the same recipe without the stems and with three stats: `build_chart_stats.py` and `train.py --row-mask 0.5 --chart-stats data/chart_stats.csv --steps 60000 --val-every 2000 --run full-v4`. Every option of `evaluate.py` (the passes on saved charts with `--from-charts`, the views and judges) is listed in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The cache layout is in `src/data/cache.py`. Not implemented: the AR baselines (on hold).

### Make a chart for your own song

```bash
python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --audio "song.mp3" --sr 2.5 3.5 4.5
                                        # the tempo guessed from the audio (printed: check it)
python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --audio "song.mp3" --bpm 174 --offset 1234
python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --audio "song.mp3" --timing timed.osu
                                        # the red lines of an .osu timed in the osu! editor
python scripts/generate_system.py --ckpt outputs/ps-v1/best.pt --osz "set.osz"
                                        # a beatmap set's audio and red lines (its charts are not used)
```

Writes one 4K difficulty per star rating and an `.osz` under `outputs/generated_system/`; open it with osu! (lazer: double-click). This is the frozen system on a new song: each window chosen among 4 draws by the judge, then the passes. A new song has no human chart, so its chart stats are a train chart's of about that SR (long notes at most 0.3 of the onsets, `--max-ln`), the near-silent lead-in and fade-out get no notes, a section that comes back takes the chart of its first time, and from SR 3 streams of chords swap hands. It needs the checkpoint, the choosing judge (`outputs/judge/sel_holds`), `data/chart_stats_v2.csv` and demucs for the stems. The same song, seed and flags give the same chart. The tempo estimate assumes one constant tempo: for songs whose tempo changes, time the song in the osu! editor and pass `--timing`. `scripts/generate.py` is the October path (one draw a window, no judge), where the long-note share is asked for directly (`--stats ln=0.4`).

## Repository Structure

```
src/
  data/               # osu! API client, chart parser, tokenizer, mel and stems, datasets
  models/             # the denoiser (diffusion.py), the sampler and its passes, judges
  training/           # training loop, losses
  evaluation/         # F1, SR, patterns, long notes, playability, structure
  unity_export/       # (planned) model output to Unity JSON
scripts/              # entry points; scripts/system.sh is the system
experiments/runs/     # the run script of every experiment, with an index
docs/                 # architecture, data format, evaluation, decisions
docs/experiments/     # the experiment log, one file a month (index: docs/EXPERIMENTS.md)
docs/paper/           # the paper draft: paper.md and paper.pdf (sh docs/paper/build.sh)
notebooks/            # exploration and chart visualization
paper/                # reading notes (the paper draft is in docs/paper/)
tests/
data/, outputs/       # not in git: the dataset (rebuilt by the pipeline) and every run
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for module details, [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) for the chart representation, and [`docs/DECISIONS.md`](docs/DECISIONS.md) for design decisions and known technical debt.

## Citation

```bibtex
@misc{rhythm-chart-diffusion-2026,
  title  = {Rhythm Game Chart Generation via Audio-Conditioned Discrete Diffusion},
  author = {Moon, Jeonghyun and Ji, Hyunwoo and Pyo, Youngbok},
  year   = {2026},
  note   = {POSTECH UGRP},
  url    = {https://github.com/qxxiit/rhythm-chart-diffusion}
}
```

## References

- [1] Donahue, Lipton, McAuley. *Dance Dance Convolution.* ICML 2017.
- [2] Takada et al. *GenéLive!: Generating Rhythm Actions in Love Live!* AAAI 2023.
- [3] Yi, Lee, Lee. *Beat-Aligned Spectrogram-to-Sequence Generation of Rhythm-Game Charts.* arXiv:2311.13687, 2023.
- [4] Austin et al. *Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM).* NeurIPS 2021.
- [5] Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.

## License

MIT License — see [`LICENSE`](LICENSE). The license covers this code only; beatmap content remains under its original authors' terms and is not distributed here.

## Contributing

This is primarily a student research project, but we welcome:
- Issue reports (bugs, unclear documentation, dataset/preprocessing edge cases)
- Suggestions on model design, evaluation metrics, or related literature
- PRs for fixes or improvements (please open an issue first to discuss)

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for workflow conventions.

## Acknowledgments

- Mentor: Prof. Wonhwa Kim (POSTECH CSE)
- POSTECH Center for Innovative Education (UGRP)
