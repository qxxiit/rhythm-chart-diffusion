"""Where in the song a bar is, as model input (train.py --struct), and the chart of the bars the
music came from when it comes back.

A model that reads these gets, after the mix's 80 bands and the stems' 64 (mel.MelStore):
    12 structure channels, one value a bar (bar_features), the same on every frame of the bar
     9 reference channels (ref_rows): where the bar's music was heard before (structure.
       section_runs: 4+ bars, 8+ bars later), the chart those bars have: an onset and a held
       note a lane, and a flag. In training they are the human chart's own earlier bars
       (dropped a share of the time); while sampling, the bars already drawn (sampler).
So the model can tell an intro from a chorus, the bar before a drop from the bar after, and a
chorus that returns can be charted as the chorus was. The user, 11/30: the model should know the
song's structure (before a drop, a chorus, an outro); before it the model saw 8 bars with no
place in the song, and the choruses were made alike by a pass (copy_sections).

The structure channels of a bar (all from the mix's bands on the token grid, norm "song"):
    0  place in the song, 0..1          1  bars from the start, / 64 (64 at most)
    2  bars to the end, / 64            3  loudness under the song's p90 bar, / 2
    4  the 4 bars before, the same      5  the next bar          6  the next 4     7  the next 8
    8  how new: 1 - similarity to the bar before
    9  how much heard before: the best similarity to a bar 8+ bars back
    10 how many bars 8+ back sound like it (similarity 0.5+), / 8 (8 at most)
    11 the lag in bars to the bars its reference is taken from, / 256 (0: none)
"""

from __future__ import annotations

import numpy as np

from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START, K, TAP
from src.evaluation.structure import section_runs, ssm_audio

N_AUDIO = 80                     # the mix's bands: what the features are computed from
STRUCT_CH = 12
REF_CH = 2 * K + 1
LAG = STRUCT_CH - 1              # the structure channel that carries the reference's lag
LAG_SCALE = 256.0
REF_MIN_LAG = 8                  # bars: a window is 8 bars, so a reference is always drawn already
REF_SIM = 0.5
QUIET = -4.0                     # the loudness given to the bars past the song's ends


def bar_features(frames: np.ndarray, n_cells: int, r: int = 4) -> np.ndarray:
    """float32 [n_bars, STRUCT_CH] for the song's whole bars (n_cells // BAR), from its frames
    on the token grid ([>= n_bars * BAR * r, >= 80]: only the first 80 channels are read)."""
    n_bars = n_cells // BAR
    out = np.zeros((n_bars, STRUCT_CH), dtype=np.float32)
    if n_bars == 0:
        return out
    x = np.asarray(frames[:n_bars * BAR * r, :N_AUDIO], dtype=np.float32)
    loud = x.reshape(n_bars, -1).mean(axis=1)
    rel = np.clip(loud - np.percentile(loud, 90), QUIET, 1.0)
    pad = np.concatenate([np.full(4, rel[0]), rel, np.full(8, QUIET)])
    b = np.arange(n_bars)
    out[:, 0] = b / max(n_bars - 1, 1)
    out[:, 1] = np.minimum(b, 64) / 64
    out[:, 2] = np.minimum(n_bars - 1 - b, 64) / 64
    out[:, 3] = rel / 2
    out[:, 4] = np.array([pad[i:i + 4].mean() for i in b]) / 2
    out[:, 5] = pad[b + 5] / 2
    out[:, 6] = np.array([pad[i + 5:i + 9].mean() for i in b]) / 2
    out[:, 7] = np.array([pad[i + 5:i + 13].mean() for i in b]) / 2
    if n_bars >= 2:
        s = ssm_audio(x, n_bars)
        out[1:, 8] = 1 - s[b[1:], b[1:] - 1]
        for i in range(REF_MIN_LAG, n_bars):
            past = s[i, :i - REF_MIN_LAG + 1]
            out[i, 9] = past.max()
            out[i, 10] = min(int((past >= REF_SIM).sum()), 8) / 8
        if n_bars > REF_MIN_LAG:
            lag = np.zeros(n_bars)
            for first, m, d in section_runs(s, sim=REF_SIM, min_lag=REF_MIN_LAG):
                free = lag[first:first + m] == 0
                lag[first:first + m][free] = d
            out[:, LAG] = lag / LAG_SCALE
    return out


def struct_frames(feats: np.ndarray, start_row: int, n_rows: int, r: int = 4) -> np.ndarray:
    """float32 [n_rows * r, STRUCT_CH + REF_CH]: the structure channels of the token rows
    [start_row, start_row + n_rows) (zeros outside the song's whole bars), the reference
    channels zero (ref_rows fills them)."""
    out = np.zeros((n_rows, STRUCT_CH + REF_CH), dtype=np.float32)
    bars = (start_row + np.arange(n_rows)) // BAR
    ok = (bars >= 0) & (bars < len(feats))
    out[ok, :STRUCT_CH] = feats[bars[ok]]
    return np.repeat(out, r, axis=0)


def lag_rows(struct: np.ndarray) -> np.ndarray:
    """[n] the reference's lag in token rows for each row, from its structure channels
    ([n, >= STRUCT_CH]: one line a row)."""
    return np.rint(np.asarray(struct)[:, LAG] * LAG_SCALE).astype(np.int64) * BAR


def ref_rows(song: np.ndarray, lags: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """float32 [hi - lo, REF_CH]: for the token rows [lo, hi) of song ([rows, K] tokens), what
    the row `lag` rows before has: an onset a lane (a tap or a long note's start), a held note
    a lane (its body or end), and 1 where there is a reference (lags [hi - lo], 0: none; a
    source before the song or not drawn yet, MASK or PAD, gives no onset and no hold)."""
    out = np.zeros((hi - lo, REF_CH), dtype=np.float32)
    rows = np.arange(lo, hi)
    src = rows - np.asarray(lags)
    ok = (np.asarray(lags) > 0) & (src >= 0) & (src < len(song))
    if not ok.any():
        return out
    tok = np.asarray(song)[src[ok]]
    out[ok, :K] = np.isin(tok, (TAP, HOLD_START))
    out[ok, K:2 * K] = np.isin(tok, (HOLD_BODY, HOLD_END))
    out[ok, 2 * K] = 1.0
    return out
