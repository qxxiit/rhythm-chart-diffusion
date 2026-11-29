"""src/data/structure_input.py and the sampler's use of it: where a bar is in the song, and the
chart of the bars its music came from."""

import numpy as np
import torch

from src.data.structure_input import (LAG, REF_CH, STRUCT_CH, bar_features, lag_rows, ref_rows,
                                      struct_frames)
from src.data.tokenizer import BAR, EMPTY, HOLD_BODY, HOLD_END, HOLD_START, K, MASK, TAP
from src.models.diffusion import Denoiser, DenoiserConfig
from src.models import sampler


def _song(n_bars: int = 32, seed: int = 0) -> np.ndarray:
    """Frames of a song whose bars 16-23 repeat bars 4-11 (other bars their own noise), the
    first 4 bars quiet."""
    rng = np.random.default_rng(seed)
    bars = rng.normal(0, 1, (n_bars, BAR * 4, 80)).astype(np.float32)
    bars[16:24] = bars[4:12]
    bars[:4] -= 3.0
    return bars.reshape(-1, 80)


def test_bar_features_place_loudness_and_the_reference():
    f = bar_features(_song(), 32 * BAR)
    assert f.shape == (32, STRUCT_CH)
    assert f[0, 0] == 0 and f[-1, 0] == 1 and f[0, 2] == 31 / 64 and f[5, 1] == 5 / 64
    assert f[0, 3] < f[8, 3] - 1                        # the quiet intro
    assert f[3, 5] > f[3, 3] + 1                        # bar 3: the next bar is the loud one
    assert np.allclose(f[16:24, LAG] * 256, 12)         # heard 12 bars before
    assert (f[:16, LAG] == 0).all() and (f[24:, LAG] == 0).all()
    assert f[18, 9] > 0.9 and f[18, 10] >= 1 / 8 and f[12, 9] < 0.5
    rows = struct_frames(f, 15 * BAR, 2 * BAR)          # bars 15 and 16, 4 frames a row
    assert rows.shape == (2 * BAR * 4, STRUCT_CH + REF_CH)
    lags = lag_rows(rows[::4])
    assert (lags[:BAR] == 0).all() and (lags[BAR:] == 12 * BAR).all()
    assert (struct_frames(f, 31 * BAR, 2 * BAR)[BAR * 4:] == 0).all()      # past the song


def test_ref_rows_reads_the_bars_already_there():
    song = np.full((20 * BAR, K), EMPTY, dtype=np.int64)
    song[4 * BAR, 1] = TAP
    song[4 * BAR + 6, 2], song[4 * BAR + 7, 2], song[4 * BAR + 8, 2] = HOLD_START, HOLD_BODY, HOLD_END
    song[5 * BAR:6 * BAR] = MASK                         # not drawn yet
    lags = np.full(2 * BAR, 12 * BAR)
    ref = ref_rows(song, lags, 16 * BAR, 18 * BAR)
    assert ref.shape == (2 * BAR, REF_CH)
    assert ref[0, 1] == 1 and ref[0, :K].sum() == 1
    assert ref[6, 2] == 1 and ref[7, K + 2] == 1 and ref[8, K + 2] == 1
    assert (ref[:BAR, 2 * K] == 1).all()
    assert ref[BAR:, :2 * K].sum() == 0                  # MASK: no notes
    assert ref_rows(song, np.zeros(BAR, dtype=int), 16 * BAR, 17 * BAR).sum() == 0


def test_the_sampler_fills_the_reference_and_keeps_its_audio_measures():
    mel80 = _song()
    feats = bar_features(mel80, 32 * BAR)
    wide = np.concatenate([mel80, np.zeros((len(mel80), 64), np.float32),
                           struct_frames(feats, 0, 32 * BAR)], axis=1)
    assert wide.shape[1] == 165
    model = Denoiser(DenoiserConfig(d_model=32, lane_dim=8, n_layers=1, n_heads=2, d_ff=32,
                                    n_mels=165)).eval()
    frames, s_audio = sampler._song_frames(model, wide, 33 * BAR, 32 * BAR)
    plain, s_plain = sampler._song_frames(model, wide[:, :144], 33 * BAR, 32 * BAR)
    assert np.allclose(s_audio, s_plain)                 # the similarity: the sound's alone
    assert (frames[32 * BAR * 4:, 144:] == 0).all()
    assert np.allclose(sampler.onset_strength(wide, 32 * BAR),
                       sampler.onset_strength(wide[:, :144], 32 * BAR))
    song = np.full((33 * BAR, K), EMPTY, dtype=np.int64)
    song[5 * BAR + 3, 0] = TAP
    sampler.ref_fill(frames, song, 16 * BAR, 24 * BAR)
    row = (17 * BAR + 3) * 4
    assert frames[row, 144 + STRUCT_CH + 0] == 1 and frames[row, 164] == 1
    assert frames[:16 * BAR * 4, 144 + STRUCT_CH:].sum() == 0
    before = plain.clone()
    sampler.ref_fill(plain, song, 0, 33 * BAR)           # a model without them: nothing
    assert torch.equal(before, plain)
    x = torch.full((1, 384, K), MASK)
    assert model(x, frames[None, :384 * 4], torch.tensor([3.0]), torch.tensor([400.0])).shape \
        == (1, 384, K, 5)
