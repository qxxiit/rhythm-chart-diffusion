"""Denoiser, forward process, loss weighting and the constrained sampler (design doc §4.7-4.10)."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from src.data.chart_parser import Chart, Note  # noqa: E402
from src.data.tokenizer import (  # noqa: E402
    EMPTY,
    MASK,
    PAD,
    TAP,
    D,
    K,
    L,
    decode,
    encode,
    grammar_violations,
    make_metas,
)
from src.models.diffusion import (  # noqa: E402
    N_CLASSES,
    Denoiser,
    DenoiserConfig,
    diffusion_loss,
    mask_tokens,
    n_params,
    sample_gamma,
)
from src.models.sampler import allowed, generate_song, refine_lanes, sample_window  # noqa: E402

TINY = DenoiserConfig(d_model=64, lane_dim=16, n_layers=2, n_heads=2, d_ff=128)


def batch(n: int = 4, pad_from: int = 300):
    g = torch.Generator().manual_seed(0)
    x0 = torch.randint(0, N_CLASSES, (n, L, K), generator=g)
    x0[-1, pad_from:] = PAD
    mel = torch.randn(n, L * 4, 80, generator=g)
    return x0, mel, torch.full((n,), 3.0), torch.full((n,), 400.0)


class Fixed(nn.Module):
    """Returns the given logits whatever the input (for testing the loss)."""

    def __init__(self, logits):
        super().__init__()
        self.logits = logits
        self.config = DenoiserConfig()

    def forward(self, x_t, mel, s, b):
        return self.logits


def test_parameter_count_matches_the_design() -> None:
    model = Denoiser()
    blocks = sum(p.numel() for p in model.blocks.parameters())
    assert blocks == 6_320_640                                   # 6 x 1,053,440 as in §4.10
    assert 6_800_000 < n_params(model) < 6_900_000


def test_forward_shapes_and_every_parameter_learns() -> None:
    for audio_add in (True, False):
        model = Denoiser(DenoiserConfig(**{**TINY.__dict__, "audio_add": audio_add}))
        x0, mel, s, b = batch()
        assert model(x0, mel, s, b).shape == (4, L, K, N_CLASSES)
        loss, _ = diffusion_loss(model, x0, mel, s, b)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters())


def test_mask_rate_is_gamma_and_pad_is_never_masked() -> None:
    x0, *_ = batch(n=8)
    gamma = torch.full((8,), 0.3)
    x_t, masked = mask_tokens(x0, gamma, torch.Generator().manual_seed(1))
    real = x0 != PAD
    assert masked[real].float().mean() == pytest.approx(0.3, abs=0.01)
    assert not masked[~real].any() and torch.equal(x_t[~real], x0[~real])
    assert torch.equal(x_t == MASK, masked)


def test_gamma_is_stratified() -> None:
    gamma = sample_gamma(8, generator=torch.Generator().manual_seed(2)).sort().values
    assert torch.allclose(gamma.diff(), torch.full((7,), 1 / 8), atol=1e-6)
    assert gamma.min() > 0 and gamma.max() <= 1


def test_loss_weighting() -> None:
    # A predictor that knows nothing scores log 5 on every scored position. The
    # 1/gamma weight makes the expected loss exactly log 5 x (non-PAD share).
    n = 2000
    x0 = torch.zeros(n, L, K, dtype=torch.long)
    x0[:, 288:] = PAD                                            # a quarter PAD
    blind = Fixed(torch.zeros(n, L, K, N_CLASSES))
    loss, _ = diffusion_loss(blind, x0, None, None, None,
                             generator=torch.Generator().manual_seed(3))
    assert float(loss) == pytest.approx(math.log(5) * 0.75, rel=0.02)
    # a predictor that knows the answer scores 0
    oracle = Fixed(nn.functional.one_hot(x0.clamp(max=4), N_CLASSES).float() * 50)
    loss, _ = diffusion_loss(oracle, x0, None, None, None)
    assert float(loss) < 1e-6


# --- sampler ---------------------------------------------------------------

class Oracle(nn.Module):
    """Knows the whole song; finds the window from mel[0, 0, 0] (frame 4r carries r)."""

    def __init__(self, song: np.ndarray):
        super().__init__()
        self.song = torch.as_tensor(song.reshape(-1, K).astype(np.int64)).clamp(max=4)
        self.config = DenoiserConfig()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, x, mel, s, b):
        row0 = round(float(mel[0, 0, 0]))
        target = self.song[row0:row0 + L]
        target = torch.cat([target, torch.zeros(L - len(target), K, dtype=torch.long)])
        return nn.functional.one_hot(target, N_CLASSES).float()[None] * 20


def song_fixture():
    rng = np.random.default_rng(0)
    bl, notes = 400.0, []
    for k in range(K):
        t = rng.uniform(-bl, bl)
        while t < 90_000:
            is_ln = rng.random() < 0.3
            dur = bl * rng.choice([0.5, 1, 2, 3])
            notes.append(Note(round(float(t)), k, round(float(t + dur)) if is_ln else None))
            t += (dur if is_ln else 0) + bl * rng.choice([0.25, 0.5, 1])
    notes.sort(key=lambda n: (n.time_ms, n.lane))
    chart = Chart(4, "a.mp3", [(0, bl), (40_123, bl * 0.8)], notes)
    tokens, metas, stats = encode(chart, 3.0)
    mel = np.zeros(((len(tokens) + 1) * L * 4, 80), np.float32)
    mel[:, 0] = np.arange(len(mel)) // 4
    return chart, tokens, metas, stats, mel


@pytest.mark.parametrize("order", ["random", "confidence", "noisy"])
def test_continuation_with_an_oracle_rebuilds_the_song(order: str) -> None:
    chart, tokens, metas, stats, mel = song_fixture()
    out = generate_song(Oracle(tokens), mel, 3.0, chart.timing_points, metas[0].cell_offset,
                        stats.n_cells, steps=16, order=order, mode="continue")
    assert np.array_equal(out, tokens)


@pytest.mark.parametrize("mode", ["continue", "independent"])
@pytest.mark.parametrize("order", ["random", "confidence", "noisy"])
def test_untrained_model_still_writes_grammatical_charts(mode: str, order: str) -> None:
    chart, tokens, metas, stats, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    out = generate_song(model, mel, 3.0, chart.timing_points, metas[0].cell_offset,
                        stats.n_cells, steps=6, order=order, mode=mode, seed=2)
    flat = out.reshape(-1, K)
    assert out.shape == tokens.shape
    assert len(grammar_violations(out)) == 0
    assert np.all(flat[stats.n_cells:] == PAD) and not np.any(flat[:stats.n_cells] == PAD)
    decode(out, make_metas(chart.timing_points, metas[0].cell_offset, len(out), 3.0))


def test_sample_window_keeps_fixed_cells() -> None:
    torch.manual_seed(0)
    model = Denoiser(TINY)
    _, tokens, *_ = song_fixture()
    x = tokens[1].astype(np.int64)
    x[96:] = MASK                                   # the first 2 bars are a fixed prefix
    out = sample_window(model, x, torch.randn(L * 4, 80), 3.0, 400.0, steps=4,
                        rng=np.random.default_rng(0), right_closed=False)
    assert np.array_equal(out[:96], tokens[1][:96])
    assert not np.any(out == MASK)
    assert len(grammar_violations(out, closed=False)) == 0


def test_the_grammar_never_leaves_a_cell_without_a_choice() -> None:
    values = [None, 0, 1, 2, 3, 4]
    assert all(allowed(left, right).any() for left in values for right in values)


def test_noisy_order_spans_confidence_and_random() -> None:
    """temperature 0 is the confidence order exactly; a high one opens cells in an
    order unrelated to confidence, the way the random order does."""
    torch.manual_seed(0)
    model = Denoiser(TINY)
    x = np.full((L, K), MASK, dtype=np.int64)
    mel = torch.randn(L * 4, 80)
    run = {o: sample_window(model, x, mel, 3.0, 400.0, steps=8, order=o, temperature=tau,
                            rng=np.random.default_rng(5))
           for o, tau in (("confidence", 1.0), ("noisy", 0.0))}
    assert np.array_equal(run["confidence"], run["noisy"])
    hot = sample_window(model, x, mel, 3.0, 400.0, steps=8, order="noisy", temperature=50.0,
                        rng=np.random.default_rng(5))
    assert not np.array_equal(hot, run["confidence"]) and not np.any(hot == MASK)


def _shuffle_taps(song: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same rhythm, chord sizes and holds; the taps of every row moved to random free lanes."""
    out = song.copy()
    for row in range(len(out)):
        free = [k for k in range(K) if out[row, k] in (EMPTY, TAP)]
        n = int(sum(out[row, k] == TAP for k in free))
        if 0 < n < len(free):
            out[row, free] = EMPTY
            out[row, rng.choice(free, n, replace=False)] = TAP
    return out


def test_refine_lanes_restores_the_lanes_a_model_knows() -> None:
    """With a model that knows the song, one sweep at temperature 0 moves shuffled taps
    back; holds, chord sizes and the rhythm never change."""
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    shuffled = _shuffle_taps(song, np.random.default_rng(3))
    assert not np.array_equal(shuffled, song)
    oracle = Oracle(tokens)
    frames = torch.as_tensor(mel[:len(song) * 4])
    out = refine_lanes(oracle, shuffled.copy(), frames, 3.0, lambda row0: 400.0, stats.n_cells,
                       sweeps=1, temperature=0.0, rng=np.random.default_rng(0))
    assert np.array_equal(out, song)


def test_refine_keeps_rhythm_holds_and_grammar() -> None:
    chart, tokens, metas, stats, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, stats.n_cells)
    plain = generate_song(*args, steps=6, seed=2)
    refined = generate_song(*args, steps=6, seed=2, refine=2, lane_temperature=0.5)
    assert len(grammar_violations(refined)) == 0
    def onsets_per_row(x):                                   # TAP or HOLD_START
        return np.isin(x.reshape(-1, K), (TAP, 2)).sum(axis=1)

    def holds(x):
        return np.where(np.isin(x, (2, 3, 4)), x, 0)

    assert np.array_equal(onsets_per_row(plain), onsets_per_row(refined))
    assert np.array_equal(holds(plain), holds(refined))
    assert not np.array_equal(plain, refined)


def test_row_masking_masks_all_lanes_of_a_row_together() -> None:
    x0, *_ = batch(n=4, pad_from=300)
    g = torch.Generator().manual_seed(1)
    rows = torch.tensor([True, False, True, False])
    _, masked = mask_tokens(x0, torch.full((4,), 0.5), g, rows)
    non_pad = (x0 != PAD)
    for i in (0, 2):                                   # whole rows: all lanes alike
        m = masked[i][non_pad[i].all(dim=1)]
        assert torch.all(m.all(dim=1) | ~m.any(dim=1))
        assert 0.4 < m.all(dim=1).float().mean() < 0.6
    m = masked[1]
    assert not torch.all(m.all(dim=1) | ~m.any(dim=1))   # cell by cell: rows get split


def test_hold_bias_and_clean_up() -> None:
    from src.evaluation.holds import hold_stats
    chart, tokens, metas, stats, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, stats.n_cells)
    raw = generate_song(*args, steps=6, seed=2, min_hold=0, release_gap=0)
    clean = generate_song(*args, steps=6, seed=2, refine=1)               # defaults: 3 cells, gap 2
    none = generate_song(*args, steps=6, seed=2, hold_bias=float("-inf"))
    assert hold_stats(raw)["short_holds"] > 0                             # an untrained model
    h = hold_stats(clean)
    assert h["short_holds"] == 0 and h["quick_regrab"] == 0
    assert len(grammar_violations(clean)) == 0
    assert not np.isin(none, (2, 3, 4)).any() and np.isin(none, TAP).any()


def test_hold_rules_follow_the_target_sr() -> None:
    from src.evaluation.holds import hold_spans, release_gaps
    from src.models.sampler import hold_rules
    assert hold_rules(1.5) == (6, 5) and hold_rules(2.3) == (5, 2) and hold_rules(6.0) == (3, 2)
    chart, tokens, metas, stats, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    easy = generate_song(model, mel, 1.5, chart.timing_points, metas[0].cell_offset,
                         stats.n_cells, steps=6, seed=2)
    spans = hold_spans(easy)
    assert spans and min(e - s for _, s, e in spans) >= 6
    gaps = release_gaps(easy, spans)
    assert np.all((gaps == -1) | (gaps >= 6))


# --- orders and lane passes (EXPERIMENTS 2026-10-02) ------------------------

class Spy(nn.Module):
    """Wraps a model and keeps every input it was called with."""

    def __init__(self, model):
        super().__init__()
        self.model, self.config, self.seen = model, model.config, []

    def forward(self, x, mel, s, b):
        self.seen.append(x[0].cpu().numpy().copy())
        return self.model(x, mel, s, b)


@pytest.mark.parametrize("order,steps", [("block", 16), ("block", 0), ("random", 0)])
def test_new_orders_with_an_oracle_rebuild_the_song(order: str, steps: int) -> None:
    chart, tokens, metas, stats, mel = song_fixture()
    out = generate_song(Oracle(tokens), mel, 3.0, chart.timing_points, metas[0].cell_offset,
                        stats.n_cells, steps=steps, order=order, mode="continue")
    assert np.array_equal(out, tokens)


def test_block_order_fills_beats_left_to_right() -> None:
    from src.data.tokenizer import D
    torch.manual_seed(0)
    spy = Spy(Denoiser(TINY))
    x = np.full((L, K), MASK, dtype=np.int64)
    x[:96] = EMPTY                                     # a fixed prefix, as in continuation
    out = sample_window(spy, x, torch.randn(L * 4, 80), 3.0, 400.0, steps=48, order="block",
                        rng=np.random.default_rng(0))
    assert not np.any(out == MASK) and len(grammar_violations(out, closed=False)) == 0
    assert 48 <= len(spy.seen) <= 48 + 24              # about steps, at least one per beat
    for seen in spy.seen:
        beat = np.flatnonzero((seen == MASK).any(axis=1))[0] // D     # the beat being filled
        assert not np.any(seen[:beat * D] == MASK)                   # every earlier beat done
        assert np.all(seen[(beat + 1) * D:] == MASK)                 # every later beat untouched


def test_sequential_steps_open_one_cell_per_pass() -> None:
    from src.models.sampler import steps_name
    assert steps_name(0) == "seq" and steps_name(128) == "128"
    torch.manual_seed(0)
    for order in ("random", "block", "confidence"):
        spy = Spy(Denoiser(TINY))
        x = np.full((L, K), MASK, dtype=np.int64)
        x[:300] = EMPTY
        sample_window(spy, x, torch.randn(L * 4, 80), 3.0, 400.0, steps=0, order=order,
                      rng=np.random.default_rng(0))
        n_mask = [int((seen == MASK).sum()) for seen in spy.seen]
        assert n_mask == list(range(84 * K, 0, -1))


def test_spread_opens_cells_of_different_beats_together() -> None:
    from src.data.tokenizer import D

    def groupings(spread: bool) -> list[tuple[int, int, int]]:
        torch.manual_seed(0)
        spy = Spy(Denoiser(TINY))
        x = np.full((L, K), MASK, dtype=np.int64)
        sample_window(spy, x, torch.randn(L * 4, 80), 3.0, 400.0, steps=64, spread=spread,
                      rng=np.random.default_rng(1))
        out = []
        for before, after in zip(spy.seen, spy.seen[1:], strict=False):
            new = np.argwhere((before == MASK) & (after != MASK))
            open_beats = len(np.unique(np.flatnonzero((before == MASK).any(axis=1)) // D))
            out.append((len(new), len(np.unique(new[:, 0] // D)), open_beats))
        return out

    spread = groupings(True)
    assert all(beats == min(n, open_beats) for n, beats, open_beats in spread)
    assert any(beats < min(n, open_beats) for n, beats, open_beats in groupings(False))


def test_empty_bias_moves_the_note_count() -> None:
    chart, tokens, metas, stats, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, stats.n_cells)
    onsets = {eb: int(np.isin(generate_song(*args, steps=6, seed=2, empty_bias=eb),
                              (TAP, 2)).sum()) for eb in (-2.0, 0.0, 2.0)}
    assert onsets[2.0] < onsets[0.0] < onsets[-2.0]


def test_forward_lanes_restores_the_lanes_a_model_knows() -> None:
    from src.models.sampler import forward_lanes
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    shuffled = _shuffle_taps(song, np.random.default_rng(3))
    frames = torch.as_tensor(mel[:len(song) * 4])
    out = forward_lanes(Oracle(tokens), shuffled.copy(), frames, 3.0, lambda row0: 400.0,
                        stats.n_cells, temperature=0.0, rng=np.random.default_rng(0))
    assert np.array_equal(out, song)


def test_dense_taps_turns_short_long_notes_where_the_chart_is_busy_into_taps() -> None:
    from src.models.sampler import STATS, dense_taps
    song = np.zeros((10 * D, K), dtype=np.int64)
    song[0:4 * D:3, 0] = TAP                            # 1/4 taps for four beats: 4 a beat
    song[D:4 * D:6, 1] = TAP                            # and 1/2 beats on lane 1: 6 a beat

    def hold(r, k, n):
        song[r, k] = 2
        song[r + 1:r + n, k] = 3
        song[r + n, k] = 4

    hold(D + 1, 2, 4)                                   # short, busy: a tap
    hold(2 * D + 1, 3, 6)                               # half a beat, busy: a tap
    hold(2 * D + 4, 2, 12)                              # a beat, busy: kept
    hold(8 * D, 2, 3)                                   # short, nothing around: kept
    before = np.isin(song, (TAP, 2)).copy()
    n0 = STATS["dense_taps"]
    assert dense_taps(song, len(song)) == 2
    assert STATS["dense_taps"] - n0 == 2
    assert np.array_equal(np.isin(song, (TAP, 2)), before)          # the onsets stay
    assert song[D + 1, 2] == TAP and not song[D + 2:D + 6, 2].any()
    assert song[2 * D + 1, 3] == TAP and not song[2 * D + 2:2 * D + 8, 3].any()
    assert song[2 * D + 4, 2] == 2 and song[8 * D, 2] == 2
    assert len(grammar_violations(song.reshape(-1, L, K) if len(song) % L == 0
                                  else song[None])) == 0


def test_dense_taps_repeats_only_takes_short_long_notes_next_to_another() -> None:
    from src.models.sampler import dense_taps
    song = np.zeros((10 * D, K), dtype=np.int64)
    song[0:6 * D:3, 0] = TAP                            # 1/4 taps for six beats: busy
    song[D:6 * D:6, 1] = TAP

    def hold(r, k, n):
        song[r, k] = 2
        song[r + 1:r + n, k] = 3
        song[r + n, k] = 4

    hold(D + 1, 2, 3)                                   # a repeat: these two become taps
    hold(D + 7, 2, 3)
    hold(2 * D + 5, 3, 12)                              # a long one, then a short one:
    hold(3 * D + 8, 3, 3)                               # alone among short ones, it stays
    hold(4 * D + 1, 2, 3)                               # the next one a beat and more on
    hold(5 * D + 2, 2, 3)
    before = np.isin(song, (TAP, 2)).copy()
    assert dense_taps(song, len(song), repeats=True) == 2
    assert np.array_equal(np.isin(song, (TAP, 2)), before)
    assert song[D + 1, 2] == TAP and song[D + 7, 2] == TAP and not song[D + 8:D + 11, 2].any()
    assert song[3 * D + 8, 3] == 2 and song[4 * D + 1, 2] == 2 and song[5 * D + 2, 2] == 2
    assert song[2 * D + 5, 3] == 2
    assert len(grammar_violations(song[None])) == 0
    assert dense_taps(song, len(song)) == 3             # all of them: the three short ones left


def _hold(song, r, k, n):
    song[r, k] = 2
    song[r + 1:r + n, k] = 3
    song[r + n, k] = 4


def test_hold_down_takes_the_long_notes_over_the_target_unreleased_and_short_first() -> None:
    from src.models.sampler import hold_down
    song = np.zeros((8 * D, K), dtype=np.int64)
    song[0:8 * D:D, 0] = TAP                            # a tap on every beat in lane 0
    _hold(song, D, 1, D)                                # released on lane 0's onset (2D)
    _hold(song, 3 * D + 1, 2, 4)                        # short, released on nothing
    _hold(song, 5 * D + 1, 3, 8)                        # longer, released on nothing
    before = np.isin(song, (TAP, 2)).copy()
    assert hold_down(song, len(song), 0.5) == 0         # 3 of 11 onsets: under the target
    assert hold_down(song, len(song), 0.1) == 2         # 3/11 -> 1/11 (<= 0.1)
    assert np.array_equal(np.isin(song, (TAP, 2)), before)
    assert song[D, 1] == 2 and song[3 * D + 1, 2] == TAP and song[5 * D + 1, 3] == TAP
    assert len(grammar_violations(song[None])) == 0


def test_snap_releases_lets_go_on_the_nearest_onset_of_another_lane() -> None:
    from src.models.sampler import snap_releases
    song = np.zeros((6 * D, K), dtype=np.int64)
    song[[0, D, 2 * D, 3 * D, 4 * D], 0] = TAP
    _hold(song, 1, 1, D - 3)                            # released at D - 2: D is 2 cells on
    _hold(song, 2 * D + 1, 2, D + 2)                    # released at 3D + 3: 3D is 3 back
    _hold(song, 4 * D + 1, 3, 4)                        # 4D + 5: nothing within 3 cells
    song[D + 1, 1] = TAP                                # lane 1 pressed again right after D
    gap = song.copy()
    assert snap_releases(gap, len(gap), max_shift=3, min_hold=3, release_gap=2) == 1
    assert gap[D - 2, 1] == 4                           # D + 1 too soon after D: stays
    before = np.isin(song, (TAP, 2)).copy()
    assert snap_releases(song, len(song), max_shift=3, min_hold=3, release_gap=0) == 2
    assert np.array_equal(np.isin(song, (TAP, 2)), before)
    assert song[D, 1] == 4 and song[D - 2, 1] == 3      # held on to lane 0's onset at D
    assert song[3 * D, 2] == 4 and not song[3 * D + 1:3 * D + 4, 2].any()
    assert song[4 * D + 5, 3] == 4
    assert len(grammar_violations(song[None])) == 0


def test_chord_share_to_thins_the_weakest_chords_or_adds_mirrored_taps() -> None:
    from src.models.sampler import chord_share_to
    n = 16 * D
    times = np.arange(n) * 25.0                         # 1/12 beat = 25 ms: 200 BPM
    strength = np.ones(n)
    song = np.zeros((n, K), dtype=np.int64)
    rows = np.arange(0, n, 6)                           # a note every half beat
    song[rows, 0] = TAP
    song[rows[::2], 3] = TAP                            # on every beat a chord: share 0.5
    before_rows = np.isin(song, (TAP, 2)).any(axis=1)
    assert chord_share_to(song.copy(), n, 0.5, strength, times, 0) == 0     # within tol
    thin = song.copy()
    assert chord_share_to(thin, n, 0.2, strength, times, 0) > 0
    size = np.isin(thin, (TAP, 2)).sum(axis=1)
    share = (size[size > 0] >= 2).mean()
    assert share <= 0.2 + 1e-9 and np.array_equal(size > 0, before_rows)
    kept = np.flatnonzero(size >= 2)
    assert (kept % (4 * D) == 0).mean() > 0.5           # the downbeats keep theirs
    add = np.zeros((n, K), dtype=np.int64)
    add[rows, rows // 6 % 2] = TAP                      # lanes 0, 1, 0, 1 ...: no chords
    assert chord_share_to(add, n, 0.3, strength, times, 0) > 0
    size = np.isin(add, (TAP, 2)).sum(axis=1)
    assert (size[size > 0] >= 2).mean() >= 0.3 - 1e-9
    assert (np.isin(add[rows], (TAP,)).sum(axis=1) <= 2).all()
    assert len(grammar_violations(add[None])) == 0


def test_widen_stats_gives_a_model_more_chart_stats_that_change_nothing_yet() -> None:
    from dataclasses import replace

    from src.models.diffusion import widen_stats
    torch.manual_seed(0)
    small = Denoiser(replace(TINY, n_stats=3, stat_bins=4)).eval()
    big = Denoiser(replace(TINY, n_stats=5, stat_bins=4)).eval()
    big.load_state_dict(widen_stats(small.state_dict(), 5, 4))
    x = torch.full((1, L, K), 5, dtype=torch.long)
    mel = torch.randn(1, L * TINY.frames_per_cell, TINY.n_mels)
    s, b = torch.tensor([3.0]), torch.tensor([400.0])
    three = torch.tensor([[1, 2, 4]])
    a = small(x, mel, s, b, stats=three)
    for extra in ([0, 0], [3, 4], [4, 1]):
        assert torch.allclose(a, big(x, mel, s, b, stats=torch.tensor([[1, 2, 4, *extra]])),
                              atol=1e-5)
    assert widen_stats(big.state_dict(), 5, 4)["stat_emb.weight"].shape[0] == 25
    with pytest.raises(ValueError):
        widen_stats(big.state_dict(), 3, 4)


def test_chord_share_to_goes_part_of_the_way_and_draws_its_order() -> None:
    from src.models.sampler import chord_share_to
    n = 16 * D
    times = np.arange(n) * 25.0
    strength = np.ones(n)
    song = np.zeros((n, K), dtype=np.int64)
    rows = np.arange(0, n, 6)
    song[rows, 0] = TAP
    song[rows[::2], 3] = TAP                            # share 0.5
    half = song.copy()
    assert chord_share_to(half, n, 0.2, strength, times, 0, step=0.5) > 0
    size = np.isin(half, (TAP, 2)).sum(axis=1)
    share = (size[size > 0] >= 2).mean()
    assert 0.2 + 0.05 < share <= 0.35 + 1e-9                # half way: 0.35
    ranked, drawn = song.copy(), song.copy()
    chord_share_to(ranked, n, 0.2, strength, times, 0)
    chord_share_to(drawn, n, 0.2, strength, times, 0, temperature=1.0,
                   rng=np.random.default_rng(3))
    sz = np.isin(drawn, (TAP, 2)).sum(axis=1)
    assert (sz[sz > 0] >= 2).mean() <= 0.2 + 1e-9           # the target still reached
    assert not np.array_equal(ranked, drawn)                # but other chords kept
    kept = np.flatnonzero(np.isin(ranked, (TAP, 2)).sum(axis=1) >= 2)
    kept_drawn = np.flatnonzero(sz >= 2)
    assert (kept_drawn % (4 * D) == 0).mean() < (kept % (4 * D) == 0).mean()


def test_mirror_bars_copies_an_earlier_bar_mirrored_where_the_rhythm_repeats() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import STATS, mirror_bars
    n = 6 * BAR
    song = np.zeros((n, K), dtype=np.int64)
    rows = np.arange(0, BAR, 6)                         # 8 onsets a bar, the same in every bar
    for b in range(6):
        song[b * BAR + rows, (rows // 6 + b) % 4] = TAP     # a stair, shifted each bar
    song[3 * BAR + 45] = song[3 * BAR + 42]             # bar 3: another rhythm
    song[3 * BAR + 42] = 0
    song[4 * BAR + 46, 2] = 2                           # bar 4 holds into bar 5
    song[4 * BAR + 46 + 1:5 * BAR + 2, 2] = 3
    song[5 * BAR + 2, 2] = 4
    before = np.isin(song, (TAP, 2)).copy()
    n0 = STATS["bars_mirrored"]
    s_audio = np.eye(6)
    s_audio[2, 1], s_audio[1, 0] = 0.9, 0.1             # bars 1-2 more alike than 0-1
    assert mirror_bars(song.copy(), n, None, shares={1: 0.0}) == 0
    one = song.copy()
    assert mirror_bars(one, n, s_audio, shares={1: 0.5}) == 1     # 2 pairs fit: 0-1 and 1-2
    assert np.array_equal(one[2 * BAR:3 * BAR], song[BAR:2 * BAR, ::-1])   # the alike pair
    assert np.array_equal(one[BAR:2 * BAR], song[BAR:2 * BAR])
    all_ = song.copy()
    assert mirror_bars(all_, n, s_audio, shares={1: 1.0}) == 1    # 0-1 can't: bar 1 the source
    assert STATS["bars_mirrored"] - n0 == 2
    assert np.array_equal(np.isin(all_, (TAP, 2)).any(axis=1), before.any(axis=1))
    assert np.array_equal(all_[3 * BAR:], song[3 * BAR:])         # other rhythm, the hold
    assert len(grammar_violations(all_[None])) == 0


def test_repeat_bars_copies_the_bar_four_back_and_the_mirrors_leave_it() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import STATS, mirror_bars
    n = 5 * BAR
    song = np.zeros((n, K), dtype=np.int64)
    rows = np.arange(0, BAR, 6)                         # 8 onsets a bar, the same in every bar
    for b, shift in enumerate((0, 1, 2, 3, 1)):
        song[b * BAR + rows, (rows // 6 + shift) % 4] = TAP
    s_audio = np.zeros((5, 5))
    s_audio[1, 0], s_audio[3, 2], s_audio[4, 3] = 0.9, 0.8, 0.95
    r0 = STATS["bars_repeated"]
    rep = song.copy()
    changed, sources = set(), set()
    assert mirror_bars(rep, n, s_audio, flip=False, shares={4: 1.0}, changed=changed,
                       sources=sources) == 1
    assert STATS["bars_repeated"] - r0 == 1 and changed == {4} and sources == {0}
    assert np.array_equal(rep[4 * BAR:], song[:BAR])    # bar 4 is bar 0 again
    after = rep.copy()
    assert mirror_bars(after, n, s_audio, shares={1: 1.0}, changed=changed,
                       sources=sources) == 2            # bars 1 and 3; 2 a source, 4 locked
    assert np.array_equal(after[4 * BAR:], song[:BAR]) and np.array_equal(after[:BAR], song[:BAR])
    assert np.array_equal(after[BAR:2 * BAR], song[:BAR, ::-1])
    assert np.array_equal(after[3 * BAR:4 * BAR], song[2 * BAR:3 * BAR, ::-1])
    free = rep.copy()                                   # without the shared sets bar 4 goes
    mirror_bars(free, n, s_audio, shares={1: 1.0})
    assert not np.array_equal(free[4 * BAR:], song[:BAR])
    assert mirror_bars(song.copy(), n, s_audio, flip=False, shares={4: 0.0}) == 0


def test_unit_temperature_draws_a_unit_s_first_onset_row_freely(monkeypatch) -> None:
    from src.models import sampler
    from src.models.sampler import forward_lanes, refine_lanes, unit_temperature
    song = np.zeros((3 * D, K), dtype=np.int64)
    song[[0, 5, D + 2, D + 3, 2 * D + 7], 0] = TAP
    song[D + 1, 1] = 2                                  # a long note's head starts a unit too
    assert unit_temperature(song, 5, 1.0, None) == 1.0
    assert [unit_temperature(song, r, 1.0, 0.25) for r in (0, 5, D + 2, D + 3, 2 * D + 7)] \
        == [1.0, 0.25, 0.25, 0.25, 1.0]
    assert unit_temperature(song, D + 1, 1.0, 0.25) == 1.0
    assert unit_temperature(song, 5, 1.0, 0.25, unit=4) == 1.0  # rows 4..7: its first
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    full = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    frames = torch.as_tensor(mel[:len(full) * 4])
    seen = []
    real = sampler._lane_sets

    def spy(free, n, p_tap, p_empty, temperature, rng, bonus=None):
        seen.append(temperature)
        return real(free, n, p_tap, p_empty, temperature, rng, bonus)

    monkeypatch.setattr(sampler, "_lane_sets", spy)
    torch.manual_seed(0)
    model = Denoiser(TINY)
    todo = sampler.lane_choice_rows(full, stats.n_cells)
    forward_lanes(model, full.copy(), frames, 3.0, lambda row0: 400.0, stats.n_cells,
                  temperature=1.0, inner_temperature=0.25, rng=np.random.default_rng(0))
    assert seen == [unit_temperature(full, r, 1.0, 0.25) for r, _, _ in todo]
    assert 1.0 in seen and 0.25 in seen
    seen.clear()
    refine_lanes(model, full.copy(), frames, 3.0, lambda row0: 400.0, stats.n_cells, sweeps=1,
                 temperature=1.0, inner_temperature=0.25, rng=np.random.default_rng(0))
    assert set(seen) == {1.0, 0.25}


def test_forward_lanes_hides_later_lanes_but_not_the_rhythm() -> None:
    from src.models.sampler import forward_lanes, lane_choice_rows
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    todo = lane_choice_rows(song, stats.n_cells)
    later = np.zeros(song.shape, dtype=bool)
    for row, free, _ in todo:
        later[row, free] = True
    torch.manual_seed(0)
    spy = Spy(Denoiser(TINY))
    frames = torch.as_tensor(mel[:len(song) * 4])
    out = forward_lanes(spy, song.copy(), frames, 3.0, lambda row0: 400.0, stats.n_cells,
                        temperature=0.5, rng=np.random.default_rng(0))
    assert len(spy.seen) == len(todo)
    for (row, free, _), seen in zip(todo, spy.seen, strict=True):
        w0 = int(np.clip(row - (L - L // 4), 0, len(song) - L))
        hidden = seen == MASK
        expect = later[w0:w0 + L].copy()
        expect[:row - w0] = False                      # rows before it: lanes as chosen
        assert np.array_equal(hidden, expect)
        assert hidden[row - w0, free].all() and hidden[row - w0].sum() == len(free)
    def onsets_per_row(x):
        return np.isin(x, (TAP, 2)).sum(axis=1)

    assert np.array_equal(onsets_per_row(out), onsets_per_row(song))
    assert np.array_equal(np.where(np.isin(out, (2, 3, 4)), out, 0),
                          np.where(np.isin(song, (2, 3, 4)), song, 0))


def test_forward_lanes_in_generate_song_keeps_rhythm_holds_and_grammar() -> None:
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, 700)   # 3 windows
    plain = generate_song(*args, steps=6, seed=2)
    forward = generate_song(*args, steps=6, seed=2, lanes="forward", refine=1)
    assert len(grammar_violations(forward)) == 0
    assert np.array_equal(np.isin(plain, (TAP, 2)).sum(axis=-1),
                          np.isin(forward, (TAP, 2)).sum(axis=-1))
    assert np.array_equal(np.where(np.isin(plain, (2, 3, 4)), plain, 0),
                          np.where(np.isin(forward, (2, 3, 4)), forward, 0))
    assert not np.array_equal(plain, forward)
    with pytest.raises(ValueError):
        generate_song(*args, steps=6, lanes="backward")


def test_probe_hides_what_forward_lanes_hides() -> None:
    """pattern_probe's past+rhythm view and forward_lanes mask the same cells."""
    from scripts.pattern_probe import lane_choice_cells, one_row_view
    from src.models.sampler import lane_choice_rows
    _, tokens, *_ = song_fixture()
    for x0 in tokens:
        x0 = x0.astype(np.int64)
        cells = np.zeros(x0.shape, dtype=bool)
        for row, free, _ in lane_choice_rows(x0, L):
            cells[row, free] = True
        assert np.array_equal(cells, lane_choice_cells(x0))
        choice_rows = np.flatnonzero(cells.any(axis=1))
        if len(choice_rows) == 0:
            continue
        row = int(choice_rows[len(choice_rows) // 2])
        view = one_row_view(x0, row, "past+rhythm")
        assert np.array_equal(view[:row], x0[:row]) and np.all(view[row] == MASK)
        assert np.array_equal(view[row + 1:] == MASK, cells[row + 1:])
        past = one_row_view(x0, row, "past")
        assert np.all(past[row:][x0[row:] != PAD] == MASK) and np.array_equal(past[:row], x0[:row])


def test_previous_single_tap() -> None:
    from scripts.pattern_probe import previous_single
    x = np.full((L, K), EMPTY, dtype=np.int64)
    x[10, 2] = TAP
    assert previous_single(x, 13) == 2 and previous_single(x, 22) == 2
    assert previous_single(x, 23) is None                  # more than a beat later
    x[12, 0] = 2                                           # a hold start counts as an onset
    assert previous_single(x, 14) == 0
    x[12, 1] = TAP                                         # a chord is not a single tap
    assert previous_single(x, 14) is None and previous_single(x, 5) is None


def test_jack_bias_repeats_the_previous_lanes() -> None:
    from src.models.sampler import _lane_sets, jack_bonus
    song = np.full((40, K), EMPTY, dtype=np.int64)
    song[10, 3] = TAP
    assert jack_bonus(song, 13, 0.0) is None and jack_bonus(song, 30, 1.0) is None
    assert list(jack_bonus(song, 13, 1.5)) == [0, 0, 0, 1.5]
    p_tap = np.array([0.5, 0.2, 0.2, 0.1])
    rng = np.random.default_rng(0)
    assert _lane_sets([0, 1, 2, 3], 1, p_tap, 1 - p_tap, 0.0, rng) == (0,)
    assert _lane_sets([0, 1, 2, 3], 1, p_tap, 1 - p_tap, 0.0, rng, jack_bonus(song, 13, 3.0)) == (3,)


def _bars_song(patterns: list[list[tuple[int, int]]]) -> np.ndarray:
    """Whole bars of taps, (row in bar, lane) each, then PAD to two windows."""
    from src.data.tokenizer import BAR
    song = np.full((2 * L, K), PAD, dtype=np.int64)
    song[:len(patterns) * BAR] = EMPTY
    for b, taps in enumerate(patterns):
        for row, lane in taps:
            song[b * BAR + row, lane] = TAP
    return song


def test_copy_bars_takes_similar_sources_within_the_bias() -> None:
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, copy_bars
    song = _bars_song([[(0, 0), (12, 1), (24, 2), (36, 3)], [(0, 3), (6, 1), (24, 0), (30, 2)],
                       [(0, 1), (12, 2), (24, 1), (36, 2)], [(0, 2), (12, 0), (24, 3), (36, 1)]])
    sims = np.eye(4)
    sims[1, 0] = sims[0, 1] = 0.6
    sims[2, 0] = sims[0, 2] = 0.9
    sims[2, 1] = sims[1, 2] = 0.2
    sims[3, :3] = sims[:3, 3] = 0.3                     # below COPY_MIN_SIM: no source
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))    # every version scores the same
    frames = torch.zeros(len(song) * 4, 80)

    def run(x, bias):
        return copy_bars(uniform, x, frames, 3.0, lambda row0: 400.0, 4 * BAR, sims,
                         copy_bias=bias)

    strict = song.copy()
    assert run(strict, -1.0) == 0 and np.array_equal(strict, song)  # must fit 1 nat better
    before = STATS["copied_bars"]
    out = song.copy()
    assert run(out, 0.0) == 2 and STATS["copied_bars"] == before + 2  # as good: repeat
    for b in (1, 2):                                    # bar 0 as it is (the first option)
        assert np.array_equal(out[b * BAR:(b + 1) * BAR], song[:BAR])
    assert np.array_equal(out[3 * BAR:], song[3 * BAR:])

    held = song.copy()                                  # a long note across bars 1 | 2
    held[2 * BAR - 2, 0], held[2 * BAR - 1, 0], held[2 * BAR, 0] = HOLD_START, HOLD_BODY, HOLD_END
    assert run(held, 0.0) == 0
    dense = song.copy()                                 # bar 0 twice as dense: no source
    dense[[6, 18, 30, 42], [3, 0, 1, 2]] = TAP
    assert run(dense, 0.0) == 0
    far = song.copy()                                   # sources 2 or more bars back: bar 2
    assert copy_bars(uniform, far, frames, 3.0, lambda row0: 400.0, 4 * BAR, sims,
                     copy_bias=0.0, min_lag=2) == 1     # takes bar 0, bar 1 has none
    assert np.array_equal(far[BAR:2 * BAR], song[BAR:2 * BAR])
    assert np.array_equal(far[2 * BAR:3 * BAR], song[:BAR])
    assert copy_bars(uniform, song.copy(), frames, 3.0, lambda row0: 400.0, 4 * BAR, sims,
                     copy_bias=0.0, min_lag=3) == 0     # bar 3's only source is bar 0 (0.3)


def test_copy_bars_prefers_the_rhythm_the_model_expects() -> None:
    """Of two similar earlier bars, the one whose rhythm the model expects is copied, even
    at bias 0; the lanes are not scored, and a sparse bar is not preferred for being sparse."""
    from src.data.tokenizer import BAR
    from src.models.sampler import copy_bars, onset_count_logp
    on_beats = [(0, 0), (12, 1), (24, 2), (36, 3)]
    song = _bars_song([on_beats, [(6, 0), (18, 1), (30, 2), (42, 3)],
                       [(3, 1), (15, 1), (27, 2), (39, 0)]])
    logits = torch.zeros(1, L, K, N_CLASSES)
    logits[..., EMPTY] = 2.0                            # mostly nothing ...
    for row, _ in on_beats:                             # ... but a note on each beat of bar 2
        logits[0, 2 * BAR + row, :, EMPTY] = 0.0        # (the window starts at row 0)
        logits[0, 2 * BAR + row, :, TAP] = 1.0
    sims = np.array([[1.0, 0.2, 0.9], [0.2, 1.0, 0.8], [0.9, 0.8, 1.0]])
    out = song.copy()
    assert copy_bars(Fixed(logits), out, torch.zeros(len(song) * 4, 80), 3.0,
                     lambda row0: 400.0, 3 * BAR, sims, copy_bias=0.0) == 1
    assert np.array_equal(out[2 * BAR:3 * BAR], song[:BAR])
    p = np.full((1, K), 0.25)                           # one sure note spread over 4 lanes
    assert np.exp(onset_count_logp(p))[0].sum() == pytest.approx(1.0)
    assert onset_count_logp(p)[0, 1] > onset_count_logp(np.full((1, K), 0.05))[0, 1]


def test_rest_bars_leaves_empty_the_bars_the_model_expects_empty() -> None:
    """A bar is cleared when the model, with the bar masked, expects fewer note starts than
    the threshold: its taps and the long notes that start in it go, to their ends; a long
    note that started earlier stays."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, rest_bars
    song = _bars_song([[(0, 0), (12, 1)], [(0, 2), (24, 3)], [(6, 0), (30, 1)]])
    song[BAR + 40, 0], song[BAR + 41:2 * BAR + 3, 0], song[2 * BAR + 3, 0] = \
        HOLD_START, HOLD_BODY, HOLD_END                 # starts in bar 1, ends in bar 2
    song[2 * BAR - 4, 3], song[2 * BAR - 3:2 * BAR + 2, 3], song[2 * BAR + 2, 3] = \
        HOLD_START, HOLD_BODY, HOLD_END                 # starts in bar 1 too
    frames = torch.zeros(len(song) * 4, 80)
    quiet = torch.zeros(1, L, K, N_CLASSES)
    quiet[..., EMPTY] = 12.0                            # expects (almost) nothing anywhere
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))    # 0.4 starts per cell: ~77 per bar

    kept = song.copy()
    assert rest_bars(uniform, kept, frames, 3.0, lambda row0: 400.0, 3 * BAR,
                     threshold=1.0) == 0 and np.array_equal(kept, song)
    before = STATS["rest_bars"]
    out = song.copy()
    assert rest_bars(Fixed(quiet), out, frames, 3.0, lambda row0: 400.0, 3 * BAR,
                     threshold=1.0) == 3 and STATS["rest_bars"] == before + 3
    assert (out[:3 * BAR] == EMPTY).all()               # the long notes went to their ends
    held = song.copy()                                  # a long note from bar 0 into bar 1
    held[BAR - 2, 2], held[BAR - 1:BAR + 6, 2], held[BAR + 6, 2] = HOLD_START, HOLD_BODY, HOLD_END
    held[:BAR - 2] = EMPTY
    held[BAR:2 * BAR, [1, 3]] = EMPTY
    held[BAR:2 * BAR, 0] = EMPTY
    held[2 * BAR:3 * BAR] = EMPTY
    held[BAR + 20, 1] = TAP
    bar1 = torch.zeros(1, L, K, N_CLASSES)              # windows start at row 0 here:
    bar1[0, BAR:2 * BAR, :, EMPTY] = 12.0               # only bar 1 is expected empty
    out = held.copy()
    assert rest_bars(Fixed(bar1), out, frames, 3.0, lambda row0: 400.0, 3 * BAR,
                     threshold=1.0) == 1
    assert out[BAR + 20, 1] == EMPTY                    # bar 1's tap went ...
    assert np.array_equal(out[BAR - 2:BAR + 7, 2], held[BAR - 2:BAR + 7, 2])   # ... not bar 0's hold



def test_rest_bars_does_not_join_emptied_bars_into_a_long_stretch() -> None:
    """With max_run (beats) a bar is left when clearing it would leave nothing at all for
    max_run beats or more around it; the bar comes back as it was."""
    from src.data.tokenizer import BAR, D
    from src.models.sampler import STATS, longest_empty_run, rest_bars
    song = _bars_song([[(0, 0), (12, 1)], [(0, 2), (24, 3)], [(0, 1), (30, 0)],
                       [(0, 3), (12, 2)]])
    frames = torch.zeros(len(song) * 4, 80)
    quiet = torch.zeros(1, L, K, N_CLASSES)
    quiet[..., EMPTY] = 12.0                            # every bar expected (almost) empty
    every = song.copy()
    assert rest_bars(Fixed(quiet), every, frames, 3.0, lambda row0: 400.0, 4 * BAR,
                     threshold=1.0) == 4
    assert longest_empty_run(every, 0, 4 * BAR) == 4 * BAR
    kept0 = STATS["rest_bars_kept"]
    out = song.copy()
    assert rest_bars(Fixed(quiet), out, frames, 3.0, lambda row0: 400.0, 4 * BAR,
                     threshold=1.0, max_run=8) == 2
    assert STATS["rest_bars_kept"] == kept0 + 2         # bars 1 and 3 would join bar 0 / 2
    assert (out[:BAR] == EMPTY).all() and (out[2 * BAR:3 * BAR] == EMPTY).all()
    assert np.array_equal(out[BAR:2 * BAR], song[BAR:2 * BAR])
    assert np.array_equal(out[3 * BAR:4 * BAR], song[3 * BAR:4 * BAR])
    assert longest_empty_run(out, 0, 4 * BAR) < 8 * D


def _answer_song() -> np.ndarray:
    """Beat 0: taps on its rows 0, 4, 8 in lanes 0, 1, 2; beat 1: three taps elsewhere."""
    song = np.full((2 * L, K), PAD, dtype=np.int64)
    song[:4 * 12] = EMPTY
    for row, lane in ((0, 0), (4, 1), (8, 2), (12, 3), (18, 2), (21, 1)):
        song[row, lane] = TAP
    return song


def _answer_logits(lanes) -> torch.Tensor:
    """The model expects a note on rows 12, 16 and 20 (beat 0's rhythm), in these lanes."""
    logits = torch.zeros(1, L, K, N_CLASSES)
    logits[..., EMPTY] = 4.0
    for row, lane in zip((12, 16, 20), lanes, strict=True):
        logits[0, row, :, EMPTY] = 0.0
        logits[0, row, lane, TAP] = 6.0
    return logits


def test_answer_beats_takes_the_rhythm_before_with_the_lanes_the_model_wants() -> None:
    from src.models.sampler import STATS, answer_beats
    song = _answer_song()
    frames = torch.zeros(len(song) * 4, 80)
    mirror = Fixed(_answer_logits((3, 2, 1)))           # beat 0's lanes 0, 1, 2 mirrored
    for lanes in ("copy", "draw"):
        before = STATS["answered_beats"]
        out = song.copy()
        assert answer_beats(mirror, out, frames, 3.0, lambda row0: 400.0, 4 * 12, bias=0.0,
                            lanes=lanes, temperature=0.0,
                            rng=np.random.default_rng(0)) == 1
        assert STATS["answered_beats"] == before + 1
        assert np.array_equal(out[:12], song[:12])      # the beat answered stays
        taps = sorted((int(r), int(k)) for r, k in zip(*np.nonzero(out[12:24] == TAP),
                                                         strict=True))
        assert taps == [(0, 3), (4, 2), (8, 1)]         # its rhythm, mirrored
    same = Fixed(_answer_logits((0, 1, 2)))
    out = song.copy()
    assert answer_beats(same, out, frames, 3.0, lambda row0: 400.0, 4 * 12, bias=0.0,
                        lanes="copy") == 1
    assert np.array_equal(out[12:24], song[:12])        # as it was, when that fits better
    out = song.copy()                                   # the rhythm fits, the bias says no
    assert answer_beats(mirror, out, frames, 3.0, lambda row0: 400.0, 4 * 12,
                        bias=-1000.0) == 0 and np.array_equal(out, song)
    out = song.copy()                                   # the next beat already has the rhythm
    out[12:24] = EMPTY
    out[[12, 16, 20], [1, 3, 0]] = TAP
    kept = out.copy()
    assert answer_beats(mirror, out, frames, 3.0, lambda row0: 400.0, 4 * 12,
                        bias=0.0, lanes="copy") == 0 and np.array_equal(out, kept)
    with pytest.raises(ValueError):
        answer_beats(mirror, song.copy(), frames, 3.0, lambda row0: 400.0, 4 * 12, bias=0.0,
                     lanes="other")


def test_thin_bars_keeps_the_rows_the_model_likes_in_a_light_bar() -> None:
    """A bar the model, with the bar masked, expects to hold one or two onset rows keeps that
    many of its rows, the likeliest; the notes starting on the others go (long notes to
    their ends); not from SR 2.7 up, and not where the model expects a busy bar."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, light_rows, thin_bars
    four = [(0, 0), (12, 1), (24, 2), (36, 3)]
    song = _bars_song([four, four, four])
    song[BAR + 12, 1], song[BAR + 13:BAR + 20, 1], song[BAR + 20, 1] = \
        HOLD_START, HOLD_BODY, HOLD_END                 # bar 1's second row: a long note
    frames = torch.zeros(len(song) * 4, 80)
    two = torch.zeros(1, L, K, N_CLASSES)               # windows start at row 0 here:
    two[..., EMPTY] = 12.0                              # nothing expected anywhere ...
    for row in (0, 24):                                 # ... but bar 1's rows 0 and 24
        two[0, BAR + row, 0, EMPTY], two[0, BAR + row, 0, TAP] = 0.0, 12.0
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))    # 0.4 starts per cell: a busy bar
    kept = song.copy()
    assert thin_bars(uniform, kept, frames, 1.5, lambda row0: 400.0, 3 * BAR,
                     threshold=0.5) == 0 and np.array_equal(kept, song)
    kept = song.copy()
    assert thin_bars(Fixed(two), kept, frames, 2.7, lambda row0: 400.0, 3 * BAR,
                     threshold=0.5) == 0 and np.array_equal(kept, song)       # Hard: none
    before = STATS["thinned_bars"]
    out = song.copy()
    assert thin_bars(Fixed(two), out, frames, 1.5, lambda row0: 400.0, 3 * BAR,
                     threshold=0.5) == 1 and STATS["thinned_bars"] == before + 1
    assert np.array_equal(out[:BAR], song[:BAR]) and np.array_equal(out[2 * BAR:], song[2 * BAR:])
    rows = np.flatnonzero(np.isin(out[BAR:2 * BAR], (TAP, HOLD_START)).any(axis=1))
    assert list(rows) == [0, 24]                        # the long note went to its end
    assert (out[BAR + 12:BAR + 21, 1] == EMPTY).all()
    one = two.clone()
    one[0, BAR + 24, 0, EMPTY], one[0, BAR + 24, 0, TAP] = 12.0, 0.0
    out = song.copy()
    assert thin_bars(Fixed(one), out, frames, 1.5, lambda row0: 400.0, 3 * BAR,
                     threshold=0.5) == 1
    assert list(np.flatnonzero(np.isin(out[BAR:2 * BAR], (TAP, HOLD_START)).any(axis=1))) == [0]
    dist = light_rows(np.array([[0.5, 0.0], [1.0, 0.0], [0.0, 0.0]]))
    assert dist == pytest.approx([0.0, 0.5, 0.5, 0.0])
    alike = _bars_song([four, four, [(0, 0), (6, 1), (30, 2)], four])
    sims = np.full((4, 4), 0.1)
    np.fill_diagonal(sims, 1.0)
    sims[1, 3] = sims[3, 1] = 0.9                       # bar 3 sounds like bar 1
    sims[0, 1] = sims[1, 0] = 0.9                       # bar 0 too, earlier
    out = alike.copy()
    assert thin_bars(Fixed(two), out, frames, 1.5, lambda row0: 400.0, 4 * BAR,
                     threshold=0.5) == 1                # alone: bar 1 only
    assert np.array_equal(out[3 * BAR:4 * BAR], alike[3 * BAR:4 * BAR])
    out = alike.copy()
    assert thin_bars(Fixed(two), out, frames, 1.5, lambda row0: 400.0, 4 * BAR,
                     threshold=0.5, s_audio=sims) == 3  # its look-alikes, before and after
    for b in (0, 1, 3):
        rows = np.flatnonzero(np.isin(out[b * BAR:(b + 1) * BAR], (TAP, HOLD_START)).any(axis=1))
        assert list(rows) == [0, 24]
    assert np.array_equal(out[2 * BAR:3 * BAR], alike[2 * BAR:3 * BAR])   # another rhythm


def test_taper_factor() -> None:
    from src.models.sampler import GATE_TAPER, taper_factor
    assert taper_factor(6.0, None) == 1.0
    assert taper_factor(2.0, GATE_TAPER) == 1.0 and taper_factor(2.7, GATE_TAPER) == 1.0
    assert taper_factor(3.85, GATE_TAPER) == pytest.approx(0.5)
    assert taper_factor(5.0, GATE_TAPER) == pytest.approx(0.35)
    assert taper_factor(9.0, GATE_TAPER) == pytest.approx(0.35)


def test_stream_holes_and_fill_holes() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import STATS, fill_holes, stream_holes
    song = _bars_song([[(r, (r // 3) % 4) for r in (0, 3, 6, 12, 15)],      # 1/4-beat stream,
                       [(0, 0)],                                            # row 9 missing
                       [(0, 1), (6, 2), (18, 3), (24, 0)]])                 # 1/2-beat, 12 missing
    assert stream_holes(song, 3 * BAR) == [9, 2 * BAR + 12]
    crowded = song.copy()                               # another note inside the span: no stream
    crowded[2 * BAR + 15, 1] = TAP
    assert stream_holes(crowded, 3 * BAR) == [9]
    frames = torch.zeros(len(song) * 4, 80)
    sure = torch.zeros(1, L, K, N_CLASSES)
    sure[..., TAP] = 4.0
    sure[0, :, 2, TAP] = 6.0                            # lane 2 the likeliest
    quiet = torch.zeros(1, L, K, N_CLASSES)
    quiet[..., EMPTY] = 8.0
    out = song.copy()
    assert fill_holes(Fixed(quiet), out, frames, 3.0, lambda row0: 400.0, 3 * BAR,
                      threshold=0.5) == 0 and np.array_equal(out, song)
    before = STATS["filled_holes"]
    assert fill_holes(Fixed(sure), out, frames, 3.0, lambda row0: 400.0, 3 * BAR,
                      threshold=0.5) == 2 and STATS["filled_holes"] == before + 2
    assert out[9, 2] == TAP and out[2 * BAR + 12, 2] == TAP
    assert stream_holes(out, 3 * BAR) == []


def test_row_onset_probs_asks_every_free_row_once_from_its_own_window() -> None:
    from src.data.tokenizer import HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import RECHECK_GROUP, row_onset_probs
    n_cells = 3 * L + 50
    song = np.full((n_cells + 2 * L, K), PAD, dtype=np.int64)
    song[:n_cells] = EMPTY
    song[:n_cells][np.random.default_rng(0).random((n_cells, K)) < 0.2] = TAP
    song[100, 0], song[101:105, 0], song[105, 0] = HOLD_START, HOLD_BODY, HOLD_END
    frames = torch.zeros(len(song) * 4, 80)
    frames[:, 0] = torch.arange(len(song) * 4) // 4             # frame 4r carries row r

    class ByRow(nn.Module):
        """Sure of a note start on the rows divisible by 3, of none elsewhere."""

        def __init__(self):
            super().__init__()
            self.config, self.seen = DenoiserConfig(), []

        def forward(self, x, mel, s, b):
            rows = mel[:, ::4, 0].long()                         # [B, L] absolute rows
            self.seen += [(int(r[0]), xi.numpy().copy()) for r, xi in zip(rows, x, strict=True)]
            on = (rows % 3 == 0)[:, :, None].expand(-1, -1, K)
            logits = torch.zeros(*x.shape, N_CLASSES)
            logits[..., TAP] = torch.where(on, 6.0, -6.0)
            logits[..., EMPTY] = torch.where(on, -6.0, 6.0)
            return logits

    model = ByRow()
    out = row_onset_probs(model, song, frames, 3.0, lambda row0: 400.0, n_cells)
    assert set(out) == {r for r in range(n_cells) if not (song[r] == HOLD_START).any()}
    assert all((p > 0.9) == (r % 3 == 0) for r, (p, _) in out.items())
    for w0, x in model.seen:                    # only free cells MASK, rows a group apart
        masked = x == MASK
        assert np.isin(song[w0:w0 + L][masked], (EMPTY, TAP)).all()
        rows = np.flatnonzero(masked.any(axis=1))
        assert len(rows) and (np.diff(rows) >= RECHECK_GROUP).all()


def test_recheck_notes_takes_out_doubted_taps_and_adds_wanted_ones() -> None:
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, recheck_notes
    song = _bars_song([[(0, 0), (12, 1), (24, 2), (36, 3)], [(0, 1), (24, 2)]])
    song[3, 3], song[4:8, 3], song[8, 3] = HOLD_START, HOLD_BODY, HOLD_END
    frames = torch.zeros(len(song) * 4, 80)
    doubt = torch.zeros(1, L, K, N_CLASSES)
    doubt[..., EMPTY] = 8.0
    out = song.copy()
    before = STATS["recheck_out"]
    assert recheck_notes(Fixed(doubt), out, frames, 3.0, lambda row0: 400.0, 2 * BAR,
                         threshold=0.5) == (6, 0)
    assert STATS["recheck_out"] == before + 6
    assert not (out == TAP).any() and np.array_equal(out[3:9], song[3:9])   # the long note
    sure = torch.zeros(1, L, K, N_CLASSES)
    sure[..., TAP] = 4.0
    sure[0, :, 1, TAP] = 6.0                            # lane 1 the likeliest
    out = song.copy()
    assert recheck_notes(Fixed(sure), out, frames, 3.0, lambda row0: 400.0, 2 * BAR,
                         threshold=0.5) == (0, 0) and np.array_equal(out, song)
    assert recheck_notes(Fixed(sure), out, frames, 3.0, lambda row0: 400.0, 2 * BAR,
                         threshold=0.5, add=0.5) == (0, 2 * BAR - 7)
    added = (out != song) & (out == TAP)
    assert (added.sum(axis=1) <= 1).all() and added[:, 1].sum() == 2 * BAR - 7
    assert len(grammar_violations(out[:2 * BAR][None])) == 0


def test_copy_bars_leaves_a_song_the_model_knows() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import copy_bars
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    n_bars = stats.n_cells // BAR
    out = song.copy()
    copy_bars(Oracle(tokens), out, torch.as_tensor(mel[:len(song) * 4]), 3.0,
              lambda row0: 400.0, stats.n_cells, np.ones((n_bars, n_bars)), copy_bias=1.0)
    assert np.array_equal(out, song)


def test_copy_bias_in_generate_song_copies_bars_of_repeated_audio() -> None:
    from src.data.tokenizer import BAR
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    loop = np.random.default_rng(1).normal(size=(2 * BAR * 4, 80))      # two bars of audio
    mel = np.tile(loop, (len(tokens) * L * 4 // len(loop) + 1, 1))      # bar b sounds as b - 2
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, 700)
    plain = generate_song(*args, steps=6, seed=2, lanes="forward").reshape(-1, K)
    copied = generate_song(*args, steps=6, seed=2, lanes="forward",
                           copy_bias=1e6).reshape(-1, K)
    assert len(grammar_violations(copied.reshape(-1, L, K))) == 0
    onsets = np.isin(copied, (TAP, 2))
    changed = [b for b in range(700 // BAR)
               if not np.array_equal(plain[b * BAR:(b + 1) * BAR], copied[b * BAR:(b + 1) * BAR])]
    assert changed
    for b in changed:                                   # onsets never move in clean_holds
        bar = onsets[b * BAR:(b + 1) * BAR]
        assert any(np.array_equal(bar, onsets[a * BAR:(a + 1) * BAR])
                   or np.array_equal(bar, onsets[a * BAR:(a + 1) * BAR, ::-1])
                   for a in range(b - 2, -1, -2))


STYLED = DenoiserConfig(d_model=64, lane_dim=16, n_layers=2, n_heads=2, d_ff=128,
                        n_genres=3, n_mappers=4)


def test_style_inputs_and_guidance() -> None:
    from src.models.diffusion import Styled
    torch.manual_seed(0)
    model = Denoiser(STYLED).eval()
    x0, mel, s, b = batch(n=2)
    x = torch.where(x0 == PAD, x0, torch.full_like(x0, MASK))
    with torch.no_grad():
        free = model(x, mel, s, b)
        null = model(x, mel, s, b, genre=torch.tensor([3, 3]), mapper=torch.tensor([4, 4]))
        c = model(x, mel, s, b, genre=torch.tensor([1, 1]), mapper=torch.tensor([2, 2]))
        assert torch.allclose(free, null)                   # None = the "no label" index
        assert not torch.allclose(c, null)
        assert torch.allclose(Styled(model, genre=1, mapper=2)(x, mel, s, b), c)
        guided = Styled(model, genre=1, mapper=2, guidance=2.0)(x, mel, s, b)
        assert torch.allclose(guided, c + 2.0 * (c - null), atol=1e-5)
    with pytest.raises(ValueError):                         # a model without style inputs
        Denoiser(TINY)(x, mel, s, b, genre=torch.tensor([0, 0]))
    loss, _ = diffusion_loss(model, x0, mel, s, b, genre=torch.tensor([0, 3]),
                             mapper=torch.tensor([4, 1]))
    assert torch.isfinite(loss)


def test_checkpoints_without_style_load(tmp_path) -> None:
    from dataclasses import asdict

    from src.models.diffusion import load_denoiser
    config = asdict(TINY)
    for k in ("n_genres", "n_mappers", "n_stats", "stat_bins"):    # as full-v1 saved it
        del config[k]
    torch.save({"model": Denoiser(TINY).state_dict(), "config": config}, tmp_path / "v1.pt")
    model = load_denoiser(tmp_path / "v1.pt")
    assert model.style is None and model.config.n_genres == model.config.n_mappers == 0
    assert model.chart_stats is None and model.config.n_stats == 0


def test_generate_song_with_style_and_guidance() -> None:
    from src.models.sampler import STATS
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(STYLED)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (mel, 3.0, chart.timing_points, metas[0].cell_offset, 400)
    p0 = STATS["passes"]
    plain = generate_song(model, *args, steps=6, seed=2)
    p1 = STATS["passes"]
    styled = generate_song(model, *args, steps=6, seed=2, genre=0, mapper=1, style_guidance=1.5)
    p2 = STATS["passes"]
    assert len(grammar_violations(styled)) == 0 and not np.array_equal(plain, styled)
    assert p2 - p1 == 2 * (p1 - p0)                         # guidance: two passes for one
    with pytest.raises(ValueError):
        generate_song(Denoiser(TINY), *args, steps=6, genre=0)


def _holds_to_taps(song: np.ndarray) -> np.ndarray:
    """Same onsets; every long note made a tap (its body and release emptied)."""
    out = song.copy()
    out[out == 2] = TAP
    out[np.isin(out, (3, 4))] = EMPTY
    return out


def test_refine_holds_restores_the_long_notes_a_model_knows() -> None:
    from src.models.sampler import refine_holds
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    taps = _holds_to_taps(song)
    assert not np.array_equal(taps, song) and (song == 2).sum() > 10
    out = taps.copy()
    changed = refine_holds(Oracle(tokens), out, torch.as_tensor(mel[:len(song) * 4]), 3.0,
                           lambda row0: 400.0, stats.n_cells, temperature=0.0,
                           release_temperature=0.0, min_hold=1, release_gap=0)
    assert np.array_equal(out, song) and changed == int((song == 2).sum())


def test_refine_holds_keeps_onsets_and_rules() -> None:
    from src.evaluation.holds import hold_spans, release_gaps
    from src.models.sampler import refine_holds
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    torch.manual_seed(0)
    out = song.copy()
    refine_holds(Denoiser(TINY), out, torch.as_tensor(mel[:len(song) * 4], dtype=torch.float32),
                 3.0, lambda row0: 400.0, stats.n_cells, min_hold=3, release_gap=2,
                 rng=np.random.default_rng(1))
    onset = np.isin(song, (TAP, 2))
    assert np.array_equal(np.isin(out, (TAP, 2)), onset)            # onsets never move
    assert len(grammar_violations(out[:stats.n_cells], closed=False)) == 0
    spans = hold_spans(out[:stats.n_cells])
    assert all(e - s >= 3 for _, s, e in spans)                      # min_hold
    gaps = release_gaps(out[:stats.n_cells], spans)
    assert not np.any((gaps > 0) & (gaps <= 2))                      # release_gap


def test_loudness_bias_thins_quiet_bars() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import loudness_bias
    mel = np.zeros((8 * BAR * 4, 80))
    mel[:4 * BAR * 4] = -1.0                                        # four quiet bars, four loud
    mel[4 * BAR * 4:] = 1.0
    bias = loudness_bias(mel, 8 * BAR, 9 * BAR, 0.5, side="both")
    assert np.all(bias[:4 * BAR] > 0) and np.all(bias[4 * BAR:8 * BAR] < 0)
    assert np.all(bias[8 * BAR:] == 0) and not loudness_bias(mel, 8 * BAR, 9 * BAR, 0.0).any()
    quiet = loudness_bias(mel, 8 * BAR, 9 * BAR, 0.5)          # default: quiet bars only
    assert np.allclose(quiet[:4 * BAR], bias[:4 * BAR]) and not quiet[4 * BAR:].any()
    with pytest.raises(ValueError):
        loudness_bias(mel, 8 * BAR, 9 * BAR, 0.5, side="loud")
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    loud = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    loud[:4 * BAR * 4] -= 2.0                                       # a quiet first part
    args = (model, loud, 3.0, chart.timing_points, metas[0].cell_offset, L)

    def quiet_onsets(**kw):
        x = generate_song(*args, steps=6, seed=2, **kw).reshape(-1, K)
        return int(np.isin(x[:4 * BAR], (TAP, 2)).sum())

    assert quiet_onsets(loud_bias=2.0) < quiet_onsets()
    assert quiet_onsets(loud_bias=2.0, loud_side="both") < quiet_onsets()


STATS_CFG = DenoiserConfig(d_model=64, lane_dim=16, n_layers=2, n_heads=2, d_ff=128,
                           n_stats=3, stat_bins=4)


def test_chart_stat_inputs_and_guidance() -> None:
    from src.models.diffusion import Styled
    torch.manual_seed(0)
    model = Denoiser(STATS_CFG).eval()
    nn.init.normal_(model.stat_emb.weight, std=1.0)          # make the inputs matter
    x0, mel, s, b = batch(n=2)
    x = torch.where(x0 == PAD, x0, torch.full_like(x0, MASK))
    with torch.no_grad():
        free = model(x, mel, s, b)
        null = model(x, mel, s, b, stats=torch.full((2, 3), 4))
        c = model(x, mel, s, b, stats=torch.tensor([[0, 1, 2], [0, 1, 2]]))
        other = model(x, mel, s, b, stats=torch.tensor([[3, 1, 2], [3, 1, 2]]))
        assert torch.allclose(free, null)                     # None = every stat's null bucket
        assert not torch.allclose(c, null) and not torch.allclose(c, other)
        assert torch.allclose(Styled(model, stats=(0, 1, 2))(x, mel, s, b), c)
        guided = Styled(model, stats=(0, 1, 2), guidance=1.5)(x, mel, s, b)
        assert torch.allclose(guided, c + 1.5 * (c - null), atol=1e-5)
    with pytest.raises(ValueError):                           # a model without chart stats
        Denoiser(TINY)(x, mel, s, b, stats=torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        Styled(Denoiser(TINY), stats=(0, 1, 2))
    with pytest.raises(ValueError):
        Styled(model, stats=(0, 1))                           # one bucket per stat
    with pytest.raises(ValueError):
        Styled(model, stats=(0, 1, 5))                        # buckets 0..4 (4 = none)
    loss, _ = diffusion_loss(model, x0, mel, s, b, stats=torch.tensor([[0, 4, 2], [4, 4, 4]]))
    assert torch.isfinite(loss)


def test_generate_song_with_chart_stats() -> None:
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(STATS_CFG)
    nn.init.normal_(model.stat_emb.weight, std=1.0)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (mel, 3.0, chart.timing_points, metas[0].cell_offset, 400)
    plain = generate_song(model, *args, steps=6, seed=2)
    asked = generate_song(model, *args, steps=6, seed=2, stats=(3, 0, 1))
    assert len(grammar_violations(asked)) == 0 and not np.array_equal(plain, asked)
    assert np.array_equal(plain, generate_song(model, *args, steps=6, seed=2, stats=None))
    with pytest.raises(ValueError):
        generate_song(Denoiser(TINY), *args, steps=6, stats=(0, 0, 0))
    from src.models.sampler import STATS
    kw = dict(steps=6, seed=2, stats=(3, 3, 3), lanes="forward", refine=1)
    p0 = STATS["passes"]
    base = generate_song(model, *args, **kw)
    p1 = STATS["passes"]
    guided = generate_song(model, *args, **kw, lane_guidance=3.0)
    p2 = STATS["passes"]
    onsets = lambda x: np.isin(x, (TAP, 2)).sum(axis=-1)                # noqa: E731
    assert np.array_equal(onsets(base), onsets(guided))   # sampling unguided: same rhythm
    assert np.array_equal((base == 2).sum(axis=-1), (guided == 2).sum(axis=-1))   # long notes
    assert p2 - p1 > p1 - p0                              # only the lane passes run twice
    assert len(grammar_violations(guided)) == 0


def test_drop_stats() -> None:
    from scripts.train import drop_stats
    torch.manual_seed(0)
    stats = torch.zeros(4000, 3, dtype=torch.long)
    out = drop_stats(stats, 8, 0.2)
    dropped = (out == 8).float()
    assert abs(dropped.mean().item() - (0.2 + 0.8 * 0.2)) < 0.02     # all with p, then each
    assert abs((dropped.sum(1) == 3).float().mean().item() - (0.2 + 0.8 * 0.2 ** 3)) < 0.02
    assert torch.equal(drop_stats(stats, 8, 0.0), stats)


def test_onset_gate_follows_the_audio() -> None:
    from src.models.sampler import onset_gate, onset_strength
    rows = 96
    mel = np.zeros((rows * 4, 80))
    clicks = list(range(10, 96, 10))
    for r in clicks:
        mel[4 * r + 1] = 5.0                                      # an onset inside row r
    f = onset_strength(mel, rows + 8)
    assert f[10] > 0 and f[9] > 0 and f[15] == 0               # the row and the one before
    assert not f[rows:].any()                                  # past the audio
    gate = onset_gate(mel, rows, rows + 8, 1.5)
    assert gate[10] == 0 and gate[9] == 0                      # strong onsets: no bias
    assert gate[15] == 1.5 and not gate[rows:].any()           # nothing starts: all of it
    assert not onset_gate(mel, rows, rows, 0.0).any()
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    audio = np.zeros((len(tokens) * L * 4, 80))
    audio[4 * np.arange(0, len(tokens) * L, 6) + 1] = 5.0     # an onset every half beat
    args = (model, audio, 3.0, chart.timing_points, metas[0].cell_offset, L)

    def off_onsets(**kw):
        x = generate_song(*args, steps=6, seed=2, **kw).reshape(-1, K)[:L]
        on = np.isin(x, (TAP, 2)).any(axis=1)
        near = np.zeros(L, dtype=bool)
        near[0::6] = near[5::6] = True                          # the onset rows and the row before
        return int((on & ~near).sum())

    assert off_onsets(onset_bias=3.0) < off_onsets()


def test_onset_penalty_spares_long_note_bodies() -> None:
    from src.data.tokenizer import HOLD_BODY
    from src.models.sampler import _open_cells
    probs = np.zeros((L, K, N_CLASSES))
    probs[:, 0, EMPTY], probs[:, 0, HOLD_BODY] = 0.5, 0.5     # lane 0: empty or inside a hold
    probs[:, 1, EMPTY], probs[:, 1, TAP] = 0.5, 0.5           # lane 1: empty or a tap
    rows = np.arange(10, 210, 2)
    pick = np.array([(r, k) for r in rows for k in (0, 1)])
    penalty = np.full(L, 3.0)

    def draw(**kw):
        x = np.full((L, K), MASK)
        _open_cells(x, pick, probs, np.random.default_rng(0), True, True, None, **kw)
        return (x[rows, 0] == HOLD_BODY).mean(), (x[rows, 1] == TAP).mean()

    body0, tap0 = draw()
    body, tap = draw(row_onset=penalty)
    assert abs(body - body0) < 0.15 and tap < 0.15 < tap0     # starts down, bodies kept
    body_e, tap_e = draw(row_bias=penalty)
    assert body_e < 0.15 and tap_e < 0.15                     # the EMPTY form cuts both


def test_release_on_onset() -> None:
    from src.evaluation.holds import hold_stats
    x = np.full((48, K), EMPTY, dtype=np.int64)
    x[0, 0], x[1:5, 0], x[5, 0] = 2, 3, 4                           # released on row 5 ...
    x[5, 2] = TAP                                                   # ... where lane 3 has a note
    x[10, 1], x[11:13, 1], x[13, 1] = 2, 3, 4                       # released on an empty row
    assert hold_stats(x)["release_on_onset"] == pytest.approx(0.5)


def test_refine_holds_leaves_long_notes_past_its_reach() -> None:
    from src.models.sampler import HOLD_REACH, refine_holds
    song = np.full((2 * L, K), EMPTY, dtype=np.int64)
    song[L + 100:] = PAD
    end = 10 + HOLD_REACH + 20
    song[10, 0], song[11:end, 0], song[end, 0] = 2, 3, 4            # 9+ beats long
    song[5:L + 100:24, 2] = TAP
    torch.manual_seed(0)
    out = song.copy()
    refine_holds(Denoiser(TINY), out, torch.zeros(len(song) * 4, 80), 3.0, lambda row0: 400.0,
                 L + 100, rng=np.random.default_rng(0))
    assert np.array_equal(out[:, 0], song[:, 0])
    assert len(grammar_violations(out[:L + 100], closed=False)) == 0


def test_refine_holds_to_a_long_note_share() -> None:
    from src.evaluation.holds import hold_stats
    from src.models.sampler import refine_holds
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    frames = torch.as_tensor(mel[:len(song) * 4], dtype=torch.float32)
    torch.manual_seed(0)
    model = Denoiser(TINY)
    for share in (0.0, 0.3):
        out = song.copy()
        refine_holds(model, out, frames, 3.0, lambda row0: 400.0, stats.n_cells,
                     hold_share=share, min_hold=1, release_gap=0)
        got = hold_stats(out[:stats.n_cells])["hold_share"]
        assert abs(got - share) < 0.02, (share, got)
        assert np.array_equal(np.isin(out, (TAP, 2)), np.isin(song, (TAP, 2)))


def test_refine_holds_only_more_adds_long_notes_up_to_the_share() -> None:
    """only_more: the long notes there stay, taps become long notes until the share is
    reached, onsets never move; a share at or under the chart's own changes nothing."""
    from src.evaluation.holds import hold_spans, hold_stats
    from src.models.sampler import STATS, refine_holds
    _, tokens, _, stats, mel = song_fixture()
    flat = tokens.reshape(-1, K).astype(np.int64)
    song = np.concatenate([flat, np.full((L, K), PAD, np.int64)])
    frames = torch.as_tensor(mel[:len(song) * 4], dtype=torch.float32)
    torch.manual_seed(0)
    model = Denoiser(TINY)
    own = hold_stats(song[:stats.n_cells])["hold_share"]
    kept = song.copy()
    assert refine_holds(model, kept, frames, 3.0, lambda row0: 400.0, stats.n_cells,
                        hold_share=own - 0.05, only_more=True, min_hold=1,
                        release_gap=0) == 0
    assert np.array_equal(kept, song)
    before = STATS["more_holds"]
    out = song.copy()
    changed = refine_holds(model, out, frames, 3.0, lambda row0: 400.0, stats.n_cells,
                           hold_share=own + 0.15, only_more=True, min_hold=1, release_gap=0,
                           rng=np.random.default_rng(0))
    got = hold_stats(out[:stats.n_cells])["hold_share"]
    assert abs(got - (own + 0.15)) < 0.02 and changed > 0
    assert STATS["more_holds"] == before + changed
    assert np.array_equal(np.isin(out, (TAP, 2)), np.isin(song, (TAP, 2)))   # onsets stay
    old = set(hold_spans(song[:stats.n_cells]))
    assert old <= set(hold_spans(out[:stats.n_cells]))
    assert len(grammar_violations(out[:stats.n_cells], closed=False)) == 0
    easy = song.copy()                                  # Easy: none under 1 beat at 180 BPM,
    refine_holds(model, easy, frames, 1.5, lambda row0: 400.0, stats.n_cells,   # 10 cells
                 hold_share=own + 0.1, only_more=True, min_hold=1, release_gap=0)
    new = set(hold_spans(easy[:stats.n_cells])) - old
    assert new and all(e - st >= 10 for _, st, e in new)
    with pytest.raises(ValueError):
        refine_holds(model, out, frames, 3.0, lambda row0: 400.0, stats.n_cells, only_more=True)


def test_only_more_holds_no_long_note_through_a_row_at_the_chord_cap() -> None:
    """Easy (cap 2): a tap under two long notes held stays a tap; Hard (cap 3) takes it."""
    from src.data.tokenizer import HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import refine_holds
    song = np.full((2 * L, K), EMPTY, dtype=np.int64)
    n_cells = L + 100
    song[n_cells:] = PAD
    song[10, 0] = TAP
    for k in (1, 2):
        song[11, k], song[12:40, k], song[40, k] = HOLD_START, HOLD_BODY, HOLD_END
    frames = torch.zeros(len(song) * 4, 80)
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))
    easy = song.copy()
    assert refine_holds(uniform, easy, frames, 1.5, lambda row0: 400.0, n_cells,
                        hold_share=1.0, only_more=True, min_hold=1, release_gap=0) == 0
    assert np.array_equal(easy, song)
    hard = song.copy()
    assert refine_holds(uniform, hard, frames, 3.0, lambda row0: 400.0, n_cells,
                        hold_share=1.0, only_more=True, min_hold=1, release_gap=0,
                        rng=np.random.default_rng(0)) == 1
    assert hard[10, 0] == HOLD_START
    assert len(grammar_violations(hard[:n_cells], closed=False)) == 0


def test_from_sr() -> None:
    from src.models.sampler import _from_sr
    assert _from_sr(True, 1.0) and not _from_sr(False, 9.0) and not _from_sr(None, 9.0)
    assert _from_sr(4.0, 4.0) and not _from_sr(4.0, 3.99) and _from_sr(0.0, 1.0)


def test_ln_agreement() -> None:
    from src.evaluation.holds import ln_agreement
    human = np.full((24, K), EMPTY, dtype=np.int64)
    human[0, 0], human[1:3, 0], human[3, 0] = 2, 3, 4                # a long note ...
    human[6, 1] = 2
    human[7, 1] = 4                                                 # ... and another
    gen = human.copy()
    gen[6, 1], gen[7, 1] = TAP, EMPTY                               # the second one as a tap
    assert ln_agreement(gen, human)["ln_f1"] == pytest.approx(2 / 3)   # P 1, R 1/2
    assert np.isnan(ln_agreement(np.where(gen == 2, TAP, gen), human)["ln_f1"])


def test_parse_taper() -> None:
    from src.models.sampler import GATE_TAPER, parse_taper, taper_factor
    assert parse_taper("2.7,5,0.35") == GATE_TAPER
    assert parse_taper("off") is None and parse_taper("0") is None and parse_taper(None) is None
    for bad in ("5,2.7,0.35", "2.7,5", "2.7,5,1.5", "a,b,c"):
        with pytest.raises(ValueError):
            parse_taper(bad)
    assert taper_factor(2.0, GATE_TAPER) == 1.0 and taper_factor(6.0, GATE_TAPER) == 0.35


def test_carry_rhythm_takes_an_earlier_rhythm_the_model_likes() -> None:
    """A bar of taps takes the rhythm of a bar 1, 2, 4 or 8 before (its rows and chord
    sizes) when the model, with the bar masked, scores it at least as well as the bar's
    own less the bias; the taps stay taps in free lanes, and bars with long notes neither
    give nor take."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, carry_rhythm
    on_beats = [(0, 0), (0, 3), (12, 1), (24, 2), (36, 3)]          # a chord, then 3 notes
    song = _bars_song([on_beats, [(6, 0), (18, 1), (30, 2), (42, 3)],
                       [(3, 1), (15, 1), (27, 2), (39, 0)]])
    logits = torch.zeros(1, L, K, N_CLASSES)
    logits[..., EMPTY] = 2.0                            # mostly nothing ...
    for row in (0, 12, 24, 36):                         # ... notes on the beats of bar 2
        logits[0, 2 * BAR + row, :, EMPTY] = 0.0        # (the windows start at row 0)
        logits[0, 2 * BAR + row, :, TAP] = 1.0
        logits[0, 2 * BAR + row + 6, :, EMPTY] = 4.0    # and surely none between them
    frames = torch.zeros(len(song) * 4, 80)

    def run(x, bias):
        return carry_rhythm(Fixed(logits), x, frames, 3.0, lambda row0: 400.0, 3 * BAR, None,
                            bias=bias, rng=np.random.default_rng(0))

    def counts(x, b):
        return (x[b * BAR:(b + 1) * BAR] == TAP).sum(axis=1)

    kept = song.copy()
    assert run(kept, -np.inf) == 0 and np.array_equal(kept, song)
    before = STATS["carried_bars"]
    out = song.copy()
    assert run(out, 0.0) == 1 and STATS["carried_bars"] == before + 1
    assert np.array_equal(out[:2 * BAR], song[:2 * BAR])        # bar 1 keeps its own: the
    assert np.array_equal(counts(out, 2), counts(song, 0))      # chord fits it worse
    assert np.isin(out[2 * BAR:3 * BAR], (EMPTY, TAP)).all()
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0
    loose = song.copy()
    assert run(loose, 2.0) == 2 and np.array_equal(counts(loose, 1), counts(song, 0))
    held = song.copy()                                  # a long note in bar 0: no source
    held[40, 1], held[41:44, 1], held[44, 1] = HOLD_START, HOLD_BODY, HOLD_END
    assert run(held, 0.0) == 0


def test_place_rhythm_keeps_out_of_released_lanes() -> None:
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import _place_rhythm
    x = _bars_song([[(0, 1)], [(6, 2), (18, 3)]])
    x[BAR - 4, 0], x[BAR - 3:BAR - 1, 0], x[BAR - 1, 0] = HOLD_START, HOLD_BODY, HOLD_END
    src = np.full((BAR, K), EMPTY)
    src[0, [2, 3]] = TAP
    counts = np.zeros(BAR, dtype=int)
    counts[0] = 4                                       # lane 0 was just released
    before = x.copy()
    assert not _place_rhythm(x, BAR, counts, src, release_gap=2)
    assert np.array_equal(x, before)
    counts[0] = 2                                       # the source's lanes first
    assert _place_rhythm(x, BAR, counts, src, release_gap=2)
    assert list(x[BAR]) == [EMPTY, EMPTY, TAP, TAP] and (x[BAR + 1:2 * BAR] == EMPTY).all()
    counts[0] = 3
    assert _place_rhythm(x, BAR, counts, src, release_gap=2)
    assert list(x[BAR]) == [EMPTY, TAP, TAP, TAP]


def test_tidy_holds_turns_long_notes_among_taps_into_taps() -> None:
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, tidy_holds

    def hold(x, row, lane, n):
        x[row, lane], x[row + 1:row + n, lane], x[row + n, lane] = HOLD_START, HOLD_BODY, HOLD_END
    song = _bars_song([[(r, r // 6 % 4) for r in range(0, BAR, 6)],     # 8 taps
                       [(0, 0), (24, 1)],
                       [(0, 0), (12, 1), (24, 2), (36, 3)]])
    hold(song, 13, 2, 6)                                # bar 0: half a beat among 8 taps
    hold(song, 27, 3, 12)                               # bar 0: a beat
    hold(song, BAR + 6, 2, 4)                           # bar 1: 3 note starts only
    hold(song, 2 * BAR + 3, 2, 6)                       # bar 2: 2 of 6 starts long
    hold(song, 2 * BAR + 27, 0, 6)
    before = STATS["tidied_holds"]
    out = song.copy()
    assert tidy_holds(out, 3 * BAR, max_beats=1.0) == 1 and STATS["tidied_holds"] == before + 1
    assert out[13, 2] == TAP and (out[14:20, 2] == EMPTY).all()
    out[13:20, 2] = song[13:20, 2]
    assert np.array_equal(out, song)                    # nothing else changed
    out = song.copy()
    assert tidy_holds(out, 3 * BAR, max_beats=2.0) == 2
    assert np.array_equal(np.isin(out, (TAP, HOLD_START)), np.isin(song, (TAP, HOLD_START)))
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0


def test_carry_and_tidy_in_generate_song_keep_the_grammar() -> None:
    from src.models.sampler import STATS
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, 700)
    carried0 = STATS["carried_bars"]
    taps = generate_song(*args, steps=6, seed=2, lanes="forward", hold_bias=-np.inf,
                         carry=50.0)                    # bars of taps only: they carry
    assert len(grammar_violations(taps)) == 0 and STATS["carried_bars"] > carried0
    flat = taps.reshape(-1, K)
    assert np.all(flat[700:] == PAD) and not np.any(flat[:700] == PAD)
    plain = generate_song(*args, steps=6, seed=2, lanes="forward")
    tidied = generate_song(*args, steps=6, seed=2, lanes="forward", ln_tidy=4.0)
    assert len(grammar_violations(tidied)) == 0         # the same onsets, fewer long notes
    assert np.array_equal(np.isin(tidied, (TAP, 2)), np.isin(plain, (TAP, 2)))
    assert (tidied == 2).sum() <= (plain == 2).sum()


def test_place_pattern_moves_long_notes_as_a_whole() -> None:
    """A source bar's notes, long notes included, replace the bar's own under the lane
    permutation the model likes; a long note coming in from the bar before stays, the
    lengths and the rhythm are the source's, and the grammar holds."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import _bar_notes, _place_pattern
    song = _bars_song([[(0, 0), (24, 1)], [(30, 2)], []])
    song[BAR - 6, 3], song[BAR - 5:BAR + 4, 3], song[BAR + 4, 3] = HOLD_START, HOLD_BODY, HOLD_END
    song[BAR + 12, 0], song[BAR + 13:BAR + 20, 0], song[BAR + 20, 0] = HOLD_START, HOLD_BODY, \
        HOLD_END                                        # bar 1's own long note: replaced
    notes = [(0, 0, 0), (6, 1, 12), (24, 2, 30), (36, 0, 0)]   # a tap, a long note within
    #                                                       the bar, one into bar 2, a tap
    logp = np.full((BAR, K, 5), np.log(0.2))
    logp[6, 2, HOLD_START] = 5.0                        # the model wants the first long note
    before = song.copy()                                # in lane 2
    assert _place_pattern(song, BAR, notes, logp, temperature=0.0,
                          rng=np.random.default_rng(0), release_gap=2)
    assert song[BAR + 6, 2] == HOLD_START and song[BAR + 18, 2] == HOLD_END
    assert np.array_equal(song[BAR - 6:BAR + 5, 3], before[BAR - 6:BAR + 5, 3])   # kept
    got = sorted((i, n) for i, _, n in _bar_notes(song, BAR))
    assert got == sorted((i, n) for i, _, n in notes)  # rhythm and lengths as the source's
    assert len(grammar_violations(song.reshape(-1, L, K))) == 0
    assert not (song[BAR + 12:BAR + 21, 0] == HOLD_BODY).all()      # the old one is gone
    blocked = before.copy()                             # every lane busy at row 0 of bar 1:
    blocked[BAR, :3] = HOLD_BODY                        # no permutation fits, nothing changes
    blocked[BAR - 1, :3], blocked[BAR + 1, :3] = HOLD_START, HOLD_END
    blocked[BAR - 1, 3] = EMPTY
    blocked[BAR, 3] = HOLD_BODY
    snapshot = blocked.copy()
    assert not _place_pattern(blocked, BAR, notes, logp, temperature=0.0,
                              rng=np.random.default_rng(0), release_gap=0)
    assert np.array_equal(blocked, snapshot)


def test_carry_rhythm_in_bars_with_long_notes() -> None:
    """With holds, a bar that starts long notes takes the rhythm of an earlier one that does
    too, the source's long notes with it; without, it is left alone; keep_notes leaves out
    sources with fewer notes than the bar, keep_rows those with fewer onset rows."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, _bar_notes, carry_rhythm

    def hold(x, row, lane, n):
        x[row, lane], x[row + 1:row + n, lane], x[row + n, lane] = HOLD_START, HOLD_BODY, HOLD_END
    song = _bars_song([[(12, 1), (36, 3)], [(6, 1), (30, 3)], [(3, 1), (27, 2)], []])
    for b, rows in ((0, (0, 24)), (1, (18, 42)), (2, (15, 39))):
        for j, row in enumerate(rows):
            hold(song, b * BAR + row, 2 * j, 4)         # two long notes in each of bars 0-2
    logits = torch.zeros(1, L, K, N_CLASSES)
    logits[..., EMPTY] = 2.0
    for row in (0, 12, 24, 36):                         # bar 2 expects bar 0's rhythm
        logits[0, 2 * BAR + row, :, EMPTY] = 0.0
        logits[0, 2 * BAR + row, :, TAP] = 1.0
        logits[0, 2 * BAR + row, :, HOLD_START] = 1.0
    frames = torch.zeros(len(song) * 4, 80)

    def run(x, **kw):
        return carry_rhythm(Fixed(logits), x, frames, 3.0, lambda row0: 400.0, 3 * BAR, None,
                            bias=-0.5, rng=np.random.default_rng(0), temperature=0.0, **kw)

    alone = song.copy()
    assert run(alone) == 0 and np.array_equal(alone, song)          # taps-only carry: none
    before = STATS["carried_ln_bars"]
    out = song.copy()
    assert run(out, holds=-0.5) == 1 and STATS["carried_ln_bars"] == before + 1
    assert sorted((i, n) for i, _, n in _bar_notes(out, 2 * BAR)) == \
        sorted((i, n) for i, _, n in _bar_notes(song, 0))          # bar 0's rhythm, lengths
    lanes_of = {i: k for i, k, _ in _bar_notes(song, 0)}
    moved = {i: k for i, k, _ in _bar_notes(out, 2 * BAR)}
    assert moved != lanes_of and moved != {i: 3 - k for i, k in lanes_of.items()}
    assert np.array_equal(out[:2 * BAR], song[:2 * BAR])
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0
    dense = song.copy()                                 # bar 2 one note more than bar 0
    dense[2 * BAR + 3, 3] = TAP
    kept = dense.copy()
    assert run(kept, holds=-0.5, keep_notes=True) == 0 and np.array_equal(kept, dense)
    assert run(dense.copy(), holds=-0.5) == 1
    chord = song.copy()                                 # as many notes, but bar 0 has a chord:
    chord[12, 3] = TAP                                  # fewer onset rows than bar 2
    chord[2 * BAR + 45, 3] = TAP
    rows_kept = chord.copy()
    assert run(rows_kept, holds=-0.5, keep_notes=True, keep_rows=True) == 0
    assert np.array_equal(rows_kept, chord)
    assert run(chord.copy(), holds=-0.5, keep_notes=True) == 1


def _taps_song(bars: list[list[tuple[int, int]]], n_rows: int) -> np.ndarray:
    """Whole bars of taps, (row in bar, lane) each, EMPTY to n_rows - L, then PAD."""
    from src.data.tokenizer import BAR
    song = np.full((n_rows, K), PAD, dtype=np.int64)
    song[:n_rows - L] = EMPTY
    for b, taps in enumerate(bars):
        for row, lane in taps:
            song[b * BAR + row, lane] = TAP
    return song


def test_copy_sections_brings_a_stretch_back_as_a_whole() -> None:
    """A stretch whose audio comes back 8+ bars later takes the earlier notes as a whole,
    as they are or mirrored, when the model likes their rhythm as well, bar by bar (bias per
    bar); a long note coming in stays (the mirrored version fits around it); keep_notes
    leaves out a sparser stretch; a stretch longer than its lag goes in pieces of the lag."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, copy_sections
    rng = np.random.default_rng(0)

    def bar():                                          # 4 taps on 4 rows: every such bar
        rows = sorted(rng.choice(np.arange(0, BAR, 3), 4, replace=False))   # scores the
        return [(int(r), int(rng.integers(K))) for r in rows]               # same (uniform)
    bars = [bar() for _ in range(20)]
    song = _taps_song(bars, 4 * L)                       # 20 bars, 4 empty, PAD
    sims = np.eye(20)
    for t in range(8, 12):                              # bars 8-11 sound as 0-3
        sims[t, t - 8] = sims[t - 8, t] = 0.9
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))
    frames = torch.zeros(len(song) * 4, 80)

    def run(x, bias, s=sims, **kw):
        return copy_sections(uniform, x, frames, 3.0, lambda row0: 400.0, 20 * BAR, s,
                             bias=bias, **kw)

    strict = song.copy()
    assert run(strict, -0.5) == 0 and np.array_equal(strict, song)   # must fit better
    before = STATS["section_bars"]
    out = song.copy()
    assert run(out, 0.0) == 4 and STATS["section_bars"] == before + 4
    assert np.array_equal(out[8 * BAR:12 * BAR], song[:4 * BAR])     # as they are (a tie)
    assert np.array_equal(out[:8 * BAR], song[:8 * BAR])
    assert np.array_equal(out[12 * BAR:], song[12 * BAR:])
    picky = torch.zeros(1, L, K, N_CLASSES)             # new lanes: the lane model wants
    picky[..., 0, TAP] = 8.0                            # lane 0; the rhythm stays
    relaned = song.copy()
    assert run(relaned, 0.0, new_lanes=True, lane_model=Fixed(picky),
               rng=np.random.default_rng(0)) == 4
    rhythm = np.isin(relaned[8 * BAR:12 * BAR], (TAP, HOLD_START)).any(axis=1)
    assert np.array_equal(rhythm, np.isin(song[:4 * BAR], (TAP, HOLD_START)).any(axis=1))
    assert (relaned[8 * BAR:12 * BAR, 0] == TAP).sum() == 16

    held = song.copy()                                  # a long note from bar 7 into bar 8,
    held[8 * BAR - 3:8 * BAR + 2] = EMPTY               # in a lane bar 0 uses early on
    lane = bars[0][0][1]
    held[0:3, :] = EMPTY
    held[1, lane] = TAP
    held[8 * BAR - 3, lane], held[8 * BAR - 2:8 * BAR + 1, lane], held[8 * BAR + 1, lane] = \
        HOLD_START, HOLD_BODY, HOLD_END
    held[8 * BAR + 2:8 * BAR + 5, :] = EMPTY
    out = held.copy()
    assert run(out, 0.0, release_gap=2) == 4            # mirrored, around the long note
    assert np.array_equal(out[8 * BAR - 3:8 * BAR + 2, lane], held[8 * BAR - 3:8 * BAR + 2, lane])
    starts = np.isin(out[8 * BAR:12 * BAR], (TAP, HOLD_START))
    assert np.array_equal(starts, np.isin(held[:4 * BAR], (TAP, HOLD_START))[:, ::-1])
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0

    sparse = song.copy()                                # bar 1 one note short: with
    sparse[BAR:2 * BAR] = EMPTY                         # keep_notes no source; a loose bias
    for row, k in bars[1][:3]:                          # takes it otherwise
        sparse[BAR + row, k] = TAP
    assert run(sparse.copy(), 5.0, keep_notes=True) == 0
    assert run(sparse.copy(), 5.0) == 4
    before = STATS["section_back"]                     # back: bars 0-3 take bars 8-11's notes
    out = sparse.copy()
    assert run(out, 5.0, back=True) == 4 and STATS["section_back"] == before + 4
    assert np.array_equal(out[:4 * BAR], sparse[8 * BAR:12 * BAR])
    assert np.array_equal(out[4 * BAR:], sparse[4 * BAR:])
    assert run(sparse.copy(), -5.0, back=True) == 0                  # the score still decides

    thin = song.copy()                                  # bars 0-3 half as dense: past the
    for b in range(4):                                  # 15% check, but not past density inf
        for row, k in bars[b][2:]:
            thin[b * BAR + row, k] = EMPTY
    assert run(thin.copy(), 5.0, keep_notes=True, back=True) == 0
    out = thin.copy()
    assert run(out, 5.0, keep_notes=True, back=True, density=float("inf")) == 4
    assert np.array_equal(out[:4 * BAR], thin[8 * BAR:12 * BAR])     # the denser one, both
    assert np.array_equal(out[8 * BAR:12 * BAR], thin[8 * BAR:12 * BAR])

    long = np.eye(20)                                   # bars 8-19 as 0-11 (lag 8): pieces
    for t in range(8, 20):                              # 8-15 from 0-7, then 16-19 from
        long[t, t - 8] = long[t - 8, t] = 0.9           # 8-11, as just copied
    out = song.copy()
    assert run(out, 0.0, s=long) == 12
    assert np.array_equal(out[8 * BAR:16 * BAR], song[:8 * BAR])
    assert np.array_equal(out[16 * BAR:20 * BAR], song[:4 * BAR])
    denser = song.copy()                                # bar 17 a note more: 16-19 would go
    denser[17 * BAR + 1, 0] = TAP                       # back into 8-11, just copied: locked
    out = denser.copy()
    assert run(out, 5.0, s=long, back=True) == 8
    assert np.array_equal(out[8 * BAR:16 * BAR], denser[:8 * BAR])
    assert np.array_equal(out[16 * BAR:], denser[16 * BAR:])


def test_sections_in_generate_song_keep_the_grammar() -> None:
    from src.data.tokenizer import BAR
    from src.models.sampler import STATS
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    loop = np.random.default_rng(1).normal(size=(2 * BAR * 4, 80))      # two bars of audio
    mel = np.tile(loop, (len(tokens) * L * 4 // len(loop) + 1, 1))      # bar b sounds as b - 2
    args = (model, mel, 3.0, chart.timing_points, metas[0].cell_offset, 700)
    before = STATS["section_bars"]
    out = generate_song(*args, steps=6, seed=2, lanes="forward", hold_bias=-np.inf,
                        sections=1e6).reshape(-1, K)
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0
    assert STATS["section_bars"] - before == 6          # bars 8-13 as 0-5
    onsets = np.isin(out, (TAP, 2))
    assert np.array_equal(onsets[8 * BAR:14 * BAR], onsets[:6 * BAR]) \
        or np.array_equal(onsets[8 * BAR:14 * BAR], onsets[:6 * BAR, ::-1])


def test_cap_chords_keeps_the_taps_the_model_likes() -> None:
    """Rows over the guideline's cap (starts plus long notes held) keep the likeliest taps;
    long notes stay; the cap follows the target SR's grade, none from Insane up."""
    from src.data.tokenizer import BAR, HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, cap_chords, guideline_cap
    song = _taps_song([[(0, 0), (0, 1), (0, 2), (12, 3)], [(0, 1), (0, 2)]], 2 * L)
    song[BAR - 4, 0], song[BAR - 3:BAR + 3, 0], song[BAR + 3, 0] = HOLD_START, HOLD_BODY, HOLD_END
    logits = torch.zeros(1, L, K, N_CLASSES)
    logits[..., 2, TAP] = 3.0                           # lane 2 the likeliest, then lane 0
    logits[..., 0, TAP] = 1.0
    frames = torch.zeros(len(song) * 4, 80)
    out = song.copy()
    before = STATS["capped_rows"]
    assert cap_chords(Fixed(logits), out, frames, 1.5, lambda row0: 400.0, 2 * BAR,
                      cap=2) == 2 and STATS["capped_rows"] == before + 2
    assert list(out[0]) == [TAP, EMPTY, TAP, EMPTY]     # the triple keeps lanes 2 and 0
    assert list(out[BAR]) == [HOLD_BODY, EMPTY, TAP, EMPTY]   # under the hold: one tap left
    assert np.array_equal(out[1:BAR], song[1:BAR]) and np.array_equal(out[BAR + 1:], song[BAR + 1:])
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0
    kept = song.copy()                                  # Hard caps at 3: nothing to cut
    assert guideline_cap(Fixed(logits), kept, frames, 3.5, lambda row0: 400.0, 2 * BAR,
                         below=4.0) == 0
    assert guideline_cap(Fixed(logits), kept, frames, 4.5, lambda row0: 400.0, 2 * BAR,
                         below=9.0) == 0
    assert np.array_equal(kept, song)
    normal = song.copy()                                # Normal: the double on the other hand
    normal[BAR, 1] = EMPTY                              # from the hold is fine
    normal[BAR, 3] = TAP
    assert guideline_cap(Fixed(logits), normal.copy(), frames, 2.5, lambda row0: 400.0,
                         2 * BAR, below=4.0) == 1       # only the triple in bar 0
    assert guideline_cap(Fixed(logits), normal.copy(), frames, 2.5, lambda row0: 400.0,
                         2 * BAR) == 0                  # by default Easy only (under 2.0)
    easy = song.copy()
    assert guideline_cap(Fixed(logits), easy, frames, 1.5, lambda row0: 400.0, 2 * BAR) == 2


def test_chord_cap_in_generate_song() -> None:
    from src.evaluation.playability import over_cap
    chart, tokens, metas, _, _ = song_fixture()
    torch.manual_seed(0)
    model = Denoiser(TINY)
    mel = np.random.default_rng(1).normal(size=(len(tokens) * L * 4, 80))
    out = generate_song(model, mel, 1.5, chart.timing_points, metas[0].cell_offset, 700,
                        steps=6, seed=2, lanes="forward", chord_cap=2.0)
    assert len(grammar_violations(out)) == 0
    assert not over_cap(out.reshape(-1, K)[:700], 2).any()
    args = (model, mel, 2.5, chart.timing_points, metas[0].cell_offset, 700)
    plain = generate_song(*args, steps=6, seed=2, lanes="forward")   # Normal: above 2.0
    assert np.array_equal(generate_song(*args, steps=6, seed=2, lanes="forward",
                                        chord_cap=2.0), plain)


def test_untangle_jacks_takes_chord_taps_out_of_fast_jacks() -> None:
    from src.data.tokenizer import HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, untangle_jacks
    song = np.full((80, K), EMPTY, dtype=np.int64)
    song[0, 0] = TAP                                    # a note, then a chord 1/6 beat later
    song[2, [0, 1]] = TAP                               # in its lane: the chord's tap goes
    song[[10, 12], 2] = TAP                             # two single notes: they stay
    song[20, [2, 3]] = TAP                              # a chord, then a note in its lane:
    song[22, 3] = TAP                                   # the chord's tap goes
    song[30, [1, 2]] = TAP                              # 1/4 beat later: not that fast
    song[33, 1] = TAP
    song[40, 0], song[41, 0], song[42, 0] = HOLD_START, HOLD_BODY, HOLD_END
    song[40, 1] = TAP                                   # a long note starting in a chord stays
    song[44, 0] = TAP
    times = np.arange(80) * 60000.0 / 180 / 12
    before = STATS["untangled"]
    out = song.copy()
    assert untangle_jacks(out, 80, times) == 2 and STATS["untangled"] == before + 2
    assert list(out[2]) == [EMPTY, TAP, EMPTY, EMPTY] and list(out[20]) == [EMPTY, EMPTY, TAP, EMPTY]
    changed = np.argwhere(out != song)
    assert sorted(map(tuple, changed.tolist())) == [(2, 0), (20, 3)]
    slow = song.copy()                                  # the limit is a time (56 ms): at 60
    assert untangle_jacks(slow, 80, times * 3) == 0     # BPM 1/6 beat is 167 ms, slow enough
    assert np.array_equal(slow, song)
    wide = song.copy()                                  # within 1/4 beat the chord at 30 too
    assert untangle_jacks(wide, 80, times, max_beats=0.25) == 3
    assert list(wide[30]) == [EMPTY, EMPTY, TAP, EMPTY]

    before = STATS["untangle_moved"]                    # move: to the free lane whose nearest
    moved = song.copy()                                 # note is furthest: 2 -> lane 3 (500
    assert untangle_jacks(moved, 80, times, move=True) == 2   # ms), 20 -> lane 0 (556 ms)
    assert STATS["untangle_moved"] == before + 2
    assert list(moved[2]) == [EMPTY, TAP, EMPTY, TAP] and list(moved[20]) == [TAP, EMPTY, TAP, EMPTY]
    assert np.isin(moved, (TAP, HOLD_START)).sum() == np.isin(song, (TAP, HOLD_START)).sum()
    boxed = np.full((80, K), EMPTY, dtype=np.int64)     # no lane free of a jack: out
    boxed[60, [0, 1]] = TAP
    boxed[61, 1] = TAP
    boxed[59, 2] = TAP                                  # lane 2 a row before, lane 3 two after
    boxed[62, 3] = TAP
    out = boxed.copy()
    assert untangle_jacks(out, 80, times, move=True) == 1 and STATS["untangle_moved"] == before + 2
    assert list(out[60]) == [TAP, EMPTY, EMPTY, EMPTY]
    kept = boxed.copy()                                 # keep: with no lane free it stays
    assert untangle_jacks(kept, 80, times, move=True, keep=True) == 0
    assert np.array_equal(kept, boxed)
    assert len(grammar_violations(moved)) == 0


def test_align_alike_gives_a_bar_the_rhythm_of_the_bars_that_sound_like_it() -> None:
    """Bars 0, 4 and 8 sound alike; 0 and 4 share a rhythm, 8 has its own: bar 8 takes theirs
    (the nearest of the most alike first), lanes chosen again; the bars sharing a rhythm stay.
    The model's score decides (bias), keep_notes leaves out sources with fewer notes."""
    from src.data.tokenizer import BAR
    from src.models.sampler import STATS, align_alike
    rng = np.random.default_rng(3)

    def bar(rows):
        return [(int(r), int(rng.integers(K))) for r in rows]
    bars = [bar(sorted(rng.choice(np.arange(0, BAR, 3), 4, replace=False))) for _ in range(12)]
    bars[0], bars[4], bars[8] = bar([0, 12, 24, 36]), bar([0, 12, 24, 36]), bar([0, 6, 18, 30])
    song = _taps_song(bars, 3 * L)                      # 12 bars, then EMPTY, then PAD
    sims = np.eye(12)
    for i, j in ((0, 4), (0, 8), (4, 8)):
        sims[i, j] = sims[j, i] = 0.9
    uniform = Fixed(torch.zeros(1, L, K, N_CLASSES))
    frames = torch.zeros(len(song) * 4, 80)

    def run(x, bias, **kw):
        return align_alike(uniform, x, frames, 3.0, lambda row0: 400.0, 12 * BAR, sims,
                           bias=bias, rng=np.random.default_rng(0), **kw)
    before = STATS["aligned_bars"]
    out = song.copy()
    assert run(out, 0.0) == 1 and STATS["aligned_bars"] == before + 1
    onsets = np.isin(out, (TAP, 2)).any(axis=1)
    assert np.array_equal(onsets[8 * BAR:9 * BAR], onsets[4 * BAR:5 * BAR])
    assert np.array_equal(out[:8 * BAR], song[:8 * BAR])
    assert np.array_equal(out[9 * BAR:], song[9 * BAR:])
    assert len(grammar_violations(out.reshape(-1, L, K))) == 0
    assert run(song.copy(), -1.0) == 0                  # must score as well
    denser = song.copy()                                # bar 8 a note more than 0 and 4 (the
    denser[8 * BAR + 42, 0] = TAP                       # uniform model likes its fifth row)
    assert run(denser.copy(), 5.0) == 1
    assert run(denser.copy(), 5.0, keep_notes=True) == 0


def test_strong_chords_moves_a_chord_tap_onto_the_stronger_onset() -> None:
    """In beat 0 a chord on a weak onset gives a tap to the single note on the strong one, in
    a free lane with no note near; the notes stay as many; not when the onsets are close
    (delta) or every free lane there has a note within 1/4 beat; long note starts stay."""
    from src.data.tokenizer import HOLD_BODY, HOLD_END, HOLD_START
    from src.models.sampler import STATS, strong_chords
    n = 240
    song = np.full((n + L, K), PAD, dtype=np.int64)
    song[:n] = EMPTY
    for r in range(24, n, 6):                           # single notes, lanes in turn
        song[r, (r // 6) % K] = TAP
    song[0, 3] = TAP                                    # beat 0: a single note, strong onset
    song[6, [0, 1]] = TAP                               # a chord, weak onset
    strength = np.ones(n)
    strength[0], strength[6] = 6.0, 0.0
    times = np.arange(n) * 60000.0 / 180 / 12
    before = STATS["strong_moved"]
    out = song.copy()
    assert strong_chords(out, n, strength, times, 0, delta=1.0) == 1
    assert STATS["strong_moved"] == before + 1
    assert (out[0] == TAP).sum() == 2 and (out[6] == TAP).sum() == 1
    assert np.isin(out, (TAP, HOLD_START)).sum() == np.isin(song, (TAP, HOLD_START)).sum()
    assert np.array_equal(out[7:], song[7:])
    assert strong_chords(song.copy(), n, strength, times, 0, delta=50.0) == 0
    boxed = song.copy()                                 # lanes 0-2 taken 2 rows after the
    boxed[2, [0, 1, 2]] = TAP                           # strong onset (56 ms), as strong
    strength[2] = 6.0
    assert strong_chords(boxed, n, strength, times, 0, delta=1.0) == 0
    held = song.copy()                                  # the chord starts a long note in lane
    held[6, 0], held[7:10, 0], held[10, 0] = HOLD_START, HOLD_BODY, HOLD_END   # 0: the tap
    strength[2] = 1.0                                   # in lane 1 is the one that moves
    out = held.copy()
    assert strong_chords(out, n, strength, times, 0, delta=1.0) == 1
    assert out[6, 0] == HOLD_START and out[6, 1] == EMPTY and (out[0] == TAP).sum() == 2
    assert len(grammar_violations(out[:n])) == 0


def test_untangle_window_by_grade() -> None:
    from src.models.sampler import untangle_window
    assert untangle_window(1.5) == untangle_window(3.9) == 0.25
    assert untangle_window(4.5) == pytest.approx(1 / 6)
    assert untangle_window(5.5) is None and untangle_window(7.0) is None
    assert untangle_window(4.5, wide=True) == 0.25
    assert untangle_window(5.5, wide=True) == pytest.approx(1 / 6)
    assert untangle_window(7.0, wide=True) is None and untangle_window(1.5, wide=True) == 0.25
    assert untangle_window(4.5, insane=True) == 0.25 and untangle_window(5.5, insane=True) is None


def test_hidden_states_feed_the_head() -> None:
    torch.manual_seed(0)
    model = Denoiser(TINY).eval()
    x0, mel, s, b = batch()
    h = model.hidden(x0, mel, s, b)
    assert h.shape == (len(x0), L, TINY.d_model)
    assert torch.allclose(model.head(h).reshape(len(x0), L, K, N_CLASSES), model(x0, mel, s, b))


def test_judge_averages_its_rows_over_the_chart() -> None:
    from src.models.judge import Judge
    torch.manual_seed(0)
    x0, mel, s, b = batch()                           # the last window is PAD from row 300
    judge = Judge(Denoiser(TINY)).eval()
    assert torch.equal(judge(x0, mel, s, b), torch.zeros(len(x0)))   # no opinion at the start
    nn.init.normal_(judge.score.weight)
    rows = judge.rows(x0, mel, s, b)
    assert rows.shape == (len(x0), L)
    logit = judge(x0, mel, s, b)
    assert torch.allclose(logit[0], rows[0].mean(), atol=1e-5)
    assert torch.allclose(logit[-1], rows[-1, :300].mean(), atol=1e-5)  # PAD rows left out
    deaf = Judge(judge.trunk, audio=False).eval()
    deaf.score.load_state_dict(judge.score.state_dict())
    assert torch.allclose(deaf(x0, mel, s, b), deaf(x0, torch.randn_like(mel), s, b))
    assert not torch.allclose(judge(x0, mel, s, b), judge(x0, torch.randn_like(mel), s, b))
    logit.sum().backward()                            # trains end to end
    assert judge.score.weight.grad is not None
    assert judge.trunk.blocks[0].ff[0].weight.grad.abs().sum() > 0
