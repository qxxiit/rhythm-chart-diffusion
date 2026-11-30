"""Does a model trained with --struct read its reference? Masked CE on validation chunks with
the reference channels as they are, at zero, and with the structure channels at zero too, on
all chunks and on those with a reference (teacher forced: the reference is the human chart's).

    python scripts/ref_check.py --ckpt outputs/ps-v2/best.pt [--batches 40]

Prints a table (and writes --out). Why: run_1151, ps-v2's draw repeats little of its reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import chartstats
from src.data.dataset import ChunkDataset
from src.data.mel import N_MELS, STEM_BANDS
from src.data.structure_input import STRUCT_CH
from src.models.diffusion import diffusion_loss, load_denoiser, pick_device

A = N_MELS + STEM_BANDS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--chart-stats", type=Path, default=Path("data/chart_stats_v2.csv"))
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    model = load_denoiser(a.ckpt, device)
    if model.config.n_mels <= A:
        print(f"{a.ckpt} has no structure channels", file=sys.stderr)
        return 2
    spec = getattr(model, "chart_stats", None)
    stats, null = None, ()
    if spec is not None:
        table = chartstats.read_stats(a.chart_stats)
        stats = {k: chartstats.encode(spec, v) for k, v in table.items()}
        null = (chartstats.null_index(spec),) * len(spec["names"])
    ds = ChunkDataset(a.manifest, a.cache, ("val",), stems=True, struct=True, stats=stats,
                      null_stats=null)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    variants = {"as it is": lambda m: m,
                "reference at zero": lambda m: torch.cat([m[..., :A + STRUCT_CH],
                                                           torch.zeros_like(m[..., A + STRUCT_CH:])], -1),
                "reference and structure at zero": lambda m: torch.cat(
                    [m[..., :A], torch.zeros_like(m[..., A:])], -1)}
    gammas = (0.5, 0.9, 1.0)
    sums = {(v, g, w): [0.0, 0] for v in variants for g in gammas for w in ("all", "ref")}
    for i, batch in enumerate(loader):
        if i >= a.batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        has_ref = batch["mel"][..., -1].amax(dim=1) > 0            # [B]: a reference in the chunk
        for j, g in enumerate(gammas):
            for v, f in variants.items():
                for w, sel in (("all", torch.ones_like(has_ref)), ("ref", has_ref)):
                    if not sel.any():
                        continue
                    gen = torch.Generator().manual_seed(10_000 * i + j)
                    gamma = torch.full((int(sel.sum()),), g, device=device)
                    with torch.no_grad():
                        _, info = diffusion_loss(model, batch["x0"][sel], f(batch["mel"][sel]),
                                                 batch["s"][sel], batch["b"][sel], gamma=gamma,
                                                 generator=gen,
                                                 stats=batch["stats"][sel] if "stats" in batch else None)
                    s = sums[(v, g, w)]
                    s[0] += info["masked_ce"] * int(sel.sum())
                    s[1] += int(sel.sum())
    lines = ["| the audio's extra channels | chunks | masked CE at 0.5 | at 0.9 | at 1.0 |",
             "|---|---|---|---|---|"]
    for w, label in (("all", "all"), ("ref", "with a reference")):
        for v in variants:
            cells = [f"{sums[(v, g, w)][0] / max(sums[(v, g, w)][1], 1):.4f}" for g in gammas]
            lines.append(f"| {v} | {label} ({sums[(v, 0.5, w)][1]}) | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
