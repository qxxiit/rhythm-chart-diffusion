"""An .osz made by scripts/generate_system.py before --quiet, its notes in the near-silent
lead-in and fade-out left out: the same charts otherwise, so a set already played stays the
same where it was fine.

    python scripts/trim_quiet.py "outputs/day6_1125/DAY6 - Welcome to the Show.osz"
    python scripts/trim_quiet.py SET.osz --quiet 8 --out SET_trimmed.osz

The span is generate_system.quiet_span's (the bars no quieter than the song's p90 bar minus
--quiet, the bars of each .osu's own red lines); a note is kept when its head is inside it.
Every other line of every .osu is kept as it was. Writes --out (default "<stem> (trimmed).osz"
beside the input); the input is not changed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate import red_lines
from scripts.generate_system import QUIET, find_audio_file, from_osz, quiet_span
from src.data.audio import load_osu
from src.data.chart_parser import _kv, _split_sections


def trim_lines(text: str, lo: float, hi: float) -> tuple[str, int, int]:
    """(the .osu text with the hit objects outside [lo, hi) ms left out, kept, left out)."""
    out, kept, cut, section = [], 0, 0, None
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            section = s
        elif section == "[HitObjects]" and s:
            fields = s.split(",")
            if len(fields) > 2 and not lo <= float(fields[2]) < hi:
                cut += 1
                continue
            kept += 1
        out.append(line)
    return "".join(out), kept, cut


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("osz", type=Path)
    ap.add_argument("--quiet", type=float, default=QUIET)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or a.osz.with_name(f"{a.osz.stem} (trimmed).osz")
    if out.resolve() == a.osz.resolve():
        print("--out is the input", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="trim_") as tmp:
        try:
            audio, _, _ = from_osz(a.osz, Path(tmp))
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        samples, _ = load_osu(audio)
        with zipfile.ZipFile(a.osz) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.is_dir():
                    continue
                data = src.read(info)
                if info.filename.lower().endswith(".osu"):
                    osu = Path(tmp) / Path(info.filename).name
                    osu.write_bytes(data)
                    text = data.decode("utf-8-sig", errors="replace")
                    name = _kv(_split_sections(text).get("General", [])).get("AudioFilename", "")
                    if find_audio_file(Path(tmp), name.strip()) is not None:
                        lo, hi = quiet_span(samples, red_lines(osu), a.quiet)
                        text, kept, cut = trim_lines(text, lo, hi)
                        print(f"{Path(info.filename).name}: {kept} notes kept, {cut} left out "
                              f"({max(lo, 0) / 1000:.1f}-{hi / 1000:.1f} s)")
                        data = text.encode("utf-8")
                dst.writestr(info, data)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
