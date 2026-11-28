import re
from pathlib import Path

from scripts import generate_system

SYSTEM = Path(__file__).resolve().parents[1] / "scripts" / "system.sh"


def shell_vars(text: str) -> dict[str, list[str]]:
    """NAME="..." assignments of a shell script (backslash continuations joined), as words;
    NAME=${NAME:-...} gives the default."""
    text = text.replace("\\\n", " ")
    out = {}
    for m in re.finditer(r'^([A-Z]+)="([^"]*)"', text, re.M):
        out[m.group(1)] = m.group(2).split()
    for m in re.finditer(r"^([A-Z]+)=\$\{\1:-(.*)\}$", text, re.M):
        out.setdefault(m.group(1), m.group(2).split())
    return out


def test_the_flags_are_the_system_scripts():
    v = shell_vars(SYSTEM.read_text())
    draw = [w for w in v["DRAW"] if w not in ("--sample-seed", "$SEED", "--select-judge", "$JUDGE")]
    assert draw == generate_system.DRAW
    passes = [w for name in ("RESTS", "REUSE", "HOLDS", "CHORDS", "JACKS", "MIRROR", "LAST", "DENSE")
              for w in v[name]]
    i = passes.index("--hold-share")
    assert passes[i + 1] == "oracle"                    # the sampled chart's share in its place
    assert passes[:i] + passes[i + 2:] == generate_system.PASSES
    ev = v["EV"]
    base = ev[ev.index("--lane-guidance"):ev.index("--stats")]
    assert base == generate_system.BASE and ev[ev.index("--stats") + 1] == "oracle"


def test_the_options_are_evaluates():
    d, p = generate_system.system_options(Path("x.pt"), Path("judge"), 0)
    assert d.select_k == 4 and d.schedule == "cosine" and d.hold_bias == 0.2 and d.lane_temp == 1
    assert d.rest is None and d.mirror_bars is False                 # no passes in the draw
    assert p.rest == 1 and p.mirror_bars and p.snap_releases == 2 and p.dense_taps == 0.2
    assert p.hold_share is None and p.stats == "sample"


OSU = """osu file format v14

[General]
AudioFilename: Audio.MP3

[Metadata]
Title:T
Artist:A

[TimingPoints]
0,500,4,2,0,100,1,0
"""


def test_zip_names_in_shift_jis_come_back():
    import zipfile
    info = zipfile.ZipInfo("稲.mp3".encode("cp932").decode("cp437"))   # as zipfile reads it
    info.flag_bits = 0
    assert generate_system.member_name(info) == "稲.mp3"
    flagged = zipfile.ZipInfo("稲.mp3")
    flagged.flag_bits = 0x800
    assert generate_system.member_name(flagged) == "稲.mp3"


def test_from_osz_finds_the_audio_whatever_its_case(tmp_path):
    import zipfile
    osz = tmp_path / "set.osz"
    with zipfile.ZipFile(osz, "w") as zf:
        zf.writestr("song [x].osu", OSU)
        zf.writestr("audio.mp3", b"not really audio")
        zf.writestr("../outside.txt", b"stays out")
    into = tmp_path / "into"
    into.mkdir()
    audio, osu, meta = generate_system.from_osz(osz, into)
    assert audio.name == "audio.mp3" and osu.name == "song [x].osu" and meta["Title"] == "T"
    assert not (tmp_path / "outside.txt").exists()
    assert generate_system.find_audio_file(into, "") == into / "audio.mp3"   # the only one


def test_long_notes_are_capped_by_default():
    a = generate_system.parse_args(["--osz", "x.osz"])
    assert a.hold_down and not generate_system.parse_args(["--osz", "x.osz", "--no-hold-down"]).hold_down


def test_the_timing_options_are_checked(tmp_path):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"")
    for argv in (["--audio", str(song), "--bpm", "174"],                    # no offset
                 ["--audio", str(song), "--offset", "120"],                 # no bpm
                 ["--audio", str(song), "--bpm", "0", "--offset", "0"],
                 ["--audio", str(song), "--bpm", "174", "--offset", "0", "--timing", str(song)],
                 ["--osz", str(song), "--bpm", "174", "--offset", "0"],
                 []):
        assert generate_system.main(argv) == 2, argv


def test_the_quiet_end_gets_no_notes():
    import numpy as np
    from src.data.audio import SAMPLE_RATE
    from src.data.chart_parser import Note
    rng = np.random.default_rng(0)
    loud = rng.normal(0, 0.3, 20 * SAMPLE_RATE)                  # 20 s of noise, 10 s near silence
    samples = np.concatenate([loud, rng.normal(0, 1e-5, 10 * SAMPLE_RATE)]).astype(np.float32)
    tps = [(0.0, 500.0)]                                          # 120 BPM: 2 s bars
    lo, hi = generate_system.quiet_span(samples, tps)
    assert lo == 0.0 and 19_000 <= hi <= 22_000, (lo, hi)
    notes = [Note(t, 0) for t in (0, 10_000, 19_500, 25_000)]
    assert [n.time_ms for n in generate_system.keep_span(notes, lo, hi)] == [0, 10_000, 19_500]
    lo, hi = generate_system.quiet_span(samples, tps, quiet=50)  # everything loud enough
    assert hi >= 30_000


def test_trim_lines_leaves_the_rest_of_the_osu_as_it_was():
    from scripts.trim_quiet import trim_lines
    text = ("[General]\nAudioFilename: audio.mp3\n\n[TimingPoints]\n0,500,4,1,0,100,1,0\n\n"
            "[HitObjects]\n64,192,1000,1,0,0:0:0:0:\n192,192,25000,128,0,25500:0:0:0:0:\n"
            "448,192,30000,1,0,0:0:0:0:\n")
    out, kept, cut = trim_lines(text, 0, 21_000)
    assert (kept, cut) == (1, 2)
    assert out.startswith("[General]\nAudioFilename: audio.mp3\n\n[TimingPoints]\n0,500,4,1,0,100,1,0")
    assert "1000,1,0" in out and "25000" not in out and "30000" not in out


def test_a_tempo_change_is_named():
    import numpy as np
    from src.data.audio import SAMPLE_RATE
    def clicks(bpm, seconds):
        x = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
        for t in np.arange(0, seconds, 60.0 / bpm):
            i = int(t * SAMPLE_RATE)
            x[i:i + 200] += np.hanning(200).astype(np.float32)
        return x
    samples = np.concatenate([clicks(120, 60), clicks(97, 60)])
    parts = generate_system.tempo_misfits(samples, 120.0)
    assert parts and all(lo >= 30 for lo, _, _ in parts), parts   # only the second minute


def test_the_quiet_bars_of_a_part_in_another_tempo_get_no_notes():
    import numpy as np
    from src.data.audio import SAMPLE_RATE
    from src.data.chart_parser import Note
    rng = np.random.default_rng(0)
    samples = np.concatenate([rng.normal(0, 0.01, 20 * SAMPLE_RATE),     # a quiet intro
                              rng.normal(0, 0.3, 40 * SAMPLE_RATE)]).astype(np.float32)
    tps = [(0.0, 500.0)]                                                 # 2 s bars
    spans = generate_system.misfit_quiet(samples, tps, [(0.0, 30.0, 97.0)])
    assert spans and spans[0][0] == 0.0 and spans[-1][1] <= 20_000, spans  # not the loud bars
    assert generate_system.misfit_quiet(samples, tps, []) == []
    notes = [Note(t, 0) for t in (1_000, 15_000, 21_000, 40_000)]
    assert [n.time_ms for n in generate_system.drop_spans(notes, spans)] == [21_000, 40_000]
