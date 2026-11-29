"""scripts/regress.py: which rows a candidate is flagged on."""

from scripts.regress import flags


def test_a_candidate_further_from_the_human_value_is_flagged():
    assert flags(["move_stair", 0.21, 0.16, 0.10, 0.20, 0.165]) == ["worse", "better", ""]
    assert flags(["fast: jacks / 1,000", 60.0, 80.0, 95.0, 83.0]) == ["worse", ""]   # a tenth
    assert flags(["sr_error", None, 0.25, 0.40, 0.20]) == ["worse", "better"]         # lower
    assert flags(["f1@50", None, 0.38, 0.30, 0.385]) == ["worse", ""]                 # higher
    assert flags(["songs", 240, 240, 240]) == [""]
