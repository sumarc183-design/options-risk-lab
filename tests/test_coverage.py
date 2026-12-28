import pytest

from options_lab.coverage import compare, movement_counts


def test_no_bridge_over_missing_close():
    counts = movement_counts(
        [1, 2, 3, 4, 5, 6], {1: 100, 2: 101, 4: 90, 5: 90.1, 6: 87}, {1, 4, 5, 6}
    )
    assert counts["at_least_1pct"] == {"observed": 2, "retained": 1}
    assert counts["below_1pct"] == {"observed": 1, "retained": 1}


def test_mixed_request_blocked_before_reading_any_files(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        compare([2015, 2018, 2024], tmp_path)
