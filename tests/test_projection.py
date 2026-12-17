from dataclasses import asdict

import numpy as np
import pytest

from options_lab.projection import project, repair_day, run, verify
from options_lab.ssvi import Surface
from options_lab.svi import Smile


def flat(variance):
    return Smile(variance, 0, 0, 0, 0.1), -0.1, 0.1


def test_projection_matches_weighted_average_for_crossed_flat_smiles():
    fixed = project([flat(0.02), flat(0.01)], [0.1, 0.2])
    expected = (0.02 * 100 + 0.01 * 25) / 125
    for smile, _, _ in fixed:
        assert smile.a == pytest.approx(expected)
    assert abs(verify(fixed)[1][1]) < 1e-12
    assert project(fixed, [0.1, 0.2]) == fixed


def test_consistent_slices_unchanged():
    curves = [flat(0.01), flat(0.012), flat(0.014)]
    assert project(curves, [0.1, 0.2, 0.3]) == curves


def test_invalid_projection_is_rejected():
    with pytest.raises(ValueError, match="breach"):
        verify([flat(0.02), flat(0.01)])
    with pytest.raises(ValueError, match="support"):
        project([flat(0.02), (flat(0.01)[0], 0.2, 0.3)], [0.1, 0.2])


def test_failure_switches_entire_day_to_joint_surface():
    t = [30 / 365, 60 / 365]
    surface = Surface(tuple(t), (0.003, 0.005), -0.5, 1.0, 0.4)
    joint = {
        "date": "1",
        "surface": asdict(surface),
        "fits": [{"expiry": str(e), "strikes": 3} for e in (31, 61)],
    }
    raw = [{"date": "1", "expiry": str(e), "strikes": 3} for e in (31, 61)]
    raw[0]["error"] = "failed"
    raw[1]["parameters"] = asdict(flat(0.01)[0])
    k = np.array([-0.02, 0, 0.02])
    rows = [(1, e, e - 1, k, np.full(3, 0.2)) for e in (31, 61)]
    fitted = repair_day(rows, raw, joint)
    assert all(x["fallback"] == "Missing raw SVI fit" for x in fitted)
    assert fitted[1]["parameters"] == asdict(surface.smile(t[1]))


def test_reserved_year_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        run(2020, tmp_path)
