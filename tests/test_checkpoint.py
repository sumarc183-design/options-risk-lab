import json

from options_lab.checkpoint import resumable_map


def test_saved_results_are_read_back_and_only_the_rest_computed(tmp_path):
    keys = ["a", "b", "c"]
    assert resumable_map(abs, [-1, -2, -3], keys, tmp_path, workers=2, log=lambda m: None) == [
        1,
        2,
        3,
    ]
    (tmp_path / "b.json").write_text(json.dumps(99))  # stands for a result kept from a past run
    (tmp_path / "c.json").unlink()  # stands for a run stopped before c
    assert resumable_map(abs, [-1, -2, -3], keys, tmp_path, workers=2, log=lambda m: None) == [
        1,
        99,
        3,
    ]
    assert not list(tmp_path.glob("*.tmp"))
