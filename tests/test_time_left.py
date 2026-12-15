"""The time left of a running experience: from its progress bar and its steps' past times."""
from __future__ import annotations

import json

from useml.exp._runtime import write_progress
from useml.monitor._snapshot import estimate_end

STEPS = [{"name": "prepare", "done": True, "seconds": 30},
         {"name": "train", "done": False, "seconds": 600},
         {"name": "evaluate", "done": False, "seconds": 120}]


def test_the_bar_speed_gives_the_step_end_and_the_next_steps_add_their_past_time():
    # 100 of 400 batches in 50 s since the bar started at 0: 300 left at 2 per second
    state = {"step": "train", "step_started": 900.0, "step_progress": [100, 400, "batch"],
             "step_progress_since": [950.0, 0]}
    ends = estimate_end(state, STEPS, now=1000.0)
    assert ends == {"at": 1000.0 + 150 + 120, "step_at": 1150.0, "sure": True}


def test_without_a_bar_the_step_takes_its_past_time():
    state = {"step": "train", "step_started": 900.0}
    assert estimate_end(state, STEPS, now=1000.0)["step_at"] == 900.0 + 600


def test_a_step_never_run_makes_the_end_a_lower_bound():
    steps = [*STEPS[:2], {"name": "evaluate", "done": False, "seconds": None}]
    state = {"step": "train", "step_progress": [100, 400, ""], "step_progress_since": [950.0, 0]}
    ends = estimate_end(state, steps, now=1000.0)
    assert ends["sure"] is False and ends["at"] == 1150.0


def test_no_clue_no_estimate():
    young = {"step": "train", "step_progress": [3, 400, ""], "step_progress_since": [995.0, 0]}
    assert estimate_end(young, [{"name": "train", "done": False, "seconds": None}], now=1000.0) is None
    assert estimate_end({"step": None}, STEPS, now=1000.0) is None


def test_a_bar_that_starts_again_counts_from_its_new_start(tmp_path):
    write_progress(tmp_path, 5, 100, "epoch")
    first = json.loads((tmp_path / "state.json").read_text())["step_progress_since"]
    write_progress(tmp_path, 50, 100, "epoch")
    assert json.loads((tmp_path / "state.json").read_text())["step_progress_since"] == first
    write_progress(tmp_path, 2, 100, "epoch")                   # went back: a new bar
    since = json.loads((tmp_path / "state.json").read_text())["step_progress_since"]
    assert since[1] == 2 and since[0] >= first[0]
    write_progress(tmp_path, 3, 10, "eval")                     # another bar
    assert json.loads((tmp_path / "state.json").read_text())["step_progress_since"][1] == 3


def test_a_step_longer_than_last_time_gives_no_estimate():
    # 53 % of a bar that started again 5 s ago, and the step already ran longer than its
    # 600 s of last time: "should end any moment" would be wrong.
    state = {"step": "train", "step_started": 0.0, "step_progress": [53, 100, "epoch 4"],
             "step_progress_since": [995.0, 50]}
    assert estimate_end(state, STEPS, now=1000.0) is None
