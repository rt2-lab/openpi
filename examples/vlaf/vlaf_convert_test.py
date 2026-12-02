"""Tests for the VLAF converter's selection, prompts, trimming and the offline error metric.
No lerobot, no model:  python -m pytest examples/vlaf/vlaf_convert_test.py"""

import json
import pathlib
import sys

import cv2
import h5py
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import convert_vlaf_data_to_lerobot as conv  # noqa: E402
import eval_offline  # noqa: E402

GOOD = {"outcome": "success", "instruction": "trace the straight groove from left to right",
        "instruction_general": "move along the straight groove", "arrangement": "A1", "episode_type": "full_trace",
        "quality": {"verdict": "ok", "failed": []}}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"outcome": "fail"}, "outcome fail"),
    ({"outcome": "unlabeled"}, "outcome unlabeled"),
    ({"instruction": " "}, "no instruction"),
    ({"quality": {"verdict": "check", "failed": ["speed_cap", "ft_drift"]}}, "quality speed_cap,ft_drift"),
    ({"quality": None}, "quality missing"),
    ({"arrangement": "A6"}, "arrangement A6 excluded"),
    ({"episode_type": "free_space"}, "type free_space excluded"),
])
def test_select(change, reason):
    assert conv.select({**GOOD, **change}, exclude_arrangements=("A6",), exclude_types=("free_space",)) == reason


def test_select_only_and_relaxed():
    assert conv.select(GOOD, only_arrangements=("A2",)) == "arrangement A1 not selected"
    bad = {**GOOD, "outcome": "fail", "quality": {"verdict": "check", "failed": ["x"]}}
    assert conv.select(bad, include_outcomes=("success", "fail"), require_quality_ok=False) is None


def test_prompt_is_deterministic_and_mixes():
    para = {GOOD["instruction"]: ["follow the straight channel left to right"]}
    prompts = [conv.pick_prompt(GOOD, f"ep{n:06d}", 0.5, para) for n in range(200)]
    assert prompts == [conv.pick_prompt(GOOD, f"ep{n:06d}", 0.5, para) for n in range(200)]
    assert set(prompts) == {GOOD["instruction"], GOOD["instruction_general"], *para[GOOD["instruction"]]}
    assert conv.pick_prompt(GOOD, "ep000001") == GOOD["instruction"]


def test_holdout_is_stable_and_sized():
    held = [n for n in range(1000) if conv.is_holdout(f"ep{n:06d}", 0.1, 0)]
    assert 60 < len(held) < 140
    assert held == [n for n in range(1000) if conv.is_holdout(f"ep{n:06d}", 0.1, 0)]
    assert not conv.is_holdout("ep000001", 0.0, 0)


def fake_episode(ep_dir: pathlib.Path, meta=GOOD, n=300):
    """30 Hz rows: still 2 s, moving 6 s along x at 3 cm/s, still 2 s; NaN target on the first row."""
    t = np.arange(n) / 30.0
    x = 0.3 + 0.03 * np.clip(t - 2.0, 0, 6.0)
    pose = np.zeros((n, 7))
    pose[:, 0], pose[:, 2], pose[:, 3] = x, 0.1, 1.0
    target = pose.copy()
    target[:, 0] += 0.001
    target[0] = np.nan
    ep_dir.mkdir(parents=True)
    jpeg = h5py.vlen_dtype(np.dtype("uint8"))
    img = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))[1].ravel()
    with h5py.File(ep_dir / "episode.h5", "w") as f:
        f["timestamps"] = t
        f["robot_current_pose"] = pose
        f["robot_desired_pose"] = target
        for key in ("gripper_image_rgb_compressed", "mount_image_rgb_compressed"):
            ds = f.create_dataset(key, (n,), dtype=jpeg)
            for i in range(n):
                ds[i] = img
        f.attrs["meta"] = json.dumps(meta)
    (ep_dir / "meta.json").write_text(json.dumps(meta))
    return t


def test_trim_and_downsample(tmp_path):
    t = fake_episode(tmp_path / "ep000001")
    with h5py.File(tmp_path / "ep000001" / "episode.h5") as f:
        rows, states, actions = conv.episode_frames(f, downsample=2)
        all_rows, _, _ = conv.episode_frames(f, downsample=1, trim=False)
    assert all_rows[0] == 1 and len(all_rows) == 299            # the NaN target row is dropped
    assert 1.6 < t[rows[0]] < 2.0 and 8.0 < t[rows[-1]] < 8.4   # hands-off windows trimmed, 0.3 s kept
    assert np.all(np.diff(rows) == 2)
    assert states.shape == actions.shape == (len(rows), 7) and np.isfinite(actions).all()


def test_find_episodes_and_decode(tmp_path):
    fake_episode(tmp_path / "ep000002")
    fake_episode(tmp_path / "ep000001", {**GOOD, "outcome": "discard"})
    (tmp_path / "ep000003").mkdir()                              # recording in progress: no h5 yet
    eps = conv.find_episodes(tmp_path)
    assert [e.name for e in eps] == ["ep000001", "ep000002"] and eps[0].meta["outcome"] == "discard"
    with h5py.File(eps[1].path / "episode.h5") as f:
        img = conv.decode(bytes(f["mount_image_rgb_compressed"][0]), (224, 224))
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8


def test_pose_errors():
    a = np.array([[0.0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]])
    b = a.copy()
    b[0, 0] = 0.003                                              # 3 mm off
    b[1, 3:] = [0, 0, np.sin(np.radians(5)), -np.cos(np.radians(5))]  # 10 deg about z, opposite sign
    pos, rot = eval_offline.pose_errors(a, b)
    assert pos == pytest.approx([3.0, 0.0]) and rot == pytest.approx([0.0, 10.0])


class FakePolicy:
    def infer(self, obs):
        assert obs["observation/mount_image"].shape == (224, 224, 3) and obs["prompt"]
        chunk = np.repeat(obs["observation/state"][None], 16, axis=0)
        chunk[:, 0] += 0.001
        return {"actions": chunk}


def test_score_episode(tmp_path):
    fake_episode(tmp_path / "ep000001")
    r = eval_offline.score_episode(FakePolicy(), tmp_path / "ep000001", "trace", downsample=2, stride=5)
    assert r["queries"] > 0
    assert r["pos_mm_first"] == pytest.approx(0.0, abs=1e-3)    # holding the target 1 mm ahead is right now
    assert r["pos_mm_chunk"] > 0.5                              # but it stops moving: later steps fall behind
