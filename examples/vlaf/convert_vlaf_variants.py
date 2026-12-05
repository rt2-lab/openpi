"""Build the phase-1 dataset variants D0, D1 and D2 from VLAF recorder episodes.

Each variant is its own LeRobot dataset (local/vlaf_d0, local/vlaf_d1, local/vlaf_d2), with its
own vlaf_manifest.json. Selection, image handling, prompts and the held-out split come from
convert_vlaf_data_to_lerobot.py (not modified), so all three use the same episodes and the same
held-out set. Only the frames and the per-frame prompt differ:

  d0  full episode: hands-off ends trimmed, every 2nd frame. Same frames as the base converter.
  d1  drawing only: frames where the nib is attached to the surface. Each continuous attached
      stretch becomes its own LeRobot episode (an episode that lifts mid-drawing gives two).
  d2  full episode (the same frames as d0) with a prompt per phase:
        free before an attach                -> APPROACH_PROMPT
        attached                             -> the episode's prompt (as in d0)
        lifting, or free after the last attach -> LIFT_PROMPT

Selection for every variant: outcome success, recorded duration >= min_duration_s, the quality
verdict is not required (the hands_off checks concern F/T tare, which phase 1 does not use).

Usage:
  python examples/vlaf/convert_vlaf_variants.py --variant d0 --dry-run
  python examples/vlaf/convert_vlaf_variants.py --variant d1
"""

import gc
import json
import pathlib
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import convert_vlaf_data_to_lerobot as conv  # noqa: E402

APPROACH_PROMPT = "move the marker to the curved surface"
LIFT_PROMPT = "lift the marker off the surface and move away"
VARIANTS = ("d0", "d1", "d2")


def duration_s(meta: dict) -> float:
    return (meta.get("stop_ns", 0) - meta.get("start_ns", 0)) / 1e9


def phases(f: h5py.File) -> np.ndarray:
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["phase"][:]])


def attached_runs(attached: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    """Row indices of each continuous stretch of attached (and finite) rows."""
    idx = np.flatnonzero(attached & valid)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    return np.split(idx, breaks)


def phase_prompts(ph: np.ndarray, rows: np.ndarray, draw_prompt: str) -> list[str]:
    """d2 prompt for each row (see module docstring)."""
    attached = np.char.startswith(ph, "attached")
    lifting = np.char.startswith(ph, "lifting")
    att_idx = np.flatnonzero(attached)
    last_att = att_idx[-1] if len(att_idx) else -1
    out = []
    for r in rows:
        if attached[r]:
            out.append(draw_prompt)
        elif lifting[r] or r > last_att:
            out.append(LIFT_PROMPT)
        else:  # free before the first attach, or between a lift and the next attach
            out.append(APPROACH_PROMPT)
    return out


def episode_pieces(f: h5py.File, variant: str, draw_prompt: str, downsample: int, min_frames: int):
    """[(rows, states, actions, prompts)] for one episode: one piece for d0/d2, one per attached
    stretch for d1."""
    if variant in ("d0", "d2"):
        rows, states, actions = conv.episode_frames(f, downsample, trim=True)
        if len(rows) < min_frames:
            return []
        prompts = [draw_prompt] * len(rows) if variant == "d0" else phase_prompts(phases(f), rows, draw_prompt)
        return [(rows, states, actions, prompts)]
    state = np.asarray(f["robot_current_pose"][:], dtype=np.float32)
    action = np.asarray(f["robot_desired_pose"][:], dtype=np.float32)
    valid = np.isfinite(state).all(axis=1) & np.isfinite(action).all(axis=1)
    pieces = []
    for run in attached_runs(np.char.startswith(phases(f), "attached"), valid):
        rows = run[::downsample]
        if len(rows) >= min_frames:
            pieces.append((rows, state[rows], action[rows], [draw_prompt] * len(rows)))
    return pieces


def main(
    variant: str,
    root: str = "~/.vlaf/episodes",
    repo_name: str | None = None,
    min_duration_s: float = 20.0,
    min_frames: int = 16,
    fps: int = 15,
    downsample: int = 2,
    image_size: tuple[int, int] = (224, 224),
    holdout_fraction: float = 0.1,
    general_fraction: float = 0.25,
    seed: int = 0,
    dry_run: bool = False,
    num_workers: int = 4,
    image_writer_threads: int = 10,
):
    """
    Args:
        variant: d0 (full episode), d1 (drawing only) or d2 (full episode, prompt per phase).
        root: Directory with the recorder's ep*/ folders.
        repo_name: LeRobot repo id; default local/vlaf_<variant>.
        min_duration_s: Skip episodes recorded for less than this.
        min_frames: Skip pieces shorter than this after downsampling (16 = one action chunk).
        fps, downsample, image_size, holdout_fraction, general_fraction, seed: as in
            convert_vlaf_data_to_lerobot.py, with the same defaults.
        dry_run: Print the selection and write nothing.
    """
    assert variant in VARIANTS, f"variant must be one of {VARIANTS}"
    repo_name = repo_name or f"local/vlaf_{variant}"
    episodes = conv.find_episodes(root)
    assert episodes, f"No ep*/episode.h5 under {root}"

    train, holdout, skipped = [], [], {}
    for ep in episodes:
        reason = conv.select(ep.meta, include_outcomes=("success",), require_quality_ok=False)
        if reason is None and duration_s(ep.meta) < min_duration_s:
            reason = f"duration {duration_s(ep.meta):.1f} s < {min_duration_s:g} s"
        if reason:
            skipped[ep.name] = reason
        elif conv.is_holdout(ep.name, holdout_fraction, seed):
            holdout.append(ep)
        else:
            train.append(ep)
    print(f"[{variant}] {len(episodes)} episodes: {len(train)} train, {len(holdout)} held out, {len(skipped)} skipped")
    for name, reason in skipped.items():
        print(f"  skip {name}: {reason}")
    print(f"  held out: {[ep.name for ep in holdout]}")

    plan = []
    for ep in train:
        prompt = conv.pick_prompt(ep.meta, ep.name, general_fraction, None, seed)
        with h5py.File(ep.path / "episode.h5", "r") as f:
            pieces = episode_pieces(f, variant, prompt, downsample, min_frames)
        if not pieces:
            skipped[ep.name] = "too short after trimming"
            continue
        plan.append((ep, prompt, [(p[0], p[1], p[2], p[3]) for p in pieces]))
    n_frames = sum(len(p[0]) for _, _, pieces in plan for p in pieces)
    n_pieces = sum(len(pieces) for _, _, pieces in plan)
    print(f"  {len(plan)} recorder episodes -> {n_pieces} LeRobot episodes, {n_frames} frames "
          f"({n_frames / fps / 60:.1f} min at {fps} Hz)")
    if variant == "d2":
        counts: dict[str, int] = {}
        for _, _, pieces in plan:
            for p in pieces:
                for t in p[3]:
                    counts[t] = counts.get(t, 0) + 1
        for t, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  prompt '{t}': {n} frames")
    if dry_run:
        return

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    output_path = HF_LEROBOT_HOME / repo_name
    if output_path.exists():
        shutil.rmtree(output_path)
    image = {"dtype": "image", "shape": (image_size[1], image_size[0], 3), "names": ["height", "width", "channel"]}
    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type="xarm6",
        fps=fps,
        features={
            "mount_image": image,
            "gripper_image": image,
            "state": {"dtype": "float32", "shape": (conv.POSE_DIM,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (conv.POSE_DIM,), "names": ["actions"]},
        },
        image_writer_threads=image_writer_threads,
        image_writer_processes=0,
    )

    pool = ThreadPoolExecutor(max_workers=num_workers)
    manifest = {"variant": variant, "root": str(root), "fps": fps, "downsample": downsample, "seed": seed,
                "min_duration_s": min_duration_s, "require_quality_ok": False,
                "approach_prompt": APPROACH_PROMPT if variant == "d2" else None,
                "lift_prompt": LIFT_PROMPT if variant == "d2" else None,
                "train": {}, "holdout": {}, "skipped": skipped}
    lerobot_index = 0
    for i, (ep, prompt, pieces) in enumerate(plan):
        entry = {"prompt": prompt, "task": ep.meta.get("task"), "type": ep.meta.get("episode_type"),
                 "arrangement": ep.meta.get("arrangement"), "pieces": []}
        with h5py.File(ep.path / "episode.h5", "r") as f:
            for rows, states, actions, prompts in pieces:
                print(f"[{variant} {i + 1}/{len(plan)}] {ep.name} rows {rows[0]}-{rows[-1]}: {len(rows)} frames")
                wrist = [bytes(f["gripper_image_rgb_compressed"][r]) for r in rows]
                scene = [bytes(f["mount_image_rgb_compressed"][r]) for r in rows]
                wrist = list(pool.map(lambda b: conv.decode(b, image_size), wrist))
                scene = list(pool.map(lambda b: conv.decode(b, image_size), scene))
                for j in range(len(rows)):
                    dataset.add_frame({"mount_image": scene[j], "gripper_image": wrist[j], "state": states[j],
                                       "actions": actions[j], "task": prompts[j]})
                dataset.save_episode()
                dataset.hf_dataset = dataset.create_hf_dataset()
                del wrist, scene
                gc.collect()
                entry["pieces"].append({"lerobot_episode": lerobot_index, "first_row": int(rows[0]),
                                        "last_row": int(rows[-1]), "frames": len(rows)})
                lerobot_index += 1
        entry["frames"] = sum(p["frames"] for p in entry["pieces"])
        manifest["train"][ep.name] = entry
    pool.shutdown()
    for ep in holdout:
        manifest["holdout"][ep.name] = {"path": str(ep.path), "prompt": str(ep.meta.get("instruction", "")),
                                        "task": ep.meta.get("task"), "arrangement": ep.meta.get("arrangement")}
    (output_path / "vlaf_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[{variant}] saved {output_path}: {len(manifest['train'])} recorder episodes, {lerobot_index} LeRobot episodes")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
