"""Convert VLAF episodes (vlaf episode_recorder) to a LeRobot dataset for pi05_vlaf.

Each episode is <root>/ep<NNNNNN>/ with episode.h5 + meta.json (schema vlaf_episode_v1).
The h5 uses the collab names, one row per wrist-camera frame (about 30 Hz):
  - timestamps                     (N,)   float64  seconds
  - robot_current_pose             (N, 7) float    [x, y, z, qx, qy, qz, qw]  (m), nib in link_base
  - robot_desired_pose             (N, 7) float    the mode 1 servo target, same layout
  - gripper_image_rgb_compressed   (N,)   JPEG     wrist camera (D405)
  - mount_image_rgb_compressed     (N,)   JPEG     scene camera (ELP)
  - wrench_nib, ft_filtered, phase, fixture, raw/...  (not used in phase 1)
meta.json carries the instruction(s), the label (outcome) and the quality report.

Unlike collab there is no gripper: state and actions are 7-D (pose), and each episode
gets its own prompt. Episodes are filtered (label, quality, arrangement), the 2 s
hands-off windows are trimmed off, and a fraction can be held out for testing.
A manifest (vlaf_manifest.json) next to the dataset lists what went in and why the
rest was skipped; eval_offline.py reads its held-out list.

Usage:
  python examples/vlaf/convert_vlaf_data_to_lerobot.py --root ~/.vlaf/episodes --repo-name local/vlaf
  # pilot on the first session only, keep everything labelled success:
  python examples/vlaf/convert_vlaf_data_to_lerobot.py --root ~/.vlaf/episodes \
      --repo-name local/vlaf_pilot --only-arrangements A1 A2
"""

import dataclasses
import gc
import glob
import json
import os
import pathlib
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import h5py
import numpy as np

POSE_DIM = 7


@dataclasses.dataclass
class Episode:
    name: str
    path: pathlib.Path
    meta: dict


def find_episodes(root) -> list[Episode]:
    """Every ep*/ under root that has an episode.h5; meta from meta.json (else the h5 attrs)."""
    out = []
    for h5 in sorted(glob.glob(os.path.join(os.path.expanduser(str(root)), "ep*", "episode.h5"))):
        ep_dir = pathlib.Path(h5).parent
        meta_path = ep_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        else:
            with h5py.File(h5, "r") as f:
                meta = json.loads(f.attrs.get("meta", "{}"))
        out.append(Episode(ep_dir.name, ep_dir, meta))
    return out


def select(
    meta: dict,
    include_outcomes=("success",),
    require_quality_ok: bool = True,
    exclude_arrangements=(),
    only_arrangements=(),
    exclude_types=(),
) -> str | None:
    """None if the episode goes in, else the reason it is skipped."""
    outcome = meta.get("outcome", "unlabeled")
    if outcome not in include_outcomes:
        return f"outcome {outcome}"
    if not str(meta.get("instruction", "")).strip():
        return "no instruction"
    arrangement = str(meta.get("arrangement", ""))
    if arrangement in exclude_arrangements:
        return f"arrangement {arrangement} excluded"
    if only_arrangements and arrangement not in only_arrangements:
        return f"arrangement {arrangement} not selected"
    if meta.get("episode_type") in exclude_types:
        return f"type {meta.get('episode_type')} excluded"
    if require_quality_ok:
        quality = meta.get("quality") or {}
        if quality.get("verdict") != "ok":
            return "quality " + (",".join(quality.get("failed", [])) or "missing")
    return None


def _rng(seed: int, name: str) -> np.random.Generator:
    digits = "".join(c for c in name if c.isdigit()) or "0"
    return np.random.default_rng([seed, int(digits)])


def is_holdout(name: str, fraction: float, seed: int) -> bool:
    """Deterministic per episode: the same episodes stay held out as the dataset grows."""
    return fraction > 0 and _rng(seed + 1, name).random() < fraction


def pick_prompt(meta: dict, name: str, general_fraction: float = 0.0, paraphrases: dict | None = None,
                seed: int = 0) -> str:
    """The episode's prompt: its specific instruction, or (with probability general_fraction) its
    general one, or one of the paraphrases listed for the chosen instruction."""
    rng = _rng(seed, name)
    prompt = str(meta.get("instruction", "")).strip()
    general = str(meta.get("instruction_general", "")).strip()
    if general and rng.random() < general_fraction:
        prompt = general
    options = [prompt] + list((paraphrases or {}).get(prompt, []))
    return options[int(rng.integers(len(options)))]


def trim_idle(timestamps: np.ndarray, position: np.ndarray, speed: float = 0.002, pad_s: float = 0.3) -> slice:
    """The span from the first to the last frame moving faster than `speed` (m/s), padded by pad_s:
    drops the hands-off windows at both ends so the policy does not learn to wait."""
    if len(timestamps) < 2:
        return slice(0, len(timestamps))
    dt = np.maximum(np.diff(timestamps), 1e-6)
    v = np.linalg.norm(np.diff(position, axis=0), axis=1) / dt
    moving = np.flatnonzero(v > speed)
    if len(moving) == 0:
        return slice(0, 0)
    t0 = timestamps[moving[0]] - pad_s
    t1 = timestamps[moving[-1] + 1] + pad_s
    return slice(int(np.searchsorted(timestamps, t0)), int(np.searchsorted(timestamps, t1, side="right")))


def episode_frames(f: h5py.File, downsample: int = 2, trim: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row indices, states (n, 7), actions (n, 7)) of the frames to use from one open episode.h5:
    rows with a finite pose and servo target, idle ends trimmed, every `downsample`-th row."""
    t = np.asarray(f["timestamps"][:], dtype=np.float64)
    state = np.asarray(f["robot_current_pose"][:], dtype=np.float32)
    action = np.asarray(f["robot_desired_pose"][:], dtype=np.float32)
    ok = np.isfinite(state).all(axis=1) & np.isfinite(action).all(axis=1)
    rows = np.flatnonzero(ok)
    if trim and len(rows):
        span = trim_idle(t[rows], state[rows, :3])
        rows = rows[span]
    rows = rows[::downsample]
    return rows, state[rows], action[rows]


def decode(jpeg: bytes, size: tuple[int, int]) -> np.ndarray:
    """JPEG -> RGB uint8 resized to size (w, h); the same path eval_offline.py uses at test time."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, size)


def main(
    root: str = "~/.vlaf/episodes",
    repo_name: str = "local/vlaf",
    fps: int = 15,
    downsample: int = 2,
    image_size: tuple[int, int] = (224, 224),
    include_outcomes: tuple[str, ...] = ("success",),
    require_quality_ok: bool = True,
    exclude_arrangements: tuple[str, ...] = (),
    only_arrangements: tuple[str, ...] = (),
    exclude_types: tuple[str, ...] = (),
    holdout_fraction: float = 0.1,
    general_fraction: float = 0.25,
    paraphrases: str | None = None,
    trim: bool = True,
    seed: int = 0,
    dry_run: bool = False,
    num_workers: int = 4,
    image_writer_threads: int = 10,
    push_to_hub: bool = False,
):
    """
    Args:
        root: Directory with the recorder's ep*/ folders.
        repo_name: LeRobot repo id; pi05_vlaf reads local/vlaf.
        fps: Frame rate after downsampling (recorder rows are about 30 Hz, so 2 -> 15).
        downsample: Take every Nth row.
        include_outcomes: Labels to train on.
        require_quality_ok: Skip episodes whose quality verdict is not ok.
        exclude_arrangements: Arrangements held out for testing (never trained on).
        only_arrangements: If given, use only these (e.g. a pilot on the first session).
        exclude_types: Episode types to leave out (e.g. free_space).
        holdout_fraction: Fraction of the remaining episodes held out (listed in the manifest).
        general_fraction: Fraction of episodes prompted with their general instruction.
        paraphrases: JSON file {instruction: [paraphrase, ...]}; a random one may replace it.
        trim: Trim the hands-off windows at the start and end.
        dry_run: Print the selection and write nothing.
    """
    paraphrase_map = json.loads(pathlib.Path(paraphrases).read_text()) if paraphrases else {}
    episodes = find_episodes(root)
    assert episodes, f"No ep*/episode.h5 under {root}"

    train, holdout, skipped = [], [], {}
    for ep in episodes:
        reason = select(ep.meta, include_outcomes, require_quality_ok, exclude_arrangements, only_arrangements,
                        exclude_types)
        if reason:
            skipped[ep.name] = reason
        elif is_holdout(ep.name, holdout_fraction, seed):
            holdout.append(ep)
        else:
            train.append(ep)
    print(f"{len(episodes)} episodes: {len(train)} train, {len(holdout)} held out, {len(skipped)} skipped")
    for name, reason in skipped.items():
        print(f"  skip {name}: {reason}")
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
            "state": {"dtype": "float32", "shape": (POSE_DIM,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (POSE_DIM,), "names": ["actions"]},
        },
        image_writer_threads=image_writer_threads,
        image_writer_processes=0,
    )

    pool = ThreadPoolExecutor(max_workers=num_workers)
    manifest = {"root": str(root), "fps": fps, "downsample": downsample, "trim": trim, "seed": seed,
                "train": {}, "holdout": {}, "skipped": skipped}
    for i, ep in enumerate(train):
        prompt = pick_prompt(ep.meta, ep.name, general_fraction, paraphrase_map, seed)
        with h5py.File(ep.path / "episode.h5", "r") as f:
            rows, states, actions = episode_frames(f, downsample, trim)
            if len(rows) < 2:
                skipped[ep.name] = "too short after trimming"
                continue
            print(f"[{i + 1}/{len(train)}] {ep.name}: {len(rows)} frames, '{prompt}'")
            wrist = [bytes(f["gripper_image_rgb_compressed"][r]) for r in rows]
            scene = [bytes(f["mount_image_rgb_compressed"][r]) for r in rows]
        wrist = list(pool.map(lambda b: decode(b, image_size), wrist))
        scene = list(pool.map(lambda b: decode(b, image_size), scene))
        for j in range(len(rows)):
            dataset.add_frame({"mount_image": scene[j], "gripper_image": wrist[j], "state": states[j],
                               "actions": actions[j], "task": prompt})
        dataset.save_episode()
        # as in the collab converter: drop the in-memory copy, or RSS grows each episode
        dataset.hf_dataset = dataset.create_hf_dataset()
        del wrist, scene
        gc.collect()
        manifest["train"][ep.name] = {"prompt": prompt, "frames": len(rows), "task": ep.meta.get("task"),
                                      "type": ep.meta.get("episode_type"),
                                      "arrangement": ep.meta.get("arrangement")}
    pool.shutdown()
    for ep in holdout:
        manifest["holdout"][ep.name] = {"path": str(ep.path), "prompt": str(ep.meta.get("instruction", "")),
                                        "task": ep.meta.get("task"), "arrangement": ep.meta.get("arrangement")}
    for name in exclude_arrangements:
        manifest.setdefault("holdout_arrangements", []).append(name)
    (output_path / "vlaf_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Dataset saved to {output_path} ({len(manifest['train'])} episodes); manifest vlaf_manifest.json")

    if push_to_hub:
        dataset.push_to_hub(tags=["vlaf", "xarm6"], private=True, push_videos=True, license="apache-2.0")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
