"""Offline test of a pi05_vlaf checkpoint on recorded VLAF episodes (no robot).

For each frame (same trimming and downsampling as the converter) the policy sees the two
images, the nib pose and the episode's prompt, and predicts a chunk of servo targets. Each
predicted step is compared with the recorded target that many frames later:
  - pos_mm: position error (mm); first = the step that would be executed next, chunk = mean
  - rot_deg: orientation error (deg)
Results per episode and grouped by task / arrangement go to a JSON file.

Episodes: the held-out list in the dataset's vlaf_manifest.json (--manifest), held-out
arrangements (--root with --arrangements), or explicit ep folders (--episodes).

  python examples/vlaf/eval_offline.py --checkpoint checkpoints/pi05_vlaf/run1/20000 \
      --manifest ~/.cache/huggingface/lerobot/local/vlaf/vlaf_manifest.json --out eval_seen.json
  python examples/vlaf/eval_offline.py --checkpoint ... --root ~/.vlaf/episodes \
      --arrangements A6_rot45 --out eval_unseen.json
"""

import json
import pathlib
import sys

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import convert_vlaf_data_to_lerobot as conv  # noqa: E402


def pose_errors(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-step position error (mm) and rotation angle (deg) between (k, 7) pose arrays."""
    pos = 1000 * np.linalg.norm(pred[:, :3] - target[:, :3], axis=1)
    qp = pred[:, 3:7] / np.linalg.norm(pred[:, 3:7], axis=1, keepdims=True)
    qt = target[:, 3:7] / np.linalg.norm(target[:, 3:7], axis=1, keepdims=True)
    dot = np.clip(np.abs(np.sum(qp * qt, axis=1)), 0.0, 1.0)
    return pos, np.degrees(2 * np.arccos(dot))


def score_episode(policy, ep_dir: pathlib.Path, prompt: str, downsample: int, stride: int,
                  image_size=(224, 224)) -> dict:
    with h5py.File(ep_dir / "episode.h5", "r") as f:
        rows, states, actions = conv.episode_frames(f, downsample)
        first_pos, first_rot, chunk_pos, chunk_rot = [], [], [], []
        for j in range(0, len(rows), stride):
            obs = {
                "observation/state": states[j],
                "observation/mount_image": conv.decode(bytes(f["mount_image_rgb_compressed"][rows[j]]), image_size),
                "observation/gripper_image": conv.decode(bytes(f["gripper_image_rgb_compressed"][rows[j]]), image_size),
                "prompt": prompt,
            }
            pred = np.asarray(policy.infer(obs)["actions"])
            k = min(len(pred), len(rows) - j)
            pos, rot = pose_errors(pred[:k], actions[j : j + k])
            first_pos.append(pos[0])
            first_rot.append(rot[0])
            chunk_pos.append(pos.mean())
            chunk_rot.append(rot.mean())
    return {"frames": len(rows), "queries": len(first_pos),
            "pos_mm_first": float(np.mean(first_pos)), "pos_mm_chunk": float(np.mean(chunk_pos)),
            "rot_deg_first": float(np.mean(first_rot)), "rot_deg_chunk": float(np.mean(chunk_rot))}


def summarise(results: dict, key: str) -> dict:
    groups = {}
    for r in results.values():
        groups.setdefault(str(r.get(key)), []).append(r)
    metrics = ("pos_mm_first", "pos_mm_chunk", "rot_deg_first", "rot_deg_chunk")
    return {g: {"episodes": len(rs), **{m: float(np.mean([r[m] for r in rs])) for m in metrics}}
            for g, rs in groups.items()}


def main(
    checkpoint: str,
    config_name: str = "pi05_vlaf",
    manifest: str | None = None,
    root: str | None = None,
    arrangements: tuple[str, ...] = (),
    episodes: tuple[str, ...] = (),
    downsample: int = 2,
    stride: int = 5,
    out: str = "vlaf_eval.json",
):
    """
    Args:
        checkpoint: Checkpoint step directory (e.g. checkpoints/pi05_vlaf/run1/20000).
        manifest: vlaf_manifest.json from the converter: tests its held-out episodes.
        root, arrangements: Test every success episode under root in these arrangements.
        episodes: Explicit ep folders.
        downsample: Must match the converter (2: 30 Hz rows -> 15 Hz).
        stride: Query the policy every Nth frame.
    """
    todo = {}  # name -> (dir, prompt, meta)
    if manifest:
        for name, h in json.loads(pathlib.Path(manifest).expanduser().read_text())["holdout"].items():
            todo[name] = (pathlib.Path(h["path"]), h["prompt"], h)
    if root:
        for ep in conv.find_episodes(root):
            if ep.meta.get("arrangement") in arrangements and ep.meta.get("outcome") == "success":
                todo[ep.name] = (ep.path, ep.meta["instruction"], ep.meta)
    for path in episodes:
        ep_dir = pathlib.Path(path).expanduser()
        meta = json.loads((ep_dir / "meta.json").read_text())
        todo[ep_dir.name] = (ep_dir, meta["instruction"], meta)
    assert todo, "no episodes: pass --manifest, --root with --arrangements, or --episodes"

    from openpi.policies import policy_config
    from openpi.training import config as _config

    policy = policy_config.create_trained_policy(_config.get_config(config_name), checkpoint)
    results = {}
    for i, (name, (ep_dir, prompt, meta)) in enumerate(sorted(todo.items())):
        r = score_episode(policy, ep_dir, prompt, downsample, stride)
        r.update(task=meta.get("task"), arrangement=meta.get("arrangement"), prompt=prompt)
        results[name] = r
        print(f"[{i + 1}/{len(todo)}] {name} {meta.get('task')}: pos {r['pos_mm_first']:.1f} mm "
              f"(chunk {r['pos_mm_chunk']:.1f}), rot {r['rot_deg_first']:.1f} deg")
    report = {"checkpoint": checkpoint, "by_task": summarise(results, "task"),
              "by_arrangement": summarise(results, "arrangement"), "episodes": results}
    pathlib.Path(out).write_text(json.dumps(report, indent=2) + "\n")
    for task, s in report["by_task"].items():
        print(f"{task}: {s['episodes']} episodes, pos {s['pos_mm_first']:.1f} mm, rot {s['rot_deg_first']:.1f} deg")
    print(f"wrote {out}")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
