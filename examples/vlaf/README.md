# VLAF phase 1: pi0.5 on hand-guided fixture traces

Episodes come from the `vlaf` ROS package's `episode_recorder` (dashboard, Episode panel):
`~/.vlaf/episodes/ep<NNNNNN>/episode.h5 + meta.json`. Phase 1 trains on images, nib pose and
language only; F/T is recorded but not used.

| Piece | What it does |
| --- | --- |
| `convert_vlaf_data_to_lerobot.py` | Recorder episodes -> LeRobot dataset `local/vlaf`, 7-D state and action, per-episode prompts, filtered and trimmed, plus `vlaf_manifest.json` |
| `LeRobotVLAFDataConfig` (`src/openpi/training/config.py`) | Maps the dataset onto pi0.5: scene camera -> base, wrist camera -> left wrist; delta xyz, absolute quaternion |
| `pi05_vlaf` (same file) | Full fine-tune from `pi05_base`, 16-step chunks (about 1 s at 15 Hz), 20k steps |
| `eval_offline.py` | Scores a checkpoint on held-out episodes: position (mm) and rotation (deg) error of the predicted servo targets |
| `vlaf_convert_test.py` | Tests for the converter and the error metric (no model, no lerobot) |

## Workflow

```bash
# 1. Check what would go in (labels, quality, arrangements); writes nothing
uv run examples/vlaf/convert_vlaf_data_to_lerobot.py --root ~/.vlaf/episodes --dry-run \
    --exclude-arrangements A6_rot45

# 2. Convert. Held-out arrangements never enter training; 10% of the rest is held out too.
uv run examples/vlaf/convert_vlaf_data_to_lerobot.py --root ~/.vlaf/episodes --repo-name local/vlaf \
    --exclude-arrangements A6_rot45 --paraphrases paraphrases.json

# 3. Stage to CHTC and train (the image must be rebuilt from this branch first:
#    pi05_vlaf only exists in this branch's config.py; see chtc/train.Dockerfile)
./chtc/stage_data.sh <netid> vlaf
condor_submit chtc/train.sub config_name=pi05_vlaf dataset_name=vlaf exp_name=vlaf_run1

# 4. Test offline: seen arrangements (manifest hold-outs), then unseen arrangements
uv run examples/vlaf/eval_offline.py --checkpoint <ckpt>/20000 \
    --manifest ~/.cache/huggingface/lerobot/local/vlaf/vlaf_manifest.json --out eval_seen.json
uv run examples/vlaf/eval_offline.py --checkpoint <ckpt>/20000 \
    --root ~/.vlaf/episodes --arrangements A6_rot45 --out eval_unseen.json

# 5. Serve to the robot
uv run scripts/serve_policy.py policy:checkpoint --policy.config pi05_vlaf --policy.dir <ckpt>/20000
```

**Pilot after the first session:** convert with `--repo-name local/vlaf_pilot --only-arrangements A1 A2`,
then train `pi05_vlaf` with `--data.repo-id local/vlaf_pilot --num-train-steps 3000`.

**Paraphrases** (`--paraphrases`): JSON mapping an instruction to alternatives, e.g.
`{"trace the straight groove from left to right": ["follow the straight channel to the right"]}`.
Keep 2 per task out of this file and use them only in testing.

**At inference** the client sends `observation/state` (7-D nib pose, xyzw quaternion),
`observation/mount_image` (scene), `observation/gripper_image` (wrist), and `prompt`; it gets back
16 absolute servo targets. Send them with `set_servo_cartesian` in mode 1, as recorded.
