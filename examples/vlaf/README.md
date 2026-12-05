# VLAF phase 1: training pi0.5 on hand-guided drawing episodes

Phase 1 fine-tunes pi0.5 on images + nib pose + language (no force) recorded with the
[`vlaf`](https://github.com/rt2-lab/vlaf) ROS package. Episodes live on the lab PC in
`~/.vlaf/episodes/ep<NNNNNN>/` (`episode.h5` + `meta.json`). Training runs on CHTC.

Run the steps in order. `<netid>` is your CHTC NetID.

## 0. One-time setup (lab PC, this repo on branch `vlaf`)

```bash
cd ~/ros2_ws/src/openpi
git checkout vlaf
GIT_LFS_SKIP_SMUDGE=1 uv sync
# The training image bundles the PaliGemma tokenizer (gitignored, so copy it in):
mkdir -p chtc/assets && cp ~/.cache/openpi/big_vision/paligemma_tokenizer.model chtc/assets/
```

## 1. Build the training dataset

Three variants of the same 48 success episodes (≥ 20 s), with the same 5 held out for testing:

| Variant | Frames | Config |
| --- | --- | --- |
| `d0` | full episode, idle ends trimmed | `pi05_vlaf_d0` |
| `d1` | drawing only (nib on the surface) | `pi05_vlaf_d1` |
| `d2` | full episode, prompt per phase (approach / draw / lift) | `pi05_vlaf_d2` |

```bash
uv run examples/vlaf/convert_vlaf_variants.py --variant d0 --dry-run   # what goes in; writes nothing
uv run examples/vlaf/convert_vlaf_variants.py --variant d0             # -> ~/.cache/huggingface/lerobot/local/vlaf_d0
```

## 2. Upload the dataset to CHTC staging

```bash
./chtc/stage_data.sh <netid> vlaf_d0      # -> /staging/groups/hagenow_group/vlaf_d0_dataset.tar.gz (password + Duo)
```

## 3. Build and push the training image (again after any change to this branch)

```bash
docker build -t openpi_train:vlaf -f chtc/train.Dockerfile .
docker tag openpi_train:vlaf <dockerhub_user>/openpi_train:vlaf
docker push <dockerhub_user>/openpi_train:vlaf
```

## 4. Submit the job (CHTC submit node)

In a clone of this repo on branch `vlaf`, set `variant`, `netid` and `container_image` at the
top of [`chtc/train_vlaf.sub`](../../chtc/train_vlaf.sub), then:

```bash
export WANDB_API_KEY=...
mkdir -p logs
condor_submit chtc/train_vlaf.sub
condor_q                    # status
condor_tail <job_id>        # live log
```

The job computes norm stats, trains 20k steps on one H100/H200 and saves a checkpoint every
5k steps to `/staging/groups/hagenow_group/openpi/vlaf_d0_<cluster>.tar`.

## 5. Pull the checkpoints (lab PC)

```bash
./chtc/pull_checkpoints.sh <netid> pi05_vlaf_d0 vlaf_d0_<cluster>
# -> checkpoints/pi05_vlaf_d0/vlaf_d0_<cluster>/{5000,10000,15000,19999}
```

## 6. Test offline on the held-out episodes

```bash
uv run examples/vlaf/eval_offline.py --config-name pi05_vlaf_d0 \
    --checkpoint checkpoints/pi05_vlaf_d0/vlaf_d0_<cluster>/<step> \
    --manifest ~/.cache/huggingface/lerobot/local/vlaf_d0/vlaf_manifest.json --out eval_d0.json
```

## 7. Serve the policy to the robot

```bash
uv run scripts/serve_policy.py --port 8001 policy:checkpoint \
    --policy.config pi05_vlaf_d0 --policy.dir checkpoints/pi05_vlaf_d0/vlaf_d0_<cluster>/<step>
```

Then use the `vlaf` dashboard: **Policy probe** first (shows what the policy would do, never moves
the arm), then the **VLA executor** (see the `vlaf` README).

## Files

| File | What it does |
| --- | --- |
| [`convert_vlaf_variants.py`](convert_vlaf_variants.py) | Builds `local/vlaf_d0`, `_d1`, `_d2` and their `vlaf_manifest.json` |
| [`convert_vlaf_data_to_lerobot.py`](convert_vlaf_data_to_lerobot.py) | The base converter (`local/vlaf`, config `pi05_vlaf`); its selection, trimming and image code is shared by the variants |
| [`eval_offline.py`](eval_offline.py) | Position (mm) and rotation (deg) error of predicted servo targets on held-out episodes |
| [`make_probe_checkpoint.py`](make_probe_checkpoint.py) | An untrained `pi05_base` checkpoint with placeholder stats, to test the serving pipeline before any training |
| [`vlaf_convert_test.py`](vlaf_convert_test.py) | Converter and metric tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest examples/vlaf` (the variable stops ROS pytest plugins from loading) |
| `LeRobotVLAFDataConfig`, `pi05_vlaf*` in [`config.py`](../../src/openpi/training/config.py) | Scene camera → base slot, wrist → left wrist; delta xyz, absolute quaternion; 16-step chunks (~1 s at 15 Hz) |
| [`chtc/train_vlaf.sub`](../../chtc/train_vlaf.sub) | The CHTC job |

**At inference** the client sends `observation/state` (nib pose `[x, y, z, qx, qy, qz, qw]`),
`observation/mount_image` (scene), `observation/gripper_image` (wrist) and `prompt`, and gets back
16 absolute servo targets, sent with `set_servo_cartesian` in mode 1 as recorded.

The theory behind all of this (pi0.5, flow matching, the openpi data path) is in the `vlaf` repo,
`docs/vla_handbook.md`.
