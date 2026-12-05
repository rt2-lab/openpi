"""A servable pi05_vlaf checkpoint for a pipeline test before any VLAF data exists.

pi05_base weights (downloaded once, linked, not copied) + PLACEHOLDER norm stats for
local/vlaf sized to the xArm workspace. The base model was never trained on this arm, so
its actions are not meaningful: use it only to check that cameras, pose, prompt, the
server, the GPU and latency all work (vlaf policy_probe). Never send its output to the robot.
Once real data exists, replace the stats with compute_norm_stats.py or a trained checkpoint.

  uv run examples/vlaf/make_probe_checkpoint.py            # -> ~/.vlaf/checkpoints/pi05_base_probe
  uv run scripts/serve_policy.py --port 8001 policy:checkpoint \
      --policy.config pi05_vlaf --policy.dir ~/.vlaf/checkpoints/pi05_base_probe
"""

import json
import pathlib

import numpy as np

from openpi.shared import download
from openpi.shared import normalize


def placeholder_stats() -> dict[str, normalize.NormStats]:
    # state: nib pose in link_base; x 0.18..0.50 m, y -0.30..0.25 m, z 0.03..0.30 m, any quaternion
    state_lo = np.array([0.18, -0.30, 0.03, -1, -1, -1, -1], dtype=np.float32)
    state_hi = np.array([0.50, 0.25, 0.30, 1, 1, 1, 1], dtype=np.float32)
    # actions after DeltaActions: xyz offset from the current pose within a 16-step chunk
    # (about 1 s at <= 5 cm/s), quaternion absolute
    act_lo = np.array([-0.05, -0.05, -0.05, -1, -1, -1, -1], dtype=np.float32)
    act_hi = -act_lo

    def stats(lo, hi):
        return normalize.NormStats(mean=(lo + hi) / 2, std=(hi - lo) / 4, q01=lo, q99=hi)

    return {"state": stats(state_lo, state_hi), "actions": stats(act_lo, act_hi)}


def main(out: str = "~/.vlaf/checkpoints/pi05_base_probe", asset_id: str = "local/vlaf"):
    out_dir = pathlib.Path(out).expanduser()
    base = download.maybe_download("gs://openpi-assets/checkpoints/pi05_base")
    out_dir.mkdir(parents=True, exist_ok=True)
    params = out_dir / "params"
    if not params.exists():
        params.symlink_to(pathlib.Path(base) / "params", target_is_directory=True)
    normalize.save(out_dir / "assets" / asset_id, placeholder_stats())
    (out_dir / "PLACEHOLDER_NORM_STATS.txt").write_text(
        "pi05_base + placeholder norm stats: pipeline test only, actions are not meaningful.\n")
    print(json.dumps({"checkpoint": str(out_dir), "params": str(params.resolve()), "asset_id": asset_id}, indent=2))


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
