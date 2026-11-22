#!/usr/bin/env python3
"""Rebuttal Exp. 2: export the first N trajectories of the calvin_task_d RLDS train split -- exactly the demos the
fine-tuning arms train on (dataset.py slices train[:N] in storage order) -- as calibration-style shards
(action_t, robot_obs_t, robot_obs_tp1, rgb_*_t) so fit_calibrator.py can fit a demonstration-based target map."""
import argparse, json, os
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
tf.config.set_visible_devices([], "GPU")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--rlds", type=Path, default=Path.home() / "vla_thesis/datasets/rlds/calvin_task_d")
a = ap.parse_args()
ver = sorted(p for p in os.listdir(a.rlds) if p[0].isdigit())[-1]
ds = tfds.builder_from_directory(str(a.rlds / ver)).as_dataset(split=f"train[:{a.n}]", shuffle_files=False)
a.out.mkdir(parents=True, exist_ok=True)
total, meta = 0, []
for i, ep in enumerate(tfds.as_numpy(ds)):
    st = list(ep["steps"])
    obs = np.stack([s["observation"]["robot_obs"] for s in st]).astype(np.float32)
    act = np.stack([s["action"] for s in st]).astype(np.float32)
    rs = np.stack([s["observation"]["rgb_static"] for s in st]); rg = np.stack([s["observation"]["rgb_gripper"] for s in st])
    T = len(st) - 1
    np.savez_compressed(a.out / f"calibration_episode_{i:05d}.npz", step=np.arange(T), action_t=act[:T],
                        robot_obs_t=obs[:T], robot_obs_tp1=obs[1:], rgb_static_t=rs[:T], rgb_gripper_t=rg[:T])
    total += T
    meta.append({"start": int(ep["episode_metadata"]["start_frame"]), "end": int(ep["episode_metadata"]["end_frame"]),
                 "task": ep["episode_metadata"]["task"].decode()})
(a.out / "manifest.json").write_text(json.dumps({"kind": "demonstration_transitions_from_rlds", "rlds": str(a.rlds / ver),
    "split": f"train[:{a.n}]", "episodes": len(meta), "transitions": total, "contains_expert_actions": True,
    "episodes_meta": meta}, indent=2) + "\n")
print("episodes", len(meta), "transitions", total, "action range", float(act.min()), float(act.max()))
