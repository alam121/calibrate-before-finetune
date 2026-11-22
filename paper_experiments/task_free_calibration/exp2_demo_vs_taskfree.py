#!/usr/bin/env python3
"""Rebuttal Exp. 2 (offline): can the TARGET (CALVIN) interface map be estimated from the fine-tuning
demonstrations instead of task-free excitation?

Target fits compared (all with the paper's ridge 1e-4 and orientation conventions):
  taskfree_1280  20 random-excitation episodes (calvin_seed101; the map used by Calibration+FT)
  taskfree_320   first 5 of those episodes
  demo_N         first N fine-tuning demonstrations (RLDS train[:N], N = 10/25/50/100)
Each fit is scored on BOTH held-out sets (task-free held-out episodes, demo episodes 81-100 never used for any fit),
so a map is judged on motions it was not fitted to. A source map is still required to build the source->target
conversion M = S T^+; demonstrations on the target cannot supply it, so S is the paper's task-free LIBERO fit
(libero_seed101) throughout, and only T changes. Writes exp2_demo_vs_taskfree.json and prints a summary."""
import json
from pathlib import Path
import numpy as np
from calibrator import TaskFreeCalibrator, fit_local_action_model, physical_pose_delta
from fit_calibrator import load_directory

D = Path(__file__).resolve().parents[2] / "data/task_free_calibration"
OUT = Path(__file__).resolve().parents[2] / "results/task_free_calibration/exp2_demo_fit"


def shards(path, idx):
    A, X, Y = [], [], []
    files = sorted(path.glob("calibration_episode_*.npz"))
    for i in idx:
        with np.load(files[i]) as z:
            A.append(z["action_t"].astype(np.float64)); X.append(z["robot_obs_t"].astype(np.float64)); Y.append(z["robot_obs_tp1"].astype(np.float64))
    return np.concatenate(A), np.concatenate(X), np.concatenate(Y)


def fit(A, X, Y):
    mask = np.zeros(len(A), bool); mask[-max(1, len(A) // 20):] = True  # tiny internal split (metrics unused)
    return fit_local_action_model(A, X, Y, mask, ridge=1e-4, orientation_kind="euler_xyz")


def score(model, A, X, Y):
    d = physical_pose_delta(X, Y, "euler_xyz"); p = model.predict_delta(A[:, :6])
    out = {}
    for name, sl in (("trans", slice(0, 3)), ("rot", slice(3, 6)), ("all", slice(0, 6))):
        r = p[:, sl] - d[:, sl]; t = d[:, sl]
        out[f"r2_{name}"] = float(1 - np.sum(r**2) / max(np.sum((t - t.mean(0))**2), 1e-12))
        out[f"mae_{name}"] = float(np.mean(np.abs(r)))
    return out


def M_of(cal):
    z = cal.map_motion(np.zeros(6)).astype(np.float64)
    # Unclipped linear part: M = S pinv(T); report via small probes to avoid the [-1,1] clip.
    return np.stack([(cal.map_motion(0.1 * e).astype(np.float64) - z) / 0.1 for e in np.eye(6)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tf_dir, demo_dir = D / "calvin_seed101", D / "calvin_demos_rlds_N100"
    a, x, y, val = load_directory(tf_dir, 0.2, 1729 + 1)  # same held-out split fit_calibrator uses for the target
    ep_len = 64
    val_eps = sorted({i // ep_len for i in np.where(val)[0]})
    tr_eps = [e for e in range(20) if e not in val_eps]
    tf_hold = shards(tf_dir, val_eps)
    demo_hold = shards(demo_dir, range(80, 100))
    src = json.loads((D / "calibrator_seed101.json").read_text())
    from calibrator import LocalActionModel
    S = LocalActionModel.from_dict(src["source"])
    fits = {"taskfree_1280": shards(tf_dir, tr_eps), "taskfree_320": shards(tf_dir, tr_eps[:5])}
    for n in (10, 25, 50, 80):
        fits[f"demo_N{n}"] = shards(demo_dir, range(n))
    fits["demo_N100_all"] = shards(demo_dir, range(100))  # the full set the FT arm sees (scored on task-free only)
    ref = None; res = {}
    for name, (A, X, Y) in fits.items():
        T = fit(A, X, Y)
        cal = TaskFreeCalibrator(S, T, 1e-4)
        M = M_of(cal)
        if name == "taskfree_1280":
            ref = M
        sv = np.linalg.svd(np.cov(A[:, :6].T), compute_uv=False)
        res[name] = {"transitions": int(len(A)),
                     "heldout_taskfree": score(T, *tf_hold),
                     "heldout_demo": score(T, *demo_hold),
                     "action_cov_condition": float(sv[0] / max(sv[-1], 1e-12)),
                     "action_std_per_dim": A[:, :6].std(0).round(4).tolist(),
                     "gripper_slope": T.gripper_slope,
                     "gripper_polarity_vs_source": float(np.sign(S.gripper_slope * T.gripper_slope)),
                     "M": M.round(4).tolist()}
    for name in res:
        M = np.array(res[name]["M"])
        res[name]["M_rel_diff_vs_taskfree_1280"] = float(np.linalg.norm(M - ref) / np.linalg.norm(ref))
    (OUT / "exp2_demo_vs_taskfree.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"{'fit':16s} {'n':>5s} {'R2 tf-hold':>10s} {'R2 demo-hold':>12s} {'R2rot tf':>9s} {'cond':>8s} {'|dM|/|M|':>9s} grip")
    for k, r in res.items():
        print(f"{k:16s} {r['transitions']:5d} {r['heldout_taskfree']['r2_all']:10.3f} {r['heldout_demo']['r2_all']:12.3f} "
              f"{r['heldout_taskfree']['r2_rot']:9.3f} {r['action_cov_condition']:8.1f} {r['M_rel_diff_vs_taskfree_1280']:9.3f} {r['gripper_polarity_vs_source']:+.0f}")


if __name__ == "__main__":
    main()
