import os
import base64
import io
import json
import re
import sys
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image

from experiments.robot.robot_utils import (
    get_model,
    normalize_gripper_action,
    invert_gripper_action,
    set_seed_everywhere,
)
from experiments.robot.openvla_utils import (
    get_processor,
    get_proprio_projector,
    get_action_head,
    get_noisy_action_projector,
    get_vla_action,
)

HOST = "127.0.0.1"
PORT = 8008

# Defaults preserve the existing LIBERO-to-CALVIN transfer path. A native
# CALVIN-OFT checkpoint can be selected entirely through environment variables.
CHECKPOINT = os.environ.get(
    "OPENVLA_CHECKPOINT",
    "moojink/openvla-7b-oft-finetuned-libero-spatial",
)
COMPONENT_CHECKPOINT = os.environ.get("OPENVLA_COMPONENT_CHECKPOINT", CHECKPOINT)
TASK_SUITE_NAME = os.environ.get("OPENVLA_TASK_SUITE", "libero_spatial")
CALVIN_NATIVE_POLICY = os.environ.get(
    "CALVIN_NATIVE_POLICY", "0"
).lower() in ["1", "true", "yes", "y"]

action_queue = deque()
_SERVER_TRACE = []
bridge_state_history = deque(maxlen=4)
bridge_action_history = deque(maxlen=4)

# -----------------------------
# CALVIN transfer ablation controls
# -----------------------------
def _env_flag(name, default="0"):
    return os.environ.get(name, default).lower() in ["1", "true", "yes", "y"]

CALVIN_CHUNK_SIZE = int(os.environ.get("CALVIN_CHUNK_SIZE", "8"))
CALVIN_ACTION_SCALE = float(os.environ.get("CALVIN_ACTION_SCALE", "1.0"))
CALVIN_GRIPPER_MODE = os.environ.get("CALVIN_GRIPPER_MODE", "normal").lower()
CALVIN_STATIC_ONLY = _env_flag("CALVIN_STATIC_ONLY", "0")
CALVIN_NUM_IMAGES_IN_INPUT = int(
    os.environ.get("CALVIN_NUM_IMAGES_IN_INPUT", "2")
)
CALVIN_USE_PROPRIO = _env_flag("CALVIN_USE_PROPRIO", "1")

if CALVIN_NUM_IMAGES_IN_INPUT not in (1, 2):
    raise ValueError("CALVIN_NUM_IMAGES_IN_INPUT must be 1 or 2")

CALVIN_ADAPTER_PATH = os.environ.get(
    "CALVIN_ADAPTER_PATH",
    "",
)
CALVIN_EMBODIMENT_BRIDGE_PATH = os.environ.get("CALVIN_EMBODIMENT_BRIDGE_PATH", "")
CALVIN_EMBODIMENT_BRIDGE_CODE = os.environ.get(
    "CALVIN_EMBODIMENT_BRIDGE_CODE",
    os.path.expanduser("~/vla_thesis/calibrate-before-finetune/paper_experiments/embodiment_bridge"),
)
CALVIN_BRIDGE_DATASET_ROOT = os.environ.get(
    "CALVIN_BRIDGE_DATASET_ROOT",
    os.path.expanduser("~/vla_thesis/calvin/dataset/task_D_D"),
)
CALVIN_BRIDGE_EVAL_ANNOTATIONS = os.environ.get("CALVIN_BRIDGE_EVAL_ANNOTATIONS", "")
CALVIN_TASK_FREE_CALIBRATION_PATH = os.environ.get("CALVIN_TASK_FREE_CALIBRATION_PATH", "")
CALVIN_TASK_FREE_CALIBRATION_CODE = os.environ.get(
    "CALVIN_TASK_FREE_CALIBRATION_CODE",
    os.path.expanduser("~/vla_thesis/calibrate-before-finetune"),
)
CALVIN_TASK_FREE_CALIBRATE_ACTION = _env_flag("CALVIN_TASK_FREE_CALIBRATE_ACTION", "1")
CALVIN_TASK_FREE_CALIBRATE_PROPRIO = _env_flag("CALVIN_TASK_FREE_CALIBRATE_PROPRIO", "1")
CALVIN_TASK_FREE_CALIBRATE_VISION = _env_flag("CALVIN_TASK_FREE_CALIBRATE_VISION", "0")
if CALVIN_NATIVE_POLICY and CALVIN_ADAPTER_PATH:
    raise ValueError(
        "CALVIN_ADAPTER_PATH must be empty when CALVIN_NATIVE_POLICY is enabled"
    )
if CALVIN_EMBODIMENT_BRIDGE_PATH and (CALVIN_NATIVE_POLICY or CALVIN_ADAPTER_PATH):
    raise ValueError(
        "The embodiment bridge requires frozen LIBERO transfer mode with CALVIN_NATIVE_POLICY=0 "
        "and CALVIN_ADAPTER_PATH empty"
    )
if CALVIN_TASK_FREE_CALIBRATION_PATH and (
    CALVIN_ADAPTER_PATH or CALVIN_EMBODIMENT_BRIDGE_PATH
):
    raise ValueError(
        "Task-free calibration cannot be combined with the supervised adapter "
        "or supervised bridge"
    )
if CALVIN_TASK_FREE_CALIBRATION_PATH and not (
    CALVIN_TASK_FREE_CALIBRATE_ACTION
    or CALVIN_TASK_FREE_CALIBRATE_PROPRIO
    or CALVIN_TASK_FREE_CALIBRATE_VISION
):
    raise ValueError("Task-free calibration must enable action, proprioception, or both")


class CalvinActionAdapter(torch.nn.Module):
    def __init__(
        self,
        input_dim=22,
        hidden_dim=128,
        output_dim=7,
    ):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


calvin_action_adapter = None
calvin_adapter_checkpoint = None
calvin_embodiment_bridge = None
calvin_bridge_checkpoint = None
calvin_bridge_language_to_task_id = {}
task_free_calibrator = None


def load_calvin_action_adapter(path):
    global calvin_action_adapter
    global calvin_adapter_checkpoint

    if not path:
        print("[CALVIN_ADAPTER] Disabled", flush=True)
        return

    checkpoint = torch.load(
        path,
        map_location="cpu",
    )

    calvin_action_adapter = CalvinActionAdapter(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        output_dim=int(checkpoint["output_dim"]),
    )

    calvin_action_adapter.load_state_dict(
        checkpoint["model_state_dict"]
    )
    calvin_action_adapter.eval()

    calvin_adapter_checkpoint = checkpoint

    print(
        "[CALVIN_ADAPTER] Loaded:",
        path,
        flush=True,
    )
    print(
        "[CALVIN_ADAPTER] Best validation loss:",
        checkpoint.get("best_val_loss"),
        flush=True,
    )
    print(
        "[CALVIN_ADAPTER] Architecture:",
        checkpoint.get("architecture", "direct_mlp_v1"),
        "residual=", bool(checkpoint.get("residual", False)),
        "tasks=", checkpoint.get("tasks", "legacy task set"),
        flush=True,
    )


def apply_calvin_action_adapter(
    openvla_action,
    robot_obs,
    goal=None,
):
    if calvin_action_adapter is None:
        return np.asarray(
            openvla_action,
            dtype=np.float32,
        )

    openvla_action = np.asarray(
        openvla_action,
        dtype=np.float32,
    ).reshape(7)

    robot_obs = np.asarray(
        robot_obs,
        dtype=np.float32,
    ).reshape(15)

    feature_parts = [openvla_action, robot_obs]
    input_mode = calvin_adapter_checkpoint.get(
        "input_mode",
        "action_state",
    )
    if input_mode == "action_state_task_onehot":
        task_order = list(calvin_adapter_checkpoint["tasks"])
        language_to_task = calvin_adapter_checkpoint.get("language_to_task", {})
        normalized_goal = re.sub(r"\s+", " ", str(goal or "").strip().lower())
        task = language_to_task.get(normalized_goal)
        task_onehot = np.zeros(len(task_order), dtype=np.float32)
        if task in task_order:
            task_onehot[task_order.index(task)] = 1.0
        else:
            print(
                "[CALVIN_ADAPTER] WARNING: unknown language for task conditioning:",
                repr(goal),
                flush=True,
            )
        feature_parts.append(task_onehot)
    elif input_mode != "action_state":
        raise ValueError(f"Unsupported CALVIN adapter input_mode: {input_mode}")

    features = np.concatenate(feature_parts, axis=0).astype(np.float32)

    x_mean = calvin_adapter_checkpoint[
        "x_mean"
    ].cpu().numpy()
    x_std = calvin_adapter_checkpoint[
        "x_std"
    ].cpu().numpy()
    y_mean = calvin_adapter_checkpoint[
        "y_mean"
    ].cpu().numpy()
    y_std = calvin_adapter_checkpoint[
        "y_std"
    ].cpu().numpy()

    features_normalized = (
        features - x_mean
    ) / x_std

    with torch.no_grad():
        model_input = torch.from_numpy(
            features_normalized
        ).float().unsqueeze(0)

        prediction_normalized = (
            calvin_action_adapter(model_input)
            .squeeze(0)
            .cpu()
            .numpy()
        )

    prediction = (
        prediction_normalized * y_std
        + y_mean
    )

    # v2 checkpoints predict a correction instead of replacing the full action.
    # Legacy checkpoints omit this flag and retain their original behavior.
    if bool(calvin_adapter_checkpoint.get("residual", False)):
        prediction = openvla_action + prediction

    prediction = np.nan_to_num(
        prediction,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0,
    )

    return np.clip(
        prediction,
        -1.0,
        1.0,
    ).astype(np.float32)


def _normalize_language(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


def load_calvin_embodiment_bridge(path):
    global calvin_embodiment_bridge
    global calvin_bridge_checkpoint
    global calvin_bridge_language_to_task_id
    if not path:
        print("[EMBODIMENT_BRIDGE] Disabled", flush=True)
        return
    code_root = str(Path(CALVIN_EMBODIMENT_BRIDGE_CODE).resolve())
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from model import BridgeConfig, DynamicsAwareEmbodimentBridge

    checkpoint = torch.load(path, map_location="cpu")
    bridge = DynamicsAwareEmbodimentBridge(BridgeConfig(**checkpoint["model_config"]))
    bridge.load_state_dict(checkpoint["model"])
    bridge.eval().to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    dataset_root = Path(CALVIN_BRIDGE_DATASET_ROOT)
    task_names = set()
    annotations = []
    for split in ("training", "validation"):
        annotation_path = dataset_root / split / "lang_annotations" / "auto_lang_ann.npy"
        annotation = np.load(annotation_path, allow_pickle=True).item()
        tasks = annotation["language"]["task"]
        languages = annotation["language"]["ann"]
        task_names.update(tasks)
        annotations.extend(zip(languages, tasks))
    task_map = {task: index for index, task in enumerate(sorted(task_names))}
    language_to_task_id = {
        _normalize_language(language): task_map[task] for language, task in annotations
    }
    if CALVIN_BRIDGE_EVAL_ANNOTATIONS:
        with Path(CALVIN_BRIDGE_EVAL_ANNOTATIONS).open() as handle:
            evaluation_annotations = yaml.safe_load(handle)
        for task, languages in evaluation_annotations.items():
            if task not in task_map:
                raise KeyError(f"Evaluation annotation contains unknown task: {task}")
            for language in languages:
                language_to_task_id[_normalize_language(language)] = task_map[task]
    if len(task_map) != checkpoint["model_config"]["num_tasks"]:
        raise ValueError(
            f"Bridge checkpoint expects {checkpoint['model_config']['num_tasks']} tasks, "
            f"but deployment annotations define {len(task_map)}"
        )
    calvin_embodiment_bridge = bridge
    calvin_bridge_checkpoint = checkpoint
    calvin_bridge_language_to_task_id = language_to_task_id
    print(
        "[EMBODIMENT_BRIDGE] Loaded",
        path,
        "selected_epoch=",
        checkpoint.get("epoch"),
        "parameters=",
        bridge.parameter_count,
        "languages=",
        len(language_to_task_id),
        flush=True,
    )


def load_task_free_calibrator(path):
    global task_free_calibrator
    if not path:
        print("[TASK_FREE_CALIBRATION] Disabled", flush=True)
        return
    code_root = str(Path(CALVIN_TASK_FREE_CALIBRATION_CODE).resolve())
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from paper_experiments.task_free_calibration.calibrator import TaskFreeCalibrator

    task_free_calibrator = TaskFreeCalibrator.load(path)
    print(
        "[TASK_FREE_CALIBRATION] Loaded",
        path,
        "source_transition_mae=",
        task_free_calibrator.source.validation_motion_mae,
        "target_transition_mae=",
        task_free_calibrator.target.validation_motion_mae,
        "uses_task_labels=False uses_expert_actions=False",
        flush=True,
    )


def apply_task_free_calibration(source_actions):
    if task_free_calibrator is None:
        return np.asarray(source_actions, dtype=np.float32)
    source_actions = np.asarray(source_actions, dtype=np.float32)
    # Reproduce the action convention actually executed by LIBERO before
    # matching its learned local motion effect in CALVIN action coordinates.
    #
    # This applies only to a LIBERO-trained policy. A CALVIN-native policy
    # already emits the CALVIN gripper convention, and the uncalibrated path
    # applies no inversion to it -- so converting here added a third inversion
    # (this one, the calibrator polarity, and the deployment polarity) and left
    # the calibrated robot closing its gripper whenever the clean one opened.
    if not CALVIN_NATIVE_POLICY:
        source_actions = normalize_gripper_action(source_actions, binarize=True)
        source_actions = invert_gripper_action(source_actions)
    return task_free_calibrator.map_action(source_actions)


def _left_pad_history(values, size, width, empty_value=0.0):
    if not values:
        return np.full((size, width), empty_value, dtype=np.float32)
    array = np.stack(values).astype(np.float32)
    if len(array) < size:
        array = np.concatenate((np.repeat(array[:1], size - len(array), axis=0), array), axis=0)
    return array[-size:]


def apply_calvin_embodiment_bridge(source_actions, action_hidden_states, robot_obs, goal):
    if calvin_embodiment_bridge is None:
        return np.asarray(source_actions, dtype=np.float32)
    config = calvin_embodiment_bridge.config
    source_actions = np.asarray(source_actions, dtype=np.float32)[: config.chunk_size]
    if source_actions.shape != (config.chunk_size, config.action_dim):
        raise ValueError(f"Unexpected source action chunk shape: {source_actions.shape}")
    state_history = _left_pad_history(
        list(bridge_state_history), config.history_size, config.state_dim
    )
    action_history = _left_pad_history(
        list(bridge_action_history), config.history_size, config.action_dim
    )
    normalization = calvin_bridge_checkpoint["normalization"]
    state_mean = np.asarray(normalization["state_mean"], dtype=np.float32)
    state_std = np.asarray(normalization["state_std"], dtype=np.float32)
    action_mean = np.asarray(normalization["action_mean"], dtype=np.float32)
    action_std = np.asarray(normalization["action_std"], dtype=np.float32)
    state_history = (state_history - state_mean) / state_std
    source_actions_normalized = source_actions.copy()
    source_actions_normalized[..., :6] = (
        source_actions_normalized[..., :6] - action_mean
    ) / action_std
    action_history_normalized = action_history.copy()
    action_history_normalized[..., :6] = (
        action_history_normalized[..., :6] - action_mean
    ) / action_std
    normalized_goal = _normalize_language(goal)
    if normalized_goal not in calvin_bridge_language_to_task_id:
        raise KeyError(f"No CALVIN task id for language instruction: {goal!r}")
    device = next(calvin_embodiment_bridge.parameters()).device
    features = action_hidden_states.detach().float().mean(dim=1).to(device)
    with torch.inference_mode():
        output = calvin_embodiment_bridge(
            features,
            torch.from_numpy(source_actions_normalized).unsqueeze(0).to(device),
            torch.from_numpy(state_history).unsqueeze(0).to(device),
            torch.from_numpy(action_history_normalized).unsqueeze(0).to(device),
            torch.tensor([calvin_bridge_language_to_task_id[normalized_goal]], device=device),
        )["actions"].squeeze(0).float().cpu().numpy()
    output[..., :6] = output[..., :6] * action_std + action_mean
    return np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)



CALVIN_STATE_MODE = os.environ.get(
    "CALVIN_STATE_MODE",
    "raw" if CALVIN_NATIVE_POLICY else "centered",
).lower()

print("[CALVIN_ABLATION_CONFIG]",
      "chunk_size=", CALVIN_CHUNK_SIZE,
      "action_scale=", CALVIN_ACTION_SCALE,
      "gripper_mode=", CALVIN_GRIPPER_MODE,
      "static_only=", CALVIN_STATIC_ONLY,
      "num_images_in_input=", CALVIN_NUM_IMAGES_IN_INPUT,
      "use_proprio=", CALVIN_USE_PROPRIO,
      "task_free_calibration=", bool(CALVIN_TASK_FREE_CALIBRATION_PATH),
      "calibrate_action=", CALVIN_TASK_FREE_CALIBRATE_ACTION,
      "calibrate_proprio=", CALVIN_TASK_FREE_CALIBRATE_PROPRIO,
      "calibrate_vision=", CALVIN_TASK_FREE_CALIBRATE_VISION,
      flush=True)


def decode_png_b64(s):
    img = Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    return np.array(img, dtype=np.uint8)


def calvin_robot_obs_to_libero_state(robot_obs):
    """
    CALVIN robot_obs is 15-D.
    OpenVLA-OFT LIBERO proprio projector expects 8-D:
    ee_pos(3), ee_orientation_axis/euler-like(3), gripper_qpos(2).

    Approximation for cross-benchmark pilot:
    use CALVIN first 3 as TCP position,
    next 3 as TCP orientation,
    and duplicate gripper width into 2 gripper values.
    """
    r = np.asarray(robot_obs, dtype=np.float32)

    ee_pos = r[0:3]
    ee_orn = r[3:6]

    # CALVIN stores the complete gripper opening width, approximately
    # 0.00 m when closed and 0.08 m when open. LIBERO uses two
    # opposing finger-joint positions.
    gripper_width = float(r[6]) if r.shape[0] > 6 else 0.0
    gripper_width = float(np.clip(gripper_width, 0.0, 0.08))
    finger_qpos = gripper_width / 2.0

    state = np.concatenate(
        [
            ee_pos,
            ee_orn,
            np.array(
                [finger_qpos, -finger_qpos],
                dtype=np.float32,
            ),
        ]
    )
    return state.astype(np.float32)


def build_cfg():
    return SimpleNamespace(
        model_family="openvla",
        pretrained_checkpoint=CHECKPOINT,

        use_l1_regression=True,
        use_diffusion=False,
        num_diffusion_steps_train=50,
        num_diffusion_steps_inference=50,
        use_film=False,
        num_images_in_input=CALVIN_NUM_IMAGES_IN_INPUT,
        use_proprio=CALVIN_USE_PROPRIO,

        center_crop=True,
        num_open_loop_steps=CALVIN_CHUNK_SIZE,

        lora_rank=32,
        unnorm_key="",

        load_in_8bit=False,
        load_in_4bit=False,

        task_suite_name=TASK_SUITE_NAME,
        seed=0,
    )


print("[OPENVLA_SERVER] Loading model...")
set_seed_everywhere(0)

cfg = build_cfg()
model = get_model(cfg)

# Frozen-backbone experiments keep the large VLA at its original checkpoint
# and store only target-side modules plus CALVIN normalization statistics.
if COMPONENT_CHECKPOINT != CHECKPOINT:
    stats_path = os.path.join(COMPONENT_CHECKPOINT, "dataset_statistics.json")
    if not os.path.isfile(stats_path):
        raise FileNotFoundError(f"Missing component dataset statistics: {stats_path}")
    with open(stats_path) as handle:
        model.norm_stats = json.load(handle)
    print("[OPENVLA_SERVER] Component checkpoint:", COMPONENT_CHECKPOINT, flush=True)

# Set unnormalization key exactly like LIBERO eval logic.
key = cfg.task_suite_name
if key not in model.norm_stats and f"{key}_no_noops" in model.norm_stats:
    key = f"{key}_no_noops"
if key not in model.norm_stats:
    print("[OPENVLA_SERVER] Available norm_stats keys:", list(model.norm_stats.keys()))
    raise RuntimeError(f"Cannot find norm_stats key: {key}")
cfg.unnorm_key = key
print("[OPENVLA_SERVER] Using unnorm_key:", cfg.unnorm_key)

processor = get_processor(cfg)
cfg.pretrained_checkpoint = COMPONENT_CHECKPOINT
proprio_projector = (
    get_proprio_projector(
        cfg,
        model.llm_dim,
        proprio_dim=15 if CALVIN_NATIVE_POLICY else 8,
    )
    if cfg.use_proprio
    else None
)
action_head = get_action_head(cfg, model.llm_dim)
noisy_action_projector = None
if cfg.use_diffusion:
    noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

print("[OPENVLA_SERVER] Model loaded.")
load_calvin_action_adapter(CALVIN_ADAPTER_PATH)
load_calvin_embodiment_bridge(CALVIN_EMBODIMENT_BRIDGE_PATH)
load_task_free_calibrator(CALVIN_TASK_FREE_CALIBRATION_PATH)
print("[OPENVLA_SERVER] Listening on http://127.0.0.1:8008")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        global action_queue
        global bridge_state_history
        global bridge_action_history

        total_start = time.perf_counter()

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))

        goal = data["goal"]
        step_counter = int(data.get("step_counter", 1))
        # Dataset collection needs the frozen policy action even when this
        # server was launched with an adapter checkpoint for evaluation.
        disable_adapter = bool(data.get("disable_adapter", False))
        adapter_active = calvin_action_adapter is not None and not disable_adapter

        # Reset action chunk at the start of each CALVIN subtask.
        # A new CALVIN language subtask must never inherit actions predicted for
        # the previous instruction. This reset is required even when the policy
        # does not consume proprioception.
        if step_counter == 1:
            action_queue.clear()
            bridge_state_history.clear()
            bridge_action_history.clear()

        rgb_static = decode_png_b64(data["rgb_static_png_b64"])
        rgb_gripper = decode_png_b64(data["rgb_gripper_png_b64"])

        # Ablation: replace wrist/gripper camera with static camera
        # to test whether two-view mismatch causes transfer failure.
        if CALVIN_STATIC_ONLY:
            rgb_gripper = rgb_static.copy()
        if task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_VISION:
            rgb_static = task_free_calibrator.map_image(rgb_static, "static")
            rgb_gripper = task_free_calibrator.map_image(rgb_gripper, "wrist")
        raw_robot_obs = np.asarray(
            data["robot_obs"],
            dtype=np.float32,
        )
        if calvin_embodiment_bridge is not None:
            bridge_state_history.append(raw_robot_obs.copy())
        if CALVIN_NATIVE_POLICY:
            raw_mapped_state = raw_robot_obs.copy()
        elif task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_PROPRIO:
            if step_counter == 1 or not hasattr(self, "task_free_state_reference"):
                self.task_free_state_reference = raw_robot_obs.copy()
            raw_mapped_state = task_free_calibrator.map_proprio(
                raw_robot_obs,
                self.task_free_state_reference,
            )
        else:
            raw_mapped_state = calvin_robot_obs_to_libero_state(raw_robot_obs)
        state = raw_mapped_state.copy()

        if CALVIN_STATE_MODE == "centered":
            proprio_stats_for_alignment = model.norm_stats[
                cfg.unnorm_key
            ]["proprio"]

            libero_q01_for_alignment = np.asarray(
                proprio_stats_for_alignment["q01"],
                dtype=np.float32,
            )
            libero_q99_for_alignment = np.asarray(
                proprio_stats_for_alignment["q99"],
                dtype=np.float32,
            )
            libero_midpoint = (
                libero_q01_for_alignment
                + libero_q99_for_alignment
            ) / 2.0

            if (
                step_counter == 1
                or not hasattr(self, "calvin_state_reference")
            ):
                self.calvin_state_reference = (
                    raw_mapped_state.copy()
                )

            # Position and orientation use the CALVIN displacement
            # from the start of the current language subtask.
            state[:6] = (
                libero_midpoint[:6]
                + raw_mapped_state[:6]
                - self.calvin_state_reference[:6]
            )

            # Gripper remains physically mapped as [+q, -q].
            state[6:8] = raw_mapped_state[6:8]

        elif CALVIN_STATE_MODE == "calibrated":
            if task_free_calibrator is None or not CALVIN_TASK_FREE_CALIBRATE_PROPRIO:
                raise ValueError(
                    "CALVIN_STATE_MODE=calibrated requires task-free proprioception calibration"
                )
        elif CALVIN_STATE_MODE != "raw":
            raise ValueError(
                f"Unsupported CALVIN_STATE_MODE: "
                f"{CALVIN_STATE_MODE}"
            )

        observation = {
            "full_image": rgb_static,
            "wrist_image": rgb_gripper,
            "state": state,
        }

        # Log exactly what the VLA is about to receive. The action mapper is
        # proven bit-exact, so the question is whether the policy's *input*
        # differs; comparing final actions cannot answer that. Enabled only by
        # CALVIN_SERVER_TRACE.
        _server_trace_path = os.environ.get("CALVIN_SERVER_TRACE", "")
        if _server_trace_path:
            import hashlib as _hl
            _rec = {
                "step": step_counter,
                "queried": len(action_queue) == 0,
                "full_image": _hl.sha1(
                    np.ascontiguousarray(rgb_static).tobytes()).hexdigest()[:16],
                "wrist_image": _hl.sha1(
                    np.ascontiguousarray(rgb_gripper).tobytes()).hexdigest()[:16],
                "state": np.asarray(state, dtype=np.float64).reshape(-1).tolist(),
                "raw_robot_obs": np.asarray(
                    raw_robot_obs, dtype=np.float64).reshape(-1).tolist(),
            }
            _SERVER_TRACE.append(_rec)
            if len(_SERVER_TRACE) % 100 == 0:
                with open(_server_trace_path, "w") as _fh:
                    json.dump(_SERVER_TRACE, _fh)

        # Diagnose CALVIN-to-LIBERO proprio conversion at the
        # beginning of every CALVIN language subtask.
        if step_counter == 1:
            proprio_stats = model.norm_stats[cfg.unnorm_key]["proprio"]

            q01 = np.asarray(proprio_stats["q01"], dtype=np.float32)
            q99 = np.asarray(proprio_stats["q99"], dtype=np.float32)
            mask = np.asarray(
                proprio_stats.get(
                    "mask",
                    np.ones_like(q01, dtype=bool),
                ),
                dtype=bool,
            )

            diagnostic_normalized_state = np.where(
                mask,
                2.0 * (state - q01) / (q99 - q01 + 1e-8) - 1.0,
                state,
            )
            diagnostic_normalized_state = np.clip(
                diagnostic_normalized_state,
                -1.0,
                1.0,
            )

            saturated = np.isclose(
                np.abs(diagnostic_normalized_state),
                1.0,
                atol=1e-5,
            )

            print("\n===== CALVIN STATE DIAGNOSTIC =====", flush=True)
            print("Goal:", goal, flush=True)
            print(
                "Raw CALVIN robot_obs:",
                np.array2string(raw_robot_obs, precision=5),
                flush=True,
            )
            print(
                "Mapped LIBERO state:",
                np.array2string(state, precision=5),
                flush=True,
            )
            print(
                "LIBERO proprio q01:",
                np.array2string(q01, precision=5),
                flush=True,
            )
            print(
                "LIBERO proprio q99:",
                np.array2string(q99, precision=5),
                flush=True,
            )
            print(
                "Normalized state:",
                np.array2string(
                    diagnostic_normalized_state,
                    precision=5,
                ),
                flush=True,
            )
            print(
                "Saturated dimensions:",
                saturated.astype(int),
                flush=True,
            )
            print(
                "Number saturated:",
                int(saturated.sum()),
                "out of",
                len(state),
                flush=True,
            )
            print("===================================\n", flush=True)

        queried_policy = False
        policy_ms = 0.0

        if len(action_queue) == 0:
            queried_policy = True
            t0 = time.perf_counter()

            if calvin_embodiment_bridge is not None:
                actions, action_hidden_states = get_vla_action(
                    cfg,
                    model,
                    processor,
                    observation,
                    goal,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                    return_features=True,
                )
                actions = apply_calvin_embodiment_bridge(
                    actions,
                    action_hidden_states,
                    raw_robot_obs,
                    goal,
                )
            else:
                actions = get_vla_action(
                    cfg,
                    model,
                    processor,
                    observation,
                    goal,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                )
                if task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_ACTION:
                    actions = apply_task_free_calibration(actions)

            policy_ms = (time.perf_counter() - t0) * 1000.0

            if step_counter == 1:
                try:
                    debug_actions = actions.detach().cpu().numpy()
                except AttributeError:
                    debug_actions = np.asarray(actions)

                print(
                    "[CALVIN_ACTION_DEBUG] raw chunk shape:",
                    debug_actions.shape,
                    flush=True,
                )
                print(
                    "[CALVIN_ACTION_DEBUG] first three raw actions:\n",
                    debug_actions[:3],
                    flush=True,
                )

            for a in actions[: cfg.num_open_loop_steps]:
                action_queue.append(np.asarray(a, dtype=np.float32))

        action = action_queue.popleft()
        raw_openvla_action = np.asarray(
            action,
            dtype=np.float32,
        ).copy()

        if adapter_active:
            action = apply_calvin_action_adapter(
                raw_openvla_action,
                raw_robot_obs,
                goal,
            )

            if step_counter <= 3:
                print(
                    "[CALVIN_ADAPTER] raw OpenVLA action:",
                    np.array2string(
                        raw_openvla_action,
                        precision=4,
                    ),
                    flush=True,
                )
                print(
                    "[CALVIN_ADAPTER] adapted CALVIN action:",
                    np.array2string(
                        action,
                        precision=4,
                    ),
                    flush=True,
                )
        elif (
            not CALVIN_NATIVE_POLICY
            and calvin_embodiment_bridge is None
            and not (
                task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_ACTION
            )
        ):
            # Use LIBERO gripper processing only when the
            # CALVIN-specific adapter and native policy are disabled.
            try:
                action = normalize_gripper_action(
                    action,
                    binarize=True,
                )
                action = invert_gripper_action(action)
            except Exception as e:
                print(
                    "[OPENVLA_SERVER] "
                    "Gripper post-process warning:",
                    repr(e),
                )

        action = np.asarray(action, dtype=np.float32)

        # CALVIN requires the gripper command to be exactly -1 or +1.
        # The learned adapter predicts a continuous value, so binarize it.
        if action.shape[0] >= 7:
            action[6] = 1.0 if action[6] >= 0.0 else -1.0

        # OpenVLA-OFT already returns bounded relative actions.
        # Apply only the optional experimental multiplier.
        if action.shape[0] >= 6:
            action[:6] = action[:6] * CALVIN_ACTION_SCALE

        # Apply gripper ablations only when the learned
        # CALVIN adapter is disabled.
        if (
            action.shape[0] >= 7
            and not adapter_active
        ):
            if CALVIN_GRIPPER_MODE == "flip":
                action[6] = -action[6]
            elif CALVIN_GRIPPER_MODE == "open":
                action[6] = 1.0
            elif CALVIN_GRIPPER_MODE == "close":
                action[6] = -1.0
            elif CALVIN_GRIPPER_MODE == "zero":
                action[6] = 0.0

        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)

        # Keep CALVIN stable for this first cross-benchmark pilot.
        action[:6] = np.clip(action[:6], -1.0, 1.0)
        action[6] = float(np.clip(action[6], -1.0, 1.0))
        if calvin_embodiment_bridge is not None:
            bridge_action_history.append(action.copy())

        if step_counter == 1:
            print(
                "[CALVIN_ACTION_DEBUG] final action sent to env:",
                np.array2string(action, precision=5),
                flush=True,
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0

        if step_counter <= 3 or queried_policy:
            print(
                "[OPENVLA_SERVER]",
                "goal=", goal,
                "step=", step_counter,
                "queried_policy=", queried_policy,
                "policy_ms=", round(policy_ms, 2),
                "total_ms=", round(total_ms, 2),
                "queue_left=", len(action_queue),
                "action=", action.tolist(),
            )

        response = {
            "action": action.tolist(),
            "latency_ms": total_ms,
            "policy_ms": policy_ms,
            "queried_policy": queried_policy,
            "num_actions": cfg.num_open_loop_steps,
            "adapter_applied": adapter_active,
            "embodiment_bridge_applied": calvin_embodiment_bridge is not None,
            "task_free_calibration_applied": task_free_calibrator is not None,
            "task_free_action_calibrated": (
                task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_ACTION
            ),
            "task_free_proprio_calibrated": (
                task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_PROPRIO
            ),
            "task_free_vision_calibrated": (
                task_free_calibrator is not None and CALVIN_TASK_FREE_CALIBRATE_VISION
            ),
        }

        out = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


server = HTTPServer((HOST, PORT), Handler)
server.serve_forever()
