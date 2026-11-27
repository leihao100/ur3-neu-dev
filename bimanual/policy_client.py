"""ALOHA-schema adapter to the openpi policy server (pi05_ur3_test_lora).

Server-side transforms (LeRobotAlohaDataConfig, adapt_to_pi=False):
- request keys: the LeRobot dataset keys, because openpi-fintune's serve_policy.py
  applies the training RepackTransform (without "actions") at inference
- observation.state : [left 6 joints, left gripper, right 6 joints, right gripper]
- observation.images.{cam_high,cam_left_wrist,cam_right_wrist} : uint8 CHW
  (AlohaInputs rearranges "c h w -> h w c" unconditionally)
- actions: [action_horizon, 14] absolute (AbsoluteActions undoes the joint deltas)
"""

import time
from typing import Dict, Tuple

import numpy as np
import websockets.sync.client
from openpi_client import action_chunk_broker, base_policy, image_tools, msgpack_numpy

from bimanual.config import PolicyServerConfig
from bimanual.data_types import ArmAction, BimanualAction, BimanualState, CameraFrames

MODEL_IMAGE_SIZE = 224


class WebsocketPolicy(base_policy.BasePolicy):
    """Websocket policy with keepalive pings disabled.

    The first request triggers JAX compilation on the server (minutes); the default
    ping timeout would drop the connection during it.
    """

    def __init__(self, config: PolicyServerConfig) -> None:
        self._packer = msgpack_numpy.Packer()
        self._ws = websockets.sync.client.connect(
            f"ws://{config.host}:{config.port}",
            compression=None,
            max_size=None,
            ping_interval=None,
            ping_timeout=None,
            close_timeout=600,
        )
        self.metadata: Dict = msgpack_numpy.unpackb(self._ws.recv())

    def infer(self, obs: Dict) -> Dict:
        self._ws.send(self._packer.pack(obs))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self._ws.close()


def _to_model_image(rgb: np.ndarray) -> np.ndarray:
    resized = image_tools.convert_to_uint8(image_tools.resize_with_pad(rgb, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE))
    return np.ascontiguousarray(resized.transpose(2, 0, 1))


def build_observation(state: BimanualState, frames: CameraFrames, prompt: str) -> Dict:
    state_vector = np.concatenate(
        [
            state.left.joints,
            [state.left.gripper],
            state.right.joints,
            [state.right.gripper],
        ]
    ).astype(np.float32)
    return {
        "observation.state": state_vector,
        "observation.images.cam_high": _to_model_image(frames.cam_high),
        "observation.images.cam_left_wrist": _to_model_image(frames.cam_left_wrist),
        "observation.images.cam_right_wrist": _to_model_image(frames.cam_right_wrist),
        "prompt": prompt,
    }


# Gripper columns of an action row [L6, Lg, R6, Rg].
GRIPPER_COLUMNS = (6, 13)


def split_action_row(row: np.ndarray) -> Tuple[ArmAction, ArmAction]:
    """[L6, Lg, R6, Rg] -> (left, right)."""
    return (
        ArmAction(joints=row[0:6], gripper=float(row[6])),
        ArmAction(joints=row[7:13], gripper=float(row[13])),
    )


class BimanualPolicy:
    """Step-wise policy: ActionChunkBroker re-queries the server every replan_steps rows."""

    def __init__(self, server: PolicyServerConfig, replan_steps: int, prompt: str) -> None:
        self._remote = WebsocketPolicy(server)
        self._broker = action_chunk_broker.ActionChunkBroker(self._remote, action_horizon=replan_steps)
        self._replan_steps = replan_steps
        self._prompt = prompt
        self._steps_since_infer = 0

    @property
    def server_metadata(self) -> Dict:
        return self._remote.metadata

    def infer(self, state: BimanualState, frames: CameraFrames) -> BimanualAction:
        inferred = self._steps_since_infer == 0
        start = time.perf_counter()
        row = np.asarray(self._broker.infer(build_observation(state, frames, self._prompt))["actions"], dtype=np.float64)
        latency_ms = (time.perf_counter() - start) * 1000.0
        self._steps_since_infer = (self._steps_since_infer + 1) % self._replan_steps
        left, right = split_action_row(row)
        return BimanualAction(
            left=left,
            right=right,
            inferred=inferred,
            latency_ms=latency_ms,
        )

    def reset(self) -> None:
        self._broker.reset()
        self._steps_since_infer = 0

    def close(self) -> None:
        self._remote.close()
