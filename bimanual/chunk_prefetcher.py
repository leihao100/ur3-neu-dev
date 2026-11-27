"""Whole-chunk inference with at most one background request in flight."""

import time
from dataclasses import dataclass
from threading import Thread
from typing import Dict, Optional

import numpy as np

from bimanual.config import PolicyServerConfig
from bimanual.data_types import BimanualState, CameraFrames
from bimanual.policy_client import WebsocketPolicy, build_observation


@dataclass(frozen=True)
class ChunkResult:
    actions: np.ndarray  # (model_horizon, 14) absolute rows
    latency_ms: float  # request round trip
    wait_ms: float  # time join() blocked the caller (0 for a blocking request)


class ChunkPrefetcher:
    """Owns the websocket. The socket is not thread-safe, so a new request (or a blocking
    one) may only start after the previous background request was joined."""

    def __init__(self, server: PolicyServerConfig, prompt: str, model_horizon: int) -> None:
        self._remote = WebsocketPolicy(server)
        self._prompt = prompt
        self._model_horizon = model_horizon
        self._thread: Optional[Thread] = None
        self._result: Optional[ChunkResult] = None
        self._error: Optional[BaseException] = None

    @property
    def server_metadata(self) -> Dict:
        return self._remote.metadata

    @property
    def in_flight(self) -> bool:
        return self._thread is not None

    def _request(self, obs: Dict) -> ChunkResult:
        start = time.perf_counter()
        actions = np.asarray(self._remote.infer(obs)["actions"], dtype=np.float64)
        latency_ms = (time.perf_counter() - start) * 1000.0
        if actions.shape != (self._model_horizon, 14):
            raise RuntimeError(
                f"server returned chunk shape {actions.shape}, expected ({self._model_horizon}, 14): "
                "--model-horizon must match the served config's action_horizon"
            )
        return ChunkResult(actions=actions, latency_ms=latency_ms, wait_ms=0.0)

    def infer_blocking(self, state: BimanualState, frames: CameraFrames) -> ChunkResult:
        if self.in_flight:
            raise RuntimeError("infer_blocking while a prefetch is in flight")
        return self._request(build_observation(state, frames, self._prompt))

    def start(self, state: BimanualState, frames: CameraFrames) -> None:
        if self.in_flight:
            raise RuntimeError("start while a prefetch is in flight")
        # Observation is built on the caller thread, so it is a snapshot of "now".
        obs = build_observation(state, frames, self._prompt)
        self._result = None
        self._error = None

        def worker() -> None:
            try:
                self._result = self._request(obs)
            except BaseException as exc:
                self._error = exc

        self._thread = Thread(target=worker, daemon=True, name="ChunkPrefetch")
        self._thread.start()

    def join(self) -> ChunkResult:
        if self._thread is None:
            raise RuntimeError("join without a prefetch in flight")
        start = time.perf_counter()
        self._thread.join()
        wait_ms = (time.perf_counter() - start) * 1000.0
        self._thread = None
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return ChunkResult(actions=self._result.actions, latency_ms=self._result.latency_ms, wait_ms=wait_ms)

    def discard(self) -> None:
        """Join and drop an in-flight request (reset / mode loss)."""
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def close(self) -> None:
        self.discard()
        self._remote.close()
