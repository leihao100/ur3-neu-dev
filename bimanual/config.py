"""Static configuration for the bimanual UR3 inference client."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class GripperSerialConfig:
    """DH AG-105, Modbus RTU over RS485 (factory default: slave 1, 115200 8N1)."""

    port: str
    slave_id: int = 1
    baudrate: int = 115200
    timeout_s: float = 0.1
    max_retries: int = 2
    init_timeout_s: float = 10.0
    # 0x0200 already reads 1 on a re-initialization before the motion starts, and the
    # init motion overwrites the target position on completion. Wait this long after
    # the init command (the teleop pipeline uses the same 3.0 s) before polling.
    init_settle_s: float = 3.0
    force_percent: int = 50  # 20-100; also sets jaw speed (AG series has no speed register)
    # "Open" = 500 permille, as in the teleop/recording pipeline (jingwu-ur DH_POS_OPEN),
    # so the wrist cameras see the same finger spread as in the training data.
    open_position: int = 500


@dataclass(frozen=True)
class ArmConfig:
    name: str
    robot_host: str
    gripper: GripperSerialConfig
    home_joints: Tuple[float, ...]  # rad, 6 joints


@dataclass(frozen=True)
class WristDepthConfig:
    """Distance from a wrist D405 to the nearest surface between/below the fingertips."""

    enabled: bool = False  # also start the depth stream on both wrist cameras
    # ROI as fractions of the image (x0, x1, y0, y1): below the fingertips, between the fingers.
    # Measured 2026-10-19: fingers occupy x 0.22-0.39 / 0.65-0.84, y < 0.33, at 7-17 cm depth.
    roi: Tuple[float, float, float, float] = (0.38, 0.62, 0.30, 0.80)
    percentile: float = 10.0  # low percentile of valid ROI depth = nearest surface, robust to speckle
    min_valid_fraction: float = 0.3  # fewer valid pixels (e.g. closer than the D405 min range) -> no reading


@dataclass(frozen=True)
class CameraConfig:
    # RealSense serial numbers (rs.camera_info.serial_number), opened with pyrealsense2;
    # independent of /dev/videoN numbering and USB port.
    cam_high: str
    cam_left_wrist: str
    cam_right_wrist: str
    # Color stream requested from every camera (4:3 like the 240x320 training images).
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30
    wrist_depth: WristDepthConfig = field(default_factory=WristDepthConfig)
    # Training images are 240x320 (H x W); frames are resized to this before inference.
    frame_width: int = 320
    frame_height: int = 240
    # Wrist cameras only (0 = same as above). pi05_ur3_pick_place_dual_lora was recorded with
    # D405 wrist images at 424x240 (W x H), a different aspect than the 320x240 top view.
    wrist_capture_width: int = 0
    wrist_capture_height: int = 0
    wrist_frame_width: int = 0
    wrist_frame_height: int = 0
    display_width: int = 480
    display_height: int = 360

    def capture_size(self, wrist: bool) -> Tuple[int, int]:
        if wrist and self.wrist_capture_width:
            return self.wrist_capture_width, self.wrist_capture_height
        return self.capture_width, self.capture_height

    def frame_size(self, wrist: bool) -> Tuple[int, int]:
        if wrist and self.wrist_frame_width:
            return self.wrist_frame_width, self.wrist_frame_height
        return self.frame_width, self.frame_height


@dataclass(frozen=True)
class PolicyServerConfig:
    host: str = "localhost"
    port: int = 8000




@dataclass(frozen=True)
class ControlConfig:
    # ur3-test was recorded at 15 fps; one action row = one 1/15 s step.
    # Another rate replays the same rows faster or slower than demonstrated.
    control_hz: float = 15.0
    # Rows per chunk returned by the served model (Pi0Config.action_horizon):
    # pi05_ur3_test_lora = 10, pi05_ur3_test_lora_h32 = 32.
    model_horizon: int = 10
    # Rows executed per chunk before the next server request (1..model_horizon).
    replan_steps: int = 10
    servo_velocity: float = 0.5
    servo_acceleration: float = 0.5
    servo_lookahead_s: float = 0.1
    servo_gain: int = 300
    # Per-joint speed cap; per-step limit = max_joint_speed_rad_s / control_hz
    # (0.05 rad/step at 15 Hz).
    max_joint_speed_rad_s: float = 0.75
    # Gripper channel is binary in the data (1 = closed).
    gripper_threshold: float = 0.5
    # After a gripper close command: hold both arms, wait at least grasp_min_wait_s
    # (0x0201 still shows the previous state right after a command), then until the grip
    # state is no longer "moving", at most grasp_timeout_s; then re-plan from a new chunk.
    grasp_wait: bool = True
    grasp_min_wait_s: float = 0.3
    grasp_timeout_s: float = 2.0
    # moveJ to home, same values as the teleop (_do_home_left/right).
    home_speed: float = 0.3
    home_acceleration: float = 0.5

    def __post_init__(self) -> None:
        if self.control_hz <= 0:
            raise ValueError(f"control_hz must be > 0, got {self.control_hz}")
        if self.model_horizon < 1:
            raise ValueError(f"model_horizon must be >= 1, got {self.model_horizon}")
        if not 1 <= self.replan_steps <= self.model_horizon:
            raise ValueError(f"replan_steps must be in 1..{self.model_horizon}, got {self.replan_steps}")

    @property
    def step_time_s(self) -> float:
        return 1.0 / self.control_hz

    @property
    def max_joint_step_rad(self) -> float:
        return self.max_joint_speed_rad_s / self.control_hz


@dataclass(frozen=True)
class RunConfig:
    left: ArmConfig
    right: ArmConfig
    cameras: CameraConfig
    server: PolicyServerConfig = field(default_factory=PolicyServerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    prompt: str = "pick up the red cube and place it on the white plate"
    stats_window: int = 30


DEFAULT_RUN_CONFIG = RunConfig(
    left=ArmConfig(
        name="left",
        robot_host="192.168.0.113",
        gripper=GripperSerialConfig(port="/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG0323G5-if00-port0"),
        # HOME_JOINTS_LEFT of the teleop/recording pipeline (episode start pose).
        home_joints=(-1.6553, -1.5411, -1.3607, -1.7022, 1.6544, 3.0440),
    ),
    right=ArmConfig(
        name="right",
        robot_host="192.168.0.112",
        gripper=GripperSerialConfig(port="/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG04GZCT-if00-port0"),
        home_joints=(1.6462, -1.5214, 1.6093, -1.8072, -1.4313, 0.0029),
    ),
    cameras=CameraConfig(
        cam_high="243222075565",  # D435i, top view
        cam_left_wrist="261122276163",  # D405-B, left gripper (sees the green box)
        cam_right_wrist="261122275392",  # D405-A, right gripper (sees the pink cube)
    ),
)


@dataclass(frozen=True)
class PrefetchConfig:
    """Async chunk prefetch (ur3_bimanual_inference_prefetch.py)."""

    # Fire the next request when this many steps of the current chunk remain.
    # 2 steps (133 ms at 15 Hz) cover the measured ~66 ms round trip.
    prefetch_lead: int = 2
    # Linearly cross-fade the first N rows of a new chunk from the last commanded row.
    blend_steps: int = 2
    # Skip the rows of a new chunk that elapsed between its observation and its adoption.
    chunk_align: bool = True
    # Execute chunk rows 0, stride, 2*stride, ...: motion runs stride times faster at the
    # same control rate. Lead, blend, replan, and alignment count executed (strided) steps.
    stride: int = 1

    def strided_horizon(self, model_horizon: int) -> int:
        return -(-model_horizon // self.stride)  # ceil

    def validate(self, control: ControlConfig) -> None:
        if not 1 <= self.stride < control.model_horizon:
            raise ValueError(f"stride must be in 1..{control.model_horizon - 1}, got {self.stride}")
        strided = self.strided_horizon(control.model_horizon)
        max_lead = min(control.replan_steps, strided)
        if not 1 <= self.prefetch_lead <= max_lead:
            raise ValueError(f"prefetch_lead must be in 1..{max_lead} "
                             f"(min of replan_steps and strided horizon {strided}), got {self.prefetch_lead}")
        if not 0 <= self.blend_steps < strided:
            raise ValueError(f"blend_steps must be in 0..{strided - 1}, got {self.blend_steps}")


# Recording rate of ur3-test: one action row = 1/DATASET_FPS s of demonstrated motion.
DATASET_FPS = 15.0


@dataclass(frozen=True)
class SmoothPlaybackConfig:
    """Dense, time-based chunk playback (ur3_bimanual_inference_smooth.py)."""

    # Playback speed multiple: rows are consumed at DATASET_FPS * speed rows/s.
    speed: float = 4.0
    # servoJ command rate. servo_hz = DATASET_FPS * speed plays every row once.
    servo_hz: float = 60.0
    # Rows of each chunk played before switching to the next one (<= model_horizon).
    replan_rows: int = 32
    # Request the next chunk when this much playback time of the current chunk remains
    # (must exceed the ~70 ms round trip).
    prefetch_lead_s: float = 0.15
    # Cosine cross-fade from the still-advancing old chunk into the new one.
    blend_s: float = 0.2
    # Skip the rows that elapsed between the observation and the switch.
    chunk_align: bool = True
    # Recording rate of the served checkpoint's dataset (rows per second of demonstration).
    dataset_fps: float = DATASET_FPS
    # "position": chunk rows are absolute joint targets. "velocity": rows are joint velocities
    # (rad/s); each adopted chunk is integrated from the last commanded position.
    action_mode: str = "position"
    # Observation gripper value: False = commanded state (1 closed), True = measured opening
    # (0x0202 / 1000, 0.5 = open command), polled at gripper_poll_hz.
    observe_gripper_opening: bool = False
    gripper_poll_hz: float = 15.0
    # > 0: a session starts only if every left joint is within this of ArmConfig.home_joints.
    left_rest_tolerance_rad: float = 0.0

    @property
    def row_rate(self) -> float:
        return self.dataset_fps * self.speed

    def validate(self, model_horizon: int) -> None:
        if self.speed <= 0 or self.servo_hz <= 0:
            raise ValueError(f"speed and servo_hz must be > 0, got {self.speed}, {self.servo_hz}")
        if not 2 <= self.replan_rows <= model_horizon:
            raise ValueError(f"replan_rows must be in 2..{model_horizon}, got {self.replan_rows}")
        lead_rows = self.prefetch_lead_s * self.row_rate
        if not 0 < lead_rows < self.replan_rows - 1:
            raise ValueError(
                f"prefetch_lead_s {self.prefetch_lead_s} = {lead_rows:.1f} rows at speed {self.speed:g}; "
                f"must be in (0, {self.replan_rows - 1}) rows"
            )
        if self.blend_s < 0:
            raise ValueError(f"blend_s must be >= 0, got {self.blend_s}")
        if self.action_mode not in ("position", "velocity"):
            raise ValueError(f"action_mode must be 'position' or 'velocity', got {self.action_mode!r}")


@dataclass(frozen=True)
class ApproachSlowdownConfig:
    """Slow playback before a predicted gripper close (ur3_bimanual_inference_approach.py).

    Distances are in chunk rows (1 row = 1/DATASET_FPS s of demonstration)."""

    slow_speed: float = 1.0  # playback speed multiple close to the grasp
    slow_start_rows: float = 24.0  # begin slowing when the close is this many rows ahead
    slow_full_rows: float = 8.0  # at slow_speed from this many rows ahead through the close
    speed_slew_per_s: float = 6.0  # max change of the speed multiple per second
    # Sources of the target speed (the slower one wins):
    use_model: bool = True  # predicted gripper close in the current chunk (slow_*_rows)
    use_depth: bool = False  # wrist D405 distance to the nearest surface below the fingertips
    depth_far_m: float = 0.30  # full speed at or beyond this distance
    depth_near_m: float = 0.20  # slow_speed at or within this distance (fingertips ~0.13-0.16 m)
    depth_max_age_s: float = 0.2  # an older reading counts as missing (-> slow)

    def validate(self, fast_speed: float) -> None:
        if not (self.use_model or self.use_depth):
            raise ValueError("enable at least one of use_model / use_depth")
        if self.use_depth and not 0 < self.depth_near_m < self.depth_far_m:
            raise ValueError(f"need 0 < depth_near_m < depth_far_m, got {self.depth_near_m}, {self.depth_far_m}")
        if not 0 < self.slow_speed <= fast_speed:
            raise ValueError(f"slow_speed must be in (0, speed={fast_speed:g}], got {self.slow_speed}")
        if not 0 <= self.slow_full_rows < self.slow_start_rows:
            raise ValueError(f"need 0 <= slow_full_rows < slow_start_rows, got {self.slow_full_rows}, "
                             f"{self.slow_start_rows}")
        if self.speed_slew_per_s <= 0:
            raise ValueError(f"speed_slew_per_s must be > 0, got {self.speed_slew_per_s}")
