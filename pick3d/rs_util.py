"""RealSense pipeline start with one automatic hardware reset.

After a USB drop-out and re-enumeration a D405 can come back half-alive: it is listed, but
setting any stream format fails (xioctl VIDIOC_S_FMT errno=5). hardware_reset() reboots the
camera firmware and fixes it; this does that once, waits for the camera to re-appear and
starts again.
"""

import time

import pyrealsense2 as rs

REENUM_TIMEOUT_S = 15.0


def _find(serial):
    for d in rs.context().query_devices():
        try:
            if d.get_info(rs.camera_info.serial_number) == serial:
                return d
        except RuntimeError:  # another camera that cannot be queried right now
            continue
    return None


def start(pipe: rs.pipeline, cfg: rs.config, serial: str) -> rs.pipeline_profile:
    """pipe.start(cfg); on failure hardware-reset camera `serial`, wait for it, try once more."""
    try:
        return pipe.start(cfg)
    except RuntimeError as exc:
        dev = _find(serial)
        if dev is None:
            raise RuntimeError(f"RealSense {serial} not connected ({exc})") from exc
        print(f"[camera] {serial} failed to start ({exc}); hardware reset and retry")
        dev.hardware_reset()
        time.sleep(3.0)  # it drops off USB first
        deadline = time.monotonic() + REENUM_TIMEOUT_S
        while _find(serial) is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"RealSense {serial} did not come back after a hardware reset") from exc
            time.sleep(0.5)
        time.sleep(1.0)
        return pipe.start(cfg)


def set_preset(sensor, name: str) -> str:
    """Set the depth visual preset whose description matches `name` (case-insensitive), e.g.
    "High Accuracy". Returns the preset now active, or a note if none matched."""
    if not sensor.supports(rs.option.visual_preset):
        return "no visual presets"
    r = sensor.get_option_range(rs.option.visual_preset)
    for v in range(int(r.min), int(r.max) + 1):
        try:
            desc = sensor.get_option_value_description(rs.option.visual_preset, v)
        except RuntimeError:
            continue
        if desc and desc.lower() == name.lower():
            sensor.set_option(rs.option.visual_preset, v)
            return desc
    return f"preset {name!r} not offered (kept {sensor.get_option_value_description(rs.option.visual_preset, sensor.get_option(rs.option.visual_preset))})"


def set_options(sensor, **opts) -> list:
    """sensor.set_option for each supported rs.option name=value; returns 'name=value' strings set.
    Note: these persist in the camera until it is power-cycled (other programs see them too)."""
    done = []
    for k, v in opts.items():
        opt = getattr(rs.option, k)
        if sensor.supports(opt):
            sensor.set_option(opt, float(v))
            done.append(f"{k}={sensor.get_option(opt):g}")
    return done


def color_intrinsics(device, width: int, height: int):
    """Colour-stream intrinsics of `device` at a resolution (any fps / format), or None."""
    for s in device.query_sensors():
        for p in s.get_stream_profiles():
            if p.stream_type() == rs.stream.color:
                v = p.as_video_stream_profile()
                if (v.width(), v.height()) == (width, height):
                    return v.get_intrinsics()
    return None


def wait_frames(pipe, timeout_ms: int = 10000):
    """pipe.wait_for_frames() replacement: polls try_wait_for_frames in 100 ms steps.

    With pyrealsense2 2.59 the blocking wait_for_frames(5000) on the D435i colour+depth 1280x720@15
    pipeline timed out every time (2026-10-23) while the very same pipeline delivered ~13 framesets/s
    to a callback and to try_wait_for_frames - polling is reliable."""
    t_end = time.monotonic() + timeout_ms / 1000.0
    while True:
        ok, frames = pipe.try_wait_for_frames(100)
        if ok:
            return frames
        if time.monotonic() > t_end:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
