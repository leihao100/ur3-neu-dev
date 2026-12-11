"""RealSense pipeline start: waits out a camera another program is using, and resets a half-alive one.

Busy (errno 16, VIDIOC_S_FMT "Device or resource busy"): another process has the camera open (a live
viewer, a pick.py still running in another terminal, another user's program). A hardware reset does not
help then - it only cuts that program's stream - so this waits up to BUSY_WAIT_S, trying again every
second, and then says so.

Half-alive (any other start failure): after a USB drop-out and re-enumeration a D405 can come back listed
but refusing every stream format (errno 5). hardware_reset() reboots the camera firmware and fixes it;
this does that once, waits for the camera to re-appear and keeps trying while its video nodes settle (a
start right after it re-appears can still hit the old /dev/videoN: "No such file or directory").
"""

import time

import pyrealsense2 as rs

REENUM_TIMEOUT_S = 15.0
BUSY_WAIT_S = 20.0


def _find(serial):
    for d in rs.context().query_devices():
        try:
            if d.get_info(rs.camera_info.serial_number) == serial:
                return d
        except RuntimeError:  # another camera that cannot be queried right now
            continue
    return None


def _busy(exc) -> bool:
    t = str(exc)
    return "errno=16" in t or "resource busy" in t.lower()


def _retry(pipe, cfg, seconds):
    """pipe.start(cfg) every second until it works or `seconds` pass -> (profile or None, last error)."""
    deadline, last = time.monotonic() + seconds, None
    while True:
        try:
            return pipe.start(cfg), None
        except RuntimeError as exc:
            last = exc
        if time.monotonic() > deadline:
            return None, last
        time.sleep(1.0)


def start(pipe: rs.pipeline, cfg: rs.config, serial: str) -> rs.pipeline_profile:
    """pipe.start(cfg); a busy camera is waited for, a half-alive one is hardware-reset (once)."""
    try:
        return pipe.start(cfg)
    except RuntimeError as exc:
        if _find(serial) is None:
            raise RuntimeError(f"RealSense {serial} not connected ({exc})") from exc
        if _busy(exc):
            print(f"[camera] {serial} is in use by another program; waiting up to {BUSY_WAIT_S:.0f} s "
                  "(close any live viewer / other script using it)")
            profile, last = _retry(pipe, cfg, BUSY_WAIT_S)
            if profile is not None:
                return profile
            raise RuntimeError(f"RealSense {serial} is still in use by another program after {BUSY_WAIT_S:.0f} s "
                               f"({last}); close it - `sudo fuser -v /dev/video*` shows which process has it "
                               "(sudo: also other users' processes)") from exc
        print(f"[camera] {serial} failed to start ({exc}); hardware reset and retry")
        _find(serial).hardware_reset()
        time.sleep(3.0)  # it drops off USB first
        deadline = time.monotonic() + REENUM_TIMEOUT_S
        while _find(serial) is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"RealSense {serial} did not come back after a hardware reset") from exc
            time.sleep(0.5)
        profile, last = _retry(pipe, cfg, REENUM_TIMEOUT_S)  # (its video nodes can take a moment to settle)
        if profile is None:
            raise RuntimeError(f"RealSense {serial} came back after a hardware reset but does not start: {last}") from exc
        return profile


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
