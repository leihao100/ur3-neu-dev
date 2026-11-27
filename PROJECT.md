# PROJECT.md

Project-specific context that supplements `AGENTS.md`.

`AGENTS.md` is fixed across projects.
`PROJECT.md` accumulates what is specific to this one.

Update this file when a new project-specific constraint, environment
detail, or convention is discovered during work.

Do not duplicate:
- verified architecture → `docs/`;
- current work → `plan.md`;
- unresolved problems → `issues.md`.

## Template

- Initialized from (source, version, or commit): explicit-agent 0.1.0 (~/AgentTemplate a01ed26)
- Last synced to (source, version, or commit): explicit-agent 0.1.0 (~/AgentTemplate a01ed26)
- Last applied migration id (see the template's `migrations.json`): 0

## Purpose

What this project is for and who it serves.

UR3 teleoperation, LeRobot data recording/cleaning, and Pi0.5 policy
inference clients for single-arm and bimanual UR3 setups. Policies are
trained and served from `/home/yuhao/pi/openpi-fintune`.

## Environment

- Platform / hardware:
  - Linux workstation, RTX 5090 (policy server runs locally on port 8000).
  - Left UR3 `192.168.0.113` (URSoftware 3.15.3); right UR3 `192.168.0.112`
    (PolyScope 3.4.5); both via `enp129s0` (host `192.168.0.100`, static
    host routes). Previously `192.168.0.3` / `192.168.0.2`.
  - Grippers: DH Robotics AG-105, Modbus RTU over two FTDI RS485 adapters
    (`/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_{BG04GZCT,BG0323G5}-if00-port0`).
  - Cameras (since 2026-10-19, all RealSense, opened by serial with
    pyrealsense2): `cam_high` D435i `243222075565`; `cam_left_wrist` D405
    `261122276163` (sees the green box); `cam_right_wrist` D405
    `261122275392` (sees the pink cube). Both D405 on USB 3 (5 Gb/s, buses
    4-3 / 4-6). The serials in `/dev/v4l/by-id` are USB descriptors
    (e.g. `261923070462`), not RealSense serials. D405s on this machine have
    come up on USB 2.1 with zero frames; check `usb_type_descriptor` first.
- Shared with (other users or projects on the same account or machine):
  multi-user machine (`jingwu`, `cizhang`, `juyi`, `yuhao`).
- Constraints imposed by the environment:
  - `/dev/video*` are `root:video`, `/dev/ttyUSB*` are `root:dialout`;
    `yuhao` is in both groups (since 2026-10-19).
  - The `spacemouse-ur` conda env described in `CLAUDE.md` does not exist on
    this machine. The bimanual client uses `.venv/` (uv, CPython 3.11 with
    tkinter): `ur_rtde`, `pyserial`, `opencv-python`, `pillow`, and
    `openpi-client` installed editable from
    `../openpi-fintune/packages/openpi-client` (plus `typing_extensions`,
    `tree`, `dm-tree`, `pyrealsense2` 2.59.1). `/usr/bin/python3.12` has no tkinter.

## Credentials

Services that require a scoped identity in this project (git remotes,
package registries, model hubs, cloud APIs).

| Service | Scope | Source | Notes |
|---|---|---|---|
| Hugging Face Hub (`LGG100/ur3-test-32`) | public model repo | none (anonymous, `HF_TOKEN` unset) | downloaded to `/home/yuhao/pi/ckpts/ur3-test-32` |
| Hugging Face Hub (`LGG100/pi05_optical_bench_lora_h32`) | public model repo | none (anonymous, `HF_TOKEN` unset) | downloaded to `/home/yuhao/pi/ckpts/pi05_optical_bench_lora_h32` |
| Hugging Face Hub (`LGG100/ur3_pick_place_dual_lora_v1`) | public model repo | none (anonymous, `HF_TOKEN` unset) | `checkpoints/9999` params + assets and docs only, in `/home/yuhao/pi/ckpts/ur3_pick_place_dual_lora_v1` |
| Hugging Face Hub (`JingwuLuo/UR3-pick-and-place`) | public dataset (raw HDF5) | none (anonymous) | one episode (0019) read for recording parameters |

Do not assume a global or default identity applies.
See `AGENTS.md` → Credentials and Environment Isolation.

Do not record token values or other secrets here.

## Project-Specific Constraints

Rules that apply only to this project, in addition to `AGENTS.md`.

## Onboarding

What a new contributor must read or know before making the first change.

- `CLAUDE.md` / `README.md` describe the single-arm scripts.
- `docs/bimanual_inference.md` describes the bimanual inference client and
  its server protocol.
