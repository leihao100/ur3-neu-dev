"""Turn a joint-velocity action chunk into a joint-position chunk for servoJ playback."""

import numpy as np

from bimanual.policy_client import GRIPPER_COLUMNS


def integrate_velocity_chunk(velocities: np.ndarray, anchor: np.ndarray, start_row: float, dt_s: float) -> np.ndarray:
    """velocities: (H, 14) rows [L6 rad/s, Lg cmd, R6 rad/s, Rg cmd], row r applied from r to r+1.
    Returns (H, 14) rows where joint columns are positions: row r = position after r rows, and the
    (fractional) start_row lands exactly on `anchor` joints. Gripper columns are copied unchanged."""
    joint_columns = [c for c in range(velocities.shape[1]) if c not in GRIPPER_COLUMNS]
    travelled = np.zeros_like(velocities)
    travelled[1:] = np.cumsum(velocities[:-1] * dt_s, axis=0)  # position change after r rows
    lower = int(np.floor(start_row))
    upper = min(lower + 1, velocities.shape[0] - 1)
    fraction = start_row - lower
    at_start = (1.0 - fraction) * travelled[lower] + fraction * travelled[upper]
    positions = velocities.copy()
    positions[:, joint_columns] = anchor[joint_columns] + travelled[:, joint_columns] - at_start[joint_columns]
    return positions
