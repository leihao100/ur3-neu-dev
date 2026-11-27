"""DH Robotics AG-105 gripper over Modbus RTU (RS485).

Register map: DH "AG系列操作说明书_MODBUS_v2.6" (in https://github.com/han-xudong/pyDHgripper docs/).
The AG series has no Modbus speed register; speed follows the force setting.
"""

import struct
import time
from threading import Lock

import serial

from bimanual.config import GripperSerialConfig

# DH AG Modbus register map.
REG_INITIALIZE = 0x0100  # 0x01: one-direction init with saved stroke; 0xA5: full recalibration
REG_FORCE = 0x0101  # 20-100 %
REG_POSITION = 0x0103  # 0-1000 permille of stroke, 1000 = fully open
REG_INIT_STATE = 0x0200  # 0 not initialized, 1 initialized, 2 initializing
REG_GRIP_STATE = 0x0201  # 0 moving, 1 reached, 2 object caught, 3 object dropped
REG_CURRENT_POSITION = 0x0202

FUNC_READ_HOLDING = 0x03
FUNC_WRITE_SINGLE = 0x06

POSITION_CLOSED = 0


def _crc16_modbus(frame: bytes) -> bytes:
    crc = 0xFFFF
    for byte in frame:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return struct.pack("<H", crc)


class DHGripper:
    def __init__(self, config: GripperSerialConfig) -> None:
        self._config = config
        self._serial = serial.Serial(
            port=config.port,
            baudrate=config.baudrate,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
            timeout=config.timeout_s,
        )
        # The control thread (commands) and GripperOpeningMonitor (reads) share the port.
        self._lock = Lock()

    def _transact(self, function: int, register: int, value: int, response_length: int) -> bytes:
        with self._lock:
            return self._transact_unlocked(function, register, value, response_length)

    def _transact_unlocked(self, function: int, register: int, value: int, response_length: int) -> bytes:
        # Every request used here is idempotent (single-register read or write), so a
        # missing or corrupt response is resent.
        body = struct.pack(">BBHH", self._config.slave_id, function, register, value)
        frame = body + _crc16_modbus(body)
        for attempt in range(1 + self._config.max_retries):
            self._serial.reset_input_buffer()
            self._serial.write(frame)
            self._serial.flush()
            response = self._serial.read(response_length)
            if len(response) == response_length and _crc16_modbus(response[:-2]) == response[-2:]:
                return response
            print(f"[Gripper {self._config.port}] bad response (attempt {attempt + 1}) to "
                  f"func=0x{function:02X} reg=0x{register:04X}: {response.hex() or 'empty'}")
        raise IOError(
            f"[Gripper {self._config.port}] no valid response to func=0x{function:02X} "
            f"reg=0x{register:04X} after {1 + self._config.max_retries} attempts"
        )

    def _write_register(self, register: int, value: int) -> None:
        # The write-single response echoes the request (8 bytes).
        self._transact(FUNC_WRITE_SINGLE, register, value, 8)

    def _read_register(self, register: int) -> int:
        # Response: id, func, byte count (2), value (2), crc (2).
        response = self._transact(FUNC_READ_HOLDING, register, 1, 7)
        return struct.unpack(">H", response[3:5])[0]

    def initialize(self) -> None:
        """Home the gripper (blocks until done), then apply the force setting."""
        self._write_register(REG_INITIALIZE, 0x01)
        time.sleep(self._config.init_settle_s)
        deadline = time.monotonic() + self._config.init_timeout_s
        while self._read_register(REG_INIT_STATE) != 1:
            if time.monotonic() > deadline:
                raise TimeoutError(f"[Gripper {self._config.port}] initialization timed out")
            time.sleep(0.1)
        self._write_register(REG_FORCE, self._config.force_percent)

    def set_low_latency(self) -> bool:
        """FTDI low-latency mode: a register read takes ~4 ms instead of ~15 ms (jingwu UR3 PROJECT.md).
        Returns False if the driver refuses (needs the ASYNC_LOW_LATENCY ioctl)."""
        try:
            self._serial.set_low_latency_mode(True)
            return True
        except (OSError, ValueError, NotImplementedError):
            return False

    def ensure_initialized(self) -> None:
        """Home only if the jaw is not initialized yet (homing waits init_settle_s and moves the jaw)."""
        if self._read_register(REG_INIT_STATE) == 1:
            self._write_register(REG_FORCE, self._config.force_percent)
        else:
            self.initialize()

    def open_jaw(self) -> None:
        self._write_register(REG_POSITION, self._config.open_position)

    def read_target_position(self) -> int:
        return self._read_register(REG_POSITION)

    def move_to(self, position: int) -> None:
        """Jaw to `position` permille of the stroke (0 closed, 1000 fully open); returns at once."""
        self._write_register(REG_POSITION, int(max(0, min(1000, position))))

    def close_jaw(self) -> None:
        self._write_register(REG_POSITION, POSITION_CLOSED)

    def read_position(self) -> int:
        return self._read_register(REG_CURRENT_POSITION)

    def read_grip_state(self) -> int:
        return self._read_register(REG_GRIP_STATE)

    def shutdown(self) -> None:
        if self._serial.is_open:
            self._serial.close()
