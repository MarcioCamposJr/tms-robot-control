from math import degrees, isfinite
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from robot.robots.elfin.elfin_connection import (
    ElfinConnection,
    MotionState,
)
from robot.robots.robot import Robot


class Elfin(Robot):
    """
    The class for communicating with Elfin robot.
    """

    # Allow updates every PID cycle and pace ServoP inside the driver.
    dynamic_motion_interval = 0.0
    STANDBY_TIMEOUT_S = 1.0
    SERVO_PERIOD_S = 0.05
    SERVO_LOOKAHEAD_S = 0.05
    MAX_TRANSLATION_STEP_MM = 4.0
    MAX_ROTATION_STEP_DEG = 1.5

    def __init__(
        self, ip, use_new_api=False, *, tcp_name=ElfinConnection.DEFAULT_TCP,
        motion_mode="waypoint",
    ):
        if motion_mode not in ("waypoint", "servop"):
            raise ValueError(f"Invalid Elfin motion_mode: {motion_mode!r}")

        self.use_new_api = use_new_api
        self._use_servop = use_new_api and motion_mode == "servop"
        self.track_linear_move_completion = use_new_api
        self.connection = ElfinConnection(
            ip=ip,
            use_new_api=use_new_api,
            tcp_name=tcp_name,
        )
        self._last_dynamic_target = None
        self._servo_active = False
        self._servo_updated_at = None
        self._last_servo_target = None
        self._servo_tcp = None

    # Connection
    def connect(self):
        with self.connection.lock:
            was_streaming = self._servo_active and not self.connection.connected
            if not self.connection.connect():
                return False
            if was_streaming:
                return self.stop_robot()
            return True

    def disconnect(self):
        return self.connection.disconnect()

    def is_connected(self):
        return self.connection.connected

    # Initialization
    def initialize(self):
        pass

    # Robot state
    def get_pose(self):
        return self.connection.get_pose()

    def is_moving(self):
        state = self.connection.get_motion_state()
        if state in (MotionState.ERROR, MotionState.UNKNOWN):
            return None
        return state == MotionState.IN_MOTION

    def is_error_state(self):
        state = self.connection.get_motion_state()
        if state == MotionState.UNKNOWN:
            return None
        return state == MotionState.ERROR

    def read_force_sensor(self):
        return self.connection.read_force_sensor()

    # Movement
    def move_linear(self, target, speed_ratio):
        self._last_dynamic_target = None
        if self._servo_active and not self.prepare_linear_move():
            return False
        success = self.connection.set_speed_ratio(speed_ratio)
        if not success:
            return False

        # After sending the speed command, wait for a while, as it takes a moment for the robot to actually change speed.
        #
        # XXX: This seems to not be enough time for at least Elfin's new (Linux-based) version to fully change speed,
        # resulting in a speed gradient. However, it's better than not waiting at all, and the current design, where
        # there is a main loop that is periodically called, does not work that well with longer waiting times, as it
        # delays the main loop.
        sleep(0.1)

        return self.connection.move_linear(target)

    def dynamic_motion(self, target, speed_ratio):
        if self._use_servop:
            with self.connection.lock:
                return self._update_servo(target, speed_ratio)

        if not self.connection.set_speed_ratio(speed_ratio):
            return False
        if self.use_new_api:
            target = self._smooth_dynamic_target(target)
        return self.connection.move_linear(target)

    def _smooth_dynamic_target(self, target):
        if self._last_dynamic_target is None:
            self._last_dynamic_target = list(target)
            return list(target)

        previous = self._last_dynamic_target
        smoothed = []
        for idx, target_value in enumerate(target):
            previous_value = previous[idx]
            blended = previous_value + 0.35 * (
                target_value - previous_value
            )

            max_step = (
                self.MAX_TRANSLATION_STEP_MM
                if idx < 3
                else self.MAX_ROTATION_STEP_DEG
            )
            delta = blended - previous_value
            if delta > max_step:
                blended = previous_value + max_step
            elif delta < -max_step:
                blended = previous_value - max_step

            smoothed.append(blended)

        self._last_dynamic_target = smoothed
        return smoothed

    def _update_servo(self, target, speed_ratio):
        try:
            target = np.asarray(target, dtype=float)
        except (TypeError, ValueError):
            return self._abort_servo("Invalid ServoP target")
        if (
            target.shape != (6,)
            or not np.isfinite(target).all()
            or not isfinite(speed_ratio)
            or not 0.01 <= speed_ratio <= 1
        ):
            return self._abort_servo("Invalid ServoP target or speed ratio")

        now = monotonic()
        period = self.SERVO_PERIOD_S
        if (
            self._last_servo_target is not None
            and now - self._servo_updated_at < period
        ):
            return True

        if self._servo_active and self._servo_updated_at is None:
            return self._abort_servo("Previous ServoP stop was not confirmed")

        if not self._servo_active:
            if self.connection.get_controller_state() != self.connection.STANDBY:
                return self._abort_servo("Controller is not in Standby")
            self._servo_tcp = self.connection.get_waypoint_tcp()
            if self._servo_tcp is None:
                return self._abort_servo("Could not read the calibrated WayPoint TCP")

        values = self.connection.get_actual_position()
        if (
            values is None
            or not np.allclose(values[12:18], self._servo_tcp, rtol=0, atol=0.001)
            or not np.allclose(values[18:24], 0, atol=0.001)
        ):
            return self._abort_servo("ServoP requires the calibrated WayPoint TCP and Base frame active")

        actual = np.asarray(values[6:12])
        if not self._servo_active:
            # A lost acknowledgement leaves the controller's motion state unknown.
            self._servo_active = True
            self._servo_updated_at = monotonic()
            self.connection.response_timeout = period
            if not self.connection.start_servo(period, self.SERVO_LOOKAHEAD_S):
                return self._abort_servo("Could not start ServoP")

        deadline = self._servo_updated_at + 2 * self.SERVO_PERIOD_S
        if monotonic() >= deadline:
            return self._abort_servo("Missed the ServoP update deadline")

        controller_state = self.connection.get_controller_state()
        if controller_state == self.connection.STANDBY and self._last_servo_target is None:
            if monotonic() < deadline:
                return True  # Wait for the controller to enter servo motion.
            return self._abort_servo("ServoP did not enter motion before its deadline")
        if controller_state != self.connection.MOVING:
            return self._abort_servo("Controller left servo motion")

        step = self._next_servo_target(actual, target, speed_ratio)
        if step is None:
            return self._abort_servo("ServoP position lag exceeded the step limit")
        sent_at = monotonic()
        if sent_at >= deadline:
            return self._abort_servo("Missed the ServoP update deadline")
        if not self.connection.move_servo(step, self._servo_tcp):
            return self._abort_servo("Controller rejected the ServoP target")

        self._servo_updated_at = sent_at
        self._last_servo_target = step
        return True

    def _next_servo_target(self, actual, target, speed_ratio):
        previous = self._last_servo_target
        if previous is None:
            return actual

        previous_rotation = Rotation.from_euler("xyz", previous[3:], degrees=True)
        actual_rotation = Rotation.from_euler("xyz", actual[3:], degrees=True)
        if (
            np.linalg.norm(previous[:3] - actual[:3]) > self.MAX_TRANSLATION_STEP_MM
            or degrees((actual_rotation.inv() * previous_rotation).magnitude())
            > self.MAX_ROTATION_STEP_DEG
        ):
            return None

        shift = target[:3] - previous[:3]
        rotation = previous_rotation.inv() * Rotation.from_euler(
            "xyz", target[3:], degrees=True
        )
        distance = np.linalg.norm(shift)
        angle = degrees(rotation.magnitude())
        translation_scale = (
            min(0.35, self.MAX_TRANSLATION_STEP_MM * speed_ratio / distance)
            if distance else 0.0
        )
        rotation_scale = (
            min(0.35, self.MAX_ROTATION_STEP_DEG * speed_ratio / angle)
            if angle else 0.0
        )
        orientation = (
            previous_rotation * Rotation.from_rotvec(rotation.as_rotvec() * rotation_scale)
        ).as_euler("xyz", degrees=True)
        orientation = previous[3:] + (orientation - previous[3:] + 180) % 360 - 180
        return np.r_[previous[:3] + shift * translation_scale, orientation]

    def prepare_linear_move(self):
        if not self.use_new_api:
            return super().prepare_linear_move()

        if self._servo_active:
            if not self.stop_robot():
                return False
        else:
            state = self.connection.get_controller_state()
            if state == self.connection.STANDBY:
                return True
            if state != self.connection.STOPPING and not self.stop_robot():
                return False

        deadline = monotonic() + self.STANDBY_TIMEOUT_S
        while (remaining := deadline - monotonic()) > 0:
            state = self.connection.get_controller_state(timeout=remaining)
            if state == self.connection.STANDBY:
                return True
            if state not in (self.connection.MOVING, self.connection.STOPPING):
                break
            sleep(0.01)

        print("Elfin did not confirm Standby before the linear move")
        return False

    def start_linear_move(self, target, speed_ratio):
        if self.use_new_api:
            return self.move_linear(target, speed_ratio)
        return super().start_linear_move(target, speed_ratio)

    def motion_requires_stop(self, cycle_succeeded):
        with self.connection.lock:
            return self._servo_active and (
                not cycle_succeeded
                or self._servo_updated_at is None
                or monotonic() - self._servo_updated_at >= 2 * self.SERVO_PERIOD_S
            )

    def _abort_servo(self, reason):
        print(f"Error: {reason}")
        if self._servo_active:
            self.stop_robot()
        return False

    def move_circular(self, start_position, waypoint, target, speed_ratio):
        if self._servo_active and not self.prepare_linear_move():
            return False
        success = self.connection.set_speed_ratio(speed_ratio)
        if not success:
            return False

        # After sending the speed command, wait for a while, as it takes a moment for the robot to actually change speed.
        #
        # XXX: This seems to not be enough time for at least Elfin's new (Linux-based) version to fully change speed,
        # resulting in a speed gradient. However, it's better than not waiting at all, and the current design, where
        # there is a main loop that is periodically called, does not work that well with longer waiting times, as it
        # delays the main loop.
        sleep(0.1)

        return self.connection.move_circular(start_position, waypoint, target)

    def stop_robot(self):
        with self.connection.lock:
            success = self.connection.stop_robot()
            self._last_dynamic_target = None
            if success:
                self._servo_active = False
                self.connection.response_timeout = None
            self._servo_updated_at = None
            self._last_servo_target = None
            self._servo_tcp = None

        # After the stop command, it takes some milliseconds for the robot to stop. Wait for that time.
        sleep(0.05)

        return success

    def enable_free_drive(self):
        if self._servo_active and not self.prepare_linear_move():
            return False
        success = self.connection.enable_assistive_robot()
        return success

    def disable_free_drive(self):
        success = self.connection.disable_assistive_robot()
        return success

    # Destruction and cleanup
    def close(self):
        self.stop_robot()
        self.disconnect()

    def clean_errors(self):
        if self._servo_active:
            if not self.stop_robot():
                return False
        else:
            self.connection.stop_robot()
        sleep(0.5)
        self.connection.clean_errors()
        sleep(1)
        self.connection.power_on_robot()
