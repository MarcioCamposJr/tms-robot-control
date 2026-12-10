import time
from enum import Enum
from math import isfinite
from socket import AF_INET, SOCK_STREAM, socket
from threading import RLock


class MotionState(Enum):
    FREE_TO_MOVE = 0
    IN_MOTION = 1
    WAITING_FOR_EXECUTION = 2
    ERROR = 3
    UNKNOWN = 4


class ReferenceFrame(Enum):
    ROBOT = 0
    TOOL = 1


class ElfinConnection:
    PORT = 10003
    REQUEST_ENDING_CHARS = ",;"
    RESPONSE_LENGTH = 1024
    ROBOT_ID = 0
    DEFAULT_TCP = "TCP_5coil"
    BASE_UCS = "Base"
    RESPONSE_TIMEOUT_S = 1.0
    STOPPING = 27
    STANDBY = 33
    MOVING = 25

    def __init__(self, ip, use_new_api, *, tcp_name=DEFAULT_TCP):
        """
        Class for low-level communication with Elfin robot.

        This class follows "HansRobot Communication Protocol Interface".
        """
        self.ip = ip
        self.use_new_api = use_new_api
        if use_new_api and (
            not isinstance(tcp_name, str)
            or not tcp_name.strip()
            or any(char in tcp_name for char in ",;\r\n")
        ):
            raise ValueError(f"Invalid Elfin TCP name: {tcp_name!r}")
        self.tcp_name = tcp_name
        self.response_timeout = None
        self.lock = RLock()

        self.connected = False
        self.socket = None

    def connect(self):
        """
        Connects to the robot.

        :return: True if successful, otherwise False.
        """
        if self.connected:
            print("Already connected to the robot")
            return True

        try:
            new_socket = socket(AF_INET, SOCK_STREAM)
            if self.response_timeout is not None:
                new_socket.settimeout(self.RESPONSE_TIMEOUT_S)
            new_socket.connect((self.ip, self.PORT))
            new_socket.settimeout(None)

            self.socket = new_socket
            self._last_speed_ratio = None
            self.connected = True
        except:
            print("Failed to connect to the robot")

        return self.connected

    def disconnect(self):
        """
        Disconnects from the robot.

        :return: True if successful, otherwise False.
        """
        success = False

        if not self.connected:
            print("Not connected to the robot, therefore cannot disconnect")
            return success

        try:
            self.socket.close()
            self.connected = False
            success = True
        except:
            print("Failed to disconnect from the robot")

        return success

    def _send_and_receive(self, request, verbose=False, *, timeout=None):
        timeout = self.response_timeout if timeout is None else timeout
        if timeout is not None:
            with self.lock:
                return self._request_with_timeout(request, timeout, verbose)

        if verbose:
            print("Sending request: {}".format(request))

        full_request = request + self.REQUEST_ENDING_CHARS
        try:
            # Send the request to the robot.
            self.socket.sendall(full_request.encode("utf-8"))

            # Receive the response from the robot.
            response = self.socket.recv(self.RESPONSE_LENGTH).decode("utf-8").split(",")

        except (BrokenPipeError, ConnectionResetError, TimeoutError) as e:
            print("Robot connection error: {}".format(e))
            self.connected = False
            return False, None

        # Process the response.
        command = response[0]
        status = response[1]
        error_code = response[2]

        if status == "OK":
            success = True

        elif status == "Fail":
            print(
                "The command {} returned the error code: {}".format(command, error_code)
            )
            success = False

        else:
            print("Unknown status")
            success = False

        if verbose and success:
            print("Done.")

        # XXX: Params returned by Elfin start from element 2 if the command was
        #   successful, otherwise element 2 is reserved for the error code. It would
        #   be cleaner if the params started always from element 3 and error code was 0
        #   if there is no error.
        fetch_params = type(response) is not bool and len(response) > 3 and success

        # The elements 2...n-1 are the parameters, where n is the last element.
        params = response[2:-1] if fetch_params else None

        return success, params

    def _request_with_timeout(self, request, timeout, verbose):
        if not self.connected:
            return False, None

        deadline = time.monotonic() + timeout
        frame = bytearray()
        try:
            self.socket.settimeout(timeout)
            self.socket.sendall((request + self.REQUEST_ENDING_CHARS).encode("utf-8"))
            while b";" not in frame:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for an Elfin response")
                self.socket.settimeout(remaining)
                chunk = self.socket.recv(self.RESPONSE_LENGTH)
                if not chunk:
                    raise ConnectionError("Controller closed the connection")
                frame.extend(chunk)
                if len(frame) > 4 * self.RESPONSE_LENGTH:
                    raise ValueError("Elfin response is too long")

            message, _, extra = frame.partition(b";")
            if extra.strip():
                raise ValueError("Unexpected data after Elfin response")
            command, status, *params = (
                field.strip() for field in message.rstrip(b" ,").decode("utf-8").split(",")
            )
            if command != request.split(",", 1)[0]:
                raise ValueError(f"Unexpected Elfin response to {request}: {command}")
            if status == "OK":
                if verbose:
                    print(f"{command}: OK")
                return True, params or None
            if status != "Fail":
                raise ValueError(f"Malformed Elfin response: {command}, {status}")
            print(f"Elfin rejected {command}: {', '.join(params)}")
        except (OSError, ValueError) as error:
            print(f"Robot connection error: {error}")
            self.disconnect()
        finally:
            if self.connected:
                self.socket.settimeout(None)

        return False, None

    def _read_numbers(self, request, count, convert=float, *, timeout):
        success, params = self._send_and_receive(request, timeout=timeout)
        if success and params is not None and len(params) == count:
            try:
                values = [convert(value) for value in params]
                if all(isfinite(value) for value in values):
                    return values
            except (ValueError, OverflowError):
                pass
        return None

    def list_to_str(self, list):
        """
        Converts a list of numbers to a string, with each number formatted to two decimal places.

        :param list: A list of numbers, e.g. [1, 2.333, 3].
        :return: A string representation of the list with two decimal places, e.g. "1.00,2.33,3.00".
        """
        return ",".join([f"{s:.2f}" for s in list])

    # Robot commands

    def stop_robot(self):
        request = f"GrpStop,{self.ROBOT_ID}"
        timeout = self.RESPONSE_TIMEOUT_S if self.use_new_api else None
        success, _ = self._send_and_receive(request, verbose=True, timeout=timeout)
        return success

    def enable_assistive_robot(self):
        """
        Enable assistive mode.

        :return: True if successful, otherwise False.
        """
        command = "GrpOpenFreeDriver" if self.use_new_api else "StartAssistiveMode"
        request = command + "," + str(self.ROBOT_ID)
        success, _ = self._send_and_receive(request, verbose=True)
        return success

    def disable_assistive_robot(self):
        """
        Disable assistive mode.

        :return: True if successful, otherwise False.
        """
        command = "GrpCloseFreeDriver" if self.use_new_api else "CloseAssistiveMode"
        request = command + "," + str(self.ROBOT_ID)
        success, _ = self._send_and_receive(request, verbose=True)
        return success

    def set_speed_ratio(self, speed_ratio):
        """
        Sets the speed ratio if it has changed.

        :param float speed_ratio: Desired speed ratio, range: 0.01–1.0
        :return: True if successful, otherwise False
        """
        if getattr(self, "_last_speed_ratio", None) == speed_ratio:
            return True  # No need to resend the same speed

        request = "SetOverride," + str(self.ROBOT_ID) + "," + str(speed_ratio)
        success, _ = self._send_and_receive(request)

        if success:
            self._last_speed_ratio = speed_ratio
            time.sleep(0.1)  # Allow speed change to take effect

        return success

    def get_pose(self):
        """
        Gets the pose of the robot TCP.

        :return: A pair of a success indicator and the current pose.

            The pose is a list [x, y, z, rx, ry, rz], where

            x, y, z are the coordinates in mm, and
            rx, ry, rz are the rotation angles in degrees.
        """
        if self.use_new_api:
            request = f"ReadActCoord,{self.ROBOT_ID},{self.BASE_UCS},{self.tcp_name}"
            timeout = self.response_timeout or self.RESPONSE_TIMEOUT_S
            values = self._read_numbers(request, 12, timeout=timeout)
            return (False, None) if values is None else (True, values[6:12])

        success, params = self._send_and_receive(f"ReadPcsActualPos,{self.ROBOT_ID}")
        return success, [float(value) for value in params] if params is not None else None

    def get_controller_state(self, *, timeout=None):
        if timeout is None:
            timeout = self.response_timeout or self.RESPONSE_TIMEOUT_S
        values = self._read_numbers(f"ReadCurFSM,{self.ROBOT_ID}", 1, int, timeout=timeout)
        return values[0] if values is not None else None

    def move_linear(self, target, velocity=2000, acc=2500, radius=0, move_type=1,
                    use_joint=0, seek=0, io_bit=0, io_state=0, cmd_id="ID1",
                    tcp_name=None, ucs_name=BASE_UCS):
        """
        Moves the robot linearly, supporting both old and new Huayan APIs.

        Parameters:
            target: [x, y, z, rx, ry, rz] – space coordinates in mm and degrees.
            velocity: double – motion velocity (mm/s for linear, °/s for joint).
            acc: double – acceleration.
            radius: double – blending radius (mm).
            move_type: int – 0 = joint move, 1 = linear move.
            use_joint: int – 0 = don't use joint coords, 1 = use joint coords.
            seek: int – 1 enables DI-stop detection.
            io_bit: int – DI index (0–7), only valid if seek=1.
            io_state: int – DI state to stop motion (0/1), only valid if seek=1.
            cmd_id: str – custom waypoint ID.
            tcp_name: str – tool coordinate system name (defaults to the configured tool).
            ucs_name: str – user coordinate system name (default "Base").
        """

        if len(target) != 6:
            raise ValueError("Target must be [x, y, z, rx, ry, rz]")

        if self.use_new_api:
            # New API: WayPoint command
            if tcp_name is None:
                tcp_name = self.tcp_name
            x, y, z, rx, ry, rz = target
            # Joint placeholders (dJ1–dJ6)
            j1 = j2 = j3 = j4 = j5 = j6 = 0

            command = (
                f"WayPoint,{self.ROBOT_ID},"
                f"{x},{y},{z},{rx},{ry},{rz},"
                f"{j1},{j2},{j3},{j4},{j5},{j6},"
                f"{tcp_name},{ucs_name},"
                f"{velocity*self._last_speed_ratio},{acc},{radius},"
                f"{move_type},{use_joint},{seek},{io_bit},{io_state},{cmd_id}"
            )

        else:
            # Old API: simpler MoveB command
            command = "MoveB"
            command = f"{command},{self.ROBOT_ID},{self.list_to_str(target)}"

        # Send command
        success, _ = self._send_and_receive(command)
        return success

    def get_actual_position(self):
        timeout = self.response_timeout or self.RESPONSE_TIMEOUT_S
        return self._read_numbers(f"ReadActPos,{self.ROBOT_ID}", 24, timeout=timeout)

    def get_waypoint_tcp(self):
        return self._read_numbers(
            f"ReadTCPByName,{self.ROBOT_ID},{self.tcp_name}", 6,
            timeout=self.RESPONSE_TIMEOUT_S,
        )

    def start_servo(self, period_s, lookahead_s):
        success, _ = self._send_and_receive(
            f"StartServo,{self.ROBOT_ID},{period_s},{lookahead_s}"
        )
        return success

    def move_servo(self, target, tcp):
        pose = ",".join(f"{value:.6f}" for value in target)
        tool = ",".join(f"{value:.6f}" for value in tcp)
        success, _ = self._send_and_receive(
            f"PushServoP,{self.ROBOT_ID},{pose},0,0,0,0,0,0,{tool}"
        )
        return success

    def read_force_sensor(self):
        """
        Reads the state of the force sensor.

        :return: A pair of a success indicator and the force sensor values.

            The force sensor values are a list [Fx, Fy, Fz, Mx, My, Mz], where

            Fx, Fy, Fz are the forces in N, and
            Mx, My, Mz are the torques in Nm.
        """
        request = "ReadForceSensorData"
        success, params = self._send_and_receive(request)

        if success and params is not None:
            force_sensor_values = [float(s) for s in params]
        else:
            force_sensor_values = None

        return success, force_sensor_values

    def get_motion_state(self):
        """
        Gets the motion state of the robot.

        :return: A MotionState enum value, indicating the motion state of the robot.
        """
        command = "ReadRobotState" if self.use_new_api else "ReadMoveState"
        request = command + "," + str(self.ROBOT_ID)
        success, params = self._send_and_receive(request)

        if not success or params is None:
            print("Could not read robot motion state")
            return MotionState.ERROR

        if self.use_new_api:
            moving_state = bool(int(params[0]))
            error_state = bool(int(params[2]))

            if error_state:
                return MotionState.ERROR

            if moving_state:
                return MotionState.IN_MOTION

            return MotionState.FREE_TO_MOVE
        else:
            code = int(params[0])
            if code == 0:
                return MotionState.FREE_TO_MOVE
            elif code == 1009:
                return MotionState.IN_MOTION
            elif code == 1013:
                return MotionState.WAITING_FOR_EXECUTION
            elif code == 1025:
                return MotionState.ERROR
            else:
                print("Unknown motion state: {}".format(code))
                return MotionState.UNKNOWN

    def move_circular(self, start_position, waypoint, target):
        """
        Moves the robot to the specified space coordinates using circular motion.

        :param: start_position: [x, y, z, rx, ry, rz], where x, y, z are the coordinates in mm and rx, ry, rz are the rotation angles in degrees.
        :param: waypoint: [x, y, z, rx, ry, rz], where x, y, z are the coordinates in mm and rx, ry, rz are the rotation angles in degrees.
        :param: target: [x, y, z, rx, ry, rz], where

            x, y, z are the coordinates in mm, and
            rx, ry, rz are the rotation angles in degrees.

        :return: True if successful, otherwise False.
        """

        if self.use_new_api:
            # XXX: The velocity is set to 300 and the acceleration to 2500. It turns out that the units specified in the API manual
            #   (mm/s and mm/s^2, respectively) are most likely incorrect. It is uncertain what is the actual unit, but these values
            #   seem to work well enough.
            request = (
                "MoveC,"
                + str(self.ROBOT_ID)
                + ","
                + self.list_to_str(start_position)
                + ","
                + self.list_to_str(waypoint)
                + ","
                + self.list_to_str(target)
                + f",0,1,0,300,2500,1,{self.tcp_name},{self.BASE_UCS},0"
            )
        else:
            # Always use movement type 0.
            movement_type_str = "0"

            # Note: The start position is unused in the old version of the Elfin API.
            request = (
                "MoveC,"
                + str(self.ROBOT_ID)
                + ","
                + self.list_to_str(waypoint[:3])
                + ","
                + self.list_to_str(target)
                + ","
                + movement_type_str
            )

        success, _ = self._send_and_receive(request, verbose=True)
        return success
    
    def power_on_robot(self):
        request = "GrpPowerOn," + str(self.ROBOT_ID)
        success, _ = self._send_and_receive(request, verbose=True)
        return success

    def clean_errors(self):
        request = ("GrpReset,"
                + str(self.ROBOT_ID))

        success, _ = self._send_and_receive(request, verbose=True)
        return success
