"""
High-Fidelity Mock xArm 6 Simulator for Offline Development
Simulates the core methods of xarm.wrapper.XArmAPI when physical hardware is unavailable.
"""

import time
import math

class MockXArmAPI:
    def __init__(self, port="127.0.0.1", is_radian=False, do_not_open=False, **kwargs):
        self.port = port
        self.default_is_radian = is_radian
        self.connected = True
        self._mode = 0
        self._state = 0
        self._error_code = 0
        self._warn_code = 0
        self._is_simulation_robot = True

        # xArm 6 initial default states
        self._joint_angles = [0.0, -25.0, -35.0, 0.0, 60.0, 0.0]
        self._tcp_pose = [300.0, 0.0, 250.0, 180.0, 0.0, 0.0]  # [X, Y, Z, Roll, Pitch, Yaw]
        
        # End effectors
        self._gripper_enabled = False
        self._gripper_mode = 0
        self._gripper_speed = 3000
        self._gripper_position = 850
        self._vacuum_state = False

        print(f"[MOCK xArm 6] Initialized virtual robot controller (Target IP: {port})")

    @property
    def has_err_warn(self):
        return self._error_code != 0 or self._warn_code != 0

    @property
    def is_simulation_robot(self):
        return self._is_simulation_robot

    def set_simulation_robot(self, on_off):
        self._is_simulation_robot = bool(on_off)
        print(f"[MOCK xArm 6] set_simulation_robot -> {self._is_simulation_robot}")
        return 0

    def clean_error(self):
        self._error_code = 0
        print("[MOCK xArm 6] clean_error() completed.")
        return 0

    def clean_warn(self):
        self._warn_code = 0
        print("[MOCK xArm 6] clean_warn() completed.")
        return 0

    def motion_enable(self, enable=True, servo_id=None):
        print(f"[MOCK xArm 6] motion_enable(enable={enable}) -> Servos enabled.")
        return 0

    def set_mode(self, mode=0):
        self._mode = mode
        mode_names = {0: "Position Mode", 1: "Servo Mode", 2: "Teach Mode", 4: "Joint Velocity", 5: "Cartesian Velocity"}
        print(f"[MOCK xArm 6] set_mode({mode}) -> {mode_names.get(mode, 'Custom Mode')}")
        return 0

    def set_state(self, state=0):
        self._state = state
        state_names = {0: "Motion Ready (Sport)", 3: "Pause", 4: "Stop"}
        print(f"[MOCK xArm 6] set_state({state}) -> {state_names.get(state, 'Unknown')}")
        return 0

    def get_state(self):
        # 1: in motion, 2: sleeping, 3: suspended, 4: stopping
        return 0, 2 if self._state == 0 else self._state

    def get_version(self):
        return 0, "1.18.4-MOCK-SIMULATOR"

    def get_err_warn_code(self, show=False, lang="en"):
        return 0, [self._error_code, self._warn_code]

    def get_servo_angle(self, servo_id=None, is_radian=None):
        rad = self.default_is_radian if is_radian is None else is_radian
        angles = list(self._joint_angles)
        if rad:
            angles = [math.radians(a) for a in angles]
        if servo_id is not None and 1 <= servo_id <= 6:
            return 0, angles[servo_id - 1]
        return 0, angles

    def set_servo_angle(self, servo_id=None, angle=None, speed=20, mvacc=350, wait=True, is_radian=None, relative=False, **kwargs):
        rad = self.default_is_radian if is_radian is None else is_radian

        if angle is None:
            return -1

        if servo_id is not None:
            # Single joint move
            target_deg = math.degrees(angle) if rad else angle
            idx = servo_id - 1
            if relative:
                self._joint_angles[idx] += target_deg
            else:
                self._joint_angles[idx] = target_deg
        else:
            # Multi-joint move (expects 6 joints for xArm 6)
            target_angles_deg = [math.degrees(a) if rad else a for a in angle]
            if relative:
                for i in range(min(len(self._joint_angles), len(target_angles_deg))):
                    self._joint_angles[i] += target_angles_deg[i]
            else:
                for i in range(min(len(self._joint_angles), len(target_angles_deg))):
                    self._joint_angles[i] = round(target_angles_deg[i], 3)

        formatted_angles = [f"{a:6.1f}°" for a in self._joint_angles]
        print(f"[MOCK Joint Move] Target: [{', '.join(formatted_angles)}] | Speed: {speed} deg/s (wait={wait})")
        if wait:
            time.sleep(0.3)
        return 0

    def get_position(self, is_radian=None):
        rad = self.default_is_radian if is_radian is None else is_radian
        pose = list(self._tcp_pose)
        if rad:
            pose[3] = math.radians(pose[3])
            pose[4] = math.radians(pose[4])
            pose[5] = math.radians(pose[5])
        return 0, pose

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, speed=100, mvacc=1000, wait=True, relative=False, is_radian=None, **kwargs):
        rad = self.default_is_radian if is_radian is None else is_radian

        vals = [x, y, z, roll, pitch, yaw]
        for i, val in enumerate(vals):
            if val is not None:
                if i >= 3 and rad:
                    val = math.degrees(val)
                if relative:
                    self._tcp_pose[i] += val
                else:
                    self._tcp_pose[i] = val

        print(f"[MOCK TCP Move] Pose: X={self._tcp_pose[0]:.1f}mm, Y={self._tcp_pose[1]:.1f}mm, Z={self._tcp_pose[2]:.1f}mm | "
              f"R={self._tcp_pose[3]:.1f}°, P={self._tcp_pose[4]:.1f}°, Y={self._tcp_pose[5]:.1f}° (Speed: {speed} mm/s)")
        if wait:
            time.sleep(0.3)
        return 0

    # Gripper APIs
    def set_gripper_enable(self, enable=True):
        self._gripper_enabled = enable
        print(f"[MOCK Gripper] Enabled: {enable}")
        return 0

    def set_gripper_mode(self, mode=0):
        self._gripper_mode = mode
        print(f"[MOCK Gripper] Mode set to: {mode} (0=Position Mode)")
        return 0

    def set_gripper_speed(self, speed=3000):
        self._gripper_speed = speed
        print(f"[MOCK Gripper] Speed set to: {speed}")
        return 0

    def set_gripper_position(self, pos, wait=True, speed=None, **kwargs):
        self._gripper_position = max(0, min(850, int(pos)))
        print(f"[MOCK Gripper] Moving to position: {self._gripper_position} (0=Closed, 850=Open)")
        if wait:
            time.sleep(0.2)
        return 0

    def get_gripper_position(self):
        return 0, self._gripper_position

    # Vacuum Gripper APIs
    def set_vacuum_gripper(self, on=False, wait=False, **kwargs):
        self._vacuum_state = bool(on)
        action = "SUCTION ON" if on else "SUCTION OFF / RELEASE"
        print(f"[MOCK Vacuum] {action}")
        if wait:
            time.sleep(0.2)
        return 0

    def get_vacuum_gripper(self):
        return 0, 1 if self._vacuum_state else 0

    def emergency_stop(self):
        self._state = 4
        print("[MOCK xArm 6] !!! EMERGENCY STOP TRIGGERED !!!")
        return 0

    def disconnect(self):
        self.connected = False
        print("[MOCK xArm 6] Disconnected.")
        return 0
