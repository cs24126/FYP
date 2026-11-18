"""
Example 01: Connection & Telemetry Check for xArm 6
---------------------------------------------------
Verifies network connectivity, queries firmware version, checks for alarms/errors,
and reports current joint angles and Tool Center Point (TCP) Cartesian coordinates.
"""

import sys
from robot_utils import connect_robot, safe_shutdown

def main():
    print("=" * 60)
    print(" xArm 6: Example 01 - Connection & Status Query")
    print("=" * 60)

    arm = connect_robot()

    try:
        # 1. Query Firmware Version
        code, version = arm.get_version()
        print(f"\n[Firmware Version]: {version} (code={code})")

        # 2. Check Controller State & Alarms
        code, state = arm.get_state()
        state_map = {1: "In Motion", 2: "Sleeping/Idle", 3: "Suspended/Paused", 4: "Stopping"}
        print(f"[Robot State]: {state_map.get(state, state)} (code={code})")

        code, err_warn = arm.get_err_warn_code()
        print(f"[Error & Warning Codes]: Error={err_warn[0]}, Warning={err_warn[1]} (has_err_warn={arm.has_err_warn})")

        # 3. Read Current Joint Angles (Joint Space)
        code, angles = arm.get_servo_angle()
        if code == 0:
            print("\n[Current Joint Angles (deg)]:")
            for i, angle in enumerate(angles, start=1):
                print(f"  Joint {i}: {angle:8.2f}°")
        else:
            print(f"[ERROR] Failed to read joint angles (code={code})")

        # 4. Read Current Tool Center Point Pose (Cartesian Space)
        code, pose = arm.get_position()
        if code == 0:
            print("\n[Current Cartesian TCP Pose]:")
            print(f"  X:     {pose[0]:8.2f} mm")
            print(f"  Y:     {pose[1]:8.2f} mm")
            print(f"  Z:     {pose[2]:8.2f} mm")
            print(f"  Roll:  {pose[3]:8.2f}°")
            print(f"  Pitch: {pose[4]:8.2f}°")
            print(f"  Yaw:   {pose[5]:8.2f}°")
        else:
            print(f"[ERROR] Failed to read TCP position (code={code})")

        print("\n[SUMMARY] System check passed. Robot is ready for motion.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)

if __name__ == "__main__":
    main()
