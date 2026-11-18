"""
Example 03: Cartesian (TCP Linear) Motion Control for xArm 6
------------------------------------------------------------
Demonstrates Cartesian space control of the Tool Center Point (TCP).
Cartesian commands define the position (X, Y, Z in mm) and orientation
(Roll, Pitch, Yaw in degrees) of the robot's end flange relative to the robot base.

Key Concepts:
- arm.set_position(x, y, z, roll, pitch, yaw, speed=..., mvacc=..., wait=True)
- Linear trajectory planning (straight line in 3D space)
- Relative motion offsets (relative=True)
- Boundary protection to avoid table/fixture collisions
"""

import time
from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import (
    DEFAULT_TCP_SPEED,
    DEFAULT_TCP_ACC,
    FAST_TCP_SPEED,
    JOINT_READY_POSE
)

def main():
    print("=" * 60)
    print(" xArm 6: Example 03 - Cartesian Space Control")
    print("=" * 60)

    arm = connect_robot()

    try:
        # Step 1: Start from the safe Joint Ready Pose
        print("\n[Step 1] Moving to Initial Ready Pose...")
        arm.set_servo_angle(angle=JOINT_READY_POSE, speed=25, wait=True)

        # Query starting Cartesian pose
        code, current_pose = arm.get_position()
        if code != 0:
            print(f"[ERROR] Could not read TCP position: code={code}")
            return

        print(f"Current TCP Pose:")
        print(f"  X={current_pose[0]:.1f}mm, Y={current_pose[1]:.1f}mm, Z={current_pose[2]:.1f}mm")
        print(f"  Roll={current_pose[3]:.1f}°, Pitch={current_pose[4]:.1f}°, Yaw={current_pose[5]:.1f}°")

        # Step 2: Absolute Cartesian move to a known safe inspection point
        # End-effector pointing vertically downward (Roll=180°, Pitch=0°, Yaw=0°)
        target_x = 35.0
        target_y = 0.0
        target_z = 25.0
        target_roll = 18.0
        target_pitch = 0.0
        target_yaw = 0.0

        if not is_within_limits(target_x, target_y, target_z):
            print("[ABORT] Target coordinates violate safety limits!")
            return

        print(f"\n[Step 2] Moving to Safe Center Pose: X={target_x}, Y={target_y}, Z={target_z}...")
        code = arm.set_position(
            x=target_x,
            y=target_y,
            z=target_z,
            roll=target_roll,
            pitch=target_pitch,
            yaw=target_yaw,
            speed=DEFAULT_TCP_SPEED,
            mvacc=DEFAULT_TCP_ACC,
            wait=True
        )
        print(f"Absolute move code: {code}")
        time.sleep(1.0)

        # Step 3: Draw a small square pattern (Linear interpolation)
        print("\n[Step 3] Executing relative Cartesian path (Square pattern in XY)...")
        step_size = 50.0  # 50 mm

        # Move +Y (to the robot's left)
        print(f"  -> Moving +Y by {step_size} mm")
        arm.set_position(y=step_size, relative=True, speed=DEFAULT_TCP_SPEED, wait=True)

        # Move +X (forward)
        print(f"  -> Moving +X by {step_size} mm")
        arm.set_position(x=step_size, relative=True, speed=DEFAULT_TCP_SPEED, wait=True)

        # Move -Y (back to center Y)
        print(f"  -> Moving -Y by {step_size} mm")
        arm.set_position(y=-step_size, relative=True, speed=DEFAULT_TCP_SPEED, wait=True)

        # Move -X (back to start X)
        print(f"  -> Moving -X by {step_size} mm")
        arm.set_position(x=-step_size, relative=True, speed=DEFAULT_TCP_SPEED, wait=True)

        time.sleep(1.0)

        # Step 4: Vertical Z-axis offset (Approach and Retreat simulation)
        print("\n[Step 4] Simulating vertical approach (-50mm Z) and retreat (+50mm Z)...")
        # Ensure descending does not violate Z minimum
        _, pos = arm.get_position()
        if pos[2] - 50.0 >= 60.0:
            print("  -> Descending 50 mm (approach)...")
            arm.set_position(z=-50.0, relative=True, speed=50.0, wait=True)
            time.sleep(0.5)

            print("  -> Ascending 50 mm (retreat)...")
            arm.set_position(z=50.0, relative=True, speed=DEFAULT_TCP_SPEED, wait=True)
        else:
            print("[SKIPPED] Z descent omitted to respect table clearance.")

        # Step 5: Safely return to Ready Joint Pose
        print("\n[Return] Returning to Ready Pose in Joint Space...")
        arm.set_servo_angle(angle=JOINT_READY_POSE, speed=25, wait=True)
        print("[DONE] Cartesian motion routine completed successfully.")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        safe_shutdown(arm)

if __name__ == "__main__":
    main()
