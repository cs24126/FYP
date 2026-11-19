"""
Example 05: Complete Pick-and-Place Application for xArm 6
----------------------------------------------------------
A structured pick-and-place routine using the UFACTORY vacuum suction
end-effector.  Motion phases:

1.  Move to Standby / Transit Pose (Joint space)
2.  Ensure suction is OFF
3.  Move to Pick Approach Pose (Above target by z_clearance)
4.  Descend vertically to Pick Height
5.  Activate suction (grasp target object)
6.  Retreat vertically to Pick Approach Pose
7.  Transit to Place Approach Pose
8.  Descend vertically to Place Height
9.  Deactivate suction (release target object)
10. Retreat vertically from Place Approach Pose
11. Return to Standby / Ready Pose
"""

import time
from robot_utils import connect_robot, safe_shutdown, is_within_limits
from config import (
    DEFAULT_TCP_SPEED,
    DEFAULT_TCP_ACC,
    FAST_TCP_SPEED,
    JOINT_READY_POSE,
)


def pick_and_place(arm, pick_xyz, place_xyz, z_clearance=60.0):
    """
    Executes a safe suction-based pick-and-place operation.

    :param arm: Connected XArmAPI handle
    :param pick_xyz: Tuple of (x, y, z) in mm for pick location
    :param place_xyz: Tuple of (x, y, z) in mm for place location
    :param z_clearance: Vertical approach/retreat distance in mm
    """
    pick_x, pick_y, pick_z = pick_xyz
    place_x, place_y, place_z = place_xyz

    # Downward tool orientation (Roll=180°, Pitch=0°, Yaw=0°)
    fixed_rpy = (180.0, 0.0, 0.0)

    # 1. Pre-motion Safety Verification
    print("\n[Safety Check] Verifying waypoints against workspace boundaries...")
    waypoints = [
        ("Pick Approach", pick_x, pick_y, pick_z + z_clearance),
        ("Pick Target", pick_x, pick_y, pick_z),
        ("Place Approach", place_x, place_y, place_z + z_clearance),
        ("Place Target", place_x, place_y, place_z),
    ]
    for name, x, y, z in waypoints:
        if not is_within_limits(x, y, z):
            print(f"[ERROR] {name} (X={x}, Y={y}, Z={z}) is outside safe limits. Aborting.")
            return False

    print("[Safety Check] All waypoints are within safe limits.")

    # 2. Move to Standby Joint Pose & Ensure Suction is OFF
    print("\n--- Phase 1: Move to Standby & Release Suction ---")
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)
    arm.set_vacuum_gripper(on=False, wait=True)
    time.sleep(0.5)

    # 3. Move to Pick Approach Pose (Hovering above object)
    print("\n--- Phase 2: Approach Pick Location ---")
    print(f"Moving to Pick Approach: X={pick_x}, Y={pick_y}, Z={pick_z + z_clearance}")
    arm.set_position(
        x=pick_x, y=pick_y, z=pick_z + z_clearance,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=FAST_TCP_SPEED, mvacc=DEFAULT_TCP_ACC, wait=True
    )

    # 4. Descend to Pick Height (Slow linear approach)
    print("\n--- Phase 3: Descending to Pick Height ---")
    print(f"Lowering to Pick Height: Z={pick_z}")
    arm.set_position(
        x=pick_x, y=pick_y, z=pick_z,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=50.0, mvacc=DEFAULT_TCP_ACC, wait=True
    )
    time.sleep(0.3)

    # 5. Activate Suction (Grasp)
    print("\n--- Phase 4: Activating Suction ---")
    arm.set_vacuum_gripper(on=True, wait=True)
    time.sleep(0.8)

    # 6. Lift Object (Vertical Retreat)
    print("\n--- Phase 5: Vertical Retreat (Lift) ---")
    arm.set_position(
        x=pick_x, y=pick_y, z=pick_z + z_clearance,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=DEFAULT_TCP_SPEED, mvacc=DEFAULT_TCP_ACC, wait=True
    )

    # 7. Transit to Place Approach Pose
    print("\n--- Phase 6: Transit to Place Approach ---")
    print(f"Transiting to Place Approach: X={place_x}, Y={place_y}, Z={place_z + z_clearance}")
    arm.set_position(
        x=place_x, y=place_y, z=place_z + z_clearance,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=FAST_TCP_SPEED, mvacc=DEFAULT_TCP_ACC, wait=True
    )

    # 8. Descend to Place Height
    print("\n--- Phase 7: Lowering to Place Height ---")
    print(f"Lowering to Place Height: Z={place_z}")
    arm.set_position(
        x=place_x, y=place_y, z=place_z,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=50.0, mvacc=DEFAULT_TCP_ACC, wait=True
    )
    time.sleep(0.3)

    # 9. Deactivate Suction (Release)
    print("\n--- Phase 8: Deactivating Suction ---")
    arm.set_vacuum_gripper(on=False, wait=True)
    time.sleep(0.8)

    # 10. Vertical Retreat from Place Position
    print("\n--- Phase 9: Retreat from Place ---")
    arm.set_position(
        x=place_x, y=place_y, z=place_z + z_clearance,
        roll=fixed_rpy[0], pitch=fixed_rpy[1], yaw=fixed_rpy[2],
        speed=DEFAULT_TCP_SPEED, mvacc=DEFAULT_TCP_ACC, wait=True
    )

    # 11. Return to Standby Joint Pose
    print("\n--- Phase 10: Returning to Standby Pose ---")
    arm.set_servo_angle(angle=JOINT_READY_POSE, speed=30, wait=True)
    print("\n[SUCCESS] Suction pick-and-place cycle finished.")
    return True


def main():
    print("=" * 60)
    print(" xArm 6: Example 05 - Suction Pick and Place Pipeline")
    print("=" * 60)

    arm = connect_robot()

    try:
        # Example Coordinates (Adjust according to your table setup):
        # Pick location on the table (X=350, Y=120, Z=150)
        pick_coords = (350.0, 120.0, 150.0)

        # Place location on the other side of table (X=350, Y=-120, Z=150)
        place_coords = (350.0, -120.0, 150.0)

        # Execute cycle
        pick_and_place(
            arm=arm,
            pick_xyz=pick_coords,
            place_xyz=place_coords,
            z_clearance=70.0
        )

    except KeyboardInterrupt:
        print("\nOperation halted by user (KeyboardInterrupt).")
    finally:
        safe_shutdown(arm)


if __name__ == "__main__":
    main()
