# Robotics & Vision Final Year Project (FYP)
## UFACTORY xArm 6 Manipulator & Intel RealSense D435 Depth Measurement Guide

This repository contains ready-to-run modules and tutorials for:
1. **Robotic Manipulation**: Controlling the 6-DOF UFACTORY xArm 6 (Joint space, Cartesian linear paths, and 2-finger/vacuum end-effectors).
2. **Computer Vision & Depth Sensing**: Using an Intel RealSense D435 RGB-D camera and OpenCV to detect square objects, measure their depth, calculate their 3D real-world coordinates, and estimate physical dimensions.
3. **Vision-Guided Robotic Manipulation**: Transforming camera 3D coordinates into robot base coordinates for autonomous pick-and-place tasks.

---

## 📁 Repository Structure

| File | Description |
| :--- | :--- |
| [`requirements.txt`](file:///c:/Users/chees/Documents/Code/FYP/requirements.txt) | Dependencies (`xarm-python-sdk`, `pyrealsense2`, `opencv-python`, `numpy`) |
| [`config.py`](file:///c:/Users/chees/Documents/Code/FYP/config.py) | Configuration: Robot IP, safety workspace limits, speeds, and preset postures |
| [`mock_xarm.py`](file:///c:/Users/chees/Documents/Code/FYP/mock_xarm.py) | High-fidelity mock simulator of `XArmAPI` for testing code without hardware |
| [`robot_utils.py`](file:///c:/Users/chees/Documents/Code/FYP/robot_utils.py) | Connection initializer, error clearance, safety checks, and safe shutdown |
| [`01_test_connection.py`](file:///c:/Users/chees/Documents/Code/FYP/01_test_connection.py) | Verifies network link, queries firmware, joint states, and Cartesian coordinates |
| [`02_joint_control.py`](file:///c:/Users/chees/Documents/Code/FYP/02_joint_control.py) | Joint-space positioning (`set_servo_angle`), homing, and multi-joint trajectories |
| [`03_cartesian_control.py`](file:///c:/Users/chees/Documents/Code/FYP/03_cartesian_control.py) | Cartesian-space linear motion (`set_position`), relative offsets, and frame control |
| [`04_gripper_control.py`](file:///c:/Users/chees/Documents/Code/FYP/04_gripper_control.py) | Parallel 2-finger gripper and vacuum pneumatic suction control |
| [`05_pick_and_place.py`](file:///c:/Users/chees/Documents/Code/FYP/05_pick_and_place.py) | Complete industrial pick-and-place state machine with approach/retreat heights |
| [`06_realsense_depth_measurement.py`](file:///c:/Users/chees/Documents/Code/FYP/06_realsense_depth_measurement.py) | RealSense D435 + OpenCV square detection, depth estimation, and 3D camera coordinates |
| [`07_vision_guided_pick_and_place.py`](file:///c:/Users/chees/Documents/Code/FYP/07_vision_guided_pick_and_place.py) | Full integration: Camera-to-Robot coordinate transformation and autonomous grasping |

---

## 🛠️ 1. Setup & Installation

### Install Python Dependencies
Open PowerShell or Command Prompt in this folder and run:
```powershell
pip install -r requirements.txt
```

---

## 🤖 2. UFACTORY xArm 6 Hardware & Network Setup

### A. Network Configuration (Windows PC to xArm Control Box)
The xArm 6 controller box uses a static IP address by default: `192.168.1.185`.
To communicate with it, your computer's Ethernet port must be on the **same subnet**:

1. Connect an Ethernet cable directly from your PC to the LAN port of the xArm Control Box.
2. On Windows: Open **Settings -> Network & Internet -> Ethernet -> Edit IP Assignment**.
3. Set to **Manual (IPv4)**:
   - **IP address:** `192.168.1.100` (Any address between `192.168.1.2` and `192.168.1.254`, except `185`)
   - **Subnet mask:** `255.255.255.0`
   - **Default gateway:** `192.168.1.1`
4. Verify connectivity in PowerShell:
   ```powershell
   ping 192.168.1.185
   ```
5. Open your web browser to test **xArm Studio Web GUI**:
   `http://192.168.1.185:18333` or `http://192.168.1.185`

### B. Standard Arm Initialization Sequence
Before the robot can execute any trajectory, it must execute this standard handshake:
```python
arm = XArmAPI('192.168.1.185', is_radian=False)
arm.clean_error()           # Clear any safety latch or collision error
arm.clean_warn()            # Clear controller warnings
arm.motion_enable(True)     # Power on joint servomotors
arm.set_mode(0)             # Mode 0: Position control mode
arm.set_state(0)            # State 0: Sport/Motion ready state
```

### C. Joint Control vs. Cartesian Control
- **Joint Space (`arm.set_servo_angle`)**:
  - Directly commands target angles for joints $J_1$ through $J_6$.
  - Best for moving to Home/Standby postures and traversing wide angles without hitting kinematic singularities.
- **Cartesian Space (`arm.set_position`)**:
  - Commands Tool Center Point (TCP) coordinates $(X, Y, Z, \text{Roll}, \text{Pitch}, \text{Yaw})$.
  - Best for linear approaches, descents, insertions, and straight-line paths.

---

## 📷 3. Intel RealSense D435 Depth Measurement & OpenCV

### A. Why Stream Alignment is Critical
The RealSense D435 has separate physical lenses for the RGB color sensor and the stereo infrared depth sensors. Because they have different fields of view and are separated by a physical baseline:
- A pixel $(u, v)$ in the RGB image does **not** automatically correspond to $(u, v)$ in the raw depth image.
- We resolve this by running `rs.align(rs.stream.color)`:
  ```python
  align = rs.align(rs.stream.color)
  aligned_frames = align.process(frames)
  depth_frame = aligned_frames.get_depth_frame()
  color_frame = aligned_frames.get_color_frame()
  ```

### B. Detecting Square Objects (`06_realsense_depth_measurement.py`)
1. **Preprocessing**: Grayscale -> Gaussian Blur -> Canny Edge Detection -> Morphological Dilation.
2. **Contour Finding**: `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`.
3. **Polygon Approximation**:
   ```python
   peri = cv2.arcLength(contour, True)
   approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
   ```
4. **Filtering**:
   - Must have exactly **4 vertices** (`len(approx) == 4`).
   - Must be **convex** (`cv2.isContourConvex(approx)`).
   - Aspect ratio $\frac{\text{width}}{\text{height}} \in [0.80, 1.25]$ ensures it is a square rather than an elongated rectangle.
5. **Centroid Calculation**:
   $$c_x = \frac{M_{10}}{M_{00}}, \quad c_y = \frac{M_{01}}{M_{00}}$$

### C. Robust Depth Estimation & 3D Deprojection
- **Median Window Filtering**: Rather than sampling a single pixel (which may have specular reflection or stereo dropout), a $7 \times 7$ window around $(c_x, c_y)$ is sampled, filtering invalid depths ($< 5\text{ cm}$) and computing the **median depth**.
- **2D Pixel to 3D Camera Coordinates**:
  Using camera focal lengths $(f_x, f_y)$ and principal points $(c_{px}, c_{py})$:
  $$X_c = \frac{(u - c_{px}) \cdot Z}{f_x}, \quad Y_c = \frac{(v - c_{py}) \cdot Z}{f_y}, \quad Z_c = Z$$
  In code:
  ```python
  point_3d = rs.rs2_deproject_pixel_to_point(intrinsics, [cx, cy], depth_m)
  ```
- **Physical Side Length Calculation**:
  $$\text{Real Width (mm)} = \frac{\text{Bounding Box Width (pixels)} \times \text{Depth (mm)}}{f_x}$$

---

## 🎯 4. Eye-to-Hand Calibration (Vision to Robot Base)

To command the robot to pick up the detected object, the 3D camera coordinate $\mathbf{P}_{\text{cam}} = [X_c, Y_c, Z_c]^T$ must be converted into the robot's base coordinate frame $\mathbf{P}_{\text{robot}} = [X_b, Y_b, Z_b]^T$:

$$\mathbf{P}_{\text{robot}} = \mathbf{R}_{\text{cam}\to\text{base}} \cdot \mathbf{P}_{\text{cam}} + \mathbf{T}_{\text{cam}\to\text{base}}$$

In [`07_vision_guided_pick_and_place.py`](file:///c:/Users/chees/Documents/Code/FYP/07_vision_guided_pick_and_place.py), this mapping is demonstrated with standard overhead mounting calibration constants that you can refine with physical ruler measurements or ArUco board calibration.

---

## 🔒 5. Safety Practices for Final Year Projects

> [!IMPORTANT]
> - Always keep the physical **Emergency Stop button** within arm's reach when running scripts with hardware connected.
> - Always set `wait=True` in motion commands so your Python script does not queue commands faster than the physical robot can execute them.
> - Test new trajectories first using the built-in **Mock Simulator** or by enabling controller simulation mode: `arm.set_simulation_robot(True)`.
> - Always enforce table clearance limits ($Z \ge 60\text{ mm}$) to prevent collisions with the table surface.
