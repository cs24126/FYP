"""
Intel RealSense D435 + OpenCV: Square Object Detection & Depth Measurement
--------------------------------------------------------------------------
This script streams aligned RGB and Depth feeds from an Intel RealSense D435 camera,
detects square objects using OpenCV contour analysis and polygon approximation,
and calculates:
  1. Accurate median depth (Z) in meters and millimeters.
  2. Real-world 3D camera coordinates (X, Y, Z) via sensor deprojection.
  3. Physical side length (width & height) of the square object.
  4. Real-time interactive point-and-click depth query.

Requirements:
  pip install pyrealsense2 opencv-python numpy
"""

import cv2
import numpy as np
from camera_calibration import compare_color_intrinsics, load_camera_calibration

# Try importing pyrealsense2
try:
    import pyrealsense2 as rs
except ImportError:
    rs = None


class RealSenseSquareDetector:
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps

        self.compare_saved_profile = True
        self.pipeline = None
        self.align = None
        self.depth_scale = 0.001  # Default D435 depth scale: 1 unit = 1mm
        self.intrinsics = None

        # Interactive click coordinates (x, y)
        self.clicked_point = None

        # Post-processing filters for cleaner depth data
        self.spatial_filter = None
        self.temporal_filter = None
        self.hole_filling = None

    def initialize_camera(self, compare_saved_profile=None):
        """Initializes and starts the RealSense D435 pipeline with aligned color & depth."""
        if rs is None:
            raise ImportError(
                "pyrealsense2 is not installed! Run: pip install pyrealsense2"
            )

        print("[INFO] Initializing Intel RealSense D435 pipeline...")
        self.pipeline = rs.pipeline()
        config = rs.config()

        # Enable Depth and Color Streams
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

        # Start streaming
        profile = self.pipeline.start(config)

        # Retrieve depth scale (e.g. 0.001 m/unit for D435)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print(f"[INFO] Depth Scale: {self.depth_scale} m/unit")

        # Create Align object (Align Depth to Color stream)
        # This is CRITICAL: Color and Depth sensors are physically offset on the D435.
        self.align = rs.align(rs.stream.color)

        # Retrieve Camera Intrinsics for 2D-to-3D deprojection
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrinsics = color_stream.get_intrinsics()
        print(f"[INFO] Camera Intrinsics: fx={self.intrinsics.fx:.1f}, fy={self.intrinsics.fy:.1f}, ppx={self.intrinsics.ppx:.1f}, ppy={self.intrinsics.ppy:.1f}")

        if compare_saved_profile is None:
            compare_saved_profile = self.compare_saved_profile
        try:
            calibration = load_camera_calibration() if compare_saved_profile else None
            if calibration is None:
                print("[INFO] No shared camera calibration file; using live RealSense intrinsics.")
            else:
                matches, message = compare_color_intrinsics(
                    calibration, self.intrinsics, self.width, self.height
                )
                level = "INFO" if matches else "WARNING"
                print(f"[{level}] {message}; 06 continues using live RealSense intrinsics.")
        except Exception as exc:
            print(f"[WARNING] Could not read optional camera_calibration.json: {exc}")

        # Optional: Initialize real-time depth filters
        self.spatial_filter = rs.spatial_filter()
        self.temporal_filter = rs.temporal_filter()
        self.hole_filling = rs.hole_filling_filter()

        print("[SUCCESS] RealSense D435 stream started successfully.")

    def get_frames(self):
        """Fetches and aligns color and depth frames."""
        frames = self.pipeline.wait_for_frames()

        # Align depth frame to color frame coordinate space
        aligned_frames = self.align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            return None, None, None

        # Apply depth post-processing filters
        filtered_depth = self.spatial_filter.process(depth_frame)
        filtered_depth = self.temporal_filter.process(filtered_depth)
        filtered_depth = self.hole_filling.process(filtered_depth)
        depth_frame = filtered_depth.as_depth_frame()

        # Convert to NumPy arrays
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        return color_image, depth_image, depth_frame

    def get_robust_depth(self, depth_frame, cx, cy, patch_radius=4):
        """
        Samples an NxN neighborhood around (cx, cy) and returns the median valid depth.
        This prevents dropouts or zero-depth noise on reflective/dark surfaces.
        """
        depths = []
        h, w = self.height, self.width

        for dy in range(-patch_radius, patch_radius + 1):
            for dx in range(-patch_radius, patch_radius + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    d = depth_frame.get_distance(int(nx), int(ny))
                    if d > 0.05:  # Filter out invalid or zero returns (< 5cm)
                        depths.append(d)

        if len(depths) > 0:
            return float(np.median(depths))
        return 0.0

    def deproject_to_3d(self, u, v, depth_m):
        """
        Converts 2D pixel coordinates (u, v) and depth (Z in meters) into 
        real-world 3D Cartesian coordinates (X, Y, Z in meters) in the camera frame.
        """
        if self.intrinsics is None or depth_m <= 0:
            return 0.0, 0.0, 0.0
        
        # rs2_deproject_pixel_to_point: uses fx, fy, ppx, ppy
        point_3d = rs.rs2_deproject_pixel_to_point(self.intrinsics, [u, v], depth_m)
        return point_3d[0], point_3d[1], point_3d[2]

    def detect_square_objects(self, color_image, min_area=1500, max_area=100000):
        """
        Detects square/quadrilateral objects in the color image using OpenCV.
        Filters contours by:
          1. Minimum & Maximum area
          2. Polygon approximation (must have 4 vertices)
          3. Convexity
          4. Aspect ratio (width / height) close to 1.0 (0.80 - 1.20)
        """
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        
        # Blur to reduce high-frequency noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection using Canny
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges to close gaps in contours
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Find external contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        squares = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area < area < max_area):
                continue

            # Approximate contour to polygon
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

            # Check if quadrilateral (4 vertices) and convex
            if len(approx) == 4 and cv2.isContourConvex(approx):
                # Calculate bounding box & aspect ratio
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = float(w) / float(h)

                # Square check: Aspect ratio should be approximately 1.0
                if 0.80 <= aspect_ratio <= 1.25:
                    # Calculate centroid using image moments
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                    else:
                        cx, cy = x + w // 2, y + h // 2

                    squares.append({
                        "contour": approx,
                        "bbox": (x, y, w, h),
                        "centroid": (cx, cy),
                        "aspect_ratio": aspect_ratio,
                        "area": area,
                        "pixel_width": w,
                        "pixel_height": h
                    })

        return squares

    def on_mouse_click(self, event, x, y, flags, param):
        """Allows clicking any point on the image to inspect its depth."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)
            print(f"[CLICK] Selected pixel: ({x}, {y})")

    def run(self):
        """Main processing loop."""
        try:
            self.initialize_camera()
        except Exception as e:
            print(f"\n[ERROR] Could not start RealSense camera: {e}")
            print("\nTroubleshooting Tips:")
            print("  1. Make sure your Intel RealSense D435 is plugged into a USB 3.0 port (blue port).")
            print("  2. Install required dependencies: pip install pyrealsense2 opencv-python numpy")
            print("  3. Verify the camera is recognized in Intel RealSense Viewer if testing on Windows.")
            return

        window_name = "Intel RealSense D435 - Square Object Depth Measurement"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, self.on_mouse_click)

        print("\n=== RealSense D435 Depth Measurement Started ===")
        print("  - Place a square object in front of the camera (0.3m to 2.0m).")
        print("  - Left-Click anywhere in the feed to inspect depth at that pixel.")
        print("  - Press 'q' or 'ESC' to exit.\n")

        try:
            while True:
                color_image, depth_image, depth_frame = self.get_frames()
                if color_image is None:
                    continue

                display_image = color_image.copy()

                # 1. Detect Square Objects
                detected_squares = self.detect_square_objects(color_image)

                for idx, sq in enumerate(detected_squares, start=1):
                    cx, cy = sq["centroid"]
                    approx = sq["contour"]
                    w, h = sq["pixel_width"], sq["pixel_height"]

                    # 2. Measure Depth at the Square's Centroid (in meters)
                    depth_m = self.get_robust_depth(depth_frame, cx, cy, patch_radius=4)
                    depth_mm = depth_m * 1000.0

                    # 3. Calculate 3D Real-World Camera Coordinates [X, Y, Z] in meters
                    cam_x, cam_y, cam_z = self.deproject_to_3d(cx, cy, depth_m)

                    # 4. Estimate Physical Side Length of the Square in millimeters
                    # Formula: physical_size = (pixel_size * depth) / focal_length
                    if self.intrinsics is not None and depth_m > 0:
                        real_w_mm = (w * depth_mm) / self.intrinsics.fx
                        real_h_mm = (h * depth_mm) / self.intrinsics.fy
                        size_str = f"Size: {real_w_mm:.1f}x{real_h_mm:.1f} mm"
                    else:
                        size_str = f"Pixels: {w}x{h}"

                    # Visual Rendering: Draw Polygon Boundary
                    cv2.drawContours(display_image, [approx], -1, (0, 255, 0), 2)

                    # Draw Centroid Crosshair
                    cv2.drawMarker(display_image, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)

                    # Text Overlays
                    header = f"Square #{idx}"
                    depth_str = f"Depth: {depth_m:.3f} m ({depth_mm:.0f} mm)"
                    coord_str = f"Cam XYZ: [{cam_x*1000:.0f}, {cam_y*1000:.0f}, {cam_z*1000:.0f}] mm"

                    # Display text above/beside object
                    text_y = max(25, cy - 35)
                    cv2.putText(display_image, header, (cx - 40, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    cv2.putText(display_image, depth_str, (cx - 70, text_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)
                    cv2.putText(display_image, coord_str, (cx - 90, text_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 2)
                    cv2.putText(display_image, size_str, (cx - 65, text_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 255), 2)

                # 5. Handle Interactive Click Point (Query any location)
                if self.clicked_point is not None:
                    px, py = self.clicked_point
                    click_depth = self.get_robust_depth(depth_frame, px, py, patch_radius=3)
                    click_x, click_y, click_z = self.deproject_to_3d(px, py, click_depth)

                    cv2.circle(display_image, (px, py), 6, (0, 0, 255), -1)
                    click_info = f"Point ({px},{py}) -> Depth: {click_depth:.3f}m | XYZ: [{click_x:.2f}, {click_y:.2f}, {click_z:.2f}]m"
                    cv2.putText(display_image, click_info, (15, self.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # 6. Colorize Depth Map for Side-by-Side Visualization
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_image, alpha=0.03), 
                    cv2.COLORMAP_JET
                )

                # Top Status HUD
                status_text = f"Squares Detected: {len(detected_squares)} | Press 'q' to Exit"
                cv2.putText(display_image, status_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Combine RGB with Depth Colormap side-by-side
                combined_view = np.hstack((display_image, depth_colormap))

                cv2.imshow(window_name, combined_view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    break

        except KeyboardInterrupt:
            print("\nTerminated by user.")
        finally:
            self.stop()

    def stop(self):
        """Releases camera resources and closes OpenCV windows."""
        print("[INFO] Shutting down RealSense pipeline and OpenCV windows...")
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        cv2.destroyAllWindows()
        print("[DONE] Camera disconnected.")


if __name__ == "__main__":
    detector = RealSenseSquareDetector(width=640, height=480, fps=30)
    detector.run()
