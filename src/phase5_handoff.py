import os
import sys
import time
import cv2
import numpy as np
import open3d as o3d

from phase1_capture import CameraCaptureEngine
from phase1_diagnostics import MeshDiagnostics
from phase3_reconstruction import MeshReconstructor


class FeatureDrivenMapper:
    """Tracks camera feature movement to trigger keyframes automatically on movement."""

    def __init__(self, focal_length: float = 800.0, min_feature_shift: float = 25.0):
        self.orb = cv2.ORB_create(nfeatures=1500)
        self.min_feature_shift = min_feature_shift
        self.camera_matrix = np.array(
            [[focal_length, 0, 640], [0, focal_length, 360], [0, 0, 1]],
            dtype=np.float64,
        )

        self.point_cloud = o3d.geometry.PointCloud()
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None

    def process_frame_if_moved(self, frame: np.ndarray) -> tuple[bool, int, str]:
        """Evaluates if the camera has moved enough to take a new 3D measurement."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None or len(kp) < 30:
            return False, len(self.point_cloud.points), "Low Texture"

        # First keyframe setup
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_kp = kp
            self.prev_des = des
            return True, 0, "Initial Reference Frame"

        # Match ORB features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(self.prev_des, des)

        if len(matches) < 15:
            return False, len(self.point_cloud.points), "Tracking Lost — Re-align"

        pts_prev = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
        pts_curr = np.float32([kp[m.trainIdx].pt for m in matches])

        # Measure average pixel displacement across matched features
        displacement = np.mean(np.linalg.norm(pts_curr - pts_prev, axis=1))

        # ONLY take a keyframe if camera moved sufficiently (no timer!)
        if displacement < self.min_feature_shift:
            return False, len(self.point_cloud.points), "Hold Steady / Rotate Angle"

        # Calculate pose & triangulate 3D points
        E, _ = cv2.findEssentialMat(
            pts_prev, pts_curr, self.camera_matrix, method=cv2.RANSAC, prob=0.99
        )

        if E is not None:
            _, R, t, mask_pose = cv2.recoverPose(
                E, pts_prev, pts_curr, self.camera_matrix
            )

            P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
            P2 = np.hstack((R, t))

            pts_prev_norm = cv2.undistortPoints(
                np.expand_dims(pts_prev, axis=1), self.camera_matrix, None
            )
            pts_curr_norm = cv2.undistortPoints(
                np.expand_dims(pts_curr, axis=1), self.camera_matrix, None
            )

            pts4D = cv2.triangulatePoints(P1, P2, pts_prev_norm, pts_curr_norm)
            pts3D = (pts4D[:3] / pts4D[3]).T

            valid_mask = (pts3D[:, 2] > 0.1) & (pts3D[:, 2] < 8.0) & (mask_pose.ravel() == 255)
            new_pts = pts3D[valid_mask]

            if len(new_pts) > 0:
                existing_pts = np.asarray(self.point_cloud.points)
                updated_pts = (
                    new_pts
                    if len(existing_pts) == 0
                    else np.vstack((existing_pts, new_pts))
                )
                self.point_cloud.points = o3d.utility.Vector3dVector(updated_pts)

                # Colorize point cloud for visual feedback
                colors = np.tile([0.2, 0.8, 0.4], (len(updated_pts), 1))
                self.point_cloud.colors = o3d.utility.Vector3dVector(colors)

        # Update previous frame references
        self.prev_gray = gray
        self.prev_kp = kp
        self.prev_des = des

        return True, len(self.point_cloud.points), "New Angle Recorded!"


class LiveInteractiveScanner:

    def __init__(self, target_points: int = 400):
        self.target_points = target_points

    def start_session(self, output_cloud_path: str = "data/meshes/live_raw_cloud.ply"):
        engine = CameraCaptureEngine(camera_index=0)
        mapper = FeatureDrivenMapper(min_feature_shift=20.0)

        if not engine.initialize_camera():
            return False

        # Open non-blocking Open3D window for real-time 3D feedback
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Live 3D Mapping Window", width=640, height=480)
        vis.add_geometry(mapper.point_cloud)

        print("\n==========================================")
        print("🎥 FEATURE-DRIVEN LIVE 3D SCANNER")
        print("   Rotate your object/hand slowly.")
        print("   Points are captured automatically on movement.")
        print("   Press [Q] on the camera window when done.")
        print("==========================================\n")

        captured_keyframes = 0

        while True:
            success, data = engine.read_frame()
            if not success or data is None:
                break

            frame = data["frame"]
            is_sharp = data["is_sharp"]

            status_msg = "Hold Steady"
            if is_sharp:
                sampled, pts_count, status_msg = mapper.process_frame_if_moved(frame)
                if sampled:
                    captured_keyframes += 1
                    # Update live 3D viewport
                    vis.update_geometry(mapper.point_cloud)

            # Update live 3D window events
            vis.poll_events()
            vis.update_renderer()

            # Render 2D HUD
            h, w, _ = frame.shape
            cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)

            pts_count = len(mapper.point_cloud.points)
            progress = min(100, int((pts_count / self.target_points) * 100))

            cv2.putText(
                frame,
                f"3D Points: {pts_count:,} | Keyframes: {captured_keyframes}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Status: {status_msg}",
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if is_sharp else (0, 0, 255),
                1,
            )

            # Draw progress bar
            fill_w = int((progress / 100) * (w - 40))
            cv2.rectangle(frame, (20, h - 25), (w - 20, h - 10), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, h - 25), (20 + fill_w, h - 10), (0, 255, 0), -1)

            cv2.imshow("Camera Viewfinder", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        engine.release()
        cv2.destroyAllWindows()
        vis.destroy_window()

        if len(mapper.point_cloud.points) > 0:
            o3d.io.write_point_cloud(output_cloud_path, mapper.point_cloud)
            print(f"\n✅ Scan saved with {len(mapper.point_cloud.points)} points.")
            return True
        return False

    def process_mesh_handoff(
        self,
        cloud_path: str = "data/meshes/live_raw_cloud.ply",
        out_mesh_path: str = "data/meshes/print_ready_output.ply",
    ):
        print("\n--- ⚙️ Reconstructing Surface Mesh ---")
        reconstructor = MeshReconstructor(cloud_path)
        reconstructor.reconstruct_watertight(depth=8)
        reconstructor.normalize(target_scale=1.0)
        reconstructor.save_mesh(out_mesh_path)

        diag = MeshDiagnostics(out_mesh_path)
        report = diag.run_full_diagnostic()
        diag.print_report(report)


if __name__ == "__main__":
    scanner = LiveInteractiveScanner(target_points=500)
    if scanner.start_session():
        scanner.process_mesh_handoff()