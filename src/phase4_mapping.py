import cv2
import open3d as o3d
import numpy as np
from typing import List, Tuple, Optional


class IncrementalMapper:

    def __init__(self, focal_length: float = 800.0):
        # Initialize ORB feature detector
        self.orb = cv2.ORB_create(nfeatures=2000)
        
        # Flann-based matcher for rapid feature matching
        FLANN_INDEX_LSH = 6
        index_params = dict(
            algorithm=FLANN_INDEX_LSH,
            table_number=6,
            key_size=12,
            multi_probe_level=1,
        )
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

        # Approximate camera intrinsic matrix
        self.focal_length = focal_length
        self.camera_matrix = np.array(
            [[focal_length, 0, 640], [0, focal_length, 360], [0, 0, 1]],
            dtype=np.float64,
        )

        # Global point cloud accumulator
        self.point_cloud = o3d.geometry.PointCloud()
        self.prev_keyframe = None
        self.prev_kp = None
        self.prev_des = None

    def add_keyframe(self, frame: np.ndarray) -> int:
        """Processes a new keyframe and appends extracted 3D points to the cloud."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None or len(kp) < 20:
            return len(self.point_cloud.points)

        # If first keyframe, initialize reference frame
        if self.prev_keyframe is None:
            self.prev_keyframe = gray
            self.prev_kp = kp
            self.prev_des = des
            return 0

        # Match features with previous keyframe
        try:
            matches = self.matcher.knnMatch(self.prev_des, des, k=2)
        except Exception:
            return len(self.point_cloud.points)

        # Lowe's ratio test for good matches
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        if len(good_matches) >= 15:
            pts_prev = np.float32(
                [self.prev_kp[m.queryIdx].pt for m in good_matches]
            )
            pts_curr = np.float32([kp[m.trainIdx].pt for m in good_matches])

            # Calculate Essential Matrix to recover relative pose
            E, mask = cv2.findEssentialMat(
                pts_prev,
                pts_curr,
                self.camera_matrix,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.0,
            )

            if E is not None:
                _, R, t, mask_pose = cv2.recoverPose(
                    E, pts_prev, pts_curr, self.camera_matrix
                )

                # Triangulate points between frames
                P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
                P2 = np.hstack((R, t))

                pts_prev_norm = cv2.undistortPoints(
                    np.expand_dims(pts_prev, axis=1), self.camera_matrix, None
                )
                pts_curr_norm = cv2.undistortPoints(
                    np.expand_dims(pts_curr, axis=1), self.camera_matrix, None
                )

                pts4D = cv2.triangulatePoints(
                    P1, P2, pts_prev_norm, pts_curr_norm
                )
                pts3D = pts4D[:3] / pts4D[3]
                pts3D = pts3D.T

                # Filter valid positive-depth points
                valid_mask = (
                    (pts3D[:, 2] > 0.1)
                    & (pts3D[:, 2] < 10.0)
                    & (mask_pose.ravel() == 255)
                )
                new_points = pts3D[valid_mask]

                if len(new_points) > 0:
                    # Append new points to Open3D cloud
                    existing_pts = np.asarray(self.point_cloud.points)
                    if len(existing_pts) == 0:
                        all_pts = new_points
                    else:
                        all_pts = np.vstack((existing_pts, new_points))

                    self.point_cloud.points = o3d.utility.Vector3dVector(all_pts)

        # Update previous frame references
        self.prev_keyframe = gray
        self.prev_kp = kp
        self.prev_des = des

        return len(self.point_cloud.points)

    def save_point_cloud(self, output_path: str):
        """Exports the generated live point cloud to file."""
        o3d.io.write_point_cloud(output_path, self.point_cloud)
        print(
            f"💾 Point cloud saved ({len(self.point_cloud.points)} points) ➡️ {output_path}"
        )


if __name__ == "__main__":
    from phase1_capture import CameraCaptureEngine
    import time

    engine = CameraCaptureEngine(camera_index=0)
    mapper = IncrementalMapper()

    if engine.initialize_camera():
        print("\n🗺️ Phase 4 Incremental Mapper Running...")
        print("Move camera slowly around an object. Press 'q' to stop.")

        while True:
            success, data = engine.read_frame()
            if not success or data is None:
                break

            frame = data["frame"]
            if data["is_sharp"]:
                point_count = mapper.add_keyframe(frame)
                cv2.putText(
                    frame,
                    f"Live 3D Points: {point_count}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Phase 4 - Incremental 3D Mapping", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        engine.release()
        cv2.destroyAllWindows()
        mapper.save_point_cloud("data/meshes/live_point_cloud.ply")