import cv2
import time
import numpy as np
from typing import Optional, Tuple, Dict, Any


class CameraCaptureEngine:

    def __init__(
        self,
        camera_index: int = 0,
        target_width: int = 1280,
        target_height: int = 720,
        blur_threshold: float = 100.0,
    ):
        self.camera_index = camera_index
        self.target_width = target_width
        self.target_height = target_height
        self.blur_threshold = blur_threshold
        self.cap: Optional[cv2.VideoCapture] = None

    def initialize_camera(self) -> bool:
        """Initializes the video capture device and sets stream properties."""
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            print(f"❌ Error: Could not open camera at index {self.camera_index}.")
            return False

        # Request resolution configuration
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"🎥 Camera initialized at index {self.camera_index} ({actual_w}x{actual_h})")
        return True

    def calculate_blur(self, frame: np.ndarray) -> float:
        """Calculates Laplacian variance to quantify image sharpness/blur."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def process_frame(
        self, frame: np.ndarray
    ) -> Dict[str, Any]:
        """Analyzes a single video frame for quality metrics."""
        blur_score = self.calculate_blur(frame)
        is_sharp = blur_score >= self.blur_threshold

        return {
            "frame": frame,
            "blur_score": round(blur_score, 2),
            "is_sharp": is_sharp,
            "timestamp": time.time(),
        }

    def read_frame(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Grabs the next frame from the camera feed and evaluates quality."""
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        frame_data = self.process_frame(frame)
        return True, frame_data

    def release(self):
        """Releases the camera device."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
            print("🔒 Camera released.")


if __name__ == "__main__":
    engine = CameraCaptureEngine(camera_index=0)

    if engine.initialize_camera():
        print("\nStarting basic capture test... Press 'q' in the window to stop.")

        while True:
            success, data = engine.read_frame()
            if not success or data is None:
                print("⚠️ Failed to read frame.")
                break

            frame = data["frame"]
            blur_score = data["blur_score"]
            is_sharp = data["is_sharp"]

            # Visual status indicator on feed
            color = (0, 255, 0) if is_sharp else (0, 0, 255)
            status_str = f"Sharpness: {blur_score:.1f} | {'OK' if is_sharp else 'BLURRY'}"

            cv2.putText(
                frame,
                status_str,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            cv2.imshow("Phase 1 - Camera Feed Setup", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        engine.release()
        cv2.destroyAllWindows()