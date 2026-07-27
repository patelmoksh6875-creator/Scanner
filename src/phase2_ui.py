import cv2
import time
import numpy as np
from typing import Dict, Any, List
from phase1_capture import CameraCaptureEngine


class LiveCaptureUI:

    def __init__(self):
        self.recorded_keyframes: List[np.ndarray] = []

    def draw_hud(
        self,
        frame: np.ndarray,
        metrics: Dict[str, Any],
        is_recording: bool = False,
    ) -> np.ndarray:
        """Renders the HUD overlay and visual indicators onto the frame."""
        hud = frame.copy()
        height, width, _ = hud.shape

        # --- 1. Top Status Bar ---
        overlay = hud.copy()
        cv2.rectangle(overlay, (0, 0), (width, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, hud, 0.4, 0, hud)

        # Status Badge (REC vs PAUSED)
        rec_color = (0, 0, 255) if is_recording else (128, 128, 128)
        rec_text = "● REC" if is_recording else "⏸ PAUSED"
        cv2.putText(
            hud, rec_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, rec_color, 2
        )

        # Keyframes Count Indicator
        count_text = f"Keyframes: {len(self.recorded_keyframes)}"
        cv2.putText(
            hud,
            count_text,
            (160, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Sharpness Quality Indicator
        blur_score = metrics.get("blur_score", 0.0)
        is_sharp = metrics.get("is_sharp", False)
        quality_color = (0, 255, 0) if is_sharp else (0, 0, 255)
        quality_text = f"Quality: {'GOOD' if is_sharp else 'BLURRY'} ({blur_score:.1f})"
        cv2.putText(
            hud,
            quality_text,
            (width - 320, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            quality_color,
            2,
        )

        # --- 2. Bounding & Framing Overlay ---
        center_x, center_y = width // 2, height // 2
        box_w, box_h = int(width * 0.5), int(height * 0.6)
        x1, y1 = center_x - box_w // 2, center_y - box_h // 2
        x2, y2 = center_x + box_w // 2, center_y + box_h // 2

        # Draw Corner Reticles for object framing
        corner_len = 30
        corner_color = (255, 200, 0) if is_recording else (180, 180, 180)
        thick = 2

        # Top-Left Corner
        cv2.line(hud, (x1, y1), (x1 + corner_len, y1), corner_color, thick)
        cv2.line(hud, (x1, y1), (x1, y1 + corner_len), corner_color, thick)

        # Top-Right Corner
        cv2.line(hud, (x2, y1), (x2 - corner_len, y1), corner_color, thick)
        cv2.line(hud, (x2, y1), (x2, y1 + corner_len), corner_color, thick)

        # Bottom-Left Corner
        cv2.line(hud, (x1, y2), (x1 + corner_len, y2), corner_color, thick)
        cv2.line(hud, (x1, y2), (x1, y2 - corner_len), corner_color, thick)

        # Bottom-Right Corner
        cv2.line(hud, (x2, y2), (x2 - corner_len, y2), corner_color, thick)
        cv2.line(hud, (x2, y2), (x2, y2 - corner_len), corner_color, thick)

        # Center Crosshair
        ch_size = 10
        cv2.line(
            hud,
            (center_x - ch_size, center_y),
            (center_x + ch_size, center_y),
            (255, 255, 255),
            1,
        )
        cv2.line(
            hud,
            (center_x, center_y - ch_size),
            (center_x, center_y + ch_size),
            (255, 255, 255),
            1,
        )

        # --- 3. Bottom Controls Guide ---
        bot_overlay = hud.copy()
        cv2.rectangle(bot_overlay, (0, height - 40), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(bot_overlay, 0.6, hud, 0.4, 0, hud)

        controls_text = "[SPACE]: Toggle Record | [R]: Reset | [Q]: Finish Phase 2"
        cv2.putText(
            hud,
            controls_text,
            (20, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        return hud


if __name__ == "__main__":
    engine = CameraCaptureEngine(camera_index=0)
    ui = LiveCaptureUI()

    if engine.initialize_camera():
        print("\n🖥️ Phase 2 Live UI Running...")
        is_recording = False
        last_sample_time = time.time()
        sample_interval = 0.5  # Collect a frame every 0.5 seconds when recording

        while True:
            success, data = engine.read_frame()
            if not success or data is None:
                print("⚠️ Failed to read frame.")
                break

            frame = data["frame"]

            # Store keyframes if recording, sharp, and interval met
            current_time = time.time()
            if (
                is_recording
                and data["is_sharp"]
                and (current_time - last_sample_time >= sample_interval)
            ):
                ui.recorded_keyframes.append(frame)
                last_sample_time = current_time

            # Render HUD
            hud_frame = ui.draw_hud(frame, data, is_recording=is_recording)

            cv2.imshow("Phase 2 - Live Capture UI", hud_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                is_recording = not is_recording
            elif key == ord("r"):
                ui.recorded_keyframes.clear()
            elif key == ord("q"):
                break

        engine.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Captured {len(ui.recorded_keyframes)} valid keyframes.")