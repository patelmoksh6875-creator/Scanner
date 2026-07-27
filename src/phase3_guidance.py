import cv2
import time
import numpy as np
from typing import Dict, Any, List, Tuple
from phase1_capture import CameraCaptureEngine
from phase2_ui import LiveCaptureUI


class GuidanceEngine:

    def __init__(self, target_keyframe_count: int = 30):
        self.target_keyframe_count = target_keyframe_count
        self.prev_gray: np.ndarray | None = None
        self.motion_speed: float = 0.0

    def calculate_optical_flow_speed(self, current_frame: np.ndarray) -> float:
        """Estimates camera movement speed using Lucas-Kanade optical flow."""
        gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0

        # Detect good feature points to track motion
        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7,
        )

        if p0 is not None:
            p1, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, p0, None
            )
            if p1 is not None and status is not None:
                good_new = p1[status == 1]
                good_old = p0[status == 1]
                movement = np.linalg.norm(good_new - good_old, axis=1)
                self.motion_speed = (
                    float(np.mean(movement)) if len(movement) > 0 else 0.0
                )
            else:
                self.motion_speed = 0.0
        else:
            self.motion_speed = 0.0

        self.prev_gray = gray
        return self.motion_speed

    def evaluate_coaching(
        self,
        frame_data: Dict[str, Any],
        keyframe_count: int,
        is_recording: bool,
    ) -> Dict[str, Any]:
        """Evaluates live metrics and produces visual coaching prompts."""
        speed = self.calculate_optical_flow_speed(frame_data["frame"])
        is_sharp = frame_data["is_sharp"]

        # Calculate coverage progress percentage
        progress = min(1.0, keyframe_count / float(self.target_keyframe_count))

        # Default state
        prompt = "STANDBY — Press SPACE to scan"
        prompt_color = (200, 200, 200)  # Gray

        if is_recording:
            if not is_sharp:
                prompt = "⚠️ HOLD STEADY — Image Blurry"
                prompt_color = (0, 0, 255)  # Red
            elif speed > 12.0:
                prompt = "🐢 SLOW DOWN — Moving Too Fast"
                prompt_color = (0, 165, 255)  # Orange
            elif speed < 0.5 and keyframe_count > 0:
                prompt = "🔄 PAN AROUND OBJECT — Cover New Angles"
                prompt_color = (255, 255, 0)  # Yellow
            elif progress >= 1.0:
                prompt = "✅ COVERAGE COMPLETE — Press Q to finish"
                prompt_color = (0, 255, 0)  # Green
            else:
                prompt = "🟢 SCANNING — Smooth movement detected"
                prompt_color = (0, 255, 0)  # Green

        return {
            "prompt": prompt,
            "prompt_color": prompt_color,
            "motion_speed": round(speed, 2),
            "coverage_progress": round(progress * 100, 1),
        }

    def render_guidance_overlay(
        self,
        frame: np.ndarray,
        coaching_info: Dict[str, Any],
    ) -> np.ndarray:
        """Renders guidance prompts and coverage progress bar onto HUD."""
        canvas = frame.copy()
        height, width, _ = canvas.shape

        # 1. Main Guidance Prompt Banner
        prompt_text = coaching_info["prompt"]
        prompt_color = coaching_info["prompt_color"]

        banner_y = 100
        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (20, banner_y - 30),
            (width - 20, banner_y + 15),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)

        cv2.putText(
            canvas,
            prompt_text,
            (35, banner_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            prompt_color,
            2,
        )

        # 2. Progress Meter Bar (Coverage Meter)
        bar_x = 20
        bar_y = height - 60
        bar_w = width - 40
        bar_h = 14

        progress_pct = coaching_info["coverage_progress"]
        fill_w = int((progress_pct / 100.0) * bar_w)

        # Background track
        cv2.rectangle(
            canvas,
            (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h),
            (50, 50, 50),
            -1,
        )
        # Progress fill
        fill_color = (0, 255, 0) if progress_pct >= 100 else (255, 180, 0)
        cv2.rectangle(
            canvas,
            (bar_x, bar_y),
            (bar_x + fill_w, bar_y + bar_h),
            fill_color,
            -1,
        )
        # Outline border
        cv2.rectangle(
            canvas,
            (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h),
            (200, 200, 200),
            1,
        )

        # Label above progress bar
        cv2.putText(
            canvas,
            f"Scan Coverage: {progress_pct:.0f}%",
            (bar_x, bar_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )

        return canvas


if __name__ == "__main__":
    engine = CameraCaptureEngine(camera_index=0)
    ui = LiveCaptureUI()
    coach = GuidanceEngine(target_keyframe_count=20)

    if engine.initialize_camera():
        print("\n🧠 Phase 3 Guidance Engine Running...")
        is_recording = False
        last_sample_time = time.time()

        while True:
            success, data = engine.read_frame()
            if not success or data is None:
                break

            frame = data["frame"]
            current_time = time.time()

            # Record sharp keyframes when moving at an acceptable pace
            coaching = coach.evaluate_coaching(
                data, len(ui.recorded_keyframes), is_recording
            )

            if (
                is_recording
                and data["is_sharp"]
                and coaching["motion_speed"] <= 12.0
                and (current_time - last_sample_time >= 0.4)
            ):
                ui.recorded_keyframes.append(frame)
                last_sample_time = current_time

            # Render UI HUD + Guidance Layer
            hud_frame = ui.draw_hud(frame, data, is_recording=is_recording)
            final_frame = coach.render_guidance_overlay(hud_frame, coaching)

            cv2.imshow("Phase 3 - Live Guidance UX", final_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                is_recording = not is_recording
            elif key == ord("r"):
                ui.recorded_keyframes.clear()
            elif key == ord("q"):
                break

        engine.release()
        cv2.destroyAllWindows()