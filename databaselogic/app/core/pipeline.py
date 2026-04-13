"""
app/core/pipeline.py
====================
The single orchestrator for the real-time attendance pipeline.

Responsibilities (ONLY these):
  1. Capture frames from the camera
  2. Run face detection / recognition inference (mock here)
  3. Dispatch results to the logic module  (Person A)
  4. Dispatch metrics and frame to the monitor module  (Person B)

Rules:
  - NO database logic
  - NO UI / rendering logic
  - NO threading
  - NO heavy computation
  - Calls external modules strictly through the documented interface contract
"""

import time
from typing import List

from app.core.types import Detection

# ---------------------------------------------------------------------------
# External module imports — Person A and Person B plug in here.
# If either module is absent the import will raise ImportError at startup,
# which is the correct, fast-fail behaviour for a collaborative system.
# ---------------------------------------------------------------------------
from app.backend.logic import AttendanceLogic       # Person A
from app.backend.database import AttendanceDB       # Person A (dependency of logic)
from monitoring.monitor import Monitor          # Person B


class Pipeline:
    """
    Top-level orchestrator.  Instantiated once and kept alive for the
    duration of the process.  All state lives in the injected modules.
    """

    def __init__(self) -> None:
        # --- Person A: attendance logic + database -----------------------
        db    = AttendanceDB()
        self._logic   = AttendanceLogic(db=db)

        # --- Person B: monitoring / UI -----------------------------------
        self._monitor = Monitor()

        # --- Camera / capture handle (replace with real capture) ---------
        self._cap = self._open_camera()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Blocking run loop.  Processes frames until the camera is closed
        or a stop signal is received.

        Loop structure per frame:
            capture → infer → logic → monitor → repeat
        """
        try:
            while True:
                frame_start: float = time.monotonic()

                # 1. Capture one frame from the camera
                frame = self._capture_frame()
                if frame is None:
                    break   # Camera closed or end of stream

                # 2. Run inference — returns List[Detection]
                #    Replace _mock_inference() with real model call
                detections: List[Detection] = self._run_inference(frame)

                current_time: float = time.time()   # Wall-clock for attendance

                # 3. Attendance logic  (Person A interface)
                #    Side-effect only — updates DB, manages active users
                self._logic.process_detections(detections, current_time)

                # 4. Monitoring / UI  (Person B interface)
                frame_end: float = time.monotonic()
                elapsed:   float = frame_end - frame_start          # seconds
                fps:       float = 1.0 / elapsed if elapsed > 0 else 0.0
                latency:   float = elapsed * 1000.0                 # ms

                self._monitor.update_metrics(fps, latency)
                self._monitor.render(frame)

        finally:
            # Always release resources on exit
            self._shutdown()

    # ------------------------------------------------------------------
    # Camera helpers — replace with real capture implementation
    # ------------------------------------------------------------------

    def _open_camera(self):
        """
        Open the video capture source.
        Returns a capture object (cv2.VideoCapture or equivalent).
        Replace this stub with the actual Jetson camera init.
        """
        try:
            import cv2  # type: ignore
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Camera device 0 could not be opened.")
            return cap
        except ImportError:
            # cv2 not available in testing — return None for mock mode
            return None

    def _capture_frame(self):
        """
        Read one frame from the capture source.
        Returns a frame (numpy array) or None if the stream is exhausted.
        """
        if self._cap is None:
            # Mock mode: return a sentinel so the loop can be exercised
            return object()

        import cv2  # type: ignore
        ret, frame = self._cap.read()
        return frame if ret else None

    # ------------------------------------------------------------------
    # Inference stub — replace with real model
    # ------------------------------------------------------------------

    def _run_inference(self, frame) -> List[Detection]:
        """
        Run face detection + recognition on a single frame.

        Returns a list of Detection dicts conforming to the shared contract
        defined in core/types.py.

        Replace this stub with the real model call (TensorRT, DeepFace, etc.).
        The return type and shape MUST NOT change.
        """
        # Stub: returns empty list — no detections in mock mode
        # Real implementation would populate name and track_id from the model.
        detections: List[Detection] = []
        return detections

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self) -> None:
        """Release camera and flush pending work in all modules."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

        # Give Person A's logic a chance to flush DB writes
        if hasattr(self._logic, "shutdown"):
            self._logic.shutdown()