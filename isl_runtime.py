from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from tensorflow import keras

from isl_utils import (
    PredictionSmoother,
    build_feature_vector,
    calc_landmark_list,
    load_labels,
    pre_process_landmark,
    resolve_project_path,
)


mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands


@dataclass(frozen=True)
class ModelConfig:
    id: str
    name: str
    model_path: Path
    labels_path: Path | None
    description: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "model_path": str(self.model_path),
            "labels_path": str(self.labels_path) if self.labels_path else "",
        }


@dataclass
class RuntimeConfig:
    camera_index: int = 0
    camera_probe_limit: int = 4
    confidence_threshold: float = 0.7
    margin_threshold: float = 0.12
    history_size: int = 6
    min_consensus: int = 4
    release_frames: int = 8
    max_text_length: int = 24
    max_num_hands: int = 1
    model_complexity: int = 0
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    mirror: bool = True


def load_classifier(model_path: Path):
    resolved_model_path = model_path.resolve()
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_model_path}")
    return keras.models.load_model(str(resolved_model_path))


def open_camera(camera_index: int) -> cv2.VideoCapture:
    attempts: list[tuple[str, cv2.VideoCapture]] = []
    backend_candidates: list[tuple[str, int | None]] = [("default", None)]

    if hasattr(cv2, "CAP_DSHOW"):
        backend_candidates.insert(0, ("DirectShow", cv2.CAP_DSHOW))
    if hasattr(cv2, "CAP_MSMF"):
        backend_candidates.append(("MediaFoundation", cv2.CAP_MSMF))

    for backend_name, backend_id in backend_candidates:
        cap = cv2.VideoCapture(camera_index) if backend_id is None else cv2.VideoCapture(camera_index, backend_id)
        if cap.isOpened():
            return cap
        attempts.append((backend_name, cap))

    for _, cap in attempts:
        cap.release()

    tried_backends = ", ".join(backend_name for backend_name, _ in backend_candidates)
    raise RuntimeError(f"Unable to open camera index {camera_index}. Tried backends: {tried_backends}.")


def build_camera_options(selected_index: int, probe_limit: int) -> list[int]:
    indices = list(range(max(0, probe_limit) + 1))
    if selected_index not in indices:
        indices.append(selected_index)
    return sorted(set(indices))


def create_default_models() -> list[ModelConfig]:
    project_models = [
        ModelConfig(
            id="full",
            name="Full Sign Set",
            model_path=resolve_project_path("model.h5"),
            labels_path=resolve_project_path("labels.txt"),
            description="Original broader model with letters and numbers.",
        ),
        ModelConfig(
            id="abc_improved",
            name="A/B/C Precision",
            model_path=resolve_project_path("model_abc_improved.h5"),
            labels_path=resolve_project_path("labels_abc.txt"),
            description="Higher-accuracy model trained only on A, B, and C.",
        ),
    ]

    return [model for model in project_models if model.model_path.exists()]


def draw_overlay(
    image,
    label: str | None,
    confidence: float,
    margin: float,
    captured_text: str,
    awaiting_release: bool,
    fps: float,
    model_name: str,
) -> None:
    status_text = label if label is not None else "No confident gesture"
    confidence_text = f"{confidence:.1%}" if label is not None else "--"
    margin_text = f"{margin:.1%}" if label is not None else "--"
    release_text = "Remove your hand to capture the next letter." if awaiting_release else "Ready for next gesture."
    top_panel_right = max(24, min(700, image.shape[1] - 12))
    bottom_panel_top = max(12, image.shape[0] - 90)

    cv2.rectangle(image, (12, 12), (top_panel_right, 174), (20, 20, 20), -1)
    cv2.putText(image, f"Model: {model_name}", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 220, 255), 2)
    cv2.putText(image, f"Prediction: {status_text}", (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(
        image,
        f"Confidence: {confidence_text} | Margin: {margin_text}",
        (28, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (210, 210, 210),
        2,
    )
    cv2.putText(image, f"FPS: {fps:.1f}", (28, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 210, 210), 2)
    cv2.putText(image, release_text, (28, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (110, 220, 255), 2)

    displayed_text = captured_text if captured_text else "[empty]"
    cv2.rectangle(image, (12, bottom_panel_top), (image.shape[1] - 12, image.shape[0] - 12), (20, 20, 20), -1)
    cv2.putText(
        image,
        f"Captured text: {displayed_text}",
        (28, image.shape[0] - 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        image,
        "Use q/c/b in the CLI or the browser buttons in the web UI.",
        (28, image.shape[0] - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (210, 210, 210),
        2,
    )


class ISLDetectorRuntime:
    def __init__(
        self,
        config: RuntimeConfig,
        models: list[ModelConfig] | None = None,
        initial_model_id: str | None = None,
    ) -> None:
        self.config = config
        self.models = {model.id: model for model in (models or create_default_models())}
        if not self.models:
            raise ValueError("No usable models were found in the project directory.")

        self.lock = threading.Lock()
        self.cap = open_camera(self.config.camera_index)
        self.camera_options = build_camera_options(self.config.camera_index, self.config.camera_probe_limit)

        self.hands = mp_hands.Hands(
            model_complexity=self.config.model_complexity,
            max_num_hands=self.config.max_num_hands,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

        selected_model_id = initial_model_id if initial_model_id in self.models else next(iter(self.models))
        self.active_model_id = ""
        self.active_model_name = ""
        self.model = None
        self.labels: list[str] = []
        self.input_size = 0
        self.smoother = PredictionSmoother(
            history_size=self.config.history_size,
            min_consensus=self.config.min_consensus,
        )
        self.captured_text = ""
        self.awaiting_release = False
        self.frames_without_valid_hand = self.config.release_frames
        self.last_prediction: str | None = None
        self.last_preview_label: str | None = None
        self.last_confidence = 0.0
        self.last_margin = 0.0
        self.last_fps = 0.0
        self.last_error = ""
        self.last_hint = "Show one sign clearly in front of the camera."
        self.previous_frame_time = time.time()

        self.set_model(selected_model_id)

    def available_models(self) -> list[dict[str, str]]:
        return [model.to_dict() for model in self.models.values()]

    def _reset_runtime_state(self, hint: str, clear_text: bool = False) -> None:
        if clear_text:
            self.captured_text = ""
        self.awaiting_release = False
        self.frames_without_valid_hand = self.config.release_frames
        self.last_prediction = None
        self.last_preview_label = None
        self.last_confidence = 0.0
        self.last_margin = 0.0
        self.last_error = ""
        self.last_hint = hint
        self.previous_frame_time = time.time()
        self.smoother.clear()

    def set_model(self, model_id: str) -> None:
        if model_id not in self.models:
            raise KeyError(f"Unknown model id: {model_id}")

        model_config = self.models[model_id]
        model = load_classifier(model_config.model_path)
        labels = load_labels(model_config.labels_path.resolve() if model_config.labels_path else None)

        output_size = int(model.output_shape[-1])
        input_size = int(model.input_shape[-1])
        if len(labels) != output_size:
            raise ValueError(
                f"Model output size ({output_size}) does not match number of labels ({len(labels)})."
            )

        with self.lock:
            self.model = model
            self.labels = labels
            self.input_size = input_size
            self.active_model_id = model_config.id
            self.active_model_name = model_config.name
            self._reset_runtime_state("Model switched. Show one sign clearly in front of the camera.", clear_text=True)

    def update_thresholds(self, confidence_threshold: float, margin_threshold: float) -> None:
        with self.lock:
            self.config.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
            self.config.margin_threshold = max(0.0, min(1.0, margin_threshold))

    def set_camera_index(self, camera_index: int) -> None:
        with self.lock:
            if camera_index == self.config.camera_index:
                self.last_hint = f"Camera index {camera_index} is already active."
                return

            previous_cap = self.cap
            previous_index = self.config.camera_index
            new_cap = open_camera(camera_index)

            self.cap = new_cap
            self.config.camera_index = camera_index
            self.camera_options = build_camera_options(camera_index, self.config.camera_probe_limit)
            self._reset_runtime_state(f"Switched to camera index {camera_index}.")

            if previous_cap.isOpened():
                previous_cap.release()

            if previous_index != camera_index:
                self.last_hint = (
                    f"Switched to camera index {camera_index}. "
                    "If this is not the right feed, try another index from the list."
                )

    def clear_text(self) -> None:
        with self.lock:
            self.captured_text = ""
            self.awaiting_release = False
            self.frames_without_valid_hand = self.config.release_frames
            self.smoother.clear()

    def backspace(self) -> None:
        with self.lock:
            self.captured_text = self.captured_text[:-1]

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "active_model_id": self.active_model_id,
                "active_model_name": self.active_model_name,
                "camera_index": self.config.camera_index,
                "camera_options": self.camera_options,
                "prediction": self.last_prediction,
                "preview_label": self.last_preview_label,
                "confidence": round(self.last_confidence, 4),
                "margin": round(self.last_margin, 4),
                "fps": round(self.last_fps, 2),
                "captured_text": self.captured_text,
                "awaiting_release": self.awaiting_release,
                "confidence_threshold": self.config.confidence_threshold,
                "margin_threshold": self.config.margin_threshold,
                "error": self.last_error,
                "hint": self.last_hint,
            }

    def _build_error_frame(self, message: str) -> np.ndarray:
        frame = np.zeros((720, 960, 3), dtype=np.uint8)
        frame[:] = (24, 24, 24)
        cv2.putText(frame, "Indian Sign Language UI", (42, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (110, 220, 255), 3)
        cv2.putText(frame, message, (42, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(
            frame,
            "Check the camera or restart the app with a different camera index.",
            (42, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            2,
        )
        return frame

    def read_processed_frame(self) -> np.ndarray:
        with self.lock:
            try:
                success, frame = self.cap.read()
                if not success:
                    self.last_error = "Unable to read a frame from the webcam."
                    self.last_hint = "Try restarting the app or switching to a different camera index."
                    return self._build_error_frame(self.last_error)

                if self.config.mirror:
                    frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = self.hands.process(rgb_frame)

                accepted_label = None
                stable_label = None
                preview_label = None
                confidence = 0.0
                confidence_margin = 0.0
                self.last_error = ""

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    landmark_list = calc_landmark_list(frame, hand_landmarks)
                    normalized_landmarks = pre_process_landmark(landmark_list)
                    enriched_landmarks = build_feature_vector(normalized_landmarks)

                    if self.input_size == len(normalized_landmarks):
                        model_features = normalized_landmarks
                    elif self.input_size == len(enriched_landmarks):
                        model_features = enriched_landmarks
                    else:
                        raise ValueError(
                            f"Model expects {self.input_size} features, but detector can only produce "
                            f"{len(normalized_landmarks)} or {len(enriched_landmarks)}."
                        )

                    features = np.asarray([model_features], dtype=np.float32)
                    probabilities = self.model.predict(features, verbose=0)[0]
                    sorted_indices = np.argsort(probabilities)[::-1]
                    best_index = int(sorted_indices[0])
                    second_best_index = int(sorted_indices[1]) if len(sorted_indices) > 1 else best_index
                    preview_label = self.labels[best_index]
                    confidence = float(probabilities[best_index])
                    second_confidence = float(probabilities[second_best_index]) if len(sorted_indices) > 1 else 0.0
                    confidence_margin = confidence - second_confidence

                    if (
                        confidence >= self.config.confidence_threshold
                        and confidence_margin >= self.config.margin_threshold
                    ):
                        accepted_label = preview_label
                        self.frames_without_valid_hand = 0
                        self.last_hint = "Prediction passed the thresholds."
                    else:
                        self.frames_without_valid_hand += 1
                        self.last_hint = (
                            f"Best guess is {preview_label}. Lower the sliders if the app feels too strict."
                        )

                    stable_label = self.smoother.update(accepted_label)
                    if stable_label is not None and not self.awaiting_release:
                        self.captured_text = (self.captured_text + stable_label)[-self.config.max_text_length :]
                        self.awaiting_release = True
                        self.last_hint = "Gesture accepted. Remove your hand before showing the next sign."
                else:
                    self.frames_without_valid_hand += 1
                    stable_label = self.smoother.update(None)
                    self.last_hint = "No hand detected. Keep one hand centered and well lit."

                if self.frames_without_valid_hand >= self.config.release_frames:
                    self.awaiting_release = False
                    self.smoother.clear()

                current_time = time.time()
                fps = 1.0 / max(current_time - self.previous_frame_time, 1e-6)
                self.previous_frame_time = current_time

                self.last_preview_label = preview_label
                self.last_prediction = stable_label if stable_label is not None else accepted_label
                self.last_confidence = confidence
                self.last_margin = confidence_margin
                self.last_fps = fps

                draw_overlay(
                    image=frame,
                    label=self.last_prediction if self.last_prediction is not None else self.last_preview_label,
                    confidence=confidence,
                    margin=confidence_margin,
                    captured_text=self.captured_text,
                    awaiting_release=self.awaiting_release,
                    fps=fps,
                    model_name=self.active_model_name,
                )
                return frame
            except Exception as exc:
                self.last_prediction = None
                self.last_preview_label = None
                self.last_confidence = 0.0
                self.last_margin = 0.0
                self.last_error = str(exc)
                self.last_hint = "The runtime hit an internal error while processing the webcam frame."
                return self._build_error_frame(self.last_error)

    def get_jpeg_frame(self) -> bytes:
        frame = self.read_processed_frame()
        success, buffer = cv2.imencode(".jpg", frame)
        if not success:
            raise RuntimeError("Unable to encode webcam frame.")
        return buffer.tobytes()

    def release(self) -> None:
        with self.lock:
            if self.cap.isOpened():
                self.cap.release()
            self.hands.close()
