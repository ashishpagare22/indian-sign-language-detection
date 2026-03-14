from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from isl_runtime import ISLDetectorRuntime, ModelConfig, RuntimeConfig
from isl_utils import resolve_project_path


def parse_args() -> argparse.Namespace:
    default_model_path = resolve_project_path("model.h5")
    default_labels_path = resolve_project_path("labels.txt")

    parser = argparse.ArgumentParser(
        description="Run real-time Indian Sign Language detection from a webcam.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-path", type=Path, default=default_model_path, help="Path to the trained model.")
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=default_labels_path if default_labels_path.exists() else None,
        help="Optional text file that maps output indices to labels.",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index passed to OpenCV.")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.7,
        help="Minimum confidence required before a prediction is considered valid.",
    )
    parser.add_argument(
        "--margin-threshold",
        type=float,
        default=0.12,
        help="Minimum gap between the top two predictions before a gesture is accepted.",
    )
    parser.add_argument(
        "--history-size",
        type=int,
        default=6,
        help="Number of recent predictions to use for temporal smoothing.",
    )
    parser.add_argument(
        "--min-consensus",
        type=int,
        default=4,
        help="How many matching predictions are required before a gesture is accepted.",
    )
    parser.add_argument(
        "--release-frames",
        type=int,
        default=8,
        help="Frames without a confident hand before a new character can be captured.",
    )
    parser.add_argument(
        "--max-text-length",
        type=int,
        default=24,
        help="Maximum number of captured characters shown on screen.",
    )
    parser.add_argument("--max-num-hands", type=int, default=1, help="Maximum hands tracked at once.")
    parser.add_argument("--model-complexity", type=int, default=0, help="Mediapipe hand model complexity.")
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum hand detection confidence used by Mediapipe.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum hand tracking confidence used by Mediapipe.",
    )
    parser.add_argument(
        "--disable-mirror",
        action="store_true",
        help="Disable the mirrored selfie view.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = ModelConfig(
        id="cli",
        name=args.model_path.stem.replace("_", " ").title(),
        model_path=args.model_path.resolve(),
        labels_path=args.labels_path.resolve() if args.labels_path else None,
        description="Model selected from the command line.",
    )
    runtime = ISLDetectorRuntime(
        config=RuntimeConfig(
            camera_index=args.camera_index,
            confidence_threshold=args.confidence_threshold,
            margin_threshold=args.margin_threshold,
            history_size=args.history_size,
            min_consensus=args.min_consensus,
            release_frames=args.release_frames,
            max_text_length=args.max_text_length,
            max_num_hands=args.max_num_hands,
            model_complexity=args.model_complexity,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
            mirror=not args.disable_mirror,
        ),
        models=[model_config],
        initial_model_id=model_config.id,
    )

    try:
        while True:
            frame = runtime.read_processed_frame()
            cv2.imshow("Indian Sign Language detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                runtime.clear_text()
            if key == ord("b"):
                runtime.backspace()
    finally:
        runtime.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
