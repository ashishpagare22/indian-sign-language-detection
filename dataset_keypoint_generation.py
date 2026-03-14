from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

from isl_utils import (
    IMAGE_EXTENSIONS,
    calc_landmark_list,
    load_labels,
    pre_process_landmark,
    resolve_project_path,
)


mp_hands = mp.solutions.hands


def parse_args() -> argparse.Namespace:
    default_dataset_dir = resolve_project_path("images", "data")
    default_output_csv = resolve_project_path("keypoint.csv")
    default_labels_path = resolve_project_path("labels.txt")

    parser = argparse.ArgumentParser(
        description="Extract Mediapipe hand landmarks from an ISL image dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=default_dataset_dir,
        help="Directory that contains one subfolder per label.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=default_output_csv,
        help="Destination CSV file for generated keypoints.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=default_labels_path if default_labels_path.exists() else None,
        help="Optional text file that defines which labels to process and in what order.",
    )
    parser.add_argument(
        "--max-samples-per-label",
        type=int,
        default=0,
        help="Maximum number of images to use per label. Use 0 for all images.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to the CSV instead of overwriting it.",
    )
    parser.add_argument(
        "--disable-flip",
        action="store_true",
        help="Disable the horizontal flip used to match the original preprocessing.",
    )
    parser.add_argument(
        "--max-num-hands",
        type=int,
        default=1,
        help="Maximum number of hands Mediapipe should detect per image.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum hand detection confidence used by Mediapipe.",
    )
    return parser.parse_args()


def discover_labels(dataset_dir: Path, labels_path: Path | None) -> list[str]:
    if labels_path is not None:
        configured_labels = load_labels(labels_path)
        labels = [label for label in configured_labels if (dataset_dir / label).is_dir()]
        if labels:
            return labels

    return sorted(child.name for child in dataset_dir.iterdir() if child.is_dir())


def iter_image_paths(label_dir: Path, max_samples: int) -> list[Path]:
    image_paths = sorted(
        path for path in label_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if max_samples > 0:
        return image_paths[:max_samples]
    return image_paths


def extract_keypoints(image_path: Path, hands, should_flip: bool) -> list[float] | None:
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    if should_flip:
        image = cv2.flip(image, 1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]
    landmark_list = calc_landmark_list(image, hand_landmarks)
    return pre_process_landmark(landmark_list)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_csv = args.output_csv.resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    labels = discover_labels(dataset_dir, args.labels_path.resolve() if args.labels_path else None)
    if not labels:
        raise ValueError(f"No label folders found in {dataset_dir}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if args.append else "w"

    print(f"Dataset directory: {dataset_dir}")
    print(f"Output CSV: {output_csv}")
    print(f"Labels: {', '.join(labels)}")

    per_label_counts: Counter[str] = Counter()
    skip_counts: Counter[str] = Counter()

    with output_csv.open(file_mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        with mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=args.max_num_hands,
            min_detection_confidence=args.min_detection_confidence,
        ) as hands:
            for label in labels:
                label_dir = dataset_dir / label
                image_paths = iter_image_paths(label_dir, args.max_samples_per_label)
                if not image_paths:
                    skip_counts[f"empty_label:{label}"] += 1
                    continue

                for image_path in image_paths:
                    keypoints = extract_keypoints(
                        image_path=image_path,
                        hands=hands,
                        should_flip=not args.disable_flip,
                    )
                    if keypoints is None:
                        skip_counts["undetected_or_unreadable"] += 1
                        continue

                    writer.writerow([label, *keypoints])
                    per_label_counts[label] += 1

    total_samples = sum(per_label_counts.values())
    print(f"Saved {total_samples} samples.")
    for label in labels:
        print(f"  {label}: {per_label_counts[label]}")

    if skip_counts:
        print("Skipped samples:")
        for reason, count in skip_counts.items():
            print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
