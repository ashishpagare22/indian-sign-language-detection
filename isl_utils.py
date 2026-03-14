from __future__ import annotations

from collections import Counter, deque
import math
from pathlib import Path
from typing import Deque, Iterable, List, Sequence
import copy
import itertools
import string


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LABELS = [str(index) for index in range(1, 10)] + list(string.ascii_uppercase)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
ANGLE_TRIPLETS = (
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    (0, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    (0, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
    (0, 13, 14),
    (13, 14, 15),
    (14, 15, 16),
    (0, 17, 18),
    (17, 18, 19),
    (18, 19, 20),
)


def resolve_project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def calc_landmark_list(image, landmarks) -> List[List[int]]:
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_points: List[List[int]] = []

    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_points.append([landmark_x, landmark_y])

    return landmark_points


def pre_process_landmark(landmark_list: Sequence[Sequence[int]]) -> List[float]:
    temp_landmark_list = copy.deepcopy(landmark_list)
    if not temp_landmark_list:
        return []

    base_x, base_y = temp_landmark_list[0][0], temp_landmark_list[0][1]
    for landmark_point in temp_landmark_list:
        landmark_point[0] -= base_x
        landmark_point[1] -= base_y

    flattened_landmarks = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max((abs(value) for value in flattened_landmarks), default=0)
    if max_value == 0:
        return [0.0 for _ in flattened_landmarks]

    return [value / max_value for value in flattened_landmarks]


def landmark_pairs_from_flat(flat_landmarks: Sequence[float]) -> List[List[float]]:
    if len(flat_landmarks) % 2 != 0:
        raise ValueError("Landmark feature list must contain an even number of values.")

    return [[float(flat_landmarks[index]), float(flat_landmarks[index + 1])] for index in range(0, len(flat_landmarks), 2)]


def _distance(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def _angle(point_a: Sequence[float], point_b: Sequence[float], point_c: Sequence[float]) -> float:
    vector_ba = (point_a[0] - point_b[0], point_a[1] - point_b[1])
    vector_bc = (point_c[0] - point_b[0], point_c[1] - point_b[1])

    magnitude = math.hypot(*vector_ba) * math.hypot(*vector_bc)
    if magnitude == 0:
        return 0.0

    cosine = ((vector_ba[0] * vector_bc[0]) + (vector_ba[1] * vector_bc[1])) / magnitude
    cosine = max(-1.0, min(1.0, cosine))
    return math.acos(cosine) / math.pi


def build_feature_vector(flat_landmarks: Sequence[float]) -> List[float]:
    points = landmark_pairs_from_flat(flat_landmarks)
    if not points:
        return []

    wrist = points[0]
    wrist_distances = [_distance(wrist, point) for point in points]
    fingertip_distances = [
        _distance(points[first_index], points[second_index])
        for position, first_index in enumerate(FINGERTIP_INDICES)
        for second_index in FINGERTIP_INDICES[position + 1 :]
    ]
    joint_angles = [_angle(points[first], points[middle], points[last]) for first, middle, last in ANGLE_TRIPLETS]

    return list(map(float, flat_landmarks)) + wrist_distances + fingertip_distances + joint_angles


def load_labels(labels_path: str | Path | None = None) -> List[str]:
    if labels_path is None:
        return DEFAULT_LABELS.copy()

    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Label file not found: {path}")

    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError(f"Label file is empty: {path}")

    return labels


def save_labels(labels: Iterable[str], labels_path: str | Path) -> Path:
    path = Path(labels_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label_lines = [str(label).strip() for label in labels if str(label).strip()]
    path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return path


class PredictionSmoother:
    def __init__(self, history_size: int = 6, min_consensus: int = 4) -> None:
        if history_size <= 0:
            raise ValueError("history_size must be positive")
        if min_consensus <= 0:
            raise ValueError("min_consensus must be positive")
        if min_consensus > history_size:
            raise ValueError("min_consensus cannot be larger than history_size")

        self.min_consensus = min_consensus
        self.history: Deque[str | None] = deque(maxlen=history_size)

    def update(self, label: str | None) -> str | None:
        self.history.append(label)
        votes = Counter(value for value in self.history if value is not None)
        if not votes:
            return None

        winning_label, winning_count = votes.most_common(1)[0]
        if winning_count >= self.min_consensus:
            return winning_label
        return None

    def clear(self) -> None:
        self.history.clear()
