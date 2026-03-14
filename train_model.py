from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from isl_utils import build_feature_vector, landmark_pairs_from_flat, resolve_project_path, save_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an ISL gesture classifier from the generated keypoint CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv-path", type=Path, default=resolve_project_path("keypoint.csv"), help="Training CSV.")
    parser.add_argument("--model-path", type=Path, default=resolve_project_path("model.h5"), help="Output model file.")
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=resolve_project_path("labels.txt"),
        help="Output label mapping file.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=resolve_project_path("training_metrics.json"),
        help="Where to save evaluation metrics as JSON.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split taken from the training set.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test split size.")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience.")
    parser.add_argument("--dropout", type=float, default=0.25, help="Base dropout rate for the classifier.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--random-seed", type=int, default=42, help="Seed for repeatable splits and training.")
    parser.add_argument("--disable-augmentation", action="store_true", help="Disable minority-class landmark augmentation.")
    parser.add_argument("--rotation-range", type=float, default=8.0, help="Maximum random rotation in degrees for augmented landmarks.")
    parser.add_argument("--jitter-std", type=float, default=0.01, help="Gaussian jitter added to augmented landmarks.")
    return parser.parse_args()


def build_model(input_size: int, class_count: int, dropout_rate: float, learning_rate: float) -> keras.Model:
    inputs = layers.Input(shape=(input_size,))
    x = layers.BatchNormalization()(inputs)

    for units, current_dropout in ((256, dropout_rate), (128, dropout_rate * 0.8), (64, dropout_rate * 0.6)):
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(current_dropout)(x)

    outputs = layers.Dense(class_count, activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def augment_landmarks(
    flat_landmarks: np.ndarray,
    rng: np.random.Generator,
    rotation_range: float,
    jitter_std: float,
) -> np.ndarray:
    points = np.asarray(landmark_pairs_from_flat(flat_landmarks), dtype=np.float32)
    angle_radians = np.deg2rad(rng.uniform(-rotation_range, rotation_range))
    rotation_matrix = np.asarray(
        [
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)],
        ],
        dtype=np.float32,
    )

    augmented_points = points @ rotation_matrix.T
    augmented_points[:, 0] *= rng.uniform(0.95, 1.05)
    augmented_points[:, 1] *= rng.uniform(0.95, 1.05)
    augmented_points[1:] += rng.normal(0.0, jitter_std, size=augmented_points[1:].shape).astype(np.float32)

    max_value = float(np.max(np.abs(augmented_points)))
    if max_value > 0:
        augmented_points /= max_value

    augmented_points[0] = 0.0
    return augmented_points.reshape(-1).astype(np.float32)


def balance_training_data(
    train_landmarks: np.ndarray,
    train_labels: np.ndarray,
    rng: np.random.Generator,
    rotation_range: float,
    jitter_std: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    class_counts = Counter(train_labels.tolist())
    target_count = max(class_counts.values())

    balanced_landmarks = [train_landmarks]
    balanced_labels = [train_labels]
    synthetic_counts: dict[str, int] = {}

    for class_id, class_count in sorted(class_counts.items()):
        needed = target_count - class_count
        if needed <= 0:
            continue

        class_landmarks = train_landmarks[train_labels == class_id]
        sampled_indices = rng.integers(0, len(class_landmarks), size=needed)
        synthetic_landmarks = np.asarray(
            [
                augment_landmarks(
                    flat_landmarks=class_landmarks[index],
                    rng=rng,
                    rotation_range=rotation_range,
                    jitter_std=jitter_std,
                )
                for index in sampled_indices
            ],
            dtype=np.float32,
        )

        balanced_landmarks.append(synthetic_landmarks)
        balanced_labels.append(np.full(needed, class_id, dtype=train_labels.dtype))
        synthetic_counts[str(class_id)] = int(needed)

    return np.vstack(balanced_landmarks), np.concatenate(balanced_labels), synthetic_counts


def to_feature_matrix(raw_landmarks: np.ndarray) -> np.ndarray:
    return np.asarray([build_feature_vector(sample.tolist()) for sample in raw_landmarks], dtype=np.float32)


def save_metrics(metrics: dict, metrics_path: Path) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.random_seed)
    rng = np.random.default_rng(args.random_seed)

    csv_path = args.csv_path.resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")

    data = pd.read_csv(csv_path, header=None)
    if data.shape[1] < 2:
        raise ValueError("The keypoint CSV must contain a label column followed by landmark features.")

    data[0] = data[0].astype(str)
    raw_landmarks = data.iloc[:, 1:].astype("float32").to_numpy()
    label_values = data[0].to_numpy()

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(label_values)

    train_landmarks, test_landmarks, train_labels, test_labels = train_test_split(
        raw_landmarks,
        encoded_labels,
        test_size=args.test_size,
        random_state=args.random_seed,
        stratify=encoded_labels,
    )

    train_landmarks, validation_landmarks, train_labels, validation_labels = train_test_split(
        train_landmarks,
        train_labels,
        test_size=args.validation_split,
        random_state=args.random_seed,
        stratify=train_labels,
    )

    synthetic_counts: dict[str, int] = {}
    if not args.disable_augmentation:
        train_landmarks, train_labels, synthetic_counts = balance_training_data(
            train_landmarks=train_landmarks,
            train_labels=train_labels,
            rng=rng,
            rotation_range=args.rotation_range,
            jitter_std=args.jitter_std,
        )

    X_train = to_feature_matrix(train_landmarks)
    X_validation = to_feature_matrix(validation_landmarks)
    X_test = to_feature_matrix(test_landmarks)

    class_weight_values = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels),
        y=train_labels,
    )
    class_weights = {int(index): float(weight) for index, weight in zip(np.unique(train_labels), class_weight_values)}

    model = build_model(
        input_size=X_train.shape[1],
        class_count=len(label_encoder.classes_),
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, args.patience // 3),
            min_lr=1e-5,
        ),
    ]

    print(f"Original samples: {len(raw_landmarks)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Classes: {', '.join(label_encoder.classes_)}")
    print("Class distribution:")
    for class_name, class_count in sorted(Counter(label_values).items()):
        print(f"  {class_name}: {class_count}")
    if synthetic_counts:
        print("Synthetic samples added to training split:")
        for class_id, count in sorted(synthetic_counts.items()):
            print(f"  {label_encoder.classes_[int(class_id)]}: {count}")

    history = model.fit(
        X_train,
        train_labels,
        validation_data=(X_validation, validation_labels),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    test_probabilities = model.predict(X_test, verbose=0)
    test_predictions = np.argmax(test_probabilities, axis=1)
    report = classification_report(
        test_labels,
        test_predictions,
        target_names=label_encoder.classes_,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "accuracy": float(accuracy_score(test_labels, test_predictions)),
        "precision_macro": float(precision_score(test_labels, test_predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(test_labels, test_predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(test_labels, test_predictions, average="macro", zero_division=0)),
        "epochs_ran": len(history.history.get("loss", [])),
        "class_count": int(len(label_encoder.classes_)),
        "input_feature_count": int(X_train.shape[1]),
        "labels": label_encoder.classes_.tolist(),
        "class_distribution": {str(label): int(count) for label, count in sorted(Counter(label_values).items())},
        "synthetic_training_samples": synthetic_counts,
        "confusion_matrix": confusion_matrix(test_labels, test_predictions).tolist(),
        "classification_report": report,
    }

    model_path = args.model_path.resolve()
    labels_path = args.labels_path.resolve()
    metrics_path = args.metrics_path.resolve()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    save_labels(label_encoder.classes_, labels_path)
    save_metrics(metrics, metrics_path)

    print(f"Saved model to {model_path}")
    print(f"Saved labels to {labels_path}")
    print(f"Saved metrics to {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
