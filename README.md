## Indian Sign Language Detection using Mediapipe

This project detects Indian Sign Language (ISL) gestures from hand landmarks extracted with Mediapipe and classified with a TensorFlow model.

![All gestures covered by project](images/allGestures.png)

### What is improved

- Shared preprocessing utilities in `isl_utils.py` so dataset generation, training, and detection stay consistent.
- A configurable dataset pipeline instead of hard-coded paths, image counts, and label extraction logic.
- A new `train_model.py` script so the model can be retrained without depending on the notebook.
- A smoother real-time detector with confidence filtering, temporal voting, and captured-text controls.
- A `labels.txt` file that keeps model output indices mapped to the correct gestures.
- Richer landmark features plus balanced augmentation to improve training accuracy on small datasets.
- A browser-based local UI with a live dashboard, text controls, and model switching.

### Project structure

- `isl_detection.py`: Runs real-time webcam inference.
- `dataset_keypoint_generation.py`: Converts a folder-based image dataset into `keypoint.csv`.
- `train_model.py`: Trains a classifier from `keypoint.csv` and saves the model, labels, and metrics.
- `isl_utils.py`: Shared label and landmark-processing helpers.
- `isl_runtime.py`: Shared live webcam runtime used by both the CLI and browser UI.
- `web_app.py`: Starts the local browser dashboard.
- `labels.txt`: Output-class order used by the detector and training script.
- `ISL_classifier.ipynb`: Original notebook workflow, kept for experimentation.
- `model.h5`: Trained classifier model.
- `keypoint.csv`: Landmark dataset used for training.

### Requirements

- Python 3.10 is the safest choice for TensorFlow 2.11 on Windows.
- A webcam for live detection.
- An ISL image dataset organized as one folder per class for dataset generation.

Install dependencies in a fresh virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Dataset generation

Expected dataset layout:

```text
images/
  data/
    A/
      0.jpg
      1.jpg
    B/
      0.jpg
    1/
      0.jpg
```

Generate keypoints:

```bash
python dataset_keypoint_generation.py
```

Useful options:

- `--dataset-dir path\to\images\data`
- `--output-csv path\to\keypoint.csv`
- `--max-samples-per-label 500`
- `--append`
- `--disable-flip`

### Training

Train a new model from the generated CSV:

```bash
python train_model.py
```

Important:

- The checked-in `keypoint.csv` currently contains only `A`, `B`, and `C`.
- If you retrain from that file, the new model will be a 3-class model for `A/B/C`.
- To recognize more gestures accurately, you need more labeled samples for those extra classes.

This saves:

- `model.h5`
- `labels.txt`
- `training_metrics.json`

Useful options:

- `--csv-path path\to\keypoint.csv`
- `--model-path path\to\model.h5`
- `--labels-path path\to\labels.txt`
- `--epochs 50`
- `--batch-size 128`
- `--disable-augmentation`

The training script now:

- builds a richer feature vector from the 21 hand landmarks
- augments minority classes with small landmark rotations and jitter
- uses an explicit train/validation/test split
- saves a confusion matrix and per-class metrics to `training_metrics.json`

### Real-time detection

Run the webcam detector:

```bash
python isl_detection.py
```

Useful options:

- `--camera-index 0`
- `--model-path path\to\model.h5`
- `--labels-path path\to\labels.txt`
- `--confidence-threshold 0.7`
- `--margin-threshold 0.12`
- `--history-size 6`
- `--min-consensus 4`

Keyboard controls:

- `q` or `Esc`: quit
- `c`: clear captured text
- `b`: remove the last captured character

The detector waits for a short "hand released" gap before capturing the next character, which makes repeated predictions much more stable than a raw frame-by-frame overlay.

### Browser UI

Run the local browser dashboard:

```bash
python web_app.py
```

This opens a local page at `http://127.0.0.1:5000` and gives you:

- a live webcam stream in the browser
- a captured text pad
- clear and backspace controls
- a model switcher between the broader model and the A/B/C precision model
- sliders for confidence and margin thresholds

Useful options:

- `--camera-index 0`
- `--host 127.0.0.1`
- `--port 5000`
- `--initial-model full`
- `--no-browser`

### Notebook

`ISL_classifier.ipynb` is still included for interactive exploration, but `train_model.py` is the recommended reproducible training entry point.

### How it works

1. Mediapipe extracts 21 hand landmarks.
2. Landmark coordinates are converted to relative, normalized features.
3. A dense neural network predicts the gesture class.
4. The live detector smooths predictions over multiple frames and rejects low-margin guesses before accepting a gesture.

![Process image](images/process.png)

### Examples

![example image 1](images/example1.png)
![example image 2](images/example2.png)
