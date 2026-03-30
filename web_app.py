from __future__ import annotations

import argparse
import atexit
import threading
import time
import webbrowser

from flask import Flask, Response, jsonify, render_template, request

from isl_runtime import ISLDetectorRuntime, RuntimeConfig, create_default_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a browser-based local UI for Indian Sign Language detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address for the local Flask server.")
    parser.add_argument("--port", type=int, default=5000, help="Port for the local Flask server.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index passed to OpenCV.")
    parser.add_argument("--initial-model", default="full", help="Model id to select when the server starts.")
    parser.add_argument("--confidence-threshold", type=float, default=0.7, help="Initial confidence threshold.")
    parser.add_argument("--margin-threshold", type=float, default=0.12, help="Initial confidence margin threshold.")
    parser.add_argument("--history-size", type=int, default=6, help="Prediction smoothing history size.")
    parser.add_argument("--min-consensus", type=int, default=4, help="Votes needed to accept a gesture.")
    parser.add_argument("--release-frames", type=int, default=8, help="Frames without a valid hand before reset.")
    parser.add_argument("--max-text-length", type=int, default=24, help="Maximum captured text length.")
    parser.add_argument("--max-num-hands", type=int, default=1, help="Maximum number of hands to track.")
    parser.add_argument("--model-complexity", type=int, default=0, help="Mediapipe hand model complexity.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5, help="Mediapipe detection confidence.")
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5, help="Mediapipe tracking confidence.")
    parser.add_argument("--disable-mirror", action="store_true", help="Disable selfie mirroring.")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the UI in a browser.")
    return parser.parse_args()


def create_app(runtime: ISLDetectorRuntime) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            models=runtime.available_models(),
            initial_status=runtime.get_status(),
        )

    @app.route("/video_feed")
    def video_feed():
        def generate():
            while True:
                try:
                    frame = runtime.get_jpeg_frame()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    )
                except Exception:
                    time.sleep(0.2)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def status():
        return jsonify(runtime.get_status())

    @app.get("/api/models")
    def models():
        return jsonify(runtime.available_models())

    @app.post("/api/model")
    def set_model():
        payload = request.get_json(silent=True) or {}
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id:
            return jsonify({"error": "model_id is required"}), 400

        try:
            runtime.set_model(model_id)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(runtime.get_status())

    @app.post("/api/settings")
    def update_settings():
        payload = request.get_json(silent=True) or {}
        confidence_threshold = float(payload.get("confidence_threshold", runtime.config.confidence_threshold))
        margin_threshold = float(payload.get("margin_threshold", runtime.config.margin_threshold))
        runtime.update_thresholds(confidence_threshold=confidence_threshold, margin_threshold=margin_threshold)
        return jsonify(runtime.get_status())

    @app.post("/api/camera")
    def set_camera():
        payload = request.get_json(silent=True) or {}
        if "camera_index" not in payload:
            return jsonify({"error": "camera_index is required"}), 400

        try:
            camera_index = int(payload["camera_index"])
            runtime.set_camera_index(camera_index)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(runtime.get_status())

    @app.post("/api/text/clear")
    def clear_text():
        runtime.clear_text()
        return jsonify(runtime.get_status())

    @app.post("/api/text/backspace")
    def backspace():
        runtime.backspace()
        return jsonify(runtime.get_status())

    return app


def main() -> None:
    args = parse_args()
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
        models=create_default_models(),
        initial_model_id=args.initial_model,
    )
    app = create_app(runtime)
    atexit.register(runtime.release)

    if not args.no_browser:
        browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        url = f"http://{browser_host}:{args.port}"
        threading.Timer(1.2, lambda: webbrowser.open_new(url)).start()
        print(f"Opening browser UI at {url}")
    else:
        print(f"Open the browser UI at http://{args.host}:{args.port}")

    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
