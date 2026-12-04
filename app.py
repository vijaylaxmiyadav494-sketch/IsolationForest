"""Flask service: CSV upload + Isolation Forest detection API and static front-end."""
import json
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from detector import DatasetError, DatasetStore, detect, load_csv, to_column_lists

BASE_DIR = Path(__file__).parent
EXAMPLES_DIR = BASE_DIR / "examples"
MAX_UPLOAD_MB = 10

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
store = DatasetStore()


def example_manifest() -> dict[str, dict]:
    entries = json.loads((EXAMPLES_DIR / "examples.json").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in entries}


def parse_detect_request(payload: dict, columns: list[str]) -> tuple[list[str], float | str, int]:
    """Validate user-controlled parameters before they reach scikit-learn."""
    features = payload.get("features")
    if not isinstance(features, list) or not features or not set(features) <= set(columns):
        raise DatasetError("Choose at least one valid feature column.")

    contamination = payload.get("contamination")
    if contamination != "auto":
        if isinstance(contamination, bool) or not isinstance(contamination, (int, float)) \
                or not 0 < contamination <= 0.5:
            raise DatasetError("contamination must be 'auto' or a number in (0, 0.5].")

    n_estimators = payload.get("n_estimators")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= 1000:
        raise DatasetError("n_estimators must be an integer between 1 and 1000.")
    return features, contamination, n_estimators


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/healthz")
def health():
    return jsonify(status="ok")


@app.get("/api/examples")
def list_examples():
    return jsonify([{k: v for k, v in e.items() if k != "file"} for e in example_manifest().values()])


@app.post("/api/upload")
def upload():
    """Accept a CSV file (multipart) or {"example": id}; return the numeric data and a dataset id."""
    try:
        if "file" in request.files:
            upload_file = request.files["file"]
            name = upload_file.filename or "upload.csv"
            frame, skipped = load_csv(upload_file.stream)
        else:
            example = example_manifest().get((request.get_json(silent=True) or {}).get("example"))
            if example is None:
                raise DatasetError("Send a CSV file or a valid example id.")
            name = example["title"]
            with open(EXAMPLES_DIR / example["file"], "rb") as handle:
                frame, skipped = load_csv(handle)
    except DatasetError as exc:
        return jsonify(error=str(exc)), 400

    dataset_id = uuid.uuid4().hex
    store.put(dataset_id, frame)
    return jsonify(dataset_id=dataset_id, name=name, n_rows=len(frame), skipped=skipped,
                   columns=list(frame.columns),
                   data=to_column_lists(frame))


@app.post("/api/detect")
def run_detection():
    payload = request.get_json(silent=True) or {}
    frame = store.get(payload.get("dataset_id", ""))
    if frame is None:  # expired or served by another worker; the client re-uploads and retries
        return jsonify(error="Dataset expired; please re-upload."), 410
    try:
        features, contamination, n_estimators = parse_detect_request(payload, list(frame.columns))
        return jsonify(detect(frame, features, contamination, n_estimators))
    except DatasetError as exc:
        return jsonify(error=str(exc)), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File is larger than {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
