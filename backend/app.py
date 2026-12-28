
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename
from io import BytesIO
import torch
import time
import warnings

from backend.model import preprocess, weights
from backend.history import (
    create_table,
    save_prediction,
    get_history,
    get_stats,
    delete_prediction,
    clear_history
)
from backend.performance import benchmark, method


# --------------------------------
# Application Configuration
# --------------------------------

app = Flask(
    __name__,
    static_folder="../frontend",
    static_url_path=""
)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

# Create database
create_table()


# --------------------------------
# Image Validation
# --------------------------------

def validate_image(file):

    if not file or not file.filename:
        raise ValueError("Please select an image.")

    filename = secure_filename(file.filename)

    if not filename:
        raise ValueError("Invalid filename.")

    if "." not in filename:
        raise ValueError("Only JPG, JPEG and PNG files are allowed.")

    extension = filename.rsplit(".", 1)[-1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only JPG, JPEG and PNG files are allowed.")

    image_data = file.stream.read(MAX_UPLOAD_SIZE + 1)

    if not image_data:
        raise ValueError("Uploaded file is empty.")

    if len(image_data) > MAX_UPLOAD_SIZE:
        raise ValueError("Image size must not exceed 10 MB.")

    try:
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(BytesIO(image_data)) as image:

                if image.format not in ("JPEG", "PNG"):
                    raise ValueError("Unsupported image format.")

                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image dimensions are too large.")

                image.verify()

            image = Image.open(BytesIO(image_data))
            image.load()
            image = image.convert("RGB")

        return image, filename

    except ValueError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):
        raise ValueError("Invalid or corrupted image file.")


# --------------------------------
# Upload Error Handling
# --------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "File too large. Maximum upload size is 10 MB."
    }), 413


# --------------------------------
# Home Page
# --------------------------------

@app.route("/")
def home():

    return send_from_directory(
        app.static_folder,
        "index.html"
    )


# --------------------------------
# Image Prediction
# --------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded."
        }), 400

    try:

        image, filename = validate_image(
            request.files["image"]
        )

        input_tensor = preprocess(image).unsqueeze(0)

        # Measure inference time
        start_time = time.perf_counter()

        with torch.inference_mode():
            output = method.execute([input_tensor])

        end_time = time.perf_counter()

        inference_time = round(
            (end_time - start_time) * 1000,
            2
        )

        # Calculate probabilities
        with torch.inference_mode():

            scores = output[0]

            probabilities = torch.softmax(
                scores,
                dim=1
            )

            # Get Top-5 predictions
            top5_probabilities, top5_indices = torch.topk(
                probabilities,
                5,
                dim=1
            )

        top5_predictions = []

        for probability, class_id in zip(
            top5_probabilities[0],
            top5_indices[0]
        ):

            top5_predictions.append({
                "label": weights.meta["categories"][class_id.item()],
                "confidence": round(
                    probability.item() * 100,
                    2
                )
            })

        label = top5_predictions[0]["label"]
        confidence = top5_predictions[0]["confidence"]

        # Save prediction in database
        save_prediction(
            filename,
            label,
            confidence,
            inference_time
        )

        return jsonify({
            "prediction": label,
            "confidence": confidence,
            "top5_predictions": top5_predictions,
            "inference_time": inference_time
        })

    except ValueError as e:

        return jsonify({
            "error": str(e)
        }), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "An internal error occurred during prediction."
        }), 500


# --------------------------------
# Prediction History
# --------------------------------

@app.route("/history")
def history():

    try:

        data = get_history()

        return jsonify([
            {
                "id": row[0],
                "image": row[1],
                "prediction": row[2],
                "confidence": row[3],
                "inference_time": row[4],
                "timestamp": row[5]
            }
            for row in data
        ])

    except Exception:

        app.logger.exception("History retrieval failed")

        return jsonify({
            "error": "Unable to retrieve prediction history."
        }), 500


# --------------------------------
# Delete Individual History Item
# --------------------------------

@app.route("/history/<int:prediction_id>", methods=["DELETE"])
def delete_history_item(prediction_id):

    try:

        deleted = delete_prediction(prediction_id)

        if not deleted:
            return jsonify({
                "error": "Prediction not found."
            }), 404

        return jsonify({
            "message": "Prediction deleted successfully."
        })

    except Exception:

        app.logger.exception("Prediction deletion failed")

        return jsonify({
            "error": "Unable to delete prediction."
        }), 500


# --------------------------------
# Clear All Prediction History
# --------------------------------

@app.route("/history/clear", methods=["DELETE"])
def clear_all_history():

    try:

        deleted = clear_history()

        return jsonify({
            "message": "History cleared successfully.",
            "deleted_count": deleted
        })

    except Exception:

        app.logger.exception("History clearing failed")

        return jsonify({
            "error": "Unable to clear prediction history."
        }), 500


# --------------------------------
# PyTorch vs ExecuTorch Benchmark
# --------------------------------

@app.route("/benchmark", methods=["POST"])
def run_benchmark():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    try:

        image, filename = validate_image(
            request.files["image"]
        )

        results = benchmark(image)

        return jsonify(results)

    except ValueError as e:

        return jsonify({
            "error": str(e)
        }), 400

    except Exception:

        app.logger.exception("Benchmark failed")

        return jsonify({
            "error": "An internal error occurred during benchmarking."
        }), 500


# --------------------------------
# Dashboard Statistics
# --------------------------------

@app.route("/stats")
def stats():

    try:

        return jsonify(get_stats())

    except Exception:

        app.logger.exception("Statistics retrieval failed")

        return jsonify({
            "error": "Unable to retrieve dashboard statistics."
        }), 500


# --------------------------------
# Run Application
# --------------------------------

if __name__ == "__main__":

    app.run(debug=False)
