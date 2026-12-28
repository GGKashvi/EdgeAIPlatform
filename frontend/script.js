
const allowedExtensions = ["jpg", "jpeg", "png"];

// Get confidence level
function getConfidenceLevel(confidence) {
    if (confidence >= 70) {
        return {
            label: "High Confidence",
            color: "#15803d",
            message: "The model is highly confident in this prediction."
        };
    }

    if (confidence >= 40) {
        return {
            label: "Moderate Confidence",
            color: "#b45309",
            message: "The prediction is reasonably confident, but may be uncertain."
        };
    }

    return {
        label: "Low Confidence",
        color: "#dc2626",
        message: "The model is not very confident. Consider uploading a clearer image."
    };
}


// Image selection and preview
document.getElementById("image").addEventListener("change", function () {
    const file = this.files[0];

    if (!file) return;

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedExtensions.includes(extension)) {
        alert("Only JPG, JPEG and PNG files are allowed.");
        this.value = "";
        return;
    }

    const preview = document.getElementById("preview");

    if (preview.dataset.objectUrl) {
        URL.revokeObjectURL(preview.dataset.objectUrl);
    }

    const objectUrl = URL.createObjectURL(file);
    preview.dataset.objectUrl = objectUrl;
    preview.src = objectUrl;

    document.getElementById("previewContainer").style.display = "block";
    document.getElementById("uploadArea").style.display = "none";

    document.getElementById("result").innerHTML =
        "<p>Image ready for analysis.</p>";

    document.getElementById("benchmarkResult").innerHTML =
        "<p>Ready to run benchmark.</p>";
});


// Remove selected image
function removeImage() {
    const preview = document.getElementById("preview");

    if (preview.dataset.objectUrl) {
        URL.revokeObjectURL(preview.dataset.objectUrl);
        delete preview.dataset.objectUrl;
    }

    document.getElementById("image").value = "";
    preview.src = "";

    document.getElementById("previewContainer").style.display = "none";
    document.getElementById("uploadArea").style.display = "flex";

    document.getElementById("result").innerHTML =
        "<p>Select an image to begin analysis.</p>";

    document.getElementById("benchmarkResult").innerHTML =
        "<p>Benchmark results will appear here.</p>";
}


// Image prediction with Top-5 results
async function predict() {
    const file = document.getElementById("image").files[0];

    if (!file) {
        alert("Please upload an image first.");
        return;
    }

    const button = document.getElementById("predictBtn");
    const result = document.getElementById("result");

    const formData = new FormData();
    formData.append("image", file);

    button.disabled = true;
    button.innerText = "Analyzing...";
    result.innerHTML = "<p>AI is analyzing your image...</p>";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        const confidence = Math.min(
            100,
            Math.max(0, Number(data.confidence))
        );

        if (!Number.isFinite(confidence)) {
            throw new Error("Invalid confidence received.");
        }

        const confidenceLevel = getConfidenceLevel(confidence);

        // Display Top-5 predictions
        const top5HTML = data.top5_predictions.map((item, index) => {
            const percentage = Math.min(
                100,
                Math.max(0, Number(item.confidence))
            );

            return `
                <div class="top-prediction">
                    <div class="prediction-heading">
                        <span>
                            ${index + 1}. ${escapeHTML(item.label)}
                        </span>
                        <strong>${percentage}%</strong>
                    </div>

                    <div class="confidence-track">
                        <div class="confidence-fill"
                             style="width: ${percentage}%"></div>
                    </div>
                </div>
            `;
        }).join("");

        result.innerHTML = `
            <strong>Prediction Result</strong>

            <h2>${escapeHTML(data.prediction)}</h2>

            <p>Top Prediction Confidence:
                <strong>${confidence}%</strong>
            </p>

            <div style="
                background: #f5f6fa;
                padding: 14px;
                border-radius: 10px;
                margin: 15px 0;
            ">
                <strong style="color: ${confidenceLevel.color};">
                    ${confidenceLevel.label}
                </strong>

                <p style="margin-top: 6px;">
                    ${confidenceLevel.message}
                </p>
            </div>

            <p>Inference Time:
                <strong>${Number(data.inference_time)} ms</strong>
            </p>

            <hr>

            <h3>Top 5 Predictions</h3>

            ${top5HTML}
        `;

        await Promise.all([loadHistory(), loadStats()]);

    } catch (error) {
        result.innerHTML =
            `<p>Prediction failed: ${escapeHTML(error.message)}</p>`;
    } finally {
        button.disabled = false;
        button.innerText = "Run AI Prediction";
    }
}


// PyTorch vs ExecuTorch benchmark
async function comparePerformance() {
    const file = document.getElementById("image").files[0];

    if (!file) {
        alert("Please upload an image first.");
        return;
    }

    const button = document.getElementById("benchmarkBtn");
    const result = document.getElementById("benchmarkResult");

    const formData = new FormData();
    formData.append("image", file);

    button.disabled = true;
    button.innerText = "Running Benchmark...";

    result.innerHTML =
        "<p>Running performance tests. Please wait...</p>";

    try {
        const response = await fetch("/benchmark", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Benchmark failed");
        }

        const pytorchTime = Number(data.pytorch_time);
        const executorchTime = Number(data.executorch_time);

        if (
            !Number.isFinite(pytorchTime) ||
            !Number.isFinite(executorchTime) ||
            pytorchTime <= 0 ||
            executorchTime <= 0
        ) {
            throw new Error("Invalid benchmark timings received");
        }

        const maxTime = Math.max(pytorchTime, executorchTime);

        const pytorchWidth = (pytorchTime / maxTime) * 100;
        const executorchWidth = (executorchTime / maxTime) * 100;

        const speedupRatio = (
            pytorchTime / executorchTime
        ).toFixed(2);

        const fasterEngine = data.faster_engine || "Unknown";

        const pytorchConfidence = Number(data.pytorch_confidence);
        const executorchConfidence = Number(data.executorch_confidence);
        const confidenceDifference = Number(data.confidence_difference);

        result.innerHTML = `
            <strong>Benchmark Results</strong>

            <p>PyTorch:
                <strong>${pytorchTime} ms</strong>
            </p>

            <div class="benchmark-track">
                <div class="pytorch-bar"
                     style="width: ${pytorchWidth}%"></div>
            </div>

            <p>ExecuTorch:
                <strong>${executorchTime} ms</strong>
            </p>

            <div class="benchmark-track">
                <div class="executorch-bar"
                     style="width: ${executorchWidth}%"></div>
            </div>

            <hr>

            <h3>Performance Analysis</h3>

            <p>Faster Engine:
                <strong>${escapeHTML(fasterEngine)}</strong>
            </p>

            <p>PyTorch / ExecuTorch Time Ratio:
                <strong>${speedupRatio}x</strong>
            </p>

            <hr>

            <h3>Prediction Comparison</h3>

            <p>PyTorch Prediction:
                <strong>${escapeHTML(data.pytorch_prediction)}</strong>
            </p>

            <p>ExecuTorch Prediction:
                <strong>${escapeHTML(data.executorch_prediction)}</strong>
            </p>

            <p>Predictions Match:
                <strong>${data.predictions_match ? "Yes" : "No"}</strong>
            </p>

            <hr>

            <h3>Confidence Comparison</h3>

            <p>PyTorch Confidence:
                <strong>${Number.isFinite(pytorchConfidence) ? pytorchConfidence + "%" : "N/A"}</strong>
            </p>

            <p>ExecuTorch Confidence:
                <strong>${Number.isFinite(executorchConfidence) ? executorchConfidence + "%" : "N/A"}</strong>
            </p>

            <p>Confidence Difference:
                <strong>${Number.isFinite(confidenceDifference) ? confidenceDifference + "%" : "N/A"}</strong>
            </p>
        `;

    } catch (error) {
        result.innerHTML =
            `<p>Benchmark failed: ${escapeHTML(error.message)}</p>`;
    } finally {
        button.disabled = false;
        button.innerText = "Compare Performance";
    }
}


// Load prediction history
async function loadHistory() {
    const history = document.getElementById("history");

    try {
        const response = await fetch("/history");
        const data = await response.json();

        if (!response.ok) {
            throw new Error("Unable to fetch history");
        }

        if (!Array.isArray(data)) {
            throw new Error("Invalid history data received");
        }

        if (data.length === 0) {
            history.innerHTML =
                "<p>No predictions yet. Upload an image to get started.</p>";
            return;
        }

        history.innerHTML = data.map(item => {
            const id = Number(item.id);

            if (!Number.isSafeInteger(id) || id <= 0) {
                return "";
            }

            return `
                <div class="history-item">
                    <div>
                        <strong>${escapeHTML(item.prediction)}</strong>
                        <br>
                        <small>${escapeHTML(item.image)}</small>
                    </div>

                    <div>
                        Confidence:
                        <strong>${Number(item.confidence)}%</strong>
                    </div>

                    <button
                        type="button"
                        class="delete-history-btn"
                        onclick="deleteHistory(${id})">
                        Delete
                    </button>
                </div>
            `;
        }).join("");

    } catch (error) {
        history.innerHTML =
            "<p>Unable to load prediction history.</p>";
    }
}


// Delete one prediction
async function deleteHistory(id) {
    if (!Number.isSafeInteger(id) || id <= 0) {
        alert("Invalid prediction ID.");
        return;
    }

    if (!confirm("Are you sure you want to delete this prediction?")) {
        return;
    }

    try {
        const response = await fetch(`/history/${id}`, {
            method: "DELETE",
            headers: {
                "Accept": "application/json"
            }
        });

        const responseText = await response.text();

        let data;

        try {
            data = JSON.parse(responseText);
        } catch {
            throw new Error(
                "Server returned an unexpected response. HTTP Status: " +
                response.status + ". Check Flask terminal."
            );
        }

        if (!response.ok) {
            throw new Error(data.error || "Deletion failed.");
        }

        await Promise.all([loadHistory(), loadStats()]);

        alert("Prediction deleted successfully!");

    } catch (error) {
        console.error("Delete error:", error);
        alert(error.message);
    }
}


// Clear all prediction history
async function clearHistory() {
    const confirmed = confirm(
        "Are you sure you want to delete ALL prediction history? This cannot be undone."
    );

    if (!confirmed) return;

    const button = document.getElementById("clearHistoryBtn");

    if (button) {
        button.disabled = true;
    }

    try {
        const response = await fetch("/history/clear", {
            method: "DELETE"
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Unable to clear history.");
        }

        await Promise.all([loadHistory(), loadStats()]);

    } catch (error) {
        alert(error.message);
    } finally {
        if (button) {
            button.disabled = false;
        }
    }
}


// Load live dashboard statistics
async function loadStats() {
    try {
        const response = await fetch("/stats");
        const data = await response.json();

        if (!response.ok) {
            throw new Error("Unable to load statistics");
        }

        document.getElementById("totalPredictions").innerText =
            data.total_predictions;

        document.getElementById("averageConfidence").innerText =
            data.average_confidence + "%";

        document.getElementById("classesDetected").innerText =
            data.classes_detected;

    } catch (error) {
        console.error("Statistics error:", error);
    }
}


// Safely display text
function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[character]);
}


// Load dashboard data when website opens
loadHistory();
loadStats();
