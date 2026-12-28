
import torch
import time

from backend.model import model, preprocess, weights
from executorch.runtime import Runtime


# Load ExecuTorch model
runtime = Runtime.get()
program = runtime.load_program("models/mobilenet_v2.pte")
method = program.load_method("forward")


def benchmark(image):

    # Prepare image
    input_tensor = preprocess(image).unsqueeze(0)

    # Number of benchmark runs
    warmup_runs = 5
    benchmark_runs = 30

    # -------------------------------
    # PyTorch Benchmark
    # -------------------------------

    with torch.inference_mode():

        # Warm-up
        for _ in range(warmup_runs):
            pytorch_output = model(input_tensor)

        # Measure inference time
        start = time.perf_counter()

        for _ in range(benchmark_runs):
            pytorch_output = model(input_tensor)

        end = time.perf_counter()

    pytorch_time = (
        (end - start) / benchmark_runs
    ) * 1000

    # -------------------------------
    # ExecuTorch Benchmark
    # -------------------------------

    # Warm-up
    for _ in range(warmup_runs):
        executorch_output = method.execute([input_tensor])

    # Measure inference time
    start = time.perf_counter()

    for _ in range(benchmark_runs):
        executorch_output = method.execute([input_tensor])

    end = time.perf_counter()

    executorch_time = (
        (end - start) / benchmark_runs
    ) * 1000

    # -------------------------------
    # Compare Predictions
    # -------------------------------

    pytorch_scores = pytorch_output
    executorch_scores = executorch_output[0]

    pytorch_probabilities = torch.softmax(
        pytorch_scores, dim=1
    )

    executorch_probabilities = torch.softmax(
        executorch_scores, dim=1
    )

    # Get predicted classes
    pytorch_class = pytorch_scores.argmax(dim=1).item()
    executorch_class = executorch_scores.argmax(dim=1).item()

    # Get confidence scores
    pytorch_confidence = (
        pytorch_probabilities[0, pytorch_class].item() * 100
    )

    executorch_confidence = (
        executorch_probabilities[0, executorch_class].item() * 100
    )

    # -------------------------------
    # Calculate Performance Metrics
    # -------------------------------

    if executorch_time > 0:
        speedup = pytorch_time / executorch_time
    else:
        speedup = 0

    if pytorch_time < executorch_time:
        faster_engine = "PyTorch"
    elif executorch_time < pytorch_time:
        faster_engine = "ExecuTorch"
    else:
        faster_engine = "Equal"

    # Final benchmark results
    results = {
        "pytorch_time": round(pytorch_time, 2),
        "executorch_time": round(executorch_time, 2),

        "pytorch_prediction": weights.meta["categories"][pytorch_class],
        "executorch_prediction": weights.meta["categories"][executorch_class],

        "pytorch_confidence": round(pytorch_confidence, 2),
        "executorch_confidence": round(executorch_confidence, 2),

        "confidence_difference": round(
            abs(pytorch_confidence - executorch_confidence), 2
        ),

        "predictions_match": pytorch_class == executorch_class,

        "speedup": round(speedup, 2),
        "faster_engine": faster_engine
    }

    return results
