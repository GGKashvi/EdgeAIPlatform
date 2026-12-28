
import torch
from executorch.runtime import Runtime
from PIL import Image

from backend.model import preprocess, weights

# Load ExecuTorch model
runtime = Runtime.get()
program = runtime.load_program("models/mobilenet_v2.pte")
method = program.load_method("forward")

# Open test image
image = Image.open("test.jpg").convert("RGB")

# Prepare image
input_tensor = preprocess(image).unsqueeze(0)

# Run prediction
output = method.execute([input_tensor])

# Get result
scores = output[0]
class_id = scores.argmax(dim=1).item()

print("Predicted object:", weights.meta["categories"][class_id])
print("Confidence:", round(torch.softmax(scores, dim=1)[0, class_id].item() * 100, 2), "%")
