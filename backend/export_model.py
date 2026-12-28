
import torch
from pathlib import Path

from backend.model import model

from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

# Sample input for the model
sample_input = (torch.randn(1, 3, 224, 224),)

# Export PyTorch model
exported_model = torch.export.export(model, sample_input)

# Convert to ExecuTorch format using XNNPACK
et_program = to_edge_transform_and_lower(
    exported_model,
    partitioner=[XnnpackPartitioner()]
).to_executorch()

# Save the model
output_path = Path("models/mobilenet_v2.pte")

with open(output_path, "wb") as file:
    file.write(et_program.buffer)

print("Model exported successfully!")
print("Saved at:", output_path)
print("Model size:", round(output_path.stat().st_size / (1024 * 1024), 2), "MB")
