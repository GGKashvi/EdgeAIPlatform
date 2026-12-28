
import torch
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

# Load pretrained MobileNetV2
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)

# Set model to evaluation mode
model.eval()

# Prepare image transformation
preprocess = weights.transforms()

print("MobileNetV2 loaded successfully!")
print("Total classes:", len(weights.meta["categories"]))
