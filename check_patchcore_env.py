
import numpy as np
import torch
import torchvision
import anomalib

print("=" * 55)
print("PATCHCORE ENVIRONMENT VERIFICATION")
print("=" * 55)

print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("Anomalib:", anomalib.__version__)

print("\nCUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print(
    "torch.compiler.is_exporting available:",
    hasattr(torch.compiler, "is_exporting")
)

# Test NumPy and PyTorch conversion
array = np.zeros((256, 256, 3), dtype=np.uint8)
tensor = torch.from_numpy(array)

print("NumPy-to-Torch conversion:", tensor.shape)

# Test Anomalib imports
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

print("\nAll PatchCore imports successful!")
print("Environment is ready.")
