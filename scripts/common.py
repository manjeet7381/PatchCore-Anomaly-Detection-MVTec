from pathlib import Path
import random
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
import torch.nn.functional as F

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_transform(image_size=256):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def load_rgb(path, transform):
    image = Image.open(path).convert("RGB")
    return transform(image)

class ResNetFeatureExtractor:
    """Frozen ImageNet ResNet-50 feature extractor using layer2 and layer3."""
    def __init__(self, device):
        self.device = device
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.model = models.resnet50(weights=weights).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.features = {}
        self.model.layer2.register_forward_hook(
            lambda _m, _i, out: self.features.__setitem__("layer2", out)
        )
        self.model.layer3.register_forward_hook(
            lambda _m, _i, out: self.features.__setitem__("layer3", out)
        )

    @torch.inference_mode()
    def __call__(self, batch):
        self.features.clear()
        _ = self.model(batch.to(self.device))
        f2 = self.features["layer2"]
        f3 = self.features["layer3"]
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear",
                           align_corners=False)
        # L2-normalize channel-wise before concatenating multi-scale features.
        f2 = F.normalize(f2, p=2, dim=1)
        f3 = F.normalize(f3, p=2, dim=1)
        combined = torch.cat([f2, f3], dim=1)
        combined = F.normalize(combined, p=2, dim=1)
        # [B,C,H,W] -> [B*H*W,C]
        b, c, h, w = combined.shape
        return combined.permute(0, 2, 3, 1).reshape(b, h*w, c), (h, w)

def nearest_patch_distance(query, memory_bank, chunk_size=2048):
    """Minimum Euclidean distance from each query patch to the memory bank."""
    outputs = []
    memory_bank = memory_bank.to(query.device)
    for start in range(0, query.shape[0], chunk_size):
        q = query[start:start + chunk_size]
        # cdist avoids constructing a [Q,M,C] tensor.
        d = torch.cdist(q.unsqueeze(0), memory_bank.unsqueeze(0)).squeeze(0)
        outputs.append(d.min(dim=1).values)
    return torch.cat(outputs, dim=0)

@torch.inference_mode()
def predict_tensor(image_tensor, extractor, memory_bank, device):
    feats, (h, w) = extractor(image_tensor.unsqueeze(0).to(device))
    flat = feats.reshape(-1, feats.shape[-1])
    distances = nearest_patch_distance(flat, memory_bank)
    anomaly_map = distances.reshape(1, 1, h, w)
    anomaly_map = F.interpolate(anomaly_map, size=(image_tensor.shape[-2],
                                  image_tensor.shape[-1]),
                                  mode="bilinear", align_corners=False)[0, 0]
    score = float(anomaly_map.max().item())
    return score, anomaly_map.cpu().numpy()
