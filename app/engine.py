"""Inference engine for the road damage classifier.

4-model EfficientNet-B0 ensemble, two heads:
  - damage type: Normal / Crack / Pothole (softmax averaged over models)
  - severity:    Low / High (High if averaged High probability >= threshold)
Severity is only reported when the predicted type is Crack or Pothole.
Grad-CAM heatmaps are averaged over the same models.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from torchvision.models import efficientnet_b0

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class TwoHead(nn.Module):
    """Same layout as the training notebook (shared backbone, two linear heads)."""

    def __init__(self):
        super().__init__()
        m = efficientnet_b0(weights=None)
        self.features, self.pool = m.features, m.avgpool
        self.drop = nn.Dropout(0.2)
        self.type_head = nn.Linear(1280, 3)
        self.sev_head = nn.Linear(1280, 2)

    def forward(self, x):
        f = self.drop(torch.flatten(self.pool(self.features(x)), 1))
        return self.type_head(f), self.sev_head(f)


def _jet(v):
    """v in [0,1] -> RGB uint8 (jet-like colormap, no matplotlib needed)."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay(pil, cam, alpha=0.45):
    """Blend a [0,1] heatmap (any size) over the original image."""
    pil = pil.convert('RGB')
    cam8 = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize(pil.size, Image.BILINEAR)
    heat = Image.fromarray(_jet(np.asarray(cam8, dtype=np.float32) / 255.0))
    return Image.blend(pil, heat, alpha)


class Engine:
    def __init__(self, bundle_path):
        b = torch.load(bundle_path, map_location='cpu')
        self.thr = float(b['thr'])
        self.res = int(b['res'])
        self.types = list(b.get('types', ['Normal', 'Crack', 'Pothole']))
        self.sevs = list(b.get('sevs', ['Low', 'High']))
        self.normal_idx = self.types.index('Normal')
        self.models = []
        for s in b['states']:
            m = TwoHead()
            m.load_state_dict(s)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models.append(m)
        # Resize to a square, as the training images were square (256 -> 224).
        self.tf = T.Compose([T.Resize((self.res, self.res)), T.ToTensor(), T.Normalize(MEAN, STD)])
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    def _result(self, pt, ph):
        k = int(np.argmax(pt))
        sev = None
        if k != self.normal_idx:
            sev = self.sevs[1] if ph >= self.thr else self.sevs[0]
        return {'type': self.types[k], 'type_idx': k, 'type_conf': float(pt[k]),
                'type_probs': [float(v) for v in pt], 'high_prob': float(ph), 'severity': sev}

    @torch.inference_mode()
    def predict(self, pils, batch=16):
        """List of PIL images -> list of result dicts."""
        out = []
        for i in range(0, len(pils), batch):
            x = torch.stack([self.tf(p.convert('RGB')) for p in pils[i:i + batch]])
            outs = [m(x) for m in self.models]
            pt = torch.stack([o[0].softmax(1) for o in outs]).mean(0).numpy()
            ph = torch.stack([o[1].softmax(1)[:, 1] for o in outs]).mean(0).numpy()
            out += [self._result(pt[j], ph[j]) for j in range(len(pt))]
        return out

    def gradcam(self, pil, target, type_idx=None):
        """Grad-CAM averaged over the ensemble. Returns a (res, res) array in [0,1].

        target='type'     -> evidence for the predicted damage type (needs type_idx)
        target='severity' -> evidence for the High class
        """
        x = self.tf(pil.convert('RGB')).unsqueeze(0)
        x.requires_grad_(True)
        cams = []
        for m in self.models:
            with torch.enable_grad():
                f = m.features(x)
                f.retain_grad()
                z = torch.flatten(m.pool(f), 1)
                score = m.type_head(z)[0, type_idx] if target == 'type' else m.sev_head(z)[0, 1]
                score.backward()
            w = f.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * f.detach()).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(self.res, self.res), mode='bilinear', align_corners=False)[0, 0]
            cam = cam.numpy()
            if cam.max() > 0:
                cam = cam / cam.max()
            cams.append(cam)
            x.grad = None
        return np.mean(cams, axis=0)
