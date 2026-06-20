import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """
    Simple Grad-CAM implementation.

    Usage:
      target_layer = model.layer4[-1]
      cam = GradCAM(model, target_layer)
      heatmap = cam.generate(input_tensor, class_idx=1)
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        """
        input_tensor: (1, C, H, W)
        class_idx: target class (int). If None, uses argmax.
        Returns: heatmap (H, W) numpy, normalized [0,1].
        """
        self.model.zero_grad()
        outputs = self.model(input_tensor)  # (1, num_classes)

        if class_idx is None:
            class_idx = outputs.argmax(dim=1).item()

        score = outputs[:, class_idx]
        score.backward(retain_graph=True)

        gradients = self.gradients  # (1, C, H, W)
        activations = self.activations  # (1, C, H, W)

        b, c, h, w = gradients.shape

        # Global average pooling on gradients
        alpha = gradients.view(b, c, -1).mean(dim=2)  # (1, C)

        # Weighted sum of activations
        weights = alpha.view(b, c, 1, 1)
        cam = (weights * activations).sum(dim=1)  # (1, H, W)
        cam = F.relu(cam)

        cam = cam.squeeze(0)  # (H, W)
        cam_np = cam.cpu().numpy()

        # Normalize to [0,1]
        cam_np -= cam_np.min()
        if cam_np.max() > 0:
            cam_np /= cam_np.max()

        return cam_np
