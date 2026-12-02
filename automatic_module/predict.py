from pathlib import Path

import numpy as np
import torch

from .automatic_segmentation_model import VGGUnet


WORK_SIZE = 1024


def load_vgg_checkpoint(checkpoint_path, device):
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Missing automatic checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = VGGUnet(out_channels=2)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def whole_image_probability(model, rgb, device):
    image = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)
    image = image.unsqueeze(0).to(device=device, dtype=torch.float32).div_(255)
    logits = model(image)
    return logits.cpu().softmax(dim=1)[0, 1].numpy()
