"""Mac inference with shared model weights and isolated single-image sessions."""

from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from automatic_module.predict import WORK_SIZE, load_vgg_checkpoint, whole_image_probability
from isegm.inference.clicker import Click
from isegm.inference.predictors.base import BasePredictor
from isegm.inference.utils import load_single_is_model


class InferenceEngine:
    def __init__(self, vgg_checkpoint, ritm_checkpoint, device="cpu"):
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "mps"):
            raise ValueError("Mac inference requires cpu, mps or auto.")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS is unavailable. Select cpu or use an MPS-capable Mac.")
        self.vgg = load_vgg_checkpoint(vgg_checkpoint, self.device)
        checkpoint = torch.load(ritm_checkpoint, map_location="cpu", weights_only=True)
        self.ritm = load_single_is_model(checkpoint, self.device, strict=True, cpu_dist_maps=True)
        if not self.ritm.with_prev_mask:
            raise ValueError("The interactive checkpoint must support an initial mask.")

    def open(self, image_bytes):
        # The desktop uses Pillow for VGG and OpenCV for the RITM image.
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("Use an upright image with the EXIF orientation applied.")
                size = image.size
                automatic_rgb = np.asarray(image.resize((WORK_SIZE, WORK_SIZE)).convert("RGB"))
            bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != size[::-1]:
                raise ValueError("The image decoders disagree on dimensions or could not decode the image.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            interactive_rgb = cv2.resize(rgb, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_LINEAR)
        except (OSError, cv2.error, Image.DecompressionBombError) as error:
            raise ValueError("Could not decode the image.") from error
        return ImageSession(self, size, automatic_rgb, interactive_rgb)


class ImageSession:
    """Cached image inputs for one annotation. The caller owns the saved edits."""

    def __init__(self, engine, original_size, automatic_rgb, interactive_rgb):
        self.engine = engine
        self.original_size = original_size
        self.automatic_rgb = automatic_rgb
        self.interactive_rgb = interactive_rgb
        self.predictor = None

    @torch.inference_mode()
    def automatic(self):
        return whole_image_probability(self.engine.vgg, self.automatic_rgb, self.engine.device)

    @torch.inference_mode()
    def refine(self, previous, clicks):
        """One full-frame pass with the current probability plane and signed centers."""
        if self.predictor is None:
            self.predictor = BasePredictor(self.engine.ritm, self.engine.device, self.interactive_rgb)
        centers = [Click(positive, (y, x), index)
                   for index, (x, y, positive) in enumerate(clicks, start=1)]
        prior = torch.tensor(previous, device=self.engine.device)[None, None]
        return self.predictor.get_prediction(centers, prior)
