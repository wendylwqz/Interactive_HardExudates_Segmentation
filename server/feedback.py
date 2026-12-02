"""Wire representation of incremental positive and negative click-center maps."""

from base64 import b64decode
from binascii import Error as Base64Error
from io import BytesIO

import numpy as np
from PIL import Image

from .archive import SIZE


def decode_centers(encoded, remaining):
    try:
        with Image.open(BytesIO(b64decode(encoded, validate=True))) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != SIZE:
                raise ValueError("Feedback must be a 1024 × 1024 grayscale PNG.")
            histogram = image.histogram()
            if sum(histogram[1:255]):
                raise ValueError("Use only 0 for empty and 255 for a click center.")
            if histogram[255] > remaining:
                raise ValueError("Too many click centers for this image.")
            rows, cols = np.nonzero(np.asarray(image))
            return list(zip(cols.tolist(), rows.tolist()))
    except (OSError, SyntaxError, Base64Error, Image.DecompressionBombError) as error:
        raise ValueError("Unreadable base64 PNG feedback map.") from error


def feedback_points(positive, negative, remaining):
    add = decode_centers(positive, remaining)
    remove = decode_centers(negative, remaining - len(add))
    if not (add or remove) or set(add).intersection(remove):
        raise ValueError("Supply new centers and use only one sign per center in this edit.")
    return [(x, y, True) for x, y in add] + [(x, y, False) for x, y in remove]
