import numpy as np
import torch

from PIL import Image, ImageOps


def preprocess_image(image):

    # Convert to grayscale
    image = image.convert("L")

    # Invert: white digit on black background
    image = ImageOps.invert(image)

    # Find digit boundaries
    pixels = np.array(image)

    rows, cols = np.where(pixels > 30)

    if len(rows) == 0:
        return None

    # Crop the digit
    top = rows.min()
    bottom = rows.max() + 1
    left = cols.min()
    right = cols.max() + 1

    image = image.crop((left, top, right, bottom))

    # Resize proportionally to fit within 20x20
    width, height = image.size

    scale = 20 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Center on a black 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - new_width) // 2
    y = (28 - new_height) // 2

    canvas.paste(image, (x, y))
    pixels = np.array(canvas, dtype=np.float32)
    pixels = pixels.reshape(1, 28, 28)
    pixels = pixels / 255.0
    image_tensor = torch.from_numpy(pixels)
    return image_tensor
