
import numpy as np
import torch

from PIL import Image, ImageOps


def preprocess_image(image):

    # 1. Convert to grayscale
    image = image.convert("L")

    # 2. Invert colors: white digit on black background
    image = ImageOps.invert(image)

    # 3. Improve contrast
    image = ImageOps.autocontrast(image)

    pixels = np.array(image, dtype=np.uint8)

    # 4. Detect digit boundaries
    rows, cols = np.where(pixels > 30)

    if len(rows) == 0:
        return None

    # 5. Crop around the digit
    top = rows.min()
    bottom = rows.max() + 1
    left = cols.min()
    right = cols.max() + 1

    image = image.crop((left, top, right, bottom))

    # 6. Resize proportionally to fit within 20x20
    width, height = image.size

    scale = 20.0 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # 7. Place digit on a black 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - new_width) // 2
    y = (28 - new_height) // 2

    canvas.paste(image, (x, y))

    # 8. Calculate center of mass
    pixels = np.array(canvas, dtype=np.float32)

    total_mass = pixels.sum()

    if total_mass == 0:
        return None

    rows, cols = np.indices(pixels.shape)

    center_x = (cols * pixels).sum() / total_mass
    center_y = (rows * pixels).sum() / total_mass

    # 9. Shift digit towards the center of mass
    target_x = 13.5
    target_y = 13.5

    shift_x = target_x - center_x
    shift_y = target_y - center_y

    canvas = canvas.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        resample=Image.Resampling.BICUBIC
    )

    # 10. Normalize pixels
    pixels = np.array(canvas, dtype=np.float32)

    pixels = pixels / 255.0

    # Convert to PyTorch tensor
    pixels = pixels.reshape(1, 28, 28)

    image_tensor = torch.from_numpy(pixels)

    return image_tensor
