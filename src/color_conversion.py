import numpy as np

def rgb_to_ycbcr(image):
    """Convert RGB to YCbCr color space (image: HxWx3, values 0-255)."""
    if image.ndim == 2 or image.shape[2] == 1:
        return image

    img = image.astype(np.float32)
    transform = np.array([
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312]
    ], dtype=np.float32)

    ycbcr = np.dot(img.reshape(-1, 3), transform.T).reshape(img.shape)
    # Add 128 to Cb and Cr channels (standard JPEG offset)
    ycbcr[..., 1:] += 128.0
    return np.clip(ycbcr, 0, 255).astype(np.float32)


def ycbcr_to_rgb(image):
    """Convert YCbCr back to RGB color space (expects floats)."""
    if image.ndim == 2 or image.shape[2] == 1:
        return image

    ycbcr = image.astype(np.float32).copy()
    # Remove the +128 offset on chroma
    ycbcr[..., 1:] -= 128.0

    transform = np.array([
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0]
    ], dtype=np.float32)

    rgb = np.dot(ycbcr.reshape(-1, 3), transform.T).reshape(ycbcr.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def level_shift(block):
    """Shift values from [0,255] to [-128,127] as float32 for DCT."""
    return block.astype(np.float32) - 128.0


def inverse_level_shift(block):
    """Shift values back from [-128,127] -> [0,255]; returns float32."""
    return np.clip(block + 128.0, 0, 255).astype(np.float32)
