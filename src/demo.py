import matplotlib.pyplot as plt
import cv2
import numpy as np
from src.jpeg_compressor import JPEGCompressor

def demo_complete_pipeline():
    image = cv2.imread('images/tree.png')
    if len(image.shape) == 3:
        image = image[:, :, [2, 1, 0]]

    qualities = [10, 25, 50, 75, 90]
    print("Complete JPEG Pipeline")
    print("=" * 70)
    print(f"{'Quality':<8} {'Original Size':<14} {'Compressed Size':<16} {'Ratio':<8} {'PSNR':<6}")
    print("-" * 70)

    for quality in qualities:
        compressor = JPEGCompressor(quality=quality)
        bitstring, compressed_size, all_blocks, img_shape = compressor.compress_to_bits(image)
        original_size = image.nbytes

        compressed_img = compressor.compress_visualization(image)
        filename = f"results/compressed_q={quality}.jpg"
        compressed_img = compressed_img[:, :, [2, 1, 0]]
        cv2.imwrite(filename, compressed_img)

        mse = np.mean((image.astype(float) - compressed_img.astype(float)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        compression_ratio = original_size / compressed_size if compressed_size > 0 else float('inf')

        print(f"{quality:<8} {original_size:<14} {compressed_size:<16} {compression_ratio:<8.2f} {psnr:<6.2f}")

    print("=" * 70)

    # Visual grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    for idx, quality in enumerate(qualities):
        compressor = JPEGCompressor(quality=quality)
        compressed = compressor.compress_visualization(image)
        bitstring, compressed_size, _, _ = compressor.compress_to_bits(image)
        original_size = image.nbytes
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 0

        row = (idx + 1) // 3
        col = (idx + 1) % 3
        axes[row, col].imshow(compressed)
        axes[row, col].set_title(f'Q: {quality}\nRatio: {compression_ratio:.1f}:1')
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.show()
