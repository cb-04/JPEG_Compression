import numpy as np
import cv2

from src.color_conversion import level_shift, inverse_level_shift, rgb_to_ycbcr, ycbcr_to_rgb
from src.transform import (
    manual_dct_2d, manual_idct_2d,
    manual_quantize, manual_dequantize,
    zigzag_scan, inverse_zigzag
)
from src.huffman import build_huffman_tables, huffman_encode_block

class JPEGCompressor:
    def __init__(self, quality=50):
        self.quality = max(1, min(100, quality))
        self.quantization_table = self._create_quantization_table()
        # will be set after building
        self.huffman_dc_codes = {}
        self.huffman_ac_codes = {}

    def _create_quantization_table(self):
        base_table = np.array([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99]
        ], dtype=np.float32)

        if self.quality < 50:
            scale = 5000 / self.quality
        else:
            scale = 200 - 2 * self.quality
        scale_factor = scale / 100.0
        quant_table = np.floor((base_table * scale_factor) + 0.5)
        quant_table = np.clip(quant_table, 1, 255)
        return quant_table.astype(np.float32)

    def _zigzag_scan(self, block):
        return zigzag_scan(block)

    def _inverse_zigzag(self, arr):
        return inverse_zigzag(arr)

    def _manual_dct_2d(self, block):
        return manual_dct_2d(block)

    def _manual_idct_2d(self, block):
        return manual_idct_2d(block)

    def _manual_quantize(self, dct_coeffs):
        return manual_quantize(dct_coeffs, self.quantization_table)

    def _manual_dequantize(self, quantized_coeffs):
        return manual_dequantize(quantized_coeffs, self.quantization_table)

    def _build_huffman_tables(self, all_blocks):
        dc_codes, ac_codes, dc_freq, ac_freq = build_huffman_tables(all_blocks)
        self.huffman_dc_codes = dc_codes
        self.huffman_ac_codes = ac_codes
        return dc_freq, ac_freq

    def _huffman_encode_block(self, zigzag_array):
        return huffman_encode_block(zigzag_array, self.huffman_dc_codes, self.huffman_ac_codes)

    def compress_to_bits(self, image):
        """Compress image and return bitstring, size in bytes, block info, and original shape."""
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        original = image.astype(np.float32)
        h, w = image.shape[:2]

        # Convert to YCbCr (float32), channels in 0-255 (Cb/Cr offset included)
        ycbcr = rgb_to_ycbcr(original)

        all_blocks = []
        bit_strings = []

        for channel_idx in range(3):
            channel = ycbcr[:, :, channel_idx].astype(np.float32)
            ch_h, ch_w = channel.shape
            h_padded = ((ch_h + 7) // 8) * 8
            w_padded = ((ch_w + 7) // 8) * 8

            padded = np.zeros((h_padded, w_padded), dtype=np.float32)
            padded[:ch_h, :ch_w] = channel

            for i in range(0, h_padded, 8):
                for j in range(0, w_padded, 8):
                    block = padded[i:i+8, j:j+8]
                    shifted = level_shift(block)
                    dct_coeffs = self._manual_dct_2d(shifted)
                    quantized = self._manual_quantize(dct_coeffs)
                    zigzag = self._zigzag_scan(quantized)
                    all_blocks.append({
                        'position': (i, j),
                        'channel': channel_idx,
                        'zigzag': zigzag,
                        'original_shape': block.shape
                    })

        # build Huffman tables from all_blocks
        dc_freq, ac_freq = self._build_huffman_tables(all_blocks)

        # encode blocks
        for block_data in all_blocks:
            bit_string = self._huffman_encode_block(block_data['zigzag'])
            bit_strings.append(bit_string)

        full_bitstring = "".join(bit_strings)
        compressed_bytes = (len(full_bitstring) + 7) // 8

        return full_bitstring, compressed_bytes, all_blocks, (h, w)

    def decompress_from_bits(self, bitstring, all_blocks, image_shape):
        """Decompress using stored zigzag data (demo-style)."""
        h, w = image_shape
        reconstructed_ycbcr = np.zeros((h, w, 3), dtype=np.float32)

        for block_data in all_blocks:
            channel_idx = block_data['channel']
            i, j = block_data['position']
            zigzag = block_data['zigzag']
            quantized_block = self._inverse_zigzag(zigzag)
            dequantized = self._manual_dequantize(quantized_block)
            idct_coeffs = self._manual_idct_2d(dequantized)
            reconstructed_block = inverse_level_shift(idct_coeffs)
            bh, bw = reconstructed_block.shape
            end_i = min(i + bh, h)
            end_j = min(j + bw, w)
            reconstructed_ycbcr[i:end_i, j:end_j, channel_idx] = reconstructed_block[:end_i-i, :end_j-j]

        reconstructed_rgb = ycbcr_to_rgb(reconstructed_ycbcr)
        return reconstructed_rgb.astype(np.uint8)

    def compress_visualization(self, image):
        """Compress and reconstruct only visually using manual pipeline (no Huffman parsing)."""
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        original = image.astype(np.float32)
        h, w = image.shape[:2]

        if original.ndim == 3:
            ycbcr = rgb_to_ycbcr(original)
            compressed_channels = []
            for c in range(3):
                processed = self._process_channel_manual(ycbcr[:, :, c])
                compressed_channels.append(processed)
            compressed_ycbcr = np.stack(compressed_channels, axis=2)
            compressed_rgb = ycbcr_to_rgb(compressed_ycbcr)
        else:
            processed = self._process_channel_manual(original)
            compressed_rgb = processed

        return compressed_rgb.astype(np.uint8)

    def _process_channel_manual(self, channel):
        h, w = channel.shape
        h_padded = ((h + 7) // 8) * 8
        w_padded = ((w + 7) // 8) * 8
        padded = np.zeros((h_padded, w_padded), dtype=np.float32)
        padded[:h, :w] = channel
        processed = np.zeros_like(padded)
        for i in range(0, h_padded, 8):
            for j in range(0, w_padded, 8):
                block = padded[i:i+8, j:j+8]
                shifted = level_shift(block)
                dct_coeffs = self._manual_dct_2d(shifted)
                quantized = self._manual_quantize(dct_coeffs)
                dequantized = self._manual_dequantize(quantized)
                idct = self._manual_idct_2d(dequantized)
                reconstructed = inverse_level_shift(idct)
                processed[i:i+8, j:j+8] = reconstructed
        return processed[:h, :w]
