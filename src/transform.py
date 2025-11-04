import numpy as np
import math

def _dct_basis(N):
    """Return DCT basis matrix (NxN)."""
    alpha = lambda x: 1.0 / math.sqrt(2.0) if x == 0 else 1.0
    M = N
    basis = np.zeros((M, M), dtype=np.float32)
    for u in range(M):
        for i in range(M):
            basis[u, i] = alpha(u) * math.cos((2 * i + 1) * u * math.pi / (2 * M))
    return basis


def manual_dct_2d(block):
    """Manual 2D DCT for an 8x8 block (or NxN)."""
    M, N = block.shape
    assert M == N, "block must be square"
    basis = _dct_basis(M)
    # proper scaling factor: 0.5 * 0.5 = 0.25 if using normalized alpha
    return 0.25 * (basis @ block @ basis.T)


def manual_idct_2d(dct_block):
    """Manual 2D IDCT for NxN block."""
    M, N = dct_block.shape
    assert M == N, "block must be square"
    basis = _dct_basis(M)
    return 0.25 * (basis.T @ dct_block @ basis)


def manual_quantize(dct_coeffs, quant_table):
    """Quantize using provided quantization table (elementwise)."""
    # round to nearest integer
    return np.round(dct_coeffs / quant_table).astype(np.int32)


def manual_dequantize(quantized_coeffs, quant_table):
    """Dequantize using provided quantization table (elementwise)."""
    return (quantized_coeffs.astype(np.float32) * quant_table).astype(np.float32)


def zigzag_scan(block):
    """Zigzag scan of 8x8 block -> length 64 1D array."""
    order = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
        28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30,
        37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
        54, 47, 55, 62, 63
    ]
    flat = np.zeros(64, dtype=block.dtype)
    for i in range(64):
        flat[i] = block[order[i] // 8, order[i] % 8]
    return flat


def inverse_zigzag(zigzag):
    """Inverse zigzag (64 -> 8x8 block)."""
    order = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
        28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30,
        37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
        54, 47, 55, 62, 63
    ]
    block = np.zeros((8, 8), dtype=zigzag.dtype)
    for i in range(64):
        block[order[i] // 8, order[i] % 8] = zigzag[i]
    return block
