import numpy as np
import heapq
from collections import Counter

class HuffmanNode:
    def __init__(self, symbol=None, freq=0):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def _build_huffman_tree(frequencies):
    heap = [HuffmanNode(symbol, freq) for symbol, freq in frequencies.items()]
    heapq.heapify(heap)
    if not heap:
        return None
    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(symbol=None, freq=left.freq + right.freq)
        merged.left = left
        merged.right = right
        heapq.heappush(heap, merged)
    return heap[0]


def _generate_huffman_codes(node, prefix="", code_dict=None):
    if code_dict is None:
        code_dict = {}
    if node is None:
        return code_dict
    if node.symbol is not None:
        code_dict[node.symbol] = prefix
    _generate_huffman_codes(node.left, prefix + "0", code_dict)
    _generate_huffman_codes(node.right, prefix + "1", code_dict)
    return code_dict


def get_size_category(value):
    """Get size category for Huffman coding (bits needed)."""
    if value == 0:
        return 0
    abs_value = abs(int(value))
    for size in range(1, 16):
        if abs_value < (1 << size):
            return size
    return 15


def encode_value(value, size):
    """Encode integer value into 'size' bits (binary / two's complement style for negatives)."""
    if size == 0:
        return ""
    if value >= 0:
        return format(value, f'0{size}b')
    else:
        # two's complement for negative numbers in 'size' bits
        return format((1 << size) + int(value) - 1, f'0{size}b')


def encode_dc_ac_coefficients(zigzag_array):
    """Return (dc_size, dc_value, ac_codes) where ac_codes is sequence of tuples and values."""
    dc_value = int(zigzag_array[0])
    dc_size = get_size_category(dc_value)
    ac_codes = []
    zero_run = 0
    for i in range(1, 64):
        ac_value = int(zigzag_array[i])
        if ac_value == 0:
            zero_run += 1
            if zero_run == 16:
                ac_codes.append((15, 0))  # ZRL
                zero_run = 0
        else:
            ac_size = get_size_category(ac_value)
            ac_codes.append((zero_run, ac_size))
            ac_codes.append(ac_value)
            zero_run = 0
    if zero_run > 0:
        ac_codes.append((0, 0))  # EOB
    return dc_size, dc_value, ac_codes


def build_huffman_tables(all_blocks):
    """Build huffman code dictionaries for DC and AC symbols from all_blocks (list of {'zigzag':...})."""
    dc_frequencies = Counter()
    ac_frequencies = Counter()

    for block_data in all_blocks:
        dc_size, _, ac_codes = encode_dc_ac_coefficients(block_data['zigzag'])
        dc_frequencies[dc_size] += 1
        for code in ac_codes:
            if isinstance(code, tuple):
                ac_frequencies[code] += 1
            else:
                # actual AC values could be counted by their size category
                ac_frequencies[('VAL', get_size_category(code))] += 1

    dc_tree = _build_huffman_tree(dc_frequencies)
    ac_tree = _build_huffman_tree(ac_frequencies)

    dc_codes = _generate_huffman_codes(dc_tree)
    ac_codes = _generate_huffman_codes(ac_tree)

    return dc_codes, ac_codes, dc_frequencies, ac_frequencies


def huffman_encode_block(zigzag_array, dc_codes, ac_codes):
    """Encode a single zigzag_array into a bitstring using provided code dicts."""
    dc_size, dc_value, ac_codes_seq = encode_dc_ac_coefficients(zigzag_array)
    dc_code = dc_codes.get(dc_size, "")
    dc_value_code = encode_value(dc_value, dc_size)
    ac_bits = ""
    i = 0
    while i < len(ac_codes_seq):
        item = ac_codes_seq[i]
        if isinstance(item, tuple):
            run_length, size = item
            symbol = (run_length, size)
            ac_symbol_code = ac_codes.get(symbol, "")
            ac_bits += ac_symbol_code
            # if next is a value, append its encoded bits
            if size > 0 and i + 1 < len(ac_codes_seq):
                val = ac_codes_seq[i + 1]
                ac_bits += encode_value(val, size)
                i += 2
            else:
                i += 1
        else:
            # shouldn't normally happen since values follow tuples, but handle gracefully
            val = item
            size = get_size_category(val)
            ac_bits += encode_value(val, size)
            i += 1

    return dc_code + dc_value_code + ac_bits
