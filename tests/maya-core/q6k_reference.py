#!/usr/bin/env python3
"""Reference Q6_K dequantiser, written from the GGUF block layout alone.

A Q6_K block holds 256 values in 210 bytes: 128 bytes of low nibbles, 64 bytes of
two-bit high parts, 16 signed sub-block scales, and one half-float super-block
scale. Values are scattered over the block, so the loops below follow the layout
rather than the value order.

Usage: q6k_reference.py FILE OFFSET[,OFFSET...]
Prints one line of 256 decimals per offset, in the order given.
"""

import struct
import sys

BLOCK_BYTES = 210
VALUES = 256


def decode(block):
    if len(block) != BLOCK_BYTES:
        raise ValueError("expected %d block bytes, got %d" % (BLOCK_BYTES, len(block)))
    d = struct.unpack_from("<e", block, 208)[0]
    scales = [d * s for s in struct.unpack_from("<16b", block, 192)]
    out = [0.0] * VALUES
    for half in (0, 1):
        ql = block[64 * half:64 * half + 64]
        qh = block[128 + 32 * half:128 + 32 * half + 32]
        dh = scales[8 * half:8 * half + 8]
        base = 128 * half
        for i in range(32):
            sub = i >> 4
            bits = qh[i]
            low_a = ql[i] & 0xF
            high_a = ql[i] >> 4
            low_b = ql[i + 32] & 0xF
            high_b = ql[i + 32] >> 4
            out[base + i] = dh[sub] * (((low_a | ((bits & 3) << 4)) - 32))
            out[base + i + 32] = dh[sub + 2] * (((low_b | (((bits >> 2) & 3) << 4)) - 32))
            out[base + i + 64] = dh[sub + 4] * (((high_a | (((bits >> 4) & 3) << 4)) - 32))
            out[base + i + 96] = dh[sub + 6] * (((high_b | (((bits >> 6) & 3) << 4)) - 32))
    return out


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    offsets = [int(x) for x in argv[2].split(",") if x]
    with open(argv[1], "rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            block = handle.read(BLOCK_BYTES)
            if len(block) != BLOCK_BYTES:
                raise ValueError("short block at offset %d" % offset)
            print(" ".join("%.9g" % v for v in decode(block)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
