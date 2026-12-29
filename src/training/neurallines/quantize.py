#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stores the weights of a line detection model as 8 bit integers."""

import struct
import sys

import numpy as np

USAGE = """\
usage: quantize.py IN.bin OUT.bin

IN.bin is a model which export.py or calibrate.py wrote. OUT.bin gets the same
model as version 3 of the format, which needs a quarter of the space. The
weights of each convolution are stored as
  float32   factor [output channel]
  int8      weights [output channel][input channel][row][column]
and a weight is its integer times the factor of its output channel. The
factor is the largest absolute weight of the output channel divided by 127.
The bias stays float32. After the convolutions follow
  uint32    number of scales (0 if IN.bin has none)
  float32   the scales for 8 bit integers as in version 2

Tesseract computes with the rounded weights, so with OUT.bin it finds nearly
the same lines as with IN.bin, not exactly the same.
"""


def main():
    if len(sys.argv) != 3:
        sys.exit(USAGE)
    data = open(sys.argv[1], "rb").read()
    if data[:8] != b"TessNLin" or len(data) < 20:
        sys.exit(f"{sys.argv[1]} is not a line detection model")
    version, line_height, count = struct.unpack_from("<IfI", data, 8)
    if version not in (1, 2):
        sys.exit(f"{sys.argv[1]} has version {version}, need 1 or 2")
    out = [b"TessNLin" + struct.pack("<IfI", 3, line_height, count)]
    pos = 20
    errors = []
    for _ in range(count):
        head = data[pos:pos + 20]
        outputs, inputs, kernel, _, _ = struct.unpack("<5I", head)
        pos += 20
        size = outputs * inputs * kernel * kernel
        w = np.frombuffer(data, "<f4", size, pos).reshape(outputs, -1)
        w = w.astype(np.float64)
        pos += 4 * size
        bias = data[pos:pos + 4 * outputs]
        pos += 4 * outputs
        largest = np.abs(w).max(axis=1, keepdims=True)
        factor = np.where(largest > 0, largest / 127, 1.0).astype("<f4")
        q = np.clip(np.rint(w / factor), -127, 127).astype(np.int8)
        difference = q * factor.astype(np.float64) - w
        errors.append(np.sqrt((difference ** 2).mean() / (w ** 2).mean()))
        out += [head, factor.tobytes(), q.tobytes(), bias]
    scales = data[pos:] if version == 2 else struct.pack("<I", 0)
    if len(scales) != (4 + 4 * count if version == 2 else 4):
        sys.exit(f"{sys.argv[1]} has a wrong size")
    out.append(scales)
    with open(sys.argv[2], "wb") as f:
        f.write(b"".join(out))
    print(f"{count} convolutions, {len(data)} -> {sum(map(len, out))} bytes,",
          "with" if version == 2 else "without", "scales for 8 bit integers;",
          f"relative error of the weights of a convolution: median "
          f"{np.median(errors):.4f}, largest {max(errors):.4f}")


if __name__ == "__main__":
    main()
