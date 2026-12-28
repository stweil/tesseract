#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Adds the scales for 8 bit integers to a model of the line detection network."""

import glob
import os
import struct
import sys

import numpy as np
import torch

from model import Net

USAGE = """\
usage: calibrate.py WEIGHTS.pt IN.bin OUT.bin DATADIR [STEP [max|high]]

Runs the network with the weights of WEIGHTS.pt on every STEP-th page (default
8) of DATADIR, which prepare.py wrote, and looks how large the output of each
convolution with a ReLU gets. OUT.bin gets the content of IN.bin, which
export.py wrote from the same weights, as version 2 of the format: after the
convolutions follow
  uint32    number of convolutions
  float32   for each convolution the value which the largest 8 bit integer
            stands for in its output, or 0 if no ReLU follows it
With "high" (default) that value is the largest over all pages of the value
which 99.99 % of the outputs of a page stay below, with "max" it is the
largest output.
"""

STAGES = [("e1", 2), ("e2", 2), ("e3", 3), ("e4", 3), ("d3", 2), ("d2", 2),
          ("d1", 2)]


def main():
    if len(sys.argv) < 5:
        sys.exit(USAGE)
    weights, src, dst, datadir = sys.argv[1:5]
    step = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    use_max = len(sys.argv) > 6 and sys.argv[6] == "max"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(weights, map_location=dev)
    images = "images.0.0.weight" in sd
    net = Net(images=images).to(dev)
    net.load_state_dict(sd)
    net.eval()
    # The convolutions in the order of export.py, None where no ReLU follows.
    blocks = [getattr(net, name)[i] for name, n in STAGES for i in range(n)]
    blocks += [net.head[0], None]
    if images:
        blocks += [net.images[0], net.images[1], net.images[2], None]
    stats = [[] for _ in blocks]

    def hook(index):
        def record(module, inputs, output):
            values = output.detach().float().flatten()
            if values.numel() > 4000000:
                values = values[:: values.numel() // 4000000 + 1]
            high = torch.quantile(values, 0.9999).item()
            stats[index].append((high, output.max().item()))
        return record

    for i, block in enumerate(blocks):
        if block is not None:
            block.register_forward_hook(hook(i))
    files = sorted(glob.glob(os.path.join(datadir, "*.npz")))[::step]
    with torch.no_grad():
        for f in files:
            a = np.load(f)["img"]
            h, w = a.shape
            h -= h % 16
            w -= w % 16
            x = torch.from_numpy(a[:h, :w].copy()).to(dev).float()[None, None]
            net(x / 255)
    full = []
    for i, s in enumerate(stats):
        if not s:
            full.append(0.0)
            continue
        high = max(v[0] for v in s)
        largest = max(v[1] for v in s)
        full.append(largest if use_max else high)
        print(f"convolution {i + 1}: 99.99 % below {high:.2f}, largest "
              f"{largest:.2f}")
    data = open(src, "rb").read()
    version, _, count = struct.unpack_from("<IfI", data, 8)
    if data[:8] != b"TessNLin" or version != 1 or count != len(full):
        sys.exit(f"{src} does not fit {weights}")
    with open(dst, "wb") as f:
        f.write(data[:8] + struct.pack("<I", 2) + data[12:])
        f.write(struct.pack(f"<I{count}f", count, *full))
    print(len(files), "pages,", dst, "written")


if __name__ == "__main__":
    main()
