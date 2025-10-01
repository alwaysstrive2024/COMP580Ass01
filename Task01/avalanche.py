"""
@Version : Python 3.10.15
@Author  : Fuyu Gu(Phil)[alwaysstrive2024@gmail.com]
@File    : avalanche.py
@Time    :    
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import os
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

try:
    from sklearn.utils import murmurhash3_32
    SKLEARN_MURMUR = True
except Exception:
    SKLEARN_MURMUR = False

    import mmh3  # pip install mmh3

P = 1048573
OUT_BITS = 10
M = 1 << OUT_BITS
INPUT_BITS = 31

@dataclass
class PolyParams:
    a: int
    b: int
    c: int = 0
    d: int = 0

def draw_params(rng: np.random.RandomState, degree: int) -> PolyParams:
    a = int(rng.randint(1, P + 1))
    b = int(rng.randint(1, P + 1))
    if degree >= 2:
        c = int(rng.randint(1, P + 1))
    else:
        c = 0
    if degree >= 3:
        d = int(rng.randint(1, P + 1))
    else:
        d = 0
    return PolyParams(a, b, c, d)

def h_2_universal(x: np.ndarray, params: PolyParams) -> np.ndarray:
    y = (params.a * x + params.b) % P
    return y % M

def h_3_universal(x: np.ndarray, params: PolyParams) -> np.ndarray:
    y = (params.a * (x * x % P) + params.b * x + params.c) % P
    return y % M

def h_4_universal(x: np.ndarray, params: PolyParams) -> np.ndarray:
    x2 = (x * x) % P
    x3 = (x2 * x) % P
    y = (params.a * x3 + params.b * x2 + params.c * x + params.d) % P
    return y % M

def h_murmur(x: np.ndarray, seed: int) -> np.ndarray:
    if SKLEARN_MURMUR:
        f = np.frompyfunc(lambda t: murmurhash3_32(t, seed=seed, positive=True) & (M - 1), 1, 1)
        return f(x).astype(np.int64)
    else:
        f = np.frompyfunc(lambda t: mmh3.hash(str(int(t)), seed=seed, signed=False) & (M - 1), 1, 1)
        return f(x).astype(np.int64)

def generate_keys(rng: np.random.RandomState, n_keys: int) -> np.ndarray:
    return rng.randint(1, (1 << INPUT_BITS), size=n_keys, dtype=np.int64)

def prob_matrix_for_hash(keys: np.ndarray, hasher, *, out_bits: int = OUT_BITS) -> np.ndarray:

    n = keys.shape[0]
    base = hasher(keys)
    base_bits = ((base[:, None] >> np.arange(out_bits)) & 1).astype(np.uint8)

    probs = np.zeros((out_bits, INPUT_BITS), dtype=np.float64)

    for j in range(INPUT_BITS):
        flipped_keys = keys ^ (1 << j)
        alt = hasher(flipped_keys)
        alt_bits = ((alt[:, None] >> np.arange(out_bits)) & 1).astype(np.uint8)
        changed = base_bits ^ alt_bits  # (n, out_bits)
        probs[:, j] = changed.mean(axis=0)

    return probs  # (10, 31)

def save_matrix_csv(mat: np.ndarray, path: str):
    header_cols = [f"in_bit_{j}" for j in range(INPUT_BITS)]
    row_labels = [f"out_bit_{i}" for i in range(OUT_BITS)]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(["row"] + header_cols) + "\n")
        for i, row in enumerate(mat):
            f.write(",".join([row_labels[i]] + [f"{v:.6f}" for v in row]) + "\n")

def plot_heatmap(prob: np.ndarray, title: str, path_png: str):

    contrast = 0.5 - np.abs(prob - 0.5)          # 0..0.5 (max at 0.5)
    img = contrast / 0.5                          # 0..1
    plt.figure(figsize=(11, 3.5))
    plt.imshow(img, aspect="auto", cmap="Greys", origin="lower")
    plt.colorbar(label="Darkness (max at p=0.5)")
    plt.yticks(range(OUT_BITS), [f"out {i}" for i in range(OUT_BITS)])
    plt.xticks(range(INPUT_BITS), [f"{j}" for j in range(INPUT_BITS)], rotation=90)
    plt.xlabel("Input bit j (0=LSB ... 30=MSB)")
    plt.ylabel("Output bit i")
    plt.title(title + " — darker = closer to 0.5")
    plt.tight_layout()
    plt.savefig(path_png, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_keys", type=int, default=5000, help="Number of random 31-bit keys")
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed")
    parser.add_argument("--murmur_seed", type=int, default=12345, help="Seed for murmurhash3_32")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Directory to save results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    params2 = draw_params(rng, degree=1)
    params3 = draw_params(rng, degree=2)
    params4 = draw_params(rng, degree=3)

    print("=== Experiment Settings ===")
    print(f"P = {P}, output bits = {OUT_BITS} (M=1024), input bits = {INPUT_BITS}")
    print(f"Global RNG seed = {args.seed}, Murmur seed = {args.murmur_seed}")
    print(f"n_keys = {args.n_keys}")
    print("Parameters drawn (uniform in [1..P]):")
    print(f"  2-universal: a={params2.a}, b={params2.b}")
    print(f"  3-universal: a={params3.a}, b={params3.b}, c={params3.c}")
    print(f"  4-universal: a={params4.a}, b={params4.b}, c={params4.c}, d={params4.d}")

    with open(os.path.join(args.out_dir, "params.txt"), "w", encoding="utf-8") as f:
        f.write(f"P={P}\nOUT_BITS={OUT_BITS}\nINPUT_BITS={INPUT_BITS}\n")
        f.write(f"seed={args.seed}\nmurmur_seed={args.murmur_seed}\n")
        f.write(f"2-universal: a={params2.a}, b={params2.b}\n")
        f.write(f"3-universal: a={params3.a}, b={params3.b}, c={params3.c}\n")
        f.write(f"4-universal: a={params4.a}, b={params4.b}, c={params4.c}, d={params4.d}\n")

    keys = generate_keys(rng, args.n_keys)

    def hash2(arr): return h_2_universal(arr, params2)
    def hash3(arr): return h_3_universal(arr, params3)
    def hash4(arr): return h_4_universal(arr, params4)
    def hashm(arr): return h_murmur(arr, args.murmur_seed)

    mats = []
    names = [
        "2-universal  ( (a*x + b) mod P ) mod 1024",
        "3-universal  ( (a*x^2 + b*x + c) mod P ) mod 1024",
        "4-universal  ( (a*x^3 + b*x^2 + c*x + d) mod P ) mod 1024",
        "murmurhash3_32  (seeded; then & 1023)"
    ]
    hashers = [hash2, hash3, hash4, hashm]
    prefixes = ["h2", "h3", "h4", "murmur"]

    for name, hasher, pref in zip(names, hashers, prefixes):
        print(f"Computing probability matrix for: {name}")
        mat = prob_matrix_for_hash(keys, hasher)
        mats.append(mat)
        csv_path = os.path.join(args.out_dir, f"{pref}_prob_matrix.csv")
        png_path = os.path.join(args.out_dir, f"{pref}_heatmap.png")
        save_matrix_csv(mat, csv_path)
        plot_heatmap(mat, name, png_path)
        dev = np.abs(mat - 0.5)
        np.save(os.path.join(args.out_dir, f"{pref}_abs_dev.npy"), dev)

    print("\n=== Mean |p-0.5| per hash (lower is better avalanche) ===")
    for name, mat in zip(names, mats):
        mad = np.abs(mat - 0.5).mean()
        print(f"{name:60s}: {mad:.4f}")

    print(f"\nAll artifacts saved to: {os.path.abspath(args.out_dir)}")
    print("Files:")
    for pref in prefixes:
        print(f"  - {pref}_prob_matrix.csv")
        print(f"  - {pref}_heatmap.png")
        print(f"  - {pref}_abs_dev.npy")
    print("  - params.txt")

if __name__ == "__main__":
    main()
