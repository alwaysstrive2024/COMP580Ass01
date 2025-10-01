# main_bloom.py
# Task 4 – Bloom Filters (Warmup + Extended)
# Outputs:
#   - Results.txt (warmup; target/theory/real FP, R, k, memory)
#   - fp_vs_memory_synth.png (synthetic FP–Memory curve)
#   - (if AOL file exists) fp_vs_memory_aol.png, AOL_Results.txt, and dict/BF memory comparison
#
# Deterministic: RNG_SEED = 580

import os
import sys
import math
import random
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from BF import BloomFilter, BitSet, hashfunc, RNG_SEED

RESULTS_FILE = "Results.txt"
SYNTH_PLOT = "fp_vs_memory_synth.png"
AOL_PLOT = "fp_vs_memory_aol.png"
AOL_RESULTS = "AOL_Results.txt"
AOL_DEFAULT_PATH = "user-ct-test-collection-01.txt"


def _build_sets():
    random.seed(RNG_SEED)
    universe_lo, universe_hi = 10000, 99999
    N = 10_000
    membership = random.sample(range(universe_lo, universe_hi + 1), N)
    s = set(membership)
    non_members_pool = [x for x in range(universe_lo, universe_hi + 1) if x not in s]
    test_not_in = random.sample(non_members_pool, 1000)
    test_in = random.sample(membership, 1000)
    return membership, test_not_in, test_in

def evaluate_warmup(fp_targets=(0.01, 0.001, 0.0001)):
    membership, test_not_in, _ = _build_sets()
    rows = []
    for fp in fp_targets:
        bf = BloomFilter(n=len(membership), fp_rate=fp, seed=RNG_SEED)
        for x in membership:
            bf.insert(x)
        cnt = 0
        for x in test_not_in:
            if bf.test(x):
                cnt += 1
        real_fp = cnt / len(test_not_in)
        rows.append({
            "target_fp": fp,
            "theory_fp": bf.theoretical_fp_rate(),
            "real_fp": real_fp,
            "R_bits": bf.R,
            "k": bf.k,
            "memory_bytes": bf.memory_usage_bytes(),
        })
    return rows

def write_results_txt(rows):
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("Target_FP\tTheory_FP(approx)\tReal_FP\tR(bits)\tk\tMemory(bytes)\n")
        for r in rows:
            f.write(f"{r['target_fp']}\t{r['theory_fp']:.6g}\t{r['real_fp']:.6g}\t{r['R_bits']}\t{r['k']}\t{r['memory_bytes']}\n")

def plot_fp_vs_memory_synth():
    random.seed(RNG_SEED)
    membership, test_not_in, _ = _build_sets()
    N = len(membership)

    ratios = [4, 6, 8, 10, 12, 16, 20, 24]
    mems, fps = [], []

    for bpe in ratios:
        target_R = bpe * N
        R = 1
        while R < target_R:
            R <<= 1

        bf = BloomFilter(n=N, fp_rate=0.01, seed=RNG_SEED)  # dummy
        bf.R = R
        bf.bits = BitSet(R)
        from BF import hashfunc as _hf
        bf._h_indices = _hf(R)
        bf.k = max(1, int(round((R / N) * math.log(2.0))))

        for x in membership:
            bf.insert(x)

        cnt = 0
        for x in test_not_in:
            if bf.test(x):
                cnt += 1
        fp = cnt / len(test_not_in)

        mems.append(bf.memory_usage_bytes())
        fps.append(fp)

    plt.figure()
    plt.plot(mems, fps, marker='o')
    plt.xlabel("Memory (bytes)")
    plt.ylabel("False Positive Rate")
    plt.title("Bloom Filter: False Positive vs Memory (Synthetic)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(SYNTH_PLOT, dpi=160)

def run_aol_extended(aol_path=AOL_DEFAULT_PATH):
    import pandas as pd

    if not os.path.exists(aol_path):
        print(f"[AOL] File not found: {aol_path}. Skipping 4.2.")
        return False

    print(f"[AOL] Loading {aol_path} ...")
    df = pd.read_csv(aol_path, sep="\t")
    if "ClickURL" not in df.columns:
        print("[AOL] Column 'ClickURL' not found. Skipping 4.2.")
        return False
    urls = df["ClickURL"].dropna().unique().tolist()
    N = len(urls)
    if N == 0:
        print("[AOL] No URLs found. Skipping 4.2.")
        return False

    print(f"[AOL] Unique URLs: N={N}")
    random.seed(RNG_SEED)
    test_in = random.sample(urls, min(1000, N))
    test_out = [f"rand://{i}-{random.getrandbits(64)}" for i in range(1000)]

    R_candidates = [1 << i for i in range(20, 26)]  # 1M..64M bits
    mem_list: List[int] = []
    fp_list: List[float] = []

    from BF import hashfunc as _hf
    for R in R_candidates:
        # k = 0.7 * R / N
        k = max(1, int(round(0.7 * R / N)))

        # manual BF (override)
        bf = object.__new__(BloomFilter)
        bf.n = N
        bf.fp_target = float('nan')
        bf.R = R
        bf.k = k
        bf.bits = BitSet(R)
        bf._h_indices = _hf(R)

        # insert membership
        for u in urls:
            for idx in bf._h_indices(u, bf.k):
                bf.bits.set(idx)

        # measure FP on negatives only
        cnt = 0
        for x in test_out:
            if all(bf.bits.get(i) == 1 for i in bf._h_indices(x, bf.k)):
                cnt += 1
        real_fp = cnt / len(test_out)

        mem_list.append(bf.memory_usage_bytes())
        fp_list.append(real_fp)

    dict_mem = sys.getsizeof({u: 1 for u in urls})

    with open(AOL_RESULTS, "w", encoding="utf-8") as f:
        f.write("R(bits)\tk\tBF_Memory(bytes)\tReal_FP\tTheoretical_BF_Bytes(R/8)\n")
        for R, k_, mem, fp in zip(R_candidates, [max(1, int(round(0.7 * R / N))) for R in R_candidates], mem_list, fp_list):
            f.write(f"{R}\t{k_}\t{mem}\t{fp:.6g}\t{R//8}\n")
        f.write(f"\nPython dict memory (sys.getsizeof) ~ {dict_mem} bytes\n")

    plt.figure()
    plt.plot(mem_list, fp_list, marker='o')
    plt.xlabel("Memory (bytes)")
    plt.ylabel("False Positive Rate")
    plt.title("Bloom Filter: False Positive vs Memory (AOL dataset)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(AOL_PLOT, dpi=160)
    print(f"[AOL] Saved {AOL_PLOT} and {AOL_RESULTS}")
    return True

def main():
    rows = evaluate_warmup()
    write_results_txt(rows)
    plot_fp_vs_memory_synth()
    print(f"Done warmup → {RESULTS_FILE}, {SYNTH_PLOT}")

    ran = run_aol_extended(AOL_DEFAULT_PATH)
    if ran:
        print("Extended 4.2 completed.")
    else:
        print("Extended 4.2 skipped (AOL file not found or invalid).")

if __name__ == "__main__":
    main()