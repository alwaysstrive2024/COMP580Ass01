"""
@Version : Python 3.10.15
@Author  : Fuyu Gu(Phil)[alwaysstrive2024@gmail.com]
@File    : BF.py
@Time    :    
"""
import math
import sys
import random
import hashlib

try:
    from sklearn.utils import murmurhash3_32
    _HAS_MURMUR = True
except Exception:
    _HAS_MURMUR = False

RNG_SEED = 580
random.seed(RNG_SEED)

def _next_power_of_two(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()

class BitSet:
    __slots__ = ("size", "_bytes")

    def __init__(self, n_bits: int):
        self.size = int(n_bits)
        n_bytes = (self.size + 7) // 8
        self._bytes = bytearray(n_bytes)

    def set(self, i: int) -> None:
        i &= 0x7FFFFFFF
        byte_idx = i >> 3
        bit_idx = i & 7
        self._bytes[byte_idx] |= (1 << bit_idx)

    def get(self, i: int) -> int:
        i &= 0x7FFFFFFF
        byte_idx = i >> 3
        bit_idx = i & 7
        return (self._bytes[byte_idx] >> bit_idx) & 1

    def nbytes(self) -> int:
        return len(self._bytes)

def hashfunc(m: int):
    m = int(m)
    mask = m - 1
    use_mask = (m & (m - 1)) == 0

    def _murmur32(x: int, seed: int) -> int:
        if _HAS_MURMUR:
            return murmurhash3_32(str(x), seed=seed) & 0xFFFFFFFF
        h = hashlib.blake2b(str(x).encode('utf-8'),
                            digest_size=16,
                            key=seed.to_bytes(4, 'little', signed=False))
        return int.from_bytes(h.digest()[:4], 'little', signed=False)

    def _idx_from_u32(u: int) -> int:
        if use_mask:
            return u & mask
        return u % m

    def _make_k_indices(x: int, k: int, seed1: int, seed2: int):
        h1 = _murmur32(x, seed1)
        h2 = _murmur32(x, seed2) | 1
        base = h1
        for j in range(k):
            yield _idx_from_u32(base)
            base = (base + h2) & 0xFFFFFFFF

    def _h_indices(x: int, k: int, seed1: int = 1337, seed2: int = 7331):
        return list(_make_k_indices(x, int(k), seed1, seed2))

    return _h_indices

class BloomFilter:
    __slots__ = ("n", "fp_target", "R", "k", "bits", "_h_indices")

    def __init__(self, n: int, fp_rate: float, seed: int = RNG_SEED):
        assert n > 0 and 0 < fp_rate < 1, "n>0 且 0<fp_rate<1"
        self.n = int(n)
        self.fp_target = float(fp_rate)

        raw_R = math.ceil(self.n * math.log(self.fp_target) / math.log(0.618))
        raw_R = max(raw_R, 1)
        R_pow2 = _next_power_of_two(raw_R)

        k_float = (R_pow2 / self.n) * math.log(2.0)
        k_int = max(1, int(round(k_float)))

        self.R = R_pow2
        self.k = k_int
        self.bits = BitSet(self.R)
        self._h_indices = hashfunc(self.R)

        random.seed(seed)

    def insert(self, key: int) -> None:
        for idx in self._h_indices(key, self.k):
            self.bits.set(idx)

    def test(self, key: int) -> bool:
        return all(self.bits.get(idx) == 1 for idx in self._h_indices(key, self.k))

    def memory_usage_bytes(self) -> int:
        return self.bits.nbytes()

    def theoretical_fp_rate(self) -> float:
        fp_exact = (1.0 - math.exp(-self.k * self.n / self.R)) ** self.k
        fp_approx = 0.618 ** (self.R / self.n)
        return fp_exact if not math.isfinite(fp_approx) else fp_approx

