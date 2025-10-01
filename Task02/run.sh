#!/usr/bin/env bash


set -euo pipefail
cd "$(dirname "$0")"

echo "=== Task 4 Bloom Filters ==="

python3 main_bloom.py

echo "=== Outputs ==="
ls -lh Results.txt fp_vs_memory_synth.png 2>/dev/null || true
ls -lh fp_vs_memory_aol.png AOL_Results.txt 2>/dev/null || true
echo "Done."