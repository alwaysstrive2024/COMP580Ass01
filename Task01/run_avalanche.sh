#!/bin/bash
# Run avalanche.py with default parameters
echo ">>> Running default experiment (5000 keys, seed=42)..."
python avalanche.py

# Run avalanche.py with custom parameters
echo ">>> Running experiment with 8000 keys, seed=2025, murmur_seed=77, out_dir=my_outputs..."
python avalanche.py --n_keys 8000 --seed 2025 --murmur_seed 77 --out_dir my_outputs