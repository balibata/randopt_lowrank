"""
Composition experiments: when we COMBINE multiple high-scoring
perturbations, does it beat any single one?

We test:
    1. mean of top-K Δ (already implemented in apply_averaged_perturbations)
    2. Performance-weighted average
    3. SVD basis combination (top-K Δ -> SVD -> reconstruct with truncation)
    4. Per-input weighted combination from a learned router

This is downstream of router_probe and the existing apply_averaged_perturbations
in worker_extn. Implement after Q3 has positive evidence.
"""

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(
        "[composition] STUB. Implement after Q3 router_probe yields positive results.\n"
    )


if __name__ == "__main__":
    main()
