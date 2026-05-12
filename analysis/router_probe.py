"""
Q3 Specialization: cheap router probe.

For each (sample, perturbation) pair we know whether the perturbation got
that sample right. Question: can a small predictor on the BASE MODEL'S
last hidden state predict which perturbation will win on a given sample?

If yes -> input-conditional routing of perturbations is feasible, which
is the entry to "Mixture-of-Perturbations" in the paper.

Pipeline:
  1. Load top-K perturbations' per_sample_correctness from records.
  2. For each train sample, compute the BASE MODEL's representation
     (last hidden state of the prompt's last token, or a pooled rep).
  3. Train a small classifier x -> argmax_i correctness_i (i.e., which
     perturbation is the best for this sample).
  4. Evaluate routed_acc against random_expert / best_global / oracle /
     majority_vote baselines.

This file is a STUB with the interface fixed. Implementation completed
in Week 5 of the timeline. Filling it in earlier would require a hidden
state cache that we don't yet have.
"""

from __future__ import annotations

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=str, required=True)
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--probe", type=str, default="logistic",
                        choices=["logistic", "mlp"])
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(
        "[router_probe] STUB. Implement in Week 5.\n"
        "Plan:\n"
        "  1. Read records, find top-K runs for (model, task, strategy=full).\n"
        "  2. Load base model, run prompts once, cache last-token hidden states.\n"
        "  3. Build label matrix Y in {0,1}^(N_samples x K) from per_sample_correctness.\n"
        "  4. Train logistic / MLP probe x -> argmax_k.\n"
        "  5. Compare routed_acc vs random_expert/best_global/oracle/MV.\n"
    )


if __name__ == "__main__":
    main()
