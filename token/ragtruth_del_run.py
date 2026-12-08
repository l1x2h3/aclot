#!/usr/bin/env python3
"""Runner for the deletion baseline on RAGTruth (so that it can be launched with setsid/nohup): see
ragtruth_eval.deletion().  Writes build/ragtruth_del.npz; folded into the table by ragtruth_eval.py --agg."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ragtruth_eval import clamp_tokens, deletion, load  # noqa: E402


def main():
    ex = clamp_tokens(load())
    sc, _ = deletion(ex)
    npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "ragtruth_del.npz")
    np.savez_compressed(npz, score=sc)
    print("wrote", npz, len(sc), "scores")


if __name__ == "__main__":
    main()
