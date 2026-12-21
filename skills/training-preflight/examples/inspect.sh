#!/usr/bin/env bash
# Synthetic launcher for static inspection only. No model code or training data included.
torchrun --standalone --nnodes=1 --nproc-per-node=8 -m torchtitan.train --job.config_file slots.json
