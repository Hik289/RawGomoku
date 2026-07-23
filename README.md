# RawGomoku

<p align="center">
  <a href="#license"><img src="https://img.shields.io/badge/license-see%20repo-0E7C66.svg" alt="License"></a> <a href="#paper-or-reference"><img src="https://img.shields.io/badge/paper-reference-1F4E79.svg" alt="Paper or reference"></a> <img src="https://img.shields.io/badge/language-Python-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>Gomoku strategies, MCTS baselines, and AlphaZero-style self-play experiments.</strong>
</p>

<p align="center">
  <img src="assets/readme-figure.png" alt="RawGomoku overview" width="100%">
</p>

The overview figure shows the full game-AI loop: encode the board, search with MCTS, train a policy-value network from self-play, and evaluate new checkpoints against baselines.

## Overview

RawGomoku is a game-AI workspace for comparing random play, MCTS variants, and AlphaZero-style policy-value training on Gomoku. The repository keeps playable strategy implementations alongside training notebooks, weights, and logs for evaluation.

## What Is Included

- `alpha0v2_strategy.py`, `alpha0v2_strategy_v2.py`: AlphaZero-style strategy implementations.
- `mcts_strategy.py`, `mctsv2_strategy.py`, `mctsv4_strategy.py`: MCTS baseline and enhanced variants.
- `random_strategy.py`: simple baseline strategy.
- `alphazero_training*.ipynb`: training notebooks for self-play experiments.
- `weights/`, `weights_v2/`, `training_log/`: saved checkpoints and training logs.

## Quick Start

1. `git clone git@github.com:Hik289/RawGomoku.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy matplotlib torch`
4. Run the strategy scripts directly for baseline matches, or open the training notebooks for self-play experiments.

## Suggested Workflow

1. Start with the smallest runnable script or notebook listed above.
2. Keep raw data paths and credentials outside the repository.
3. Save generated figures, tables, and reports under the existing result folders.
4. When an experiment becomes stable, record the exact data window, parameters, and command used to reproduce it.

## Repository Map

- `assets/readme-figure.png`: README overview figure.
- Project scripts and notebooks: core research entry points.
- Result or report folders: generated artifacts used for analysis and review.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## License

This repository includes a `LICENSE` file. Review it before reuse or redistribution.

## Maintenance Notes

- Add a pinned environment file if this project is prepared for external installation.
- Keep large datasets outside Git and document where each script expects them locally.
- Prefer small, named experiment outputs over overwriting shared result files.
