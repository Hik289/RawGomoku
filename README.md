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

**Figure 1.** The overview figure shows the full game-AI loop: encode the board, search with MCTS, train a policy-value network from self-play, and evaluate new checkpoints against baselines.

## Scope

This repository is organized as a conference-style research artifact for Gomoku MCTS baselines and AlphaZero-style self-play. RawGomoku is a game-AI workspace for comparing random play, MCTS variants, and AlphaZero-style policy-value training on Gomoku. The repository keeps playable strategy implementations alongside training notebooks, weights, and logs for evaluation.

The README is structured for fast inspection by reviewers and future collaborators: it states the artifact scope, the main entry points, the reproduction path, and the outputs that should be checked after a run.

## Artifact Contents

| Component | Role |
| --- | --- |
| `alpha0v2_strategy.py`, `alpha0v2_strategy_v2.py` | AlphaZero-style strategy implementations. |
| `mcts_strategy.py`, `mctsv2_strategy.py`, `mctsv4_strategy.py` | MCTS baseline and enhanced variants. |
| `random_strategy.py` | simple baseline strategy. |
| `alphazero_training*.ipynb` | training notebooks for self-play experiments. |
| `weights/`, `weights_v2/`, `training_log/` | saved checkpoints and training logs. |

## Reproduction Guide

1. `git clone git@github.com:Hik289/RawGomoku.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy matplotlib torch`
4. Run the strategy scripts directly for baseline matches, or open the training notebooks for self-play experiments.

For a full rerun, record the data window, random seed, software versions, machine type, and command used for each experiment. Keep raw datasets outside Git unless they are small public fixtures.

## Experimental Workflow

| Stage | What to Check |
| --- | --- |
| Setup | Confirm local data paths, environment packages, and any MATLAB or notebook paths before running experiments. |
| Run | Execute the smallest script or notebook first, then scale to the full experiment once outputs match expectations. |
| Inspect | Compare generated figures, logs, tables, and saved result folders against the intended analysis. |
| Extend | Add new experiments as separate scripts or notebooks with explicit names instead of overwriting existing artifacts. |

## Expected Outputs

- Recreated figures, tables, notebooks, reports, or saved result files from the listed entry points.
- A clear mapping from each experiment command to its generated output location.
- Updated notes when a script depends on local data, private paths, or external software.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports academic work, cite the linked paper when available. Otherwise cite the repository version used in your experiment.

```bibtex
@misc{rawgomoku_artifact_2026,
  title = {{RawGomoku}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/RawGomoku}},
  note = {Research artifact}
}
```

## License

This repository includes a `LICENSE` file. Review it before reuse or redistribution.

## Reviewer Notes

| Item | Status |
| --- | --- |
| Code | Included in this repository. |
| Data | Expected to be configured locally unless a small fixture is committed. |
| Environment | Base dependencies are listed in the reproduction guide; pin a lockfile for archival release. |
| Results | Store generated artifacts under the existing result, report, log, or output folders. |
