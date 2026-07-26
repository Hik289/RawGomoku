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

## Abstract

This repository is a conference-style artifact for Gomoku game AI with MCTS baselines and AlphaZero-style self-play. It packages the code and notes needed to inspect the central research question: How do search-only and self-play-trained strategies compare on Gomoku? The emphasis is on transparent entry points, reproducible execution, and clear separation between code, local data, and generated outputs.

## Artifact at a Glance

| Item | Details |
| --- | --- |
| Research question | How do search-only and self-play-trained strategies compare on Gomoku? |
| Primary artifact | Strategy implementations, training notebooks, weights, and logs. |
| Main entry points | `alpha0v2_strategy.py`, `mcts_strategy.py`, `alphazero_training*.ipynb` |
| Expected outputs | Match records, checkpoints, and training logs. |

## Repository Structure

| Item | Details |
| --- | --- |
| `alpha0v2_strategy.py`, `alpha0v2_strategy_v2.py` | AlphaZero-style strategy implementations. |
| `mcts_strategy.py`, `mctsv2_strategy.py`, `mctsv4_strategy.py` | MCTS baseline and enhanced variants. |
| `random_strategy.py` | simple baseline strategy. |
| `alphazero_training*.ipynb` | training notebooks for self-play experiments. |
| `weights/`, `weights_v2/`, `training_log/` | saved checkpoints and training logs. |

## Reproducibility Protocol

1. `git clone git@github.com:Hik289/RawGomoku.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy matplotlib torch`
4. Run the strategy scripts directly for baseline matches, or open the training notebooks for self-play experiments.
5. Record the data window, random seed, software versions, machine type, and exact command used for any full rerun.
6. Store regenerated figures, tables, checkpoints, or reports under the existing result folders instead of overwriting raw inputs.

## Evaluation Protocol

| Step | Reviewer-facing check |
| --- | --- |
| Environment | Confirm the listed runtime or notebook environment starts without modifying tracked files. |
| Minimal run | Execute the smallest entry point before launching longer experiments. |
| Output check | Compare regenerated files with the expected figures, tables, logs, or reports named in this README. |
| Extension check | Add new runs as separate scripts, notebooks, or result folders with explicit names. |

## Expected Results

- The main scripts or notebooks should regenerate the project-specific artifacts listed in **Artifact at a Glance**.
- Outputs should be traceable to a command, parameter setting, and data window.
- Any private data path or machine-specific setting should be documented before sharing the artifact externally.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## Citation

If this repository supports a paper, cite the paper first and the artifact version second. If no paper is attached, cite the repository snapshot used in the experiment.

```bibtex
@misc{rawgomoku_artifact_2026,
  title = {{RawGomoku}},
  author = {Hik289},
  year = {2026},
  howpublished = {\url{https://github.com/Hik289/RawGomoku}},
  note = {Conference-style research artifact}
}
```

## License

This repository includes a `LICENSE` file. Review it before reuse or redistribution.

## Reviewer Checklist

| Claim | How to inspect it |
| --- | --- |
| Code availability | Code and notebooks are present in the repository. |
| Reproducibility | The protocol above gives the expected setup and run order. |
| Result traceability | Generated outputs should live in named result, report, log, or output folders. |
| Extensibility | New experiments should preserve existing artifacts and add clearly named outputs. |
