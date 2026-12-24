# CDUP: bottleneck upsampling reference

**TL;DR:** A small, dependency-free reference implementation of CDUP's core data mechanics: cumulative episode reach, first-below-threshold bottleneck detection, state marking from the cutoff onward, and deterministic fixed-budget visit allocation. Seven unit tests pass on synthetic fixtures.

This is *not* a reimplementation of the authors' CDUP training or environment pipeline. The official MIT-licensed implementation is already available at [Tim-Siu/cdup](https://github.com/Tim-Siu/cdup), including training/evaluation code, benchmark stage classifiers, configs, tests, and links to trained models. Start there for the full method. This compact project isolates the mathematical/data-allocation core for inspection and reproducible CPU tests.

Paper: [Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling](https://arxiv.org/abs/2612.38896), Shuyao Xu, Xinyu Zhu, Wei-Lin Chen, Zhepei Wei, Rongcan Pei, Kunjun Li, Tongyan Hu, Bryan Hooi, and Yu Meng (ICLR 2027).

## Method

1. Provide each deployment episode's *furthest stage reached*, including its final action.
2. Compute cumulative reach: a run that reaches stage `j` also counts toward every earlier stage.
3. Choose the first stage whose reach fraction is strictly below threshold `η`; that stage and later states form the bottleneck group.
4. Split a fixed pass budget between bottleneck and other states in target ratio `κ`, while keeping at least one pass per state. Within each group, spread integer passes as evenly as possible, breaking remainders by a stable seeded hash.

If no bottleneck group (or no other group) exists, this reference falls back to uniform allocation. The paper's ratio allocation uses the same fixed-total principle; exact per-state remainder assignments need not match the authors' implementation.

## Run

Requires Python 3.10+; no third-party packages.

```bash
python3 -m unittest discover -s tests -v
```

Seven tests cover cumulative reach, strict cutoff, state marking, total-budget preservation, minimum-one-pass behavior, determinism, and invalid inputs.

## Example

```python
from cdup_reference import bottleneck_report, mark_bottleneck_states, allocate_visits

stages = ["search", "results", "product", "purchase"]
episodes = [
    {"furthest_stage": "purchase"},
    {"furthest_stage": "product"},
    {"furthest_stage": "results"},
]
report = bottleneck_report(episodes, stages, threshold=0.5)
# report gives cumulative counts/fractions and the first below-threshold stage

states = [
    {"state_id": "a", "stage": "search"},
    {"state_id": "b", "stage": "product"},
]
marked = mark_bottleneck_states(states, stages, report["bottleneck_index"])
visits = allocate_visits(
    [row["state_id"] for row in marked],
    [row["bottleneck"] for row in marked],
    total_passes=20,
    ratio=8,
    seed=17,
)
```

Input episodes must already have been assigned meaningful task stages by a verified benchmark-specific classifier. This project intentionally does not invent stage classifiers or process raw benchmark trajectories.

## Scope and limitations

- No trajectory ingestion, teacher-response generation, context distillation, model fine-tuning, agent/environment wrappers, or benchmark evaluation.
- No WebShop/ScienceWorld/ALFWorld stage classifier is included. The upstream repository includes paper-specific classifiers and configs.
- Does not reproduce the paper's reported success improvements, model results, or training compute.
- `furthest_stage` is a stage name; the caller must establish it correctly from trajectory evidence. Bad labels yield bad reach and allocation.
- Visit-allocation integer rounding uses stable hashing for repeatability, not necessarily byte-for-byte parity with upstream.

All results in this repository are synthetic unit tests, not benchmark measurements. Paper numbers remain author-reported and unverified here.

## Upstream

- Official authors' code: https://github.com/Tim-Siu/cdup (MIT)
- Paper: https://arxiv.org/abs/2612.38896
- The independent source here is written anew; no upstream code is copied.

## Citation

```bibtex
@inproceedings{xu2027cdup,
  title     = {Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling},
  author    = {Xu, Shuyao and Zhu, Xinyu and Chen, Wei-Lin and Wei, Zhepei and Pei, Rongcan and Li, Kunjun and Hu, Tongyan and Hooi, Bryan and Meng, Yu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.38896}
}
```

## License

MIT; see `LICENSE`.
