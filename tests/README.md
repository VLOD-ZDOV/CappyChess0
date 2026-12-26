# Test suite (`tests`)

Automated unit and regression tests covering neural network architecture, training/distillation invariants, MCTS correctness, QAT/ONNX export, and opening theory move legality across Android and desktop frontends.

## What is here

| File | Coverage |
| --- | --- |
| `test_review_regressions.py` | End-to-end regressions for `CapablancaNet` (`Smolgen`, `ChessRayMix`, `--los-bias`, `Q-move`, `value-error`, `optimistic policy`), `train.py` optimizer/EMA/replay buffer, `mcts.py` cache & weight sync, `export_onnx.py`, balanced eval book, and 54-line opening theory legality + Android/Qt6 parity |
| `test_qat.py` | QAT straight-through estimator gradients (`QATLinear`, `QATConv2d`), sensitive-layer exclusion policy, weight folding, and Q/DQ ONNX export validation |

## Running tests

### Full suite on CPU (fast, no GPU required)

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

### Including CUDA BF16 and `torch.compile` tests

```bash
python -m unittest discover -s tests -v
```

### Running a focused subset

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -k opening_theory -v
CUDA_VISIBLE_DEVICES="" python -m unittest tests/test_qat.py -v
```
