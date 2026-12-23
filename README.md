# xLSTM: sLSTM and mLSTM in PyTorch

A compact, readable, single-file implementation of the two recurrent cells from [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517) (Beck et al., 2024).

| Class | What it is |
|---|---|
| `sLSTMCell`, `sLSTM` | Scalar memory with an exponential input gate and a normalizer state |
| `mLSTMCell`, `mLSTM` | Matrix memory addressed by queries and keys |

Both cells use the paper's log-space stabilization, and tests check them against the unstabilized equations.

This implements the cells only. It does not include the paper's residual blocks, multiple heads or the parallel form of mLSTM, so it is meant for study and small experiments.

## Installation

Copy `xLSTM.py` into your project. It needs only PyTorch.

```bash
pip install torch
```

## Usage

```python
import torch
from xLSTM import mLSTM, sLSTM

x = torch.randn(8, 50, 10)  # (batch, sequence, features)

for model in (sLSTM, mLSTM):
    net = model(input_size=10, hidden_size=20, num_layers=2, batch_first=True)
    output, states = net(x)
    print(output.shape)  # torch.Size([8, 50, 20])
```

`states` holds four tensors, stacked over layers and time as `(num_layers, sequence, batch, ...)`:

- `sLSTM`: hidden state, cell state, normalizer, stabilizer
- `mLSTM`: hidden state, matrix memory, normalizer, stabilizer

One step at a time:

```python
from xLSTM import sLSTMCell

cell = sLSTMCell(input_size=10, hidden_size=20)
state = cell.init_hidden(batch_size=8)
for x_t in torch.randn(50, 8, 10):
    h, state = cell(x_t, state)
```

mLSTM memory is a `hidden_size × hidden_size` matrix per sample, so memory use grows quadratically with `hidden_size`.

## Tests

```bash
pip install pytest
pytest
```

## Changes to earlier behaviour

- The mLSTM input and forget gates are now scalars, as in the paper, so checkpoints saved with the old `mLSTM` do not load.
- `sLSTM` now returns each state in its correct position.
- With `batch_first=True`, the output is batch-first too.

## License

MIT. See [LICENSE](LICENSE).
