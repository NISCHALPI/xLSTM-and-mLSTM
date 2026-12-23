"""Check the stabilized cells against the unstabilized equations of the paper."""

import math

import pytest
import torch

from xLSTM import mLSTM, mLSTMCell, sLSTM, sLSTMCell

torch.set_default_dtype(torch.float64)


def test_slstm_cell_matches_unstabilized_recurrence():
    torch.manual_seed(0)
    cell = sLSTMCell(3, 4)
    x = torch.randn(12, 2, 3)
    state = cell.init_hidden(2)
    h = c = n = torch.zeros(2, 4)
    for x_t in x:
        h_got, state = cell(x_t, state)
        z, i, f, o = (torch.cat((x_t, h), 1) @ cell.W + cell.B).chunk(4, 1)
        c = f.sigmoid() * c + i.exp() * z.tanh()
        n = f.sigmoid() * n + i.exp()
        h = o.sigmoid() * c / n
        torch.testing.assert_close(h_got, h)


def test_mlstm_cell_matches_unstabilized_recurrence():
    torch.manual_seed(0)
    cell = mLSTMCell(3, 4)
    x = torch.randn(12, 2, 3)
    state = cell.init_hidden(2)
    C, n = torch.zeros(2, 4, 4), torch.zeros(2, 4)
    for x_t in x:
        h_got, state = cell(x_t, state)
        i = (x_t @ cell.W_i + cell.B_i).exp()
        f = (x_t @ cell.W_f + cell.B_f).sigmoid()
        o = (x_t @ cell.W_o + cell.B_o).sigmoid()
        q = x_t @ cell.W_q + cell.B_q
        k = x_t @ cell.W_k / math.sqrt(4) + cell.B_k
        v = x_t @ cell.W_v + cell.B_v
        C = f[..., None] * C + i[..., None] * v[:, :, None] * k[:, None, :]
        n = f * n + i * k
        bound = (n * q).sum(1, keepdim=True).abs().clamp_min(1)
        h = o * torch.einsum("bij,bj->bi", C, q) / bound
        torch.testing.assert_close(h_got, h)


@pytest.mark.parametrize("model", [sLSTM, mLSTM])
@pytest.mark.parametrize("batch_first", [False, True])
def test_shapes_and_gradients(model, batch_first):
    net = model(3, 4, num_layers=2, batch_first=batch_first)
    x = torch.randn((2, 5, 3) if batch_first else (5, 2, 3))
    out, states = net(x)
    assert out.shape == (*x.shape[:2], 4)
    assert states[0].shape[:3] == (2, 5, 2)
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_slstm_returns_each_state_under_its_own_name():
    net = sLSTM(3, 4, num_layers=1)
    x = torch.randn(5, 2, 3)
    _, (H, C, N, M) = net(x)
    state = net.cells[0].init_hidden(2)
    for x_t in x:
        _, state = net.cells[0](x_t, state)
    for stacked, last in zip((H, C, N, M), state):
        torch.testing.assert_close(stacked[0, -1], last)


@pytest.mark.parametrize("model", [sLSTM, mLSTM])
def test_callers_states_are_not_modified(model):
    net = model(3, 4, num_layers=2)
    states = net.init_hidden(2)
    before = list(states)
    net(torch.randn(5, 2, 3), states)
    assert all(a is b for a, b in zip(states, before))
