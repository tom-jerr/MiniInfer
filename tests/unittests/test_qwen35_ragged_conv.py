"""Short continuation must retain real conv history in a ragged FLA batch."""

from types import SimpleNamespace

import pytest
import torch

import miniinfer.models.fused_qwen3_5 as q35
from miniinfer.config.model.qwen3_5 import Qwen35Config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ragged extend is CUDA-only")


@pytest.mark.parametrize(
  "kernel,lengths",
  [(4, (16, 1)), (4, (2, 16)), (4, (16, 3)), (4, (1, 2, 5)), (4, (4, 16)), (1, (1, 5))],
)
@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("pooled", [False, True])
@torch.no_grad()
def test_ragged_short_conv_matches_independent_history_and_preserves_pool_rows(
  monkeypatch, kernel, lengths, pooled, cold
):
  monkeypatch.setenv("MINIINFER_HYBRID_BATCHED_PREFILL", "1")
  cfg = Qwen35Config(
    hidden_size=8,
    num_hidden_layers=1,
    linear_num_key_heads=1,
    linear_num_value_heads=1,
    linear_key_head_dim=4,
    linear_value_head_dim=4,
    linear_conv_kernel_dim=kernel,
  )
  net = q35.Qwen35GatedDeltaNet(cfg).cuda().float()
  monkeypatch.setattr(net.norm, "forward", lambda x, z: x)
  net.conv1d_weight.copy_(
    torch.arange(1, kernel + 1, device="cuda").expand(net.conv_dim, 1, kernel) * 0.1
  )
  n, total = len(lengths), sum(lengths)
  history = (
    torch.arange(n * net.conv_dim * kernel, device="cuda", dtype=torch.float32).reshape(
      n, net.conv_dim, kernel
    )
    * 0.001
    + 0.25
  )
  inputs = (
    torch.arange(total * net.conv_dim, device="cuda", dtype=torch.float32).reshape(
      1, total, net.conv_dim
    )
    * 0.001
    + 0.1
  )
  monkeypatch.setattr(
    net,
    "_in_proj_split",
    lambda x: (
      inputs,
      torch.ones(1, total, net.value_dim, device="cuda"),
      torch.zeros(1, total, 1, device="cuda"),
      torch.zeros(1, total, 1, device="cuda"),
    ),
  )
  states = (
    torch.arange(n * 16, device="cuda", dtype=torch.float32).reshape(n, 1, 4, 4) * 0.001 + 0.2
  )
  if cold:
    history[0].zero_()
    states[0].zero_()
  final = states + 0.5
  observed = []

  def delta(q, k, v, **kwargs):
    torch.testing.assert_close(kwargs["initial_state"], states, atol=0, rtol=0)
    observed.append(torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim=-1))
    return v, final

  monkeypatch.setattr(q35, "_fla_ops", lambda: (None, None, delta))
  caches = [
    SimpleNamespace(
      conv_state=history[i : i + 1].clone(), recurrent_state=states[i : i + 1].clone(), pooled=False
    )
    for i in range(n)
  ]
  if cold:
    caches[0].conv_state = caches[0].recurrent_state = None
  slots = torch.tensor([n, 0, 2][:n], device="cuda")
  if pooled:
    conv = torch.full((n + 1, net.conv_dim, kernel), 42.0, device="cuda")
    rec = torch.full((n + 1, 1, 4, 4), 42.0, device="cuda")
    conv.index_copy_(0, slots, history)
    rec.index_copy_(0, slots, states)
    net._active_pool = {"conv": [conv], "recurrent": [rec]}
    net._pool_rank = 0
  slices, expected, tails, start = [], [], [], 0
  for i, length in enumerate(lengths):
    segment = inputs[:, start : start + length].transpose(1, 2)
    full = torch.cat((history[i : i + 1], segment), dim=-1)
    expected.append(
      q35.causal_conv1d_fn(full, net.conv1d_weight, activation="silu")[:, :, -length:].transpose(
        1, 2
      )
    )
    tails.append(full[:, :, -kernel:])
    slices.append((start, start + length, caches[i]))
    start += length
  net.forward_batched_extend(
    torch.zeros(total, 8, device="cuda"), slices, slots if pooled else None
  )
  torch.testing.assert_close(observed[0], torch.cat(expected, dim=1), atol=1e-6, rtol=1e-6)
  actual = (
    conv.index_select(0, slots) if pooled else torch.cat([c.conv_state for c in caches], dim=0)
  )
  torch.testing.assert_close(actual, torch.cat(tails, dim=0), atol=0, rtol=0)
  actual_state = (
    rec.index_select(0, slots) if pooled else torch.cat([c.recurrent_state for c in caches], dim=0)
  )
  torch.testing.assert_close(actual_state, final, atol=0, rtol=0)
  if pooled:
    hole = next(i for i in range(n + 1) if i not in slots.tolist())
    assert torch.all(conv[hole] == 42) and torch.all(rec[hole] == 42), (
      "unselected active slot must remain unchanged"
    )
