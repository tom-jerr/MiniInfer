import pytest
import torch

from miniinfer.layers.attention import (
  causal_mask,
  get_attention,
)

from ..utils import *


def grouped_attention_helper(
  device: torch.device,
  dtype: torch.dtype,
  batch_dimension: int,
  scale: float | None,
  is_causal_mask: bool,
):
  H_q = 18
  H = 6
  L = 3
  D = 5
  S = 7
  BATCH = 10
  BATCH_2 = 2

  if batch_dimension == 0:
    q_shape = (H_q, L, D)
    kv_shape = (H, S, D)
    mask_shape = (H_q, L, S)
  elif batch_dimension == 1:
    q_shape = (BATCH, H_q, L, D)
    kv_shape = (BATCH, H, S, D)
    mask_shape = (BATCH, H_q, L, S)
  elif batch_dimension == 2:
    q_shape = (BATCH_2, BATCH, H_q, L, D)
    kv_shape = (BATCH_2, BATCH, H, S, D)
    mask_shape = (BATCH_2, BATCH, H_q, L, S)

  for _ in range(100):
    query = torch.rand(q_shape, dtype=dtype, device=device)
    key = torch.rand(kv_shape, dtype=dtype, device=device)
    value = torch.rand(kv_shape, dtype=dtype, device=device)
    mask = torch.rand(mask_shape, dtype=dtype, device=device)

    # PyTorch's scaled_dot_product_attention expects shape: (batch, num_heads, seq_len, head_dim)
    # Need to reshape and transpose appropriately
    query_reshaped = query.reshape(-1, H_q, L, D)
    key_reshaped = key.reshape(-1, H, S, D)
    value_reshaped = value.reshape(-1, H, S, D)
    mask_reshaped = mask.reshape(-1, H_q, L, S) if not is_causal_mask else None

    scale_factor = scale if scale is not None else (1.0 / (D**0.5))

    # Convert mask to attention mask format (additive mask with -inf for masked positions)
    if not is_causal_mask:
      attn_mask = mask_reshaped
    else:
      attn_mask = None

    reference_output = get_attention("ref")(
      query_reshaped,
      key_reshaped,
      value_reshaped,
      enable_gqa=True,
      attn_mask=attn_mask,
      scale=scale_factor,
      is_causal=is_causal_mask,
    )

    # Reshape reference output back to original shape
    reference_output = reference_output.reshape(query.shape)

    user_output = get_attention("gqa")(
      query,
      key,
      value,
      scale=scale,
      mask=mask if not is_causal_mask else "causal",
    )

    assert_allclose(user_output, reference_output, precision=dtype)


@pytest.mark.parametrize("device", DEVICES, ids=DEVICES_IDS)
@pytest.mark.parametrize("dtype", PRECISIONS, ids=PRECISION_IDS)
@pytest.mark.parametrize("batch_dimension", [0, 1, 2], ids=["batch_0", "batch_1", "batch_2"])
@pytest.mark.parametrize("scale", [None, 0.8])
def test_task_1_grouped_attention(
  device: str, dtype: torch.dtype, batch_dimension: int, scale: float | None
):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA not available")

  dev = torch.device(device)
  grouped_attention_helper(dev, dtype, batch_dimension, scale, False)


@pytest.mark.parametrize("device", DEVICES, ids=DEVICES_IDS)
def test_task_2_mask_only_same_dim(device: str):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA not available")

  dev = torch.device(device)
  L = 3
  S = 3
  user_output = causal_mask(L, S, torch.float32, device=dev)

  expected = torch.tensor(
    [
      [0, -float("inf"), -float("inf")],
      [0, 0, -float("inf")],
      [0, 0, 0],
    ],
    dtype=torch.float32,
    device=dev,
  )

  assert_allclose(user_output, expected, precision=torch.float32)


@pytest.mark.parametrize("device", DEVICES, ids=DEVICES_IDS)
def test_task_2_mask_only_different_dim(device: str):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA not available")

  dev = torch.device(device)
  L = 3
  S = 5
  user_output = causal_mask(L, S, torch.float32, device=dev)

  expected = torch.tensor(
    [
      [0, 0, 0, -float("inf"), -float("inf")],
      [0, 0, 0, 0, -float("inf")],
      [0, 0, 0, 0, 0],
    ],
    dtype=torch.float32,
    device=dev,
  )

  assert_allclose(user_output, expected, precision=torch.float32)


@pytest.mark.parametrize("device", DEVICES, ids=DEVICES_IDS)
@pytest.mark.parametrize("dtype", PRECISIONS, ids=PRECISION_IDS)
@pytest.mark.parametrize("batch_dimension", [0, 1, 2], ids=["batch_0", "batch_1", "batch_2"])
@pytest.mark.parametrize("scale", [None, 0.8])
def test_task_2_grouped_attention_causal_mask(
  device: str, dtype: torch.dtype, batch_dimension: int, scale: float | None
):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA not available")

  dev = torch.device(device)
  grouped_attention_helper(dev, dtype, batch_dimension, scale, True)
