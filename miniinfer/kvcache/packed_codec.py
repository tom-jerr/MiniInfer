"""Packed bit-stream codec for hybrid recurrent-state snapshots.

Ported from the standalone C1 sandbox (`experiments/quantization/qz/codecs.py`)
after it was validated there; `tests/unittests/test_packed_codec.py` asserts the
two implementations produce identical bytes for identical inputs, so a drift
between experiment and engine cannot go unnoticed.

Two properties matter for the engine:

1. The code plane is a real bitstream (`ceil(n * bits / 8)` bytes), not a uint8
   container: a 6-bit snapshot must not be reported as 8-bit storage.
2. The transform (if any) is orthogonal and exactly invertible, and the inverse
   runs **before** the model's norm/gate/out_proj (a rotation may not commute
   with per-channel gains).
"""

from __future__ import annotations

import torch

_CODE_BITS = (2, 3, 4, 6, 8)


def qmax_affine(bits: int) -> int:
    return (1 << bits) - 1


def qmax_sym(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def bytes_for_codes(n_elements: int, bits: int) -> int:
    if bits not in _CODE_BITS:
        raise ValueError(f"unsupported bit width {bits}")
    return (int(n_elements) * bits + 7) // 8


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned codes (< 2**bits) into a bitstream along the flattened order."""
    if bits not in _CODE_BITS:
        raise ValueError(f"unsupported bit width {bits}")
    flat = codes.reshape(-1).to(torch.int64)
    if flat.numel() and (flat.min() < 0 or flat.max() > qmax_affine(bits)):
        raise ValueError("codes out of range for the requested bit width")
    if bits == 8:
        return flat.to(torch.uint8).contiguous()
    if bits == 4:
        if flat.numel() & 1:
            flat = torch.nn.functional.pad(flat, (0, 1))
        pair = flat.reshape(-1, 2)
        return (pair[:, 0] | (pair[:, 1] << 4)).to(torch.uint8)
    if bits == 6:
        original_n = flat.numel()
        pad = (-flat.numel()) % 4
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        quad = flat.reshape(-1, 4)
        word = quad[:, 0] | (quad[:, 1] << 6) | (quad[:, 2] << 12) | (quad[:, 3] << 18)
        return torch.stack((word, word >> 8, word >> 16), dim=1).reshape(-1).to(torch.uint8)[
          :bytes_for_codes(original_n, bits)
        ]
    n = flat.numel()
    # Allocate on the *input's* device: a CPU accumulator with CUDA indices would
    # raise "found at least two devices" (the first packed snapshot did exactly that).
    acc = torch.zeros(bytes_for_codes(n, bits), dtype=torch.int32, device=codes.device)
    bit_pos = torch.arange(n, dtype=torch.int64, device=codes.device) * bits
    for b in range(bits):
        pos = bit_pos + b
        acc.index_add_(0, pos >> 3, ((flat >> b) & 1).to(torch.int32) << (pos & 7).to(torch.int32))
    return acc.to(torch.uint8)


def unpack_codes(packed: torch.Tensor, bits: int, n_elements: int, *, shape=None) -> torch.Tensor:
    if bits not in _CODE_BITS:
        raise ValueError(f"unsupported bit width {bits}")
    if bits == 8:
        out = packed.reshape(-1).to(torch.int64)[:n_elements]
    elif bits == 4:
        src = packed.reshape(-1).to(torch.int64)
        out = torch.stack((src & 0xF, src >> 4), dim=1).reshape(-1)[:n_elements]
    elif bits == 6:
        src = packed.reshape(-1).to(torch.int64)
        pad = (-src.numel()) % 3
        if pad:
            src = torch.nn.functional.pad(src, (0, pad))
        tri = src.reshape(-1, 3)
        word = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
        out = torch.stack(
          (word & 0x3F, (word >> 6) & 0x3F, (word >> 12) & 0x3F, (word >> 18) & 0x3F),
          dim=1,
        ).reshape(-1)[:n_elements]
    else:
        src = packed.to(torch.int64)
        out = torch.zeros(n_elements, dtype=torch.int64, device=packed.device)
        bit_pos = torch.arange(n_elements, dtype=torch.int64, device=packed.device) * bits
        for b in range(bits):
            pos = bit_pos + b
            out |= ((src[pos >> 3] >> (pos & 7)) & 1) << b
    return out.reshape(shape) if shape is not None else out


def hadamard(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (n must be a power of two)."""
    if n & (n - 1):
        raise ValueError("Hadamard requires a power of two")
    h = torch.ones(1, 1, device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (n ** 0.5)


def resolve_transform(name: str) -> str:
    value = str(name or "none").strip().lower()
    if value not in ("none", "hadamard"):
        raise ValueError(f"unsupported state transform {name!r} (none|hadamard)")
    return value


def encode_rows(rows: torch.Tensor, bits: int, *, group: int = 128, symmetric: bool = True,
                scale_dtype: torch.dtype = torch.float32, amax_scale: float = 1.0):
    """Quantize `[R, C]` rows (grouped along C) and return (packed_bytes, scale, cols_padded).

    Symmetric (scale-only) by default: the sandbox measured that the state's
    per-group range is what matters, and a zero-point doubles the metadata.
    """
    if rows.dim() != 2:
        raise ValueError("encode_rows expects [rows, cols]")
    if isinstance(amax_scale, torch.Tensor):
        if bool((amax_scale <= 0).any()):
            raise ValueError("amax_scale must be positive")
    elif amax_scale <= 0:
        raise ValueError("amax_scale must be positive")
    r, c = rows.shape
    pad = (-c) % group
    xp = torch.nn.functional.pad(rows, (0, pad)) if pad else rows
    cols = c + pad
    xg = xp.reshape(r, cols // group, group).to(torch.float32)
    if symmetric:
        multiplier = (
          amax_scale.to(device=xg.device, dtype=torch.float32)
          if isinstance(amax_scale, torch.Tensor)
          else float(amax_scale)
        )
        amax = (xg.abs().amax(dim=-1, keepdim=True) * multiplier).clamp_min(1e-8)
        scale = amax / qmax_sym(bits)
        codes = (xg / scale).round().clamp(-qmax_sym(bits) - 1, qmax_sym(bits)) + (1 << (bits - 1))
    else:
        lo = xg.amin(dim=-1, keepdim=True)
        hi = xg.amax(dim=-1, keepdim=True)
        span = (hi - lo).clamp_min(1e-8)
        scale = span / qmax_affine(bits)
        zero = lo
        codes = ((xg - zero) / scale).round().clamp(0, qmax_affine(bits))
    codes = codes.reshape(r, cols).to(torch.int64)
    packed_rows = pack_codes(codes.reshape(-1), bits)
    # keep the bitstream per row so a row can be replaced independently
    per_row = bytes_for_codes(cols, bits)
    return packed_rows.reshape(r, per_row), scale.squeeze(-1).to(scale_dtype), cols


def decode_rows(packed: torch.Tensor, scale: torch.Tensor, bits: int, cols: int, out_cols: int, *,
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of `encode_rows` (returns `[R, out_cols]`)."""
    r, _per_row = packed.shape
    n = r * cols
    codes = unpack_codes(packed.reshape(-1), bits, n).reshape(r, cols).to(torch.float32)
    codes = codes - (1 << (bits - 1))  # offset binary
    n_groups = scale.shape[-1]
    grouped = codes.reshape(r, n_groups, cols // n_groups)
    out = grouped * scale.to(torch.float32).unsqueeze(-1)
    return out.reshape(r, cols)[:, :out_cols].to(dtype)


def state_bytes(n_layers: int, heads: int, key_dim: int, value_dim: int, *, bits: int,
                group: int = 128, scale_dtype_bytes: int = 4, transform: str = "none") -> dict:
    """Real bytes of the packed recurrent plane (conv is counted by the caller)."""
    rows = heads * key_dim
    cols = value_dim
    cols_padded = cols + ((-cols) % group)
    code_bytes = n_layers * rows * bytes_for_codes(cols_padded, bits)
    groups = n_layers * rows * (cols_padded // group)
    meta_bytes = groups * scale_dtype_bytes
    total = code_bytes + meta_bytes
    elements = n_layers * rows * cols
    return {
        "code_bytes": code_bytes, "meta_bytes": meta_bytes, "payload_bytes": total,
        "elements": elements, "b_eff_payload": 8 * total / elements,
        "transform": transform,
    }


__all__ = ["bytes_for_codes", "decode_rows", "encode_rows", "hadamard", "pack_codes",
           "qmax_affine", "qmax_sym", "resolve_transform", "state_bytes", "unpack_codes"]
