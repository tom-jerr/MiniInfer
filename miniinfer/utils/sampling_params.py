import math
import struct
from dataclasses import dataclass
from numbers import Integral, Real


def _uint(value, bits, name):
  if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 1 << bits:
    raise ValueError(f"{name} must be an unsigned {bits}-bit integer")
  return int(value)


def _float32(value, name):
  if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
    raise ValueError(f"{name} must be a finite number representable as float32")
  try:
    converted = struct.unpack("f", struct.pack("f", float(value)))[0]
  except OverflowError:
    raise ValueError(f"{name} must be representable as float32") from None
  if not math.isfinite(converted) or (value != 0 and converted == 0):
    raise ValueError(f"{name} must be representable as float32")
  return float(value)


@dataclass
class SamplingParams:
  temperature: float = 1.0
  max_tokens: int = 1
  ignore_eos: bool = False
  # Sampling controls. Set `temperature=0` for greedy decoding.
  top_k: int = 0  # 0 disables top-k
  top_p: float = 1.0  # 1.0 disables top-p
  seed: int | None = None  # independent per-request RNG; None chooses a fresh seed

  def __post_init__(self):
    self.temperature = _float32(self.temperature, "temperature")
    if self.temperature < 0:
      raise ValueError("temperature must be >= 0")
    self.max_tokens = _uint(self.max_tokens, 32, "max_tokens")
    if self.top_k is None:
      self.top_k = 0
    if (
      isinstance(self.top_k, bool)
      or not isinstance(self.top_k, Integral)
      or not 0 <= self.top_k < 1 << 63
    ):
      raise ValueError("top_k must be a nonnegative signed 64-bit integer")
    self.top_k = int(self.top_k)
    self.top_p = _float32(self.top_p, "top_p")
    if not (0.0 < self.top_p <= 1.0):
      raise ValueError("top_p must be in (0, 1]")
    if self.seed is not None:
      self.seed = _uint(self.seed, 64, "seed")
