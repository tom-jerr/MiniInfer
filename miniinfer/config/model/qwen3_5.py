"""Qwen3.5（hybrid: gated DeltaNet + full attention）文本塔配置。

与 Qwen3 的主要区别:
- 混合层: ``layer_types`` 逐层指定 ``linear_attention`` / ``full_attention``，
  前者是 gated DeltaNet（depthwise causal conv + 递归/分块 delta rule）。
- RMSNorm 是 **zero-centered** 的: ``(1 + w)`` 而不是 ``w``。
- 全注意力使用 partial RoPE（``partial_rotary_factor``）+ 输出 gate。
- HF 的 ``Qwen3_5ForConditionalGeneration`` 把文本塔放在 ``text_config`` 里，
  所以这里的 ``from_pretrained`` / ``from_hf_config`` 都要能处理嵌套结构。
"""

from .base import PretrainedConfig


class Qwen35Config(PretrainedConfig):
  """Qwen3.5 文本塔配置。"""

  model_type = "qwen3_5"

  def __init__(
    self,
    vocab_size=248320,
    hidden_size=1024,
    intermediate_size=3584,
    num_hidden_layers=24,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    layer_types=None,
    linear_num_key_heads=16,
    linear_num_value_heads=16,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    hidden_act="silu",
    max_position_embeddings=262144,
    initializer_range=0.02,
    rms_norm_eps=1e-6,
    rope_theta=10000000.0,
    partial_rotary_factor=0.25,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    attention_bias=False,
    attention_dropout=0.0,
    attn_output_gate=True,
    full_attention_interval=4,
    tie_word_embeddings=False,
    use_cache=True,
    dtype="bfloat16",
    **kwargs,
  ):
    self.vocab_size = vocab_size
    self.hidden_size = hidden_size
    self.intermediate_size = intermediate_size
    self.num_hidden_layers = num_hidden_layers
    self.num_attention_heads = num_attention_heads
    self.num_key_value_heads = (
      num_attention_heads if num_key_value_heads is None else num_key_value_heads
    )
    self.head_dim = head_dim

    self.full_attention_interval = full_attention_interval
    if layer_types is None:
      layer_types = [
        "full_attention" if (i + 1) % full_attention_interval == 0 else "linear_attention"
        for i in range(num_hidden_layers)
      ]
    layer_types = list(layer_types)
    if len(layer_types) != num_hidden_layers:
      raise ValueError(
        f"layer_types 长度 {len(layer_types)} 与 num_hidden_layers {num_hidden_layers} 不一致"
      )
    invalid = set(layer_types) - {"linear_attention", "full_attention"}
    if invalid:
      raise ValueError(f"不支持的 layer_types: {sorted(invalid)}")
    self.layer_types = layer_types

    # DeltaNet（linear attention）超参
    self.linear_num_key_heads = linear_num_key_heads
    self.linear_num_value_heads = linear_num_value_heads
    self.linear_key_head_dim = linear_key_head_dim
    self.linear_value_head_dim = linear_value_head_dim
    self.linear_conv_kernel_dim = linear_conv_kernel_dim
    # 两者相等时 q/k 不需要 repeat_interleave
    if linear_num_value_heads % linear_num_key_heads != 0:
      raise ValueError("linear_num_value_heads 必须是 linear_num_key_heads 的整数倍")

    self.hidden_act = hidden_act
    self.max_position_embeddings = max_position_embeddings
    self.initializer_range = initializer_range
    self.rms_norm_eps = rms_norm_eps
    self.rope_theta = rope_theta
    self.partial_rotary_factor = partial_rotary_factor
    self.mrope_section = list(mrope_section)
    self.mrope_interleaved = mrope_interleaved
    self.attention_bias = attention_bias
    self.attention_dropout = attention_dropout
    self.attn_output_gate = attn_output_gate

    super().__init__(
      tie_word_embeddings=tie_word_embeddings,
      use_cache=use_cache,
      dtype=dtype,
      **kwargs,
    )

  @property
  def num_key_value_groups(self) -> int:
    return self.num_attention_heads // self.num_key_value_heads

  @property
  def full_attention_layer_ids(self) -> list[int]:
    """layer id 列表：只有这些层持有 paged KV（其余是 linear attention）。"""
    return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

  @property
  def rotary_dim(self) -> int:
    """partial RoPE 实际旋转的维度（head_dim 的子集）。"""
    return int(self.head_dim * self.partial_rotary_factor)

  @classmethod
  def from_hf_config(cls, hf_config):
    """从 HF 配置对象创建 Qwen35Config。

    兼容两种输入:
    - ``Qwen3_5Config``（多模态顶层配置，文本参数在 ``text_config`` 里）
    - ``Qwen3_5TextConfig``（纯文本塔配置）
    """
    text_config = getattr(hf_config, "text_config", None)
    is_nested = text_config is not None
    cfg = text_config if is_nested else hf_config

    rope_parameters = getattr(cfg, "rope_parameters", None) or {}
    # HF 把 rope 相关参数收进 rope_parameters，旧版本可能仍是顶层字段
    rope_theta = rope_parameters.get("rope_theta", getattr(cfg, "rope_theta", 10000000.0))
    partial_rotary_factor = rope_parameters.get(
      "partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0)
    )
    mrope_section = rope_parameters.get(
      "mrope_section", getattr(cfg, "mrope_section", [11, 11, 10])
    )

    tie_word_embeddings = getattr(hf_config, "tie_word_embeddings", None)
    if tie_word_embeddings is None:
      tie_word_embeddings = getattr(cfg, "tie_word_embeddings", False)
    if is_nested:
      tie_word_embeddings = getattr(hf_config, "tie_word_embeddings", tie_word_embeddings)

    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    dtype = getattr(cfg, "dtype", None) or getattr(hf_config, "dtype", "float32")

    return cls(
      vocab_size=cfg.vocab_size,
      hidden_size=cfg.hidden_size,
      intermediate_size=cfg.intermediate_size,
      num_hidden_layers=cfg.num_hidden_layers,
      num_attention_heads=cfg.num_attention_heads,
      num_key_value_heads=getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
      head_dim=head_dim,
      layer_types=getattr(cfg, "layer_types", None),
      linear_num_key_heads=getattr(cfg, "linear_num_key_heads", 16),
      linear_num_value_heads=getattr(cfg, "linear_num_value_heads", 16),
      linear_key_head_dim=getattr(cfg, "linear_key_head_dim", 128),
      linear_value_head_dim=getattr(cfg, "linear_value_head_dim", 128),
      linear_conv_kernel_dim=getattr(cfg, "linear_conv_kernel_dim", 4),
      hidden_act=getattr(cfg, "hidden_act", "silu"),
      max_position_embeddings=getattr(cfg, "max_position_embeddings", 262144),
      initializer_range=getattr(cfg, "initializer_range", 0.02),
      rms_norm_eps=getattr(cfg, "rms_norm_eps", 1e-6),
      rope_theta=rope_theta,
      partial_rotary_factor=partial_rotary_factor,
      mrope_section=mrope_section,
      mrope_interleaved=rope_parameters.get("mrope_interleaved", True),
      attention_bias=getattr(cfg, "attention_bias", False),
      attention_dropout=getattr(cfg, "attention_dropout", 0.0),
      attn_output_gate=getattr(cfg, "attn_output_gate", True),
      full_attention_interval=getattr(cfg, "full_attention_interval", 4),
      tie_word_embeddings=tie_word_embeddings,
      use_cache=getattr(cfg, "use_cache", True),
      dtype=(str(dtype).split(".")[-1] if dtype is not None else "float32"),
    )

  @classmethod
  def from_dict(cls, config_dict, **kwargs):
    """支持 HF ``config.json`` 的嵌套 ``text_config`` 结构。"""
    config_dict = dict(config_dict)
    text_config = config_dict.pop("text_config", None)
    if text_config is not None:
      merged = dict(text_config)
      # 顶层字段只补充文本塔缺失的键（如 tie_word_embeddings）
      for key in ("tie_word_embeddings", "dtype", "use_cache"):
        if key in config_dict and key not in merged:
          merged[key] = config_dict[key]
      config_dict = merged
    config_dict.update(kwargs)
    return cls(**config_dict)


__all__ = ["Qwen35Config"]
