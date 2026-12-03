"""
LLMEngine - C++20 控制面与 Python/CUDA 数据面的统一接口

单一运行模式：单进程，C++20 控制面（csrc/scheduler -> miniinfer_scheduler）负责调度与缓存账本，
Python/CUDA 数据面负责模型执行。

Usage:
    engine = LLMEngine(model="...")
    outputs = engine.generate(prompts, sampling_params)
"""

import atexit
import gc
import os
import queue
import threading
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from miniinfer.config.engine.capabilities import (
  environment_flag,
  resolve_execution,
  validate_engine_options,
  validate_runtime,
)
from miniinfer.config.engine.config import EngineConfig, resolve_kv_cache_dtype
from miniinfer.kvcache.kv_cache_manager import KVCacheManager
from miniinfer.kvcache.prefetch import PrefetchCostModel
from miniinfer.layers.linear import clear_quant_weight_cache
from miniinfer.scheduler.scheduler_batch import (
  ForwardBatch,
  Req,
)
from miniinfer.utils import get_logger
from miniinfer.utils.memory_utils import calc_max_total_tokens
from miniinfer.utils.profiler_utils import profile_methods, stage

from ..utils.request_validation import validate_request
from ..utils.sampling_params import SamplingParams
from .detokenizer import IncrementalDecoder
from .incremental_batch_tokenizer import IncrementalBatchTokenizer
from .model_runner import ModelRunner

logger = get_logger(__name__)


@dataclass
class RequestOutput:
  """单个请求的输出结果"""

  request_id: int
  delta_text: str
  full_text: str
  token_id: Optional[int]
  output_token_ids: List[int]
  finished: bool
  finish_reason: Optional[str] = None


@dataclass
class StepOutput:
  """单步推理的输出"""

  outputs: List[RequestOutput]
  num_prefill_tokens: int = 0
  num_decode_tokens: int = 0
  # When this step runs a prefill/extend batch, expose per-request cache stats.
  prefill_prefix_lens: Dict[int, int] = field(default_factory=dict)
  #: Requests whose prefill row this step started a *new* incarnation (a fresh
  #: admission, i.e. `state_action != CONTINUE`). A retracted request re-enters
  #: this way, which is how a caller can tell "chunk of one prefill" from
  #: "computed twice because of a retract" without guessing.
  prefill_cold_ids: frozenset = frozenset()
  prefill_extend_lens: Dict[int, int] = field(default_factory=dict)
  # `prefill_prefix_lens` carries the joint reusable boundary. Rust packets do
  # not expose the raw page-only hybrid match, so production leaves
  # `prefill_page_hit_lens` empty rather than inventing a component hit.
  prefill_state_hit_lens: Dict[int, int] = field(default_factory=dict)
  prefill_page_hit_lens: Dict[int, int] = field(default_factory=dict)

  @property
  def has_output(self) -> bool:
    return len(self.outputs) > 0


@profile_methods("LLMEngine")
class LLMEngine:
  """
  LLM 推理引擎

  单进程：Rust 控制面 + Python/CUDA 数据面。
  """

  def __init__(
    self,
    model: str,
    **kwargs,
  ):
    """
    初始化 LLM Engine

    Args:
        model: 模型路径或 HuggingFace model id
        **kwargs: 其他配置参数
    """
    # 提取出 EngineConfig 类真正定义了的参数；未知选项直接拒绝，不静默忽略。
    config_fields = {field.name for field in fields(EngineConfig)}
    validate_engine_options(kwargs, config_fields)
    config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
    self.config = EngineConfig(model, **config_kwargs)

    # Prompt formatting (chat template) config.
    # - True: always use tokenizer.apply_chat_template when available
    # - False: never use chat template (raw text completion)
    # - "auto": enable for likely chat/instruct models
    self.use_chat_template = kwargs.get("use_chat_template", "auto")
    self.system_prompt = kwargs.get("system_prompt", "You are a helpful assistant.")
    self.debug = bool(kwargs.get("debug", True))
    # Optional callback to generate per-batch vocab masks for grammar-constrained sampling.
    # Signature: fn(forward_batch: ForwardBatch) -> Optional[torch.Tensor]
    self.vocab_mask_fn = kwargs.get("vocab_mask_fn", None)
    self._maintenance_policy = kwargs.get("maintenance_policy")
    self._physical_pages = kwargs.get("physical_pages")
    policy_file = os.environ.get("MINIINFER_MAINTENANCE_POLICY")
    if self._maintenance_policy is None and policy_file:
      import json

      with open(policy_file) as file:
        self._maintenance_policy = json.load(file)

    self._started = False
    # 流式模式下每步 detokenize 产出 delta_text；非流式（generate）跳过每步 detok
    # （避免 O(seq_len) × num_steps 的开销，长序列下占 CPU ~60%），改为结束时对
    # 每个请求 decode 一次全量 token。
    self._streaming = False

    # 能力门禁：未实现/不兼容的组合在加载权重前拒绝（host/flash checkpoint、
    # KV offload、TP>1、未知架构、内核几何等），并记录本次请求的执行能力。
    self.capability = resolve_execution(
      self.config,
      resolve_kv_cache_dtype(getattr(self.config, "kv_cache_dtype", "auto"), self.config.dtype),
      options=kwargs,
      environment=os.environ,
    )
    # Validate the C++20 control-plane extension before loading model weights.
    from .cpp_control_plane import load_native  # noqa: F401

    load_native()
    self.execution_backend = "cpp"
    self._init_single_process_mode()
    self._req_by_id: Dict[int, Req] = {}

    atexit.register(self.stop)

  # ======================== private helper function ========================

  # ======== prompt encoding (compat) ========
  def _encode_prompt(self, prompt: str) -> List[int]:
    """
    Encode a user prompt into token ids.

    Kept for backward-compat/tests; production code uses `self.prompt_tokenizer`.
    """
    prompt_tokenizer = getattr(self, "prompt_tokenizer", None)
    if prompt_tokenizer is None:
      prompt_tokenizer = IncrementalBatchTokenizer(
        self.tokenizer,
        use_chat_template=self.use_chat_template,
        model_name=str(getattr(self.config, "model", "")),
        system_prompt=self.system_prompt,
      )
    with stage("stage::Tokenizer.encode_one"):
      return prompt_tokenizer.encode_one(prompt)

  # ======== hybrid 模型（Qwen3.5 等）的状态池 ========
  def _hybrid_model(self):
    """自管 hybrid 状态的模型（Qwen3.5），非 hybrid 返回 None。"""
    model = getattr(self.model_runner, "model", None)
    return model if hasattr(model, "hybrid_state_spec") else None

  def _kv_num_layers(self) -> int:
    """paged KV 实际占用的层数：hybrid 模型只有 full-attention 层占 KV。"""
    model = self._hybrid_model()
    kv_layers = getattr(model, "kv_num_layers", None) if model is not None else None
    return int(kv_layers) if kv_layers else self.config.text_hf_config.num_hidden_layers

  @staticmethod
  def plan_state_slots(config, spec, *, available_bytes: int | None = None) -> int:
    """状态槽数：**按并发推导**，再用字节上限与环境变量收敛（对齐 SGLang 口径）。

    SGLang 的 `max_mamba_cache_size` 是 ``ratio × max_running_requests``（基数 3：
    一个请求的工作态 + 最多 2 份留给前缀复用的快照），并受字节预算约束。这里同构：

    - ``MINIINFER_HYBRID_STATE_SLOTS`` 显式指定时以它为准（调试/压测用）；
    - 否则 ``ratio × max_num_seqs``，``ratio = MINIINFER_HYBRID_STATE_SLOT_RATIO``（默认 3）；
    - 上限：``MINIINFER_HYBRID_STATE_MAX_MB``，未设时取可用显存的 25%（给出
      ``available_bytes`` 时）——避免高并发下状态池把 KV 预算吃光。
    """
    slot_bytes = int(spec.bytes_per_snapshot())
    explicit = os.environ.get("MINIINFER_HYBRID_STATE_SLOTS")
    if explicit:
      wanted = max(int(explicit), 1)
    else:
      ratio_env = os.environ.get("MINIINFER_HYBRID_STATE_SLOT_RATIO")
      if ratio_env:
        ratio = max(int(ratio_env), 1)
      else:
        # Measured on the tool group (32 sessions x 4 turns): whether a host
        # checkpoint can be restored is decided by `handles + holds < slots`
        # (`state_restore_slot_available`), with `handles` up to
        # `snapshot_keep x live sessions` and `holds` up to `max_num_seqs`. The old
        # 3x ratio (18 slots at 6 sequences) sat exactly on that bound and forfeited
        # about half the restores: turn-3 hits 49k, vs 69k with `keep + 2` (24) and
        # 73k with 48 slots. `snapshot_keep + 2` is the first size with slack.
        snapshot_keep = max(int(os.environ.get("MINIINFER_HYBRID_SNAPSHOT_KEEP", "2") or 2), 1)
        ratio = snapshot_keep + 2
      wanted = max(ratio * max(int(getattr(config, "max_num_seqs", 1) or 1), 1), 1)
    cap_mb = float(os.environ.get("MINIINFER_HYBRID_STATE_MAX_MB", "0") or 0)
    budget = (
      int(cap_mb * 1024 * 1024)
      if cap_mb > 0
      else (int(available_bytes * 0.25) if available_bytes else 0)
    )
    if budget > 0 and slot_bytes > 0:
      wanted = min(wanted, max(budget // slot_bytes, 1))
    return max(wanted, 1)

  def _init_hybrid_state_pool(self):
    """建状态快照池并注入模型；非 hybrid 模型返回 None。

    槽位数按并发推导（`plan_state_slots`：``ratio × max_num_seqs``，默认 ratio=3），
    可用 ``MINIINFER_HYBRID_STATE_SLOTS`` 显式覆盖。每个槽位存全部 linear 层在某个页边界
    的状态，只有被 radix 节点引用的槽位不会被 LRU 驱逐。
    """
    model = self._hybrid_model()
    if model is None:
      return None
    import os

    from miniinfer.kvcache import StatePool

    spec = model.hybrid_state_spec()
    from miniinfer.utils.memory_utils import get_available_gpu_memory

    slots = self.plan_state_slots(
      self.config,
      spec,
      available_bytes=int(
        get_available_gpu_memory(gpu_memory_utilization=self.config.gpu_memory_utilization)
      ),
    )
    # 默认开启：统一池（KV 与 GDN 状态共用一条缓冲、联合预算 + 运行时让位）已与独立池
    # 性能持平、正确性对齐（见 docs/统一池_前缀复用NaN_定位与修复.md，e2e 6/6）。
    # 需要退回两个独立池时显式置 0。
    unified = os.environ.get("MINIINFER_UNIFIED_POOL", "1").strip().lower() in (
      "1",
      "true",
      "on",
      "yes",
    )
    pool = None
    if unified:
      pool = self._init_unified_hybrid_pool(model, spec, slots)
    if pool is None:
      pool = StatePool(spec, num_slots=slots, device="cuda")
    model.attach_engine_cache(pool, self.config.page_size)
    # P0.5c：槽位预算才是复用率的开关之一。压到并发以下时池必然饱和，
    # 前缀复用会退化成「退到更浅的边界重算」（τ-bench 实测 state hit 0.108 vs 0.218）。
    max_seqs = int(getattr(self.config, "max_num_seqs", 0) or 0)
    if max_seqs and int(slots) < max_seqs:
      logger.warning(
        "Hybrid state pool 只有 %d 槽 < 并发上限 %d：状态池必然饱和，前缀复用会退化 —— "
        "见 docs/KV外置_tier_manager_方案与执行计划.md §6（可用 MINIINFER_HYBRID_STATE_SLOTS 覆盖）",
        slots,
        max_seqs,
      )
    logger.info(
      "Hybrid state pool: %d slots x %.1f MB = %.2f GB (recurrent=%s%s, conv=%s)",
      slots,
      spec.bytes_per_snapshot() / (1024**2),
      slots * spec.bytes_per_snapshot() / (1024**3),
      spec.recurrent_dtype,
      "" if spec.recurrent_store == "none" else f"->{spec.recurrent_store}",
      spec.conv_dtype,
    )
    return pool

  @staticmethod
  def _build_unified_state_views(buffer, spec, *, state_slots: int, want_scale: bool):
    """切出统一池右端的每槽状态视图（槽自右向左锚定：slot 0 在最右端）。

    `within` 是**相对该槽起点**的偏移。槽地址 = total - (slot+1)*slot_bytes，与"当前用了
    多少个槽"无关：在边界侧回收槽时其余槽不搬家、视图不用重切、CUDA Graph 地址不失效。
    """

    def itemsize(dtype):
      return torch.tensor([], dtype=dtype).element_size()

    rec_dtype, conv_dtype = spec.recurrent_dtype, spec.conv_dtype
    rec_itemsize, conv_itemsize = itemsize(rec_dtype), itemsize(conv_dtype)
    scale_itemsize = itemsize(rec_dtype)
    rec_elems = spec.num_value_heads * spec.key_head_dim * spec.value_head_dim
    scale_elems = spec.num_value_heads * spec.key_head_dim
    conv_elems = spec.conv_dim * spec.conv_kernel
    views = {"recurrent": [], "conv": [], "recurrent_scale": [] if want_scale else None}

    def cut(slot: int, offset: int, nbytes: int, dtype, shape, bucket: str):
      tensor = buffer.state_slot_view(slot, offset, nbytes, dtype=dtype, shape=shape)
      if bucket != "recurrent_scale" or views["recurrent_scale"] is not None:
        views[bucket].append(tensor)

    slot_bytes = 0
    for slot in range(state_slots):
      # `off` is the offset **inside one slot**: the loop below must start from
      # zero for every slot, otherwise slot `s`'s views land at `total - slot_bytes
      # + off` and alias slot 0's bytes (all slots would share one state).
      off = 0
      for _layer in range(spec.num_layers):
        cut(
          slot,
          off,
          rec_elems * rec_itemsize,
          rec_dtype,
          (spec.num_value_heads, spec.key_head_dim, spec.value_head_dim),
          "recurrent",
        )
        off += rec_elems * rec_itemsize
        if want_scale:
          cut(
            slot,
            off,
            scale_elems * scale_itemsize,
            rec_dtype,
            (spec.num_value_heads, spec.key_head_dim, 1),
            "recurrent_scale",
          )
          off += scale_elems * scale_itemsize
        cut(
          slot,
          off,
          conv_elems * conv_itemsize,
          conv_dtype,
          (spec.conv_dim, spec.conv_kernel),
          "conv",
        )
        off += conv_elems * conv_itemsize
      slot_bytes = off
    return views, slot_bytes

  def _unified_capacity_at(self, boundary: int) -> int:
    """Usable tokens inside complete physical pages, excluding page zero."""
    page = self.kv_cache_mgr.page_size if hasattr(self, "kv_cache_mgr") else self.config.page_size
    bpt = self._unified_bytes_per_token
    return max(min((boundary // (bpt * page) - 1) * page, self._unified_kv_span_tokens), 0)

  def _unified_reclaim_kv(self, need_tokens: int) -> int:
    """Release unreferenced boundary slots; count complete pages only."""
    pool, state = self._unified_pool, self._unified_state_pool
    if pool is None or state is None or not pool.compact_kv or need_tokens <= 0:
      return 0
    old = self._unified_kv_tokens
    slot_tokens = self._unified_slot_bytes // self._unified_bytes_per_token
    page = self.kv_cache_mgr.page_size
    if slot_tokens < page:
      return 0
    want = min(max(1, (need_tokens + slot_tokens - 1) // slot_tokens), state.num_slots - 1)
    if self._unified_capacity_at(pool.state_start + want * self._unified_slot_bytes) <= old:
      return 0
    freed = state.reclaim_tail_slots(want)
    if not freed:
      return 0
    pool.release_state_slots(freed)
    capacity = self._unified_capacity_at(pool.state_start)
    tokens = capacity - old
    self._unified_kv_tokens = self.max_total_tokens = capacity
    self.kv_cache_mgr.size = capacity
    return tokens

  def _unified_slot_pages(self) -> int:
    """Exact frontier reduction required to restore one state slot."""
    pool, state = self._unified_pool, self._unified_state_pool
    if pool is None or state is None or state.num_slots >= state.capacity_slots:
      return 0
    future = self._unified_capacity_at(pool.state_start - self._unified_slot_bytes)
    return (self._unified_kv_tokens - future) // self.kv_cache_mgr.page_size

  def _unified_lend_to_state(self, pages: int) -> int:
    """Commit one restored slot after Rust drains and shrinks its frontier."""
    pool, state = self._unified_pool, self._unified_state_pool
    required = self._unified_slot_pages()
    if pool is None or state is None or required <= 0 or pages != required:
      return 0
    gained = state.restore_tail_slots(1)
    if not gained:
      return 0
    if pool.restore_state_slots(gained) != gained:
      state.reclaim_tail_slots(gained)
      raise RuntimeError("unified state and byte geometry disagree")
    capacity = self._unified_capacity_at(pool.state_start)
    self._unified_kv_tokens = self.max_total_tokens = capacity
    self.kv_cache_mgr.size = capacity
    return gained

  def _unified_yieldable_tokens(self) -> int:
    """还能从状态侧让出多少 KV token（准入用；无副作用，真正让位发生在缺页时）。

    只算**边界侧空闲槽**（下标最大、地址最低的那一端），并按页取整：与
    `_unified_reclaim_kv` 的换算口径一致，避免"账面有、分配器发不出"。
    """
    pool = self._unified_pool
    state_pool = getattr(self, "_unified_state_pool", None)
    slot_bytes = int(getattr(self, "_unified_slot_bytes", 0))
    bpt = int(getattr(self, "_unified_bytes_per_token", 0))
    if pool is None or state_pool is None or slot_bytes <= 0 or bpt <= 0:
      return 0
    if not getattr(pool, "compact_kv", False):
      return 0
    page = int(getattr(getattr(self, "kv_cache_mgr", None), "page_size", 1) or 1)
    per_slot = slot_bytes // bpt
    if per_slot < page:
      return 0
    room = int(getattr(self, "_unified_kv_span_tokens", 0)) - int(
      getattr(self, "_unified_kv_tokens", 0)
    )
    if room <= 0:
      return 0
    live = state_pool.live_slots()
    free_boundary = 0
    while (
      state_pool.num_slots - 1 - free_boundary >= 1
      and (state_pool.num_slots - 1 - free_boundary) not in live
    ):
      free_boundary += 1
    return (
      self._unified_capacity_at(pool.state_start + free_boundary * slot_bytes)
      - self._unified_kv_tokens
    )

  def _init_unified_hybrid_pool(self, model, spec, slots: int):
    """统一池：一条 `uint8` 缓冲区同时承载 Full KV 与 GDN 状态（SGLang UnifiedKVPool 口径）。

    预算一份、两端分配：先满足 KV 下限，再把状态槽给到想要的个数，其余字节全给 KV。
    好处是「状态槽多占一段、KV 就少一段」不再是两个各自拍脑袋的预算（见
    `miniinfer/kvcache/unified_pool.py`）。任一环节失败都返回 None，回落成两个独立池
    ——这条路径是容量优化，正确性不依赖它。
    """
    import os

    from miniinfer.config.engine.config import resolve_kv_cache_dtype
    from miniinfer.kvcache.state_pool import StatePool
    from miniinfer.kvcache.unified_pool import UnifiedMemoryPool, plan_unified_split
    from miniinfer.utils.memory_utils import (
      get_available_gpu_memory,
      get_kv_cache_bytes_per_token,
    )

    try:
      config = self.config
      available = int(
        get_available_gpu_memory(gpu_memory_utilization=config.gpu_memory_utilization)
      )
      if available <= 0:
        return None
      bytes_per_token = int(get_kv_cache_bytes_per_token(config, layers=self._kv_num_layers()))
      slot_bytes = int(spec.bytes_per_snapshot())
      # 与独立池同口径的留白：`calc_max_total_tokens` 用 reserved_ratio=0.20 给激活/GEMM
      # workspace/attention 临时缓冲留余量。统一池若把 available 吃干，这些临时缓冲只能
      # 现申请（大块 conv-join cat、int8 GEMM 输出），实测 conv-join 的 cat 有效带宽从
      # 56 GB/s 掉到 1.7 GB/s、W8A8 慢 8.8×（见 docs §8.4）——原来独立池"没有这个问题"
      # 只是因为那 20% 余量刚好够，不是统一池本身的性质。
      reserve = max(
        min(float(os.environ.get("MINIINFER_UNIFIED_RESERVED_RATIO", "0.20")), 0.9), 0.0
      )
      available = int(available * (1.0 - reserve))
      # 缓冲区尺寸必须对齐：状态区起点是 `total - state_bytes`，total 不对齐会让 fp32
      # 状态视图的 storage_offset 不是 4 的倍数（torch 直接报 storage_offset must be
      # divisible by 4），整个统一池会静默初始化失败。按 4096 向下取整，顺带保证行首 16B 对齐。
      available -= available % 4096
      kv_min_mb = float(os.environ.get("MINIINFER_UNIFIED_KV_MIN_MB", "512"))
      # 预算连「最小 KV + 至少一个状态槽」都不够时**不要**动手：统一池会一次性吃掉
      # 整段 available，小预算/多进程共卡时（0.4 util + 别的任务占着显存）会让紧随其后的
      # 回退估算（按 mem_get_info）算出 0，引擎直接起不来。
      min_need = int(kv_min_mb * 1024 * 1024) + slot_bytes * 1
      if available < min_need:
        logger.info(
          "UnifiedKVPool: 预算 %.2fGB(留白 %.0f%%) < 最小需求 %.2fGB(kv_min %.2fGB + 1 槽)，跳过统一池",
          available / 1024**3,
          reserve * 100,
          min_need / 1024**3,
          kv_min_mb / 1024,
        )
        return None
      kv_bytes, state_bytes = plan_unified_split(
        available,
        kv_bytes_min=int(kv_min_mb * 1024 * 1024),
        state_slot_bytes=slot_bytes,
        state_slots_wanted=slots,
      )
      state_slots = max(state_bytes // slot_bytes, 1)
      kv_dtype = resolve_kv_cache_dtype(getattr(config, "kv_cache_dtype", "auto"), config.dtype)
      if kv_dtype == torch.int8:
        # int8 KV 还要一张 fp32 的 per-(slot, head) scale 平面，统一池的 KV 视图没有它；
        # 回落两个独立池（KV 独立分配 + 独立的状态槽池）。
        logger.info("int8 KV 暂不支持统一池（缺 scale 平面）；回落独立的 KV / 状态池")
        self._unified_kv_tokens = 0
        return None
      text = config.text_hf_config
      heads = int(text.num_key_value_heads)
      head_dim = int(getattr(text, "head_dim", text.hidden_size // text.num_attention_heads))
      kv_layers = int(self._kv_num_layers())
      page = int(config.page_size)
      per_row_bytes = heads * head_dim * torch.tensor([], dtype=kv_dtype).element_size()
      page_major = (
        os.environ.get("MINIINFER_KV_LAYOUT", "page_major").strip().lower() == "page_major"
        and kv_dtype.itemsize == 2  # 量化 KV 的 store 未做 stride 化，退回层主序
      )
      # KV 视图跨度：
      # - 页主序（紧凑寻址）：每个 token 的 2L 行在 token 内连续 ⇒ 已用字节 = 容量 × 每 token
      #   字节（从 0 连续），所以跨度可以**超分**到"整段预算减去最小状态保留"，容量仍由当前
      #   边界 state_start 约束 ⇒ 状态侧让出的字节能在运行时**就地**变成 KV 容量（无需搬迁）。
      # - 层主序：只能按自己那份预算切；跨度一大会让后面几层的切片落进状态区，写快照就把那几层
      #   KV 覆盖成垃圾（见 docs/统一池_前缀复用NaN_定位与修复.md）。
      if page_major:
        span_bytes = max(available - slot_bytes, bytes_per_token * page * 2)
      else:
        span_bytes = max(kv_bytes, bytes_per_token * page * 2)
      span_rows = max(span_bytes // bytes_per_token, 1)
      kv_row = max(span_rows // page * page, page * 2)
      buffer = UnifiedMemoryPool(
        available,
        kv_span_bytes=kv_row * bytes_per_token,
        device="cuda",
        state_bytes=state_bytes,
        # 槽是地址锚定的最小单位；槽自右向左排，边界随槽数移动
        slot_bytes=slot_bytes,
        # 紧凑寻址 ⇒ 允许声明跨度越过当前边界（容量仍受边界约束）
        compact_kv=page_major,
      )
      if page_major:
        ks, vs = buffer.kv_page_major_views(
          0, kv_row, num_layers=kv_layers, heads=heads, dim=head_dim, dtype=kv_dtype
        )
        kv_views = list(zip(ks, vs))
      else:
        view_off = 0
        kv_views = []
        per_kv = kv_row * per_row_bytes
        for _ in range(kv_layers):
          k = buffer.kv_view(view_off, per_kv, dtype=kv_dtype, shape=(kv_row, heads, head_dim))
          v = buffer.kv_view(
            view_off + per_kv, per_kv, dtype=kv_dtype, shape=(kv_row, heads, head_dim)
          )
          kv_views.append((k, v))
          view_off += 2 * per_kv

      # 状态视图（统一池的高端区域，按 [slot * layers + layer] 顺序）
      want_scale = spec.recurrent_store == "int8"
      state_views, state_off = self._build_unified_state_views(
        buffer, spec, state_slots=state_slots, want_scale=want_scale
      )
      if state_off > state_bytes:
        raise ValueError(f"状态视图需要 {state_off} B 超过规划 {state_bytes} B")

      pool = StatePool(spec, num_slots=state_slots, device="cuda", views=state_views)
      self._unified_bytes_per_token = bytes_per_token
      self._unified_slot_bytes = slot_bytes
      self._unified_state_pool = pool
      self._unified_pool = buffer
      self._unified_kv_views = kv_views
      # 容量受**当前边界**约束（超分的跨度只是"将来可以用"），上限是视图能覆盖的行数
      self._unified_kv_span_tokens = max(kv_row - page, 1)
      self._unified_kv_tokens = max(
        min(
          (buffer.state_start // (bytes_per_token * page) - 1) * page, self._unified_kv_span_tokens
        ),
        1,
      )
      logger.info(
        "UnifiedKVPool: total=%.2fGB -> KV span %.2fGB(kv_min %.2fGB, 初始容量 %d tok) + "
        "state %.2fGB(%d 槽 x %.1fMB)",
        available / 1024**3,
        buffer.kv_span_bytes / 1024**3,
        kv_min_mb / 1024,
        self._unified_kv_tokens,
        state_bytes / 1024**3,
        state_slots,
        slot_bytes / 1024**2,
      )
      return pool
    except Exception as error:  # noqa: BLE001 - 纯容量优化，失败回落独立池
      logger.warning("UnifiedKVPool 初始化失败(%r)；回落两个独立池", error)
      # 必须把统一池的引用全部丢掉并归还缓存：否则那条 GB 级缓冲被 torch 缓存住，
      # 紧接着的 calc_max_total_tokens 按 mem_get_info 只会算出 0，引擎直接起不来
      # （"no GPU memory left for the KV cache"）。
      self._unified_pool = None
      self._unified_kv_views = None
      self._unified_state_pool = None
      self._unified_state_layout = []
      self._unified_state_spec = None
      self._unified_kv_tokens = 0
      gc.collect()
      torch.cuda.empty_cache()
      return None

  # ======== init helper function =========
  def _init_single_process_mode(self):
    """初始化单进程模式"""
    logger.info("Initializing LLMEngine in single-process mode")

    # TP 子进程（暂未启用）
    self.ps = []
    self.events = []
    # ======== engine config =============
    config = self.config

    # 步骤 1: 先创建 ModelRunner 并加载模型（不传入 kv_cache_mgr）
    logger.info("Step 1: Loading model...")
    with stage("stage::LLMEngine.init.model_runner"):
      self.model_runner = ModelRunner(
        self.config,
        kv_cache_mgr=None,
        rank=0,
        events=self.events,
        attn_backend=config.attention_backend,
      )

    # 步骤 2: 模型加载完成后，基于实际已分配显存计算 max_total_tokens
    # 混合模型（Qwen3.5 等）：先建状态快照池（它就是显存的一部分，先分配让
    # calc_max_total_tokens 用 mem_get_info 看到它），KV 预算按 full-attention 层算。
    logger.info("Step 2: Calculating max_total_tokens based on actual GPU memory usage...")
    with stage("stage::LLMEngine.init.hybrid_state_pool"):
      state_pool = self._init_hybrid_state_pool()
    if getattr(self, "_unified_kv_tokens", None):
      # 统一池已经把预算一次性分配完（KV 张量 + 状态区都在那条缓冲里），
      # 再按「剩余显存」估算 KV 只会算出 0——容量由联合规划直接给出。
      self.max_total_tokens = int(self._unified_kv_tokens)
      logger.info("UnifiedKVPool: KV 容量取自联合规划 = %d tokens", self.max_total_tokens)
    elif getattr(self.config, "max_total_tokens", None):
      # 显式预算（覆盖自动计算）：探测在 WSL2 上会被分配器里不可回收的 split 块压成 0，
      # 而分配器的缓存池其实还能放 KV —— 这时按调用方给的容量建池。
      self.max_total_tokens = int(self.config.max_total_tokens)
      logger.info(
        "KV 容量由 config.max_total_tokens 指定 = %d tokens（跳过显存探测）",
        self.max_total_tokens,
      )
    else:
      with stage("stage::LLMEngine.init.calc_max_total_tokens"):
        self.max_total_tokens = calc_max_total_tokens(
          self.config, kv_layers=self._kv_num_layers(), log=logger
        )

    # 步骤 3: 初始化 KV Cache 管理器
    logger.info("Step 3: Initializing KV Cache Manager...")
    with stage("stage::LLMEngine.init.kv_cache_mgr"):
      self.kv_cache_mgr = KVCacheManager(
        size=self.max_total_tokens,
        storage_only=True,
        max_requests=config.max_num_seqs,
        max_context_len=config.max_context_len,
        num_layers=self._kv_num_layers(),
        num_heads=config.text_hf_config.num_key_value_heads,  # 使用 KV head 数量，支持 GQA
        head_dim=getattr(
          config.text_hf_config,
          "head_dim",
          config.text_hf_config.hidden_size // config.text_hf_config.num_attention_heads,
        ),
        dtype=config.dtype,
        device="cuda",
        enable_prefix_cache=config.enable_prefix_cache,
        page_size=config.page_size,
        max_extend_tokens=config.max_extend_len,
        state_pool=state_pool,
        # 统一池：KV 张量由引擎那条 uint8 缓冲区切出（见 _init_unified_hybrid_pool）
        kv_views=getattr(self, "_unified_kv_views", None),
        kv_cache_dtype=resolve_kv_cache_dtype(
          getattr(config, "kv_cache_dtype", "auto"), config.dtype
        ),
        kv_cache_scale=float(getattr(config, "kv_cache_scale", 1.0)),
        # HiCache 代价模型：默认带宽按 PCIe 标定（可用 env 覆盖），prefill 速率给本机
        # 实测量级。两者都只影响「拉 L2 还是重算」的取舍，不影响正确性。
        prefetch_model=PrefetchCostModel(
          bandwidth_bytes_per_s=float(os.environ.get("MINIINFER_HICACHE_BW_GBPS", "6.0")) * 1e9,
          prefill_tokens_per_s=float(os.environ.get("MINIINFER_HICACHE_PREFILL_TPS", "6000")),
        ),
      )

    if getattr(self, "_unified_state_pool", None) is not None:
      # 统一池：准入把"可让出"的容量算进可用量；缺页时真正让位（零搬迁、容量受跨度约束）
      self.kv_cache_mgr.set_yield_query(self._unified_yieldable_tokens)
      self.kv_cache_mgr.set_reclaim_hook(self._unified_reclaim_kv)
      # 反向（KV → 状态）由 Rust frontier 驱动，先 drain/resize，再恢复状态槽。
      self.kv_cache_mgr.set_shrink_query(self._unified_slot_pages)
      self.kv_cache_mgr.set_shrink_hook(self._unified_lend_to_state)
    # 步骤 4: 设置 ModelRunner 的 kv_cache_mgr 并初始化 attn_backend
    logger.info("Step 4: Initializing attention backend...")
    with stage("stage::LLMEngine.init.set_kv_cache_mgr"):
      self.model_runner.set_kv_cache_mgr(self.kv_cache_mgr)

    # Tokenizer
    with stage("stage::Tokenizer.from_pretrained"):
      self.tokenizer = AutoTokenizer.from_pretrained(
        self.config.model,
        use_fast=True,
        trust_remote_code=True,
      )
    with stage("stage::LLMEngine.init.prompt_tokenizer"):
      self.prompt_tokenizer = IncrementalBatchTokenizer(
        self.tokenizer,
        use_chat_template=self.use_chat_template,
        model_name=str(getattr(self.config, "model", "")),
        system_prompt=self.system_prompt,
      )
    # Stream detokenizer
    with stage("stage::LLMEngine.init.detokenizer"):
      self.detokenizer = IncrementalDecoder(
        tokenizer=self.tokenizer,
        skip_special_tokens=True,
      )
    self.config.eos = self.tokenizer.eos_token_id

    # 步骤 5: 初始化 CUDA Graph (如果未禁用)
    if not self.config.enforce_eager:
      logger.info("Step 5: Initializing CUDA Graph for decode acceleration...")
      cuda_graph_max_bs = self.config.cuda_graph_max_bs
      if cuda_graph_max_bs <= 0:
        cuda_graph_max_bs = self.config.max_num_seqs
      if cuda_graph_max_bs > self.config.max_num_seqs:
        # 捕获的 batch 不能超过请求池大小：否则捕获时的 dummy batch 会越过
        # req_pool / 状态池边界，直接 device-side assert（实测）
        logger.warning(
          "cuda_graph_max_bs=%d 大于 max_num_seqs=%d，已钳制到后者",
          cuda_graph_max_bs,
          self.config.max_num_seqs,
        )
        cuda_graph_max_bs = self.config.max_num_seqs
      with stage("stage::LLMEngine.init.cuda_graph"):
        self.model_runner.init_cuda_graph(
          max_batch_size=cuda_graph_max_bs,
          max_context_len=self.config.max_context_len,
        )
    else:
      logger.info("Step 5: CUDA Graph disabled (enforce_eager=True)")

    # Sole production control plane: C++20 miniinfer_scheduler.
    from .cpp_control_plane import CppControlPlane

    unified = getattr(self, "_unified_pool", None)
    self.capability = validate_runtime(
      self.capability,
      self.model_runner,
      self.kv_cache_mgr.storage,
      unified=unified is not None,
    )
    for notice in self.capability.notices:
      logger.warning("execution capability: %s", notice)
    logger.info(
      "Execution capability: family=%s attention=%s kv=%s layout=%s requested_graph=%s actual_graph=%s unified=%s",
      self.capability.model_family,
      self.capability.attention.name,
      self.capability.kv_dtype,
      self.capability.kv_layout,
      self.capability.graph_strategy,
      self.capability.actual_graph_strategy,
      self.capability.actual_unified_pool,
    )
    total_pages = self.max_total_tokens // config.page_size
    self.control_plane = CppControlPlane(
      self.model_runner,
      max_running=config.max_num_seqs,
      token_budget=config.max_extend_len,
      num_pages=total_pages,
      page_size=config.page_size,
      enable_prefix_cache=config.enable_prefix_cache,
      overlap_depth=config.overlap_depth if config.enable_overlap else 0,
      vocab_mask_fn=self._build_vocab_mask if self.vocab_mask_fn is not None else None,
    )
    self._host_tier = None
    self._host_store = None
    self._pending_requests: queue.Queue = queue.Queue()
    self._request_lock = threading.Lock()
    self._closing = False
    self._started = True

  # @staticmethod
  # def host_tier_requested(environment: Mapping[str, str] | None = None) -> bool:
  #   """Whether this process asks for the pinned host L2 (`MINIINFER_TIER_KV`)."""
  #   from miniinfer.config.engine.capabilities import environment_flag

  #   return environment_flag(
  #     environment if environment is not None else os.environ, "MINIINFER_TIER_KV", False
  #   )

  def _build_vocab_mask(self, forward_batch: ForwardBatch) -> Optional[torch.Tensor]:
    fn = getattr(self, "vocab_mask_fn", None)
    if fn is None:
      return None
    mask = fn(forward_batch)
    if mask is None:
      return None
    if not isinstance(mask, torch.Tensor):
      mask = torch.as_tensor(mask)
    if mask.dtype != torch.bool:
      mask = mask.to(torch.bool)
    return mask

  # ===================== C++20 production request API =====================
  def _register_request(
    self, req: Req, *, namespace_id: int = 0, sched_rank: Optional[int] = None
  ) -> int:
    prompt = req.origin_input_ids
    if not prompt:
      raise ValueError("a prompt must have at least one token")
    self.control_plane.submit(req, namespace_id=namespace_id, sched_rank=sched_rank)
    self._req_by_id[req.req_id] = req
    return req.req_id

  def set_namespace_meta(
    self,
    namespace_id: int,
    *,
    tier: int = 1,
    lossy_depth: int = 0,
    keep_value: float = 0.0,
    retain_until_ns: int = 0,
  ) -> None:
    self.control_plane.set_namespace_meta(
      namespace_id,
      tier=tier,
      lossy_depth=lossy_depth,
      keep_value=keep_value,
      retain_until_ns=retain_until_ns,
    )

  def add_requests(
    self, prompts, sampling_params, *, namespace_ids=None, sched_ranks=None
  ) -> List[int]:
    if len(prompts) != len(sampling_params):
      raise ValueError("prompts and sampling_params length mismatch")
    encoded = [None] * len(prompts)
    strings = [(i, prompt) for i, prompt in enumerate(prompts) if isinstance(prompt, str)]
    if strings:
      ids = self.prompt_tokenizer.encode_batch([prompt for _, prompt in strings])
      for (index, _), tokens in zip(strings, ids):
        encoded[index] = tokens
    for index, prompt in enumerate(prompts):
      if encoded[index] is None:
        encoded[index] = list(prompt)
    # Preflight the entire API batch before accepting any request.
    requests = [
      Req(*self._validate_request(tokens, params))
      for tokens, params in zip(encoded, sampling_params)
    ]
    ns_list = namespace_ids if namespace_ids is not None else [0] * len(requests)
    rank_list = sched_ranks if sched_ranks is not None else [None] * len(requests)
    return [
      self._register_request(req, namespace_id=ns, sched_rank=rk)
      for req, ns, rk in zip(requests, ns_list, rank_list)
    ]

  def _validate_request(self, tokens, params):
    return validate_request(
      tokens, params, self.config.max_context_len, self.config.text_hf_config.vocab_size
    )

  def add_request(
    self, prompt, sampling_params=None, *, namespace_id: int = 0, sched_rank: Optional[int] = None
  ) -> int:
    params = sampling_params or SamplingParams()
    return self.add_requests(
      [prompt], [params], namespace_ids=[namespace_id], sched_ranks=[sched_rank]
    )[0]

  def submit_request(self, prompt, sampling_params=None) -> int:
    """Thread-safe enqueue; the serving thread alone calls the C++ scheduler."""
    params = sampling_params or SamplingParams()
    tokens = self.prompt_tokenizer.encode_one(prompt) if isinstance(prompt, str) else list(prompt)
    req = Req(*self._validate_request(tokens, params))
    with self._request_lock:
      if self._closing or not self._started:
        raise RuntimeError("engine is closing or stopped")
      self._req_by_id[req.req_id] = req
      self._pending_requests.put(req)
    return req.req_id

  def _recv_requests(self) -> int:
    count = 0
    while True:
      try:
        req = self._pending_requests.get_nowait()
      except queue.Empty:
        return count
      if not req.finished:
        self._register_request(req)
        count += 1

  def _cpp_step(self, overlap: bool) -> StepOutput:
    self._recv_requests()
    result = self.control_plane.advance(overlap=overlap)
    if result is None:
      return StepOutput(outputs=[])
    outputs = []
    for client, token in result.tokens.items():
      req = self._req_by_id[client]
      finished = client in result.finished
      reason = None
      if finished:
        reason = "eos" if not req.ignore_eos and token == self.config.eos else "max_tokens"
        req.finished, req.finished_reason = True, reason
      delta, full = "", ""
      if self._streaming:
        delta, _, full = self.detokenizer.decode_batch(
          [client],
          [token],
          eos_token_id=-1 if req.ignore_eos else self.config.eos,
          return_full_text=True,
        )[0]
        if finished:
          delta += self.detokenizer.flush(client)
          self.detokenizer.cleanup(client)
      outputs.append(
        RequestOutput(
          request_id=client,
          delta_text=delta,
          full_text=full,
          token_id=token,
          output_token_ids=list(req.output_ids),
          finished=finished,
          finish_reason=reason,
        )
      )
    for client in result.finished:
      if client in result.tokens:
        continue
      req = self._req_by_id[client]
      req.finished, req.finished_reason = True, "prefill"
      outputs.append(
        RequestOutput(
          request_id=client,
          delta_text="",
          full_text="",
          token_id=None,
          output_token_ids=list(req.output_ids),
          finished=True,
          finish_reason="prefill",
        )
      )
    return StepOutput(
      outputs=outputs,
      num_prefill_tokens=result.num_prefill_tokens,
      num_decode_tokens=result.num_decode_tokens,
      prefill_prefix_lens=result.prefill_prefix_lens,
      prefill_extend_lens=result.prefill_extend_lens,
      prefill_cold_ids=frozenset(result.prefill_cold_ids),
      prefill_page_hit_lens=dict(result.prefill_prefix_lens),
    )

  def step(self) -> StepOutput:
    return self._cpp_step(False)

  def step_overlap(self) -> StepOutput:
    return self._cpp_step(self.config.enable_overlap)

  def is_finished(self) -> bool:
    return self._pending_requests.empty() and self.control_plane.idle()

  def cancel_request(self, request_id: int) -> None:
    req = self._req_by_id[request_id]
    if not req.finished:
      self.control_plane.cancel(request_id)
      req.finished, req.finished_reason = True, "cancelled"
      self.detokenizer.cleanup(request_id)

  @staticmethod
  def _normalize(prompts, sampling_params):
    if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
      prompts = [prompts]
    params = sampling_params or SamplingParams()
    if not isinstance(params, list):
      params = [params] * len(prompts)
    return prompts, params

  def generate(self, prompts, sampling_params=None, use_tqdm=True):
    self.start()
    prompts, params = self._normalize(prompts, sampling_params)
    ids = self.add_requests(prompts, params)
    results = {}
    bar = tqdm(total=len(ids), desc="Generating", dynamic_ncols=True) if use_tqdm else None
    try:
      while not self.is_finished():
        for output in self.step_overlap().outputs:
          if output.finished and output.request_id in ids:
            results[output.request_id] = {
              "request_id": output.request_id,
              "token_ids": output.output_token_ids,
              "text": self.detokenizer._decode(output.output_token_ids),
            }
            if bar:
              bar.update(1)
    finally:
      if bar:
        bar.close()
    return [results[rid] for rid in ids]

  def stream_generate(self, prompts, sampling_params=None):
    self.start()
    prompts, params = self._normalize(prompts, sampling_params)
    self.add_requests(prompts, params)
    self._streaming = True
    try:
      while not self.is_finished():
        yield from self.step_overlap().outputs
    finally:
      self._streaming = False

  def start(self):
    if not self._started:
      raise RuntimeError("engine was stopped; construct a new LLMEngine")

  def stop(self):
    if not self._started:
      return
    plane = getattr(self, "control_plane", None)
    with self._request_lock:
      self._closing = True
    if plane is not None:
      plane.close()
    manager = getattr(self, "kv_cache_mgr", None)
    state_pool = getattr(manager, "state_pool", None)
    if state_pool is not None:
      state_pool.set_evict_hook(None)
    self.control_plane = None
    self.model_runner = None
    self.kv_cache_mgr = None
    self._unified_pool = None
    self._unified_state_pool = None
    self._unified_kv_views = None
    clear_quant_weight_cache()
    for request in self._req_by_id.values():
      if not request.finished:
        request.finished = True
        request.finished_reason = "cancelled"
    while not self._pending_requests.empty():
      self._pending_requests.get_nowait()
    self._started = False
    atexit.unregister(self.stop)
    del plane, manager, state_pool
    gc.collect()
    torch.cuda.empty_cache()

  def __enter__(self):
    self.start()
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    self.stop()
