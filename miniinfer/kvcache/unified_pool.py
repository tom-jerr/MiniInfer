"""统一显存池：一个字节缓冲区、两套视图、两端生长（SGLang `UnifiedKVPool` 的最小可验证版）。

布局（地址从低到高）：

```
[ 保留 slot 0 | Full KV 页（低端，向上生长） | 间隙 | GDN 状态槽（高端，向下生长） ]
```

- **Full KV**：每层 K/V 张量按**最大可能尺寸**（= 整个预算）切好放在低端，进度不重建
  ⇒ 地址稳定、CUDA Graph 不受影响；真正可变的是**容量边界** `state_start`：
  只有地址低于它的页会被分配器发出去，高于它的字节留给/来自状态区。
- **GDN 状态**：每层 recurrent/scale/conv 张量是高端区域的视图。状态区**可以整体下移**
  让位给 KV（`grow_state_region` 的反向是 `shrink_state_region`）：搬迁是一次字节拷贝，
  数据保留，视图重建；调用方需要重新拿视图（模型侧 `rebind`），主动失效任何冻了地址的图。

为什么要统一：分开两个池时，一侧用满另一侧空闲也无法借用。统一后「状态槽多占一段，
KV 就少一段可分配页」，释放/淘汰后这段间隙还能还回去。

**边界与不变量**（与 SGLang 口径一致）：
1. 已分配物理区间不重叠：KV 上限 + 状态区起点 ≤ 缓冲区大小；
2. 视图的 base 必须落在缓冲区内部（用 `data_ptr()` 断言，避免把虚拟 id 当物理偏移）；
3. 让位（状态区下移）必须先确认「被 KV 拿走的那些页」在设备上不再被读（调用方保证：
   只从**空闲**页里拿；本模块只做容量记账，不做页搬迁）。
"""

from __future__ import annotations

import torch

from miniinfer.utils import get_logger

logger = get_logger(__name__)


class UnifiedMemoryPool:
  """单缓冲区 + 两端生长的容量记账（只做布局与容量，不做页搬迁策略）。"""

  def __init__(
    self,
    total_bytes: int,
    *,
    kv_span_bytes: int,
    device: str = "cuda",
    state_bytes: int = 0,
    slot_bytes: int | None = None,
    compact_kv: bool = False,
  ) -> None:
    if total_bytes <= 0:
      raise ValueError("UnifiedMemoryPool needs a positive budget")
    if total_bytes % 16:
      # 视图是按字节偏移重解释 dtype 的：total 不对齐会让状态区的 base 落在非 4/8 字节
      # 边界上，`view(torch.float32)` 直接失败（而且报错来自 torch 内部，很难查）。
      raise ValueError(f"total_bytes({total_bytes}) 必须 16 字节对齐")
    self.total_bytes = int(total_bytes)
    self.device = device
    #: KV 张量占用的字节区间（固定，不随容量变化）
    self.kv_span_bytes = int(kv_span_bytes)
    if self.kv_span_bytes > self.total_bytes:
      raise ValueError(
        f"KV 视图需要的字节({self.kv_span_bytes}) 超过总预算({self.total_bytes})"
      )
    #: 状态区起点（相对缓冲区起点）；状态占 [state_start, total_bytes)。
    #: 它同时就是 **KV 的容量边界**：KV 张量声明到 kv_span_bytes（≤ total），但只有
    #: 地址低于 state_start 的页会被分配出去——所以「声明上的重叠」不会真的重叠，
    #: 容量在两侧之间转移时 KV 张量不需要重建（地址稳定）。
    #: 一个状态槽的字节数（槽是地址锚定的最小单位）
    self.slot_bytes = int(slot_bytes) if slot_bytes else max(int(state_bytes), 1)
    if int(state_bytes) % self.slot_bytes:
      raise ValueError(f"state_bytes({state_bytes}) 不是 slot_bytes({self.slot_bytes}) 的整数倍")
    self.num_state_slots = int(state_bytes) // self.slot_bytes
    #: Slots the views were cut for. Slot addresses depend only on
    #: `(total, slot_bytes, index)`, so `release_state_slots` moves the boundary
    #: without touching them and `restore_state_slots` can move it back — no
    #: re-cut, so a CUDA graph that froze those addresses stays valid.
    self.state_capacity_slots = self.num_state_slots
    if self.num_state_slots * self.slot_bytes > self.total_bytes:
      raise ValueError(f"状态槽区({state_bytes} B) 超过总预算({self.total_bytes})")
    #: 紧凑寻址（页主序）时，KV 视图的**声明跨度**可以超过当前边界：每个 token 的
    #: 2L 行在 token 内连续，已用字节 = 容量 × 每 token 字节（从 0 连续），所以只要
    #: 容量 ≤ 边界就不会踩到状态区（这正是"超分 + frontier 浮动"的前提）。
    self.compact_kv = bool(compact_kv)
    if self.kv_span_bytes > self.state_start and not self.compact_kv:
      # KV 张量的**声明跨度**必须整个落在状态槽区之下。反之（跨度伸进状态区）时，后面几层
      # 的 K/V 切片地址与状态槽重叠，快照一写就把 KV 覆盖成垃圾——不会报错，只会静默算错。
      raise ValueError(
        f"KV 视图跨度({self.kv_span_bytes} B) 越过状态区起点({self.state_start} B)："
        "两者会在同一条缓冲区里地址重叠"
      )
    self._buffer = torch.empty(self.total_bytes, dtype=torch.uint8, device=device)
    self._base = self._buffer.data_ptr()

  # ------------------------------------------------------------------ 视图
  @property
  def buffer(self) -> torch.Tensor:
    return self._buffer

  def _region(self, offset: int, nbytes: int) -> torch.Tensor:
    if offset < 0 or offset + nbytes > self.total_bytes:
      raise ValueError(
        f"视图越界：offset={offset} nbytes={nbytes} total={self.total_bytes}"
      )
    view = self._buffer[offset : offset + nbytes]
    if view.data_ptr() < self._base:
      raise AssertionError("视图 base 落在缓冲区之外（虚拟 id 当物理偏移用的征兆）")
    return view

  def kv_view(self, offset: int, nbytes: int, *, dtype: torch.dtype, shape: tuple[int, ...]):
    """KV 张量视图：一段字节按 dtype/shape 解释（必须字节对齐/整除）。"""
    itemsize = torch.tensor([], dtype=dtype).element_size()
    if nbytes % itemsize:
      raise ValueError(f"{nbytes} 字节不是 {dtype} 的整数倍")
    if offset % itemsize:
      raise ValueError(f"视图起始 {offset} 未按 {dtype}({itemsize}B) 对齐")
    if nbytes // itemsize != int(torch.tensor(shape).prod().item()):
      raise ValueError(f"shape {shape} 与 {nbytes} 字节({dtype}) 不匹配")
    return self._region(offset, nbytes).view(dtype).view(shape)

  def kv_page_major_views(
    self, offset: int, rows: int, *, num_layers: int, heads: int, dim: int,
    dtype: torch.dtype,
  ) -> tuple[list, list]:
    """按**页主序**切每层 K/V 视图：一个 token 的 2L 行连续（层在 token 内交织），
    于是一页 = `page_size × 2L × row_bytes` 的紧凑 envelope（可整页搬迁的前提）。

    每层视图是 `as_strided` 出来的：`stride(0) = 2L×row_elems`，行内仍然连续——
    `store_kv_cache` 会从张量 stride 推出"块间步长"，flashinfer 也按 stride 寻址（已实测）。
    """
    row_elems = heads * dim
    stride0 = 2 * num_layers * row_elems
    itemsize = torch.tensor([], dtype=dtype).element_size()
    nbytes = rows * stride0 * itemsize
    flat = self._region(offset, nbytes).view(dtype)
    ks = [
      torch.as_strided(flat, (rows, heads, dim), (stride0, dim, 1), l * row_elems)
      for l in range(num_layers)
    ]
    vs = [
      torch.as_strided(flat, (rows, heads, dim), (stride0, dim, 1), (l + num_layers) * row_elems)
      for l in range(num_layers)
    ]
    return ks, vs

  @property
  def state_start(self) -> int:
    """动态边界：KV 可用的最高字节 = 状态槽区的最低地址（状态自右向左生长）。"""
    return self.total_bytes - self.num_state_slots * self.slot_bytes

  def state_slot_view(
    self, slot: int, within: int, nbytes: int, *, dtype: torch.dtype, shape: tuple[int, ...]
  ):
    """槽内视图：槽**自右向左**排（slot 0 在最右端），``within`` 是槽内自槽底向上的偏移。

    槽地址 = ``total - (slot + 1) * slot_bytes``，只取决于 (total, slot_bytes, 槽号)，与
    "当前用了多少个槽"无关——在边界侧回收槽（下标最大、地址最低）时，其余槽不搬家、
    视图不用重切、冻结了地址的 CUDA Graph 也不会失效。
    """
    slot = int(slot)
    if not 0 <= slot < self.num_state_slots:
      raise ValueError(f"槽号 {slot} 超出 [{0}, {self.num_state_slots})")
    base = self.total_bytes - (slot + 1) * self.slot_bytes
    return self.kv_view(base + int(within), nbytes, dtype=dtype, shape=shape)

  def release_state_slots(self, count: int) -> int:
    """从边界侧（下标最大、地址最低）回收 count 个槽：边界随之上移，不搬数据。

    这些槽必须已经无引用（调用方保证）；至少保留 1 个槽，避免出现"零长度状态区"。
    """
    freed = max(min(int(count), self.num_state_slots - 1), 0)
    self.num_state_slots -= freed
    return freed

  def restore_state_slots(self, count: int) -> int:
    """[`UnifiedMemoryPool.release_state_slots`] 的反向：把边界收回 count 个槽。

    地址锚定 ⇒ 槽地址不变、不用重切视图；**调用方负责**这些字节已经不再被 KV 使用
    （Rust 账本的做法是先把高地址 frame 排空、`resize_physical` 收边界，再调这里）。
    """
    gained = max(min(int(count), self.state_capacity_slots - self.num_state_slots), 0)
    self.num_state_slots += gained
    return gained

  # ------------------------------------------------------------ 容量与生长
  def kv_capacity_bytes(self) -> int:
    """当前可供 KV 使用的字节 = 动态边界 ``state_start``（页按地址升序发放）。"""
    return self.state_start

  @property
  def state_bytes(self) -> int:
    return self.num_state_slots * self.slot_bytes

  def stats(self) -> dict:
    return {
      "total_mb": self.total_bytes / (1024**2),
      "kv_span_mb": self.kv_span_bytes / (1024**2),
      "kv_capacity_mb": self.kv_capacity_bytes() / (1024**2),
      "state_mb": self.state_bytes / (1024**2),
      "state_start_mb": self.state_start / (1024**2),
      "state_slots": self.num_state_slots,
      "slot_mb": self.slot_bytes / (1024**2),
    }


def plan_unified_split(
  total_bytes: int,
  *,
  kv_bytes_min: int,
  state_slot_bytes: int,
  state_slots_wanted: int,
  state_slots_min: int = 1,
) -> tuple[int, int]:
  """联合预算：先满足最小 KV，再把状态槽给到想要的个数，KV 拿剩下的。

  返回 ``(kv_bytes, state_bytes)``。两侧都不再各自拍脑袋定预算——这是统一池的主要收益：
  状态槽多要一段，KV 就少一段；反之亦然。
  """
  total_bytes = int(total_bytes)
  slot = max(int(state_slot_bytes), 1)
  # 状态区永远是**整槽**：槽是地址锚定的最小单位，半槽字节既浪费又会让池无法建视图。
  max_slots = max((total_bytes - kv_bytes_min) // slot, int(state_slots_min))
  slots = min(max(int(state_slots_wanted), int(state_slots_min)), max_slots)
  state_bytes = slot * slots
  kv_bytes = total_bytes - state_bytes
  if kv_bytes < kv_bytes_min:
    raise ValueError(
      f"联合预算不可行：total={total_bytes} 至少要给 KV {kv_bytes_min} + "
      f"状态 {state_slots_min} 槽（每槽 {state_slot_bytes} 字节）"
    )
  return kv_bytes, state_bytes


__all__ = ["UnifiedMemoryPool", "plan_unified_split"]
