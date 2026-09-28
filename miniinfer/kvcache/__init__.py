"""
KV Cache 模块

包含:
- KVCacheManager: KV Cache 管理器
- MemoryBudgetManager: 显存预算管理器
- PrefillAdder: Prefill 预算控制器（支持 chunked prefill）
- TokenBudgetAdder: Token 预算加法器（旧版兼容）
- MHAKVCacheStorage, PagedTokenAllocator, RequestPool: 底层存储组件
"""

from .kv_cache_manager import KVCacheManager
from .interface import (
  IKVCacheStorage,
  ITokenAllocator,
  IRequestPool,
  IPrefixCache,
)
from .memory_pool import (
  MHAKVCacheStorage,
  PagedTokenAllocator,
  RequestPool,
  TokenAllocator,
)
from .radix_cache import RadixCache
from .unified_pool import CacheComponentSpec, UnifiedKVCachePool, qwen35_cache_components
from .unified_radix import ComponentRule, ResourceRef, UnifiedRadixIndex

__all__ = [
  # Manager
  "KVCacheManager",
  # Storage
  "MHAKVCacheStorage",
  "PagedTokenAllocator",
  "TokenAllocator",
  "RequestPool",
  # Interfaces
  "IKVCacheStorage",
  "ITokenAllocator",
  "IRequestPool",
  "IPrefixCache",
  "RadixCache",
  "CacheComponentSpec",
  "UnifiedKVCachePool",
  "qwen35_cache_components",
  "ComponentRule",
  "ResourceRef",
  "UnifiedRadixIndex",
]
