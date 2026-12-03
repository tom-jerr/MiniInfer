"""
KV Cache 模块

包含:
- KVCacheManager: KV Cache 管理器
- MHAKVCacheStorage, PagedTokenAllocator, RequestPool, TokenAllocator: 底层存储组件
- RadixCache: 前缀 Radix 树缓存
- HybridStateSpec, StatePool: 混合模型（线性注意力 + 全注意力）状态池
- IKVCacheStorage, ITokenAllocator, IRequestPool, IPrefixCache: 存储接口
"""

from .interface import (
  IKVCacheStorage,
  IPrefixCache,
  IRequestPool,
  ITokenAllocator,
)
from .kv_cache_manager import KVCacheManager
from .memory_pool import (
  MHAKVCacheStorage,
  PagedTokenAllocator,
  RequestPool,
  TokenAllocator,
)
from .radix_cache import RadixCache
from .state_pool import HybridStateSpec, StatePool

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
  # Hybrid models (linear attention + full attention)
  "HybridStateSpec",
  "StatePool",
]
