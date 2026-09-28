#include <algorithm>
#include <cstdint>

#include "../common.h"

namespace miniinfer::kernel {

namespace {

template <typename IndexType, bool EqualRowSize>
__global__ void StoreKVCacheVectorizedKernel(const uint4* __restrict__ key,
                                             const uint4* __restrict__ value,
                                             const IndexType* __restrict__ indices,
                                             uint4* __restrict__ key_cache,
                                             uint4* __restrict__ value_cache,
                                             int key_vecs_per_token, int value_vecs_per_token,
                                             int key_stride_vecs, int value_stride_vecs) {
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int64_t target = static_cast<int64_t>(__ldg(indices + token));

  if constexpr (EqualRowSize) {
    const int64_t key_src = token * key_stride_vecs;
    const int64_t value_src = token * value_stride_vecs;
    const int64_t dst = target * key_vecs_per_token;
    for (int64_t i = threadIdx.x; i < key_vecs_per_token; i += blockDim.x) {
      // Keep both independent loads in flight before issuing the stores.  This exposes more
      // memory-level parallelism than copying the complete K row followed by the V row.
      const uint4 key_value = __ldcg(key + key_src + i);
      const uint4 value_value = __ldcg(value + value_src + i);
      __stcg(key_cache + dst + i, key_value);
      __stcg(value_cache + dst + i, value_value);
    }
  } else {
    const int64_t key_src = token * key_stride_vecs;
    const int64_t key_dst = target * key_vecs_per_token;
    for (int64_t i = threadIdx.x; i < key_vecs_per_token; i += blockDim.x) {
      key_cache[key_dst + i] = key[key_src + i];
    }

    const int64_t value_src = token * value_stride_vecs;
    const int64_t value_dst = target * value_vecs_per_token;
    for (int64_t i = threadIdx.x; i < value_vecs_per_token; i += blockDim.x) {
      value_cache[value_dst + i] = value[value_src + i];
    }
  }
}

template <typename IndexType>
__global__ void StoreKVCacheBytesKernel(const uint8_t* __restrict__ key,
                                        const uint8_t* __restrict__ value,
                                        const IndexType* __restrict__ indices,
                                        uint8_t* __restrict__ key_cache,
                                        uint8_t* __restrict__ value_cache,
                                        int64_t key_bytes_per_token, int64_t value_bytes_per_token,
                                        int64_t key_stride_bytes, int64_t value_stride_bytes) {
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int64_t target = static_cast<int64_t>(__ldg(indices + token));

  const int64_t key_src = token * key_stride_bytes;
  const int64_t key_dst = target * key_bytes_per_token;
  for (int64_t i = threadIdx.x; i < key_bytes_per_token; i += blockDim.x) {
    key_cache[key_dst + i] = key[key_src + i];
  }

  const int64_t value_src = token * value_stride_bytes;
  const int64_t value_dst = target * value_bytes_per_token;
  for (int64_t i = threadIdx.x; i < value_bytes_per_token; i += blockDim.x) {
    value_cache[value_dst + i] = value[value_src + i];
  }
}

int SelectThreads(int64_t work_items) {
  if (work_items <= 32) {
    return 32;
  }
  if (work_items <= 64) {
    return 64;
  }
  if (work_items <= 128) {
    return 128;
  }
  return 256;
}

template <typename IndexType>
void LaunchStoreKVCache(const ffi::TensorView& key_cache, const ffi::TensorView& value_cache,
                        const ffi::TensorView& indices, const ffi::TensorView& key,
                        const ffi::TensorView& value, int64_t key_bytes_per_token,
                        int64_t value_bytes_per_token, int64_t key_stride_bytes,
                        int64_t value_stride_bytes, int64_t num_tokens, cudaStream_t stream) {
  const auto* index_ptr = static_cast<const IndexType*>(ConstDataPtr(indices));
  const uintptr_t combined_alignment = reinterpret_cast<uintptr_t>(ConstDataPtr(key)) |
                                       reinterpret_cast<uintptr_t>(ConstDataPtr(value)) |
                                       reinterpret_cast<uintptr_t>(DataPtr(key_cache)) |
                                       reinterpret_cast<uintptr_t>(DataPtr(value_cache));
  const bool vectorized =
      (combined_alignment & 0xF) == 0 && key_bytes_per_token % sizeof(uint4) == 0 &&
      value_bytes_per_token % sizeof(uint4) == 0 && key_stride_bytes % sizeof(uint4) == 0 &&
      value_stride_bytes % sizeof(uint4) == 0;

  if (vectorized) {
    const int key_vecs = static_cast<int>(key_bytes_per_token / sizeof(uint4));
    const int value_vecs = static_cast<int>(value_bytes_per_token / sizeof(uint4));
    const int key_stride_vecs = static_cast<int>(key_stride_bytes / sizeof(uint4));
    const int value_stride_vecs = static_cast<int>(value_stride_bytes / sizeof(uint4));
    const int threads = SelectThreads(std::max(key_vecs, value_vecs));
    if (key_vecs == value_vecs) {
      StoreKVCacheVectorizedKernel<IndexType, true>
          <<<static_cast<unsigned int>(num_tokens), threads, 0, stream>>>(
              static_cast<const uint4*>(ConstDataPtr(key)),
              static_cast<const uint4*>(ConstDataPtr(value)), index_ptr,
              static_cast<uint4*>(DataPtr(key_cache)), static_cast<uint4*>(DataPtr(value_cache)),
              key_vecs, value_vecs, key_stride_vecs, value_stride_vecs);
    } else {
      StoreKVCacheVectorizedKernel<IndexType, false>
          <<<static_cast<unsigned int>(num_tokens), threads, 0, stream>>>(
              static_cast<const uint4*>(ConstDataPtr(key)),
              static_cast<const uint4*>(ConstDataPtr(value)), index_ptr,
              static_cast<uint4*>(DataPtr(key_cache)), static_cast<uint4*>(DataPtr(value_cache)),
              key_vecs, value_vecs, key_stride_vecs, value_stride_vecs);
    }
  } else {
    const int threads = SelectThreads(std::max(key_bytes_per_token, value_bytes_per_token));
    StoreKVCacheBytesKernel<<<static_cast<unsigned int>(num_tokens), threads, 0, stream>>>(
        static_cast<const uint8_t*>(ConstDataPtr(key)),
        static_cast<const uint8_t*>(ConstDataPtr(value)), index_ptr,
        static_cast<uint8_t*>(DataPtr(key_cache)), static_cast<uint8_t*>(DataPtr(value_cache)),
        key_bytes_per_token, value_bytes_per_token, key_stride_bytes, value_stride_bytes);
  }
}

}  // namespace

void StoreKVCache(ffi::TensorView key_cache, ffi::TensorView value_cache, ffi::TensorView indices,
                  ffi::TensorView key, ffi::TensorView value) {
  CheckCuda(key_cache, "key_cache");
  CheckCuda(value_cache, "value_cache");
  CheckCuda(indices, "indices");
  CheckCuda(key, "key");
  CheckCuda(value, "value");
  CheckContiguous(key_cache, "key_cache");
  CheckContiguous(value_cache, "value_cache");
  CheckContiguous(indices, "indices");
  CheckSameDevice(key_cache, value_cache, "key_cache", "value_cache");
  CheckSameDevice(key_cache, indices, "key_cache", "indices");
  CheckSameDevice(key_cache, key, "key_cache", "key");
  CheckSameDevice(key_cache, value, "key_cache", "value");

  TVM_FFI_CHECK(key_cache.ndim() >= 2 && value_cache.ndim() >= 2, ValueError)
      << "key_cache and value_cache must have at least 2 dimensions";
  TVM_FFI_CHECK(key.ndim() >= 2 && value.ndim() >= 2, ValueError)
      << "key and value must have at least 2 dimensions";
  CheckRowsContiguous(key, "key");
  CheckRowsContiguous(value, "value");
  TVM_FFI_CHECK(indices.ndim() == 1, ValueError) << "indices must be a 1D tensor";
  TVM_FFI_CHECK(SameDType(key_cache, key), TypeError)
      << "key_cache and key must have the same dtype";
  TVM_FFI_CHECK(SameDType(value_cache, value), TypeError)
      << "value_cache and value must have the same dtype";

  const int64_t num_tokens = key.size(0);
  TVM_FFI_CHECK(value.size(0) == num_tokens && indices.size(0) == num_tokens, ValueError)
      << "key, value, and indices must have the same leading dimension";
  TVM_FFI_CHECK(key_cache.size(0) == value_cache.size(0), ValueError)
      << "key_cache and value_cache must have the same capacity";
  TVM_FFI_CHECK(key_cache.size(0) > 0 && value_cache.size(0) > 0, ValueError)
      << "KV cache capacity must be positive";
  if (num_tokens == 0) {
    return;
  }
  TVM_FFI_CHECK(key_cache.numel() / key_cache.size(0) == key.numel() / num_tokens, ValueError)
      << "key and key_cache rows must contain the same number of elements";
  TVM_FFI_CHECK(value_cache.numel() / value_cache.size(0) == value.numel() / num_tokens, ValueError)
      << "value and value_cache rows must contain the same number of elements";

  const DLDataType index_dtype = indices.dtype();
  TVM_FFI_CHECK(index_dtype.code == kDLInt && index_dtype.lanes == 1 &&
                    (index_dtype.bits == 32 || index_dtype.bits == 64),
                TypeError)
      << "indices must have int32 or int64 dtype";

  const int64_t key_bytes_per_token = key.numel() / num_tokens * DTypeBytes(key);
  const int64_t value_bytes_per_token = value.numel() / num_tokens * DTypeBytes(value);
  const int64_t key_stride_bytes = key.stride(0) * DTypeBytes(key);
  const int64_t value_stride_bytes = value.stride(0) * DTypeBytes(value);
  TVM_FFI_CHECK(num_tokens <= static_cast<int64_t>(UINT32_MAX), ValueError)
      << "too many tokens for a CUDA grid";

  ffi::CUDADeviceGuard guard(key.device().device_id);
  const cudaStream_t stream = GetCudaStream(key);
  if (index_dtype.bits == 32) {
    LaunchStoreKVCache<int32_t>(key_cache, value_cache, indices, key, value, key_bytes_per_token,
                                value_bytes_per_token, key_stride_bytes, value_stride_bytes,
                                num_tokens, stream);
  } else {
    LaunchStoreKVCache<int64_t>(key_cache, value_cache, indices, key, value, key_bytes_per_token,
                                value_bytes_per_token, key_stride_bytes, value_stride_bytes,
                                num_tokens, stream);
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

}  // namespace miniinfer::kernel

TVM_FFI_DLL_EXPORT_TYPED_FUNC(store_kv_cache, miniinfer::kernel::StoreKVCache);
