// Rotary position embedding, ported from the CUDA-learn `rope_neox` kernel and
// re-packaged as a TVM-FFI op with shape-driven template dispatch.
//
// Semantics (matches `miniinfer.layers.position_encoding.RotaryEmbedding`):
//   q [tokens, q_heads, head_dim], k [tokens, kv_heads, head_dim]  -- rotated in place
//   cos_sin_cache [max_position, head_dim]  -- first half cos, second half sin, same dtype
//   positions [tokens] int32/int64
// The first `rotary_dim` elements of every head are rotated; `is_neox_style` picks
// split-half (NeoX) or pairwise (GPT-J) pairing.  `rotary_dim == head_dim` takes the
// vectorized kernel, anything smaller the scalar one.
//
// Dispatch table (explicit instantiations so the row loop unrolls):
//   full:    dtype{fp16,bf16} x head_dim{64,128,256} x style{neox,gpt-j} x idx{32,64}
//   partial: dtype{fp16,bf16} x style{neox,gpt-j} x idx{32,64}
//
// CuTe supplies the tensor/layout vocabulary for the row views; the row work is
// mapped flat (token x head x 16-byte chunk) so every thread in a block has an item.

#include <algorithm>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cute/tensor.hpp>

#include "../common.h"

namespace miniinfer::kernel {

namespace {

namespace cute_ns = cute;
using cute_ns::Int;
using cute_ns::make_gmem_ptr;
using cute_ns::make_layout;
using cute_ns::make_shape;
using cute_ns::make_stride;

template <typename T>
struct to_float {
  __device__ static float convert(T value) { return static_cast<float>(value); }
};

template <>
struct to_float<__half> {
  __device__ static float convert(__half value) { return __half2float(value); }
};

template <>
struct to_float<__nv_bfloat16> {
  __device__ static float convert(__nv_bfloat16 value) { return __bfloat162float(value); }
};

template <typename T>
struct from_float {
  __device__ static T convert(float value) { return static_cast<T>(value); }
};

template <>
struct from_float<__half> {
  __device__ static __half convert(float value) { return __float2half_rn(value); }
};

template <>
struct from_float<__nv_bfloat16> {
  __device__ static __nv_bfloat16 convert(float value) { return __float2bfloat16_rn(value); }
};

//: 16 bytes expressed in elements of T (fp16/bf16 -> 8).
template <typename T>
constexpr int kVecElems = 16 / static_cast<int>(sizeof(T));

template <typename T>
struct Vec16 {
  T data[kVecElems<T>];
};

template <typename T>
__device__ __forceinline__ Vec16<T> LoadVec(const T* ptr) {
  Vec16<T> vec;
  auto src = make_tensor(make_gmem_ptr(ptr),
                         make_layout(make_shape(Int<kVecElems<T>>{}), make_stride(Int<1>{})));
  auto dst = cute_ns::make_tensor(
      cute_ns::make_rmem_ptr(vec.data),
      make_layout(make_shape(Int<kVecElems<T>>{}), make_stride(Int<1>{})));
  cute_ns::copy(cute_ns::AutoVectorizingCopyWithAssumedAlignment<16>{}, src, dst);
  return vec;
}

template <typename T>
__device__ __forceinline__ void StoreVec(T* ptr, const Vec16<T>& vec) {
  auto src = cute_ns::make_tensor(
      cute_ns::make_rmem_ptr(const_cast<T*>(vec.data)),
      make_layout(make_shape(Int<kVecElems<T>>{}), make_stride(Int<1>{})));
  auto dst = make_tensor(make_gmem_ptr(ptr),
                         make_layout(make_shape(Int<kVecElems<T>>{}), make_stride(Int<1>{})));
  cute_ns::copy(cute_ns::AutoVectorizingCopyWithAssumedAlignment<16>{}, src, dst);
}

/// Split-half (NeoX) rotation of one 16-byte chunk: both halves are contiguous, so
/// one thread loads two aligned vectors, rotates, and stores both back.
template <typename T>
__device__ __forceinline__ void RotateHalfChunk(T* row, const T* cos_row, const T* sin_row,
                                                int offset, int half) {
  Vec16<T> lo = LoadVec(row + offset);
  Vec16<T> hi = LoadVec(row + half + offset);
  Vec16<T> out_lo;
  Vec16<T> out_hi;
#pragma unroll
  for (int i = 0; i < kVecElems<T>; ++i) {
    const float c = to_float<T>::convert(cos_row[offset + i]);
    const float s = to_float<T>::convert(sin_row[offset + i]);
    const float x1 = to_float<T>::convert(lo.data[i]);
    const float x2 = to_float<T>::convert(hi.data[i]);
    out_lo.data[i] = from_float<T>::convert(x1 * c - x2 * s);
    out_hi.data[i] = from_float<T>::convert(x2 * c + x1 * s);
  }
  StoreVec(row + offset, out_lo);
  StoreVec(row + half + offset, out_hi);
}

/// GPT-J (interleaved) rotation: element pairs (2i, 2i+1) share cos/sin[i].
template <typename T>
__device__ __forceinline__ void RotateInterleavedChunk(T* row, const T* cos_row, const T* sin_row,
                                                       int offset) {
  Vec16<T> x = LoadVec(row + offset);
  Vec16<T> out;
#pragma unroll
  for (int i = 0; i < kVecElems<T> / 2; ++i) {
    const int pair = (offset >> 1) + i;
    const float c = to_float<T>::convert(cos_row[pair]);
    const float s = to_float<T>::convert(sin_row[pair]);
    const float even = to_float<T>::convert(x.data[2 * i]);
    const float odd = to_float<T>::convert(x.data[2 * i + 1]);
    out.data[2 * i] = from_float<T>::convert(even * c - odd * s);
    out.data[2 * i + 1] = from_float<T>::convert(odd * c + even * s);
  }
  StoreVec(row + offset, out);
}

/// Vectorized kernel: `rotary_dim == head_dim`.  Work is flattened to
/// (token x head x chunk) so a block of 32/64 threads stays full for every head_dim.
template <typename T, int kHeadDim, bool kInterleaved, typename IndexT>
__global__ void RopeFullKernel(const T* __restrict__ cache, const IndexT* __restrict__ positions,
                               T* __restrict__ q, T* __restrict__ k, int tokens, int q_heads,
                               int kv_heads) {
  constexpr int kHalf = kHeadDim / 2;
  constexpr int kVec = kVecElems<T>;
  constexpr int kChunks = (kInterleaved ? kHeadDim : kHalf) / kVec;
  const int heads = max(q_heads, kv_heads);
  const int64_t items = static_cast<int64_t>(tokens) * heads * kChunks;

  for (int64_t item = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; item < items;
       item += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int chunk = static_cast<int>(item % kChunks);
    const int head = static_cast<int>((item / kChunks) % heads);
    const int token = static_cast<int>(item / (static_cast<int64_t>(kChunks) * heads));
    const int position = static_cast<int>(positions[token]);
    const int offset = chunk * kVec;
    const T* cos_row = cache + static_cast<int64_t>(position) * kHeadDim;
    const T* sin_row = cos_row + kHalf;

    if (head < q_heads) {
      T* row = q + (static_cast<int64_t>(token) * q_heads + head) * kHeadDim;
      if constexpr (kInterleaved) {
        RotateInterleavedChunk(row, cos_row, sin_row, offset);
      } else {
        RotateHalfChunk(row, cos_row, sin_row, offset, kHalf);
      }
    }
    if (head < kv_heads) {
      T* row = k + (static_cast<int64_t>(token) * kv_heads + head) * kHeadDim;
      if constexpr (kInterleaved) {
        RotateInterleavedChunk(row, cos_row, sin_row, offset);
      } else {
        RotateHalfChunk(row, cos_row, sin_row, offset, kHalf);
      }
    }
  }
}

/// Partial rotary (`rotary_dim < head_dim`): rotate the first `rotary_dim` elements
/// and leave the tail untouched.  One item per (token, head).
template <typename T, bool kInterleaved, typename IndexT>
__global__ void RopePartialKernel(const T* __restrict__ cache, const IndexT* __restrict__ positions,
                                  T* __restrict__ q, T* __restrict__ k, int tokens, int q_heads,
                                  int kv_heads, int head_dim, int rotary_dim) {
  const int heads = max(q_heads, kv_heads);
  const int64_t items = static_cast<int64_t>(tokens) * heads;
  const int half = rotary_dim / 2;

  for (int64_t item = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; item < items;
       item += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int head = static_cast<int>(item % heads);
    const int token = static_cast<int>(item / heads);
    const int position = static_cast<int>(positions[token]);
    // The cache is [cos(head_dim/2) | sin(head_dim/2)], so the sin half always
    // starts at head_dim/2 -- not at rotary_dim/2, which is only the end of the
    // rotated prefix.
    const T* cos_row = cache + static_cast<int64_t>(position) * head_dim;
    const T* sin_row = cos_row + head_dim / 2;

    T* rows[2] = {nullptr, nullptr};
    int count = 0;
    if (head < q_heads) {
      rows[count++] = q + (static_cast<int64_t>(token) * q_heads + head) * head_dim;
    }
    if (head < kv_heads) {
      rows[count++] = k + (static_cast<int64_t>(token) * kv_heads + head) * head_dim;
    }

    for (int r = 0; r < count; ++r) {
      T* row = rows[r];
      if constexpr (kInterleaved) {
        for (int pair = 0; pair < half; ++pair) {
          const float c = to_float<T>::convert(cos_row[pair]);
          const float s = to_float<T>::convert(sin_row[pair]);
          const float even = to_float<T>::convert(row[2 * pair]);
          const float odd = to_float<T>::convert(row[2 * pair + 1]);
          row[2 * pair] = from_float<T>::convert(even * c - odd * s);
          row[2 * pair + 1] = from_float<T>::convert(odd * c + even * s);
        }
      } else {
        for (int i = 0; i < half; ++i) {
          const float c = to_float<T>::convert(cos_row[i]);
          const float s = to_float<T>::convert(sin_row[i]);
          const float lo = to_float<T>::convert(row[i]);
          const float hi = to_float<T>::convert(row[i + half]);
          row[i] = from_float<T>::convert(lo * c - hi * s);
          row[i + half] = from_float<T>::convert(hi * c + lo * s);
        }
      }
    }
  }
}

int64_t GridSize(int64_t items, int threads) {
  const int64_t blocks = (items + threads - 1) / threads;
  return std::min<int64_t>(std::max<int64_t>(blocks, 1), 65535);
}

template <typename T>
void LaunchFull(const T* cache, const void* positions, bool positions_64, T* q, T* k, int tokens,
                int q_heads, int kv_heads, int head_dim, bool interleaved, cudaStream_t stream) {
  const int threads = 64;
  const int64_t heads = std::max(q_heads, kv_heads);

#define MINIINFER_ROPE_LAUNCH(HEAD_DIM, INTERLEAVED, IDX_T)                                     \
  do {                                                                                          \
    const int chunks = (INTERLEAVED ? HEAD_DIM : HEAD_DIM / 2) / kVecElems<T>;                   \
    const int64_t items = static_cast<int64_t>(tokens) * heads * chunks;                         \
    RopeFullKernel<T, HEAD_DIM, INTERLEAVED, IDX_T>                                             \
        <<<static_cast<unsigned>(GridSize(items, threads)), threads, 0, stream>>>(              \
            cache, static_cast<const IDX_T*>(positions), q, k, tokens, q_heads, kv_heads);       \
  } while (0)

#define MINIINFER_ROPE_DISPATCH_INDEX(HEAD_DIM, INTERLEAVED)                                    \
  do {                                                                                          \
    if (positions_64) {                                                                         \
      MINIINFER_ROPE_LAUNCH(HEAD_DIM, INTERLEAVED, int64_t);                                    \
    } else {                                                                                    \
      MINIINFER_ROPE_LAUNCH(HEAD_DIM, INTERLEAVED, int32_t);                                    \
    }                                                                                           \
  } while (0)

#define MINIINFER_ROPE_DISPATCH_STYLE(HEAD_DIM)                                                 \
  do {                                                                                          \
    if (interleaved) {                                                                          \
      MINIINFER_ROPE_DISPATCH_INDEX(HEAD_DIM, true);                                            \
    } else {                                                                                    \
      MINIINFER_ROPE_DISPATCH_INDEX(HEAD_DIM, false);                                           \
    }                                                                                           \
  } while (0)

  switch (head_dim) {
    case 64:
      MINIINFER_ROPE_DISPATCH_STYLE(64);
      break;
    case 128:
      MINIINFER_ROPE_DISPATCH_STYLE(128);
      break;
    case 256:
      MINIINFER_ROPE_DISPATCH_STYLE(256);
      break;
    default:
      break;
  }
#undef MINIINFER_ROPE_DISPATCH_STYLE
#undef MINIINFER_ROPE_DISPATCH_INDEX
#undef MINIINFER_ROPE_LAUNCH
}

template <typename T>
void LaunchPartial(const T* cache, const void* positions, bool positions_64, T* q, T* k, int tokens,
                   int q_heads, int kv_heads, int head_dim, int rotary_dim, bool interleaved,
                   cudaStream_t stream) {
  const int threads = 128;
  const int64_t heads = std::max(q_heads, kv_heads);
  const int64_t items = static_cast<int64_t>(tokens) * heads;
  const unsigned grid = static_cast<unsigned>(GridSize(items, threads));

#define MINIINFER_ROPE_PARTIAL(STYLE, IDX_T)                                                    \
  RopePartialKernel<T, STYLE, IDX_T><<<grid, threads, 0, stream>>>(                             \
      cache, static_cast<const IDX_T*>(positions), q, k, tokens, q_heads, kv_heads, head_dim,   \
      rotary_dim)

  if (interleaved) {
    if (positions_64) {
      MINIINFER_ROPE_PARTIAL(true, int64_t);
    } else {
      MINIINFER_ROPE_PARTIAL(true, int32_t);
    }
  } else {
    if (positions_64) {
      MINIINFER_ROPE_PARTIAL(false, int64_t);
    } else {
      MINIINFER_ROPE_PARTIAL(false, int32_t);
    }
  }
#undef MINIINFER_ROPE_PARTIAL
}

}  // namespace

void Rope(ffi::TensorView q, ffi::TensorView k, ffi::TensorView cos_sin_cache,
          ffi::TensorView positions, int64_t rotary_dim, bool is_neox_style) {
  CheckCuda(q, "q");
  CheckCuda(k, "k");
  CheckCuda(cos_sin_cache, "cos_sin_cache");
  CheckCuda(positions, "positions");
  CheckContiguous(q, "q");
  CheckContiguous(k, "k");
  CheckContiguous(cos_sin_cache, "cos_sin_cache");
  CheckContiguous(positions, "positions");
  CheckSameDevice(q, k, "q", "k");
  CheckSameDevice(q, cos_sin_cache, "q", "cos_sin_cache");
  CheckSameDevice(q, positions, "q", "positions");

  TVM_FFI_CHECK(q.ndim() == 3 && k.ndim() == 3, ValueError)
      << "q and k must be [tokens, heads, head_dim]";
  TVM_FFI_CHECK(cos_sin_cache.ndim() == 2, ValueError)
      << "cos_sin_cache must be [max_position, head_dim]";
  TVM_FFI_CHECK(positions.ndim() == 1, ValueError) << "positions must be 1D";
  TVM_FFI_CHECK(SameDType(q, k), TypeError) << "q and k must have the same dtype";
  TVM_FFI_CHECK(SameDType(q, cos_sin_cache), TypeError)
      << "q and cos_sin_cache must have the same dtype";

  const DLDataType dtype = q.dtype();
  TVM_FFI_CHECK(dtype.lanes == 1 && dtype.bits == 16, TypeError) << "rope supports fp16/bf16 only";
  const DLDataType pos_dtype = positions.dtype();
  TVM_FFI_CHECK(pos_dtype.code == kDLInt && pos_dtype.lanes == 1 &&
                    (pos_dtype.bits == 32 || pos_dtype.bits == 64),
                TypeError)
      << "positions must be int32 or int64";

  const int64_t tokens = q.size(0);
  const int64_t q_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_heads = k.size(1);
  TVM_FFI_CHECK(k.size(0) == tokens, ValueError) << "k and q must have the same token count";
  TVM_FFI_CHECK(k.size(2) == head_dim, ValueError) << "k and q must have the same head_dim";
  TVM_FFI_CHECK(positions.size(0) == tokens, ValueError)
      << "positions must have one entry per token";
  TVM_FFI_CHECK(cos_sin_cache.size(1) == head_dim, ValueError)
      << "cos_sin_cache must be [max_position, head_dim]";
  TVM_FFI_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= head_dim, ValueError)
      << "rotary_dim must be a positive even number <= head_dim";
  if (tokens == 0) {
    return;
  }
  TVM_FFI_CHECK(q_heads > 0 && kv_heads > 0, ValueError) << "head counts must be positive";

  const auto* cache_ptr = static_cast<const void*>(ConstDataPtr(cos_sin_cache));
  const void* pos_ptr = ConstDataPtr(positions);
  const bool positions_64 = pos_dtype.bits == 64;
  const bool interleaved = !is_neox_style;

  ffi::CUDADeviceGuard guard(q.device().device_id);
  const cudaStream_t stream = GetCudaStream(q);

#define MINIINFER_ROPE_LAUNCH_T(T)                                                                \
  do {                                                                                            \
    if (rotary_dim == head_dim) {                                                                 \
      LaunchFull<T>(static_cast<const T*>(cache_ptr), pos_ptr, positions_64,                      \
                    static_cast<T*>(DataPtr(q)), static_cast<T*>(DataPtr(k)),                     \
                    static_cast<int>(tokens), static_cast<int>(q_heads), static_cast<int>(kv_heads), \
                    static_cast<int>(head_dim), interleaved, stream);                             \
    } else {                                                                                      \
      LaunchPartial<T>(static_cast<const T*>(cache_ptr), pos_ptr, positions_64,                   \
                       static_cast<T*>(DataPtr(q)), static_cast<T*>(DataPtr(k)),                  \
                       static_cast<int>(tokens), static_cast<int>(q_heads),                        \
                       static_cast<int>(kv_heads), static_cast<int>(head_dim),                     \
                       static_cast<int>(rotary_dim), interleaved, stream);                        \
    }                                                                                             \
  } while (0)

  if (dtype.code == kDLFloat && dtype.bits == 16) {
    MINIINFER_ROPE_LAUNCH_T(__half);
  } else if (dtype.code == kDLBfloat && dtype.bits == 16) {
    MINIINFER_ROPE_LAUNCH_T(__nv_bfloat16);
  } else {
    TVM_FFI_THROW(TypeError) << "rope got an unsupported dtype";
  }
#undef MINIINFER_ROPE_LAUNCH_T
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

}  // namespace miniinfer::kernel

TVM_FFI_DLL_EXPORT_TYPED_FUNC(rope, miniinfer::kernel::Rope);
