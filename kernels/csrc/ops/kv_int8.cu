// int8 KV cache: per-(token, kv_head) symmetric quantization of the paged K/V
// cache plus a paged decode attention that consumes it.
//
// Layout contract (identical to the fp16 `store_kv_cache` path, only narrower):
//   k_cache / v_cache  [slots, kv_heads, head_dim]  int8
//   k_scales / v_scales[slots, kv_heads]            fp32
//   slot = page * page_size + offset, page 0 reserved (never addressed)
//
// Quantization contract: for every (slot, kv_head) row of `head_dim` elements
//   scale = amax / 127   (amax = max|x|, fp32; 0 when the row is all zeros)
//   q     = clamp(round(x * (127 / amax)), -127, 127)   stored as int8
// so `x ~= q * scale`.  The scale is applied once per row (it factors out of the
// QK^T reduction), which keeps the same numerics as dequantize-then-attend.
//
// Attention (decode, one query token per request): one warp per
// (request, kv_head, sequence split) unit, K/V tiles staged in shared memory
// with `cp.async` double buffering, `kGroup` query rows per warp so a GQA group
// reuses the K/V tile it loaded, fp32 online softmax.  A request's sequence is
// split across up to 64 warps (each writing a partial online-softmax state that
// `CombineAttentionSplitsKernel` merges) because one warp per KV head cannot
// fill the device at small batch; `splits == 1` writes the output directly.
// Reads stay inside the sequence: only floor((seq_len - 1) / page_size) + 1
// pages are dereferenced and the last page only up to `seq_len % page_size`
// rows, so unwritten slots (including the reserved page 0) are never touched.
// The same tiling with a 16-bit cache dtype (`attention_kv_f16`) is the
// bandwidth control for the benchmark.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

#include "../common.h"

namespace miniinfer::kernel {

namespace {

// ---------------------------------------------------------------------------
// dtype helpers
// ---------------------------------------------------------------------------

template <typename T>
struct ToFloat;

template <>
struct ToFloat<__half> {
  __device__ static float cvt(__half value) { return __half2float(value); }
};
template <>
struct ToFloat<__nv_bfloat16> {
  __device__ static float cvt(__nv_bfloat16 value) { return __bfloat162float(value); }
};
template <>
struct ToFloat<int8_t> {
  __device__ static float cvt(int8_t value) { return static_cast<float>(value); }
};

template <typename T>
struct FromFloat;

template <>
struct FromFloat<__half> {
  __device__ static __half cvt(float value) { return __float2half_rn(value); }
};
template <>
struct FromFloat<__nv_bfloat16> {
  __device__ static __nv_bfloat16 cvt(float value) { return __float2bfloat16_rn(value); }
};

//: 16 bytes expressed in elements of T (fp16/bf16 -> 8, int8 -> 16).
template <typename T>
constexpr int kVecElems = 16 / static_cast<int>(sizeof(T));

__device__ __forceinline__ int ClampInt8(int value) {
  return value < -127 ? -127 : (value > 127 ? 127 : value);
}

__device__ __forceinline__ float WarpMax(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  return value;
}

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// ---------------------------------------------------------------------------
// Write side: quantize one K/V row per (token, head) and scatter it into the
// paged cache.  One warp owns a head: it reduces the row's absmax across the
// lane, then rounds and stores the int8 bytes.  Two passes over the row (the
// second one is an L1 hit) keep the register footprint flat for any head_dim.
// ---------------------------------------------------------------------------

constexpr int kWriteThreads = 128;

//: 16-byte chunks a lane can hold in registers while the row max is reduced.
//: Two chunks cover head_dim up to 512 for fp16/bf16, which is every shape this
//: is used with; anything wider falls back to the re-read path.
constexpr int kCachedChunks = 2;

template <typename T>
__device__ __forceinline__ void QuantizeRowInt8(const T* __restrict__ src,
                                                int8_t* __restrict__ dst,
                                                float* __restrict__ scale_out, int head_dim,
                                                int lane, bool vectorized) {
  constexpr int kElems = kVecElems<T>;
  float amax = 0.0f;
  if (vectorized) {
    const int vecs = head_dim / kElems;
    if (vecs <= 32 * kCachedChunks) {
      // One pass: keep the lane's chunks in registers so the row is read once
      // and only the absmax reduction interrupts the copy.
      float cached[kCachedChunks][kElems];
#pragma unroll
      for (int c = 0; c < kCachedChunks; ++c) {
        const int v = lane + c * 32;
        if (v < vecs) {
          T raw[kElems];
          memcpy(raw, src + v * kElems, sizeof(T) * kElems);
#pragma unroll
          for (int i = 0; i < kElems; ++i) {
            cached[c][i] = ToFloat<T>::cvt(raw[i]);
            amax = fmaxf(amax, fabsf(cached[c][i]));
          }
        }
      }
      amax = WarpMax(amax);
      const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
      if (lane == 0) {
        scale_out[0] = amax > 0.0f ? amax / 127.0f : 0.0f;
      }
#pragma unroll
      for (int c = 0; c < kCachedChunks; ++c) {
        const int v = lane + c * 32;
        if (v < vecs) {
          int8_t quantized[kElems];
#pragma unroll
          for (int i = 0; i < kElems; ++i) {
            quantized[i] = static_cast<int8_t>(
                ClampInt8(__float2int_rn(cached[c][i] * inverse)));
          }
          memcpy(dst + v * kElems, quantized, kElems);
        }
      }
      return;
    }
    // Wide rows: reduce first, then re-read the (L1-resident) row to quantize.
    for (int v = lane; v < vecs; v += 32) {
      T vals[kElems];
      memcpy(vals, src + v * kElems, sizeof(T) * kElems);
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        amax = fmaxf(amax, fabsf(ToFloat<T>::cvt(vals[i])));
      }
    }
    amax = WarpMax(amax);
    const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) {
      scale_out[0] = amax > 0.0f ? amax / 127.0f : 0.0f;
    }
    for (int v = lane; v < vecs; v += 32) {
      T vals[kElems];
      memcpy(vals, src + v * kElems, sizeof(T) * kElems);
      int8_t quantized[kElems];
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        quantized[i] =
            static_cast<int8_t>(ClampInt8(__float2int_rn(ToFloat<T>::cvt(vals[i]) * inverse)));
      }
      memcpy(dst + v * kElems, quantized, kElems);
    }
  } else {
    // head_dim not divisible by the 16-byte vector width: element-wise fallback.
    for (int i = lane; i < head_dim; i += 32) {
      amax = fmaxf(amax, fabsf(ToFloat<T>::cvt(src[i])));
    }
    amax = WarpMax(amax);
    const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) {
      scale_out[0] = amax > 0.0f ? amax / 127.0f : 0.0f;
    }
    for (int i = lane; i < head_dim; i += 32) {
      dst[i] = static_cast<int8_t>(ClampInt8(__float2int_rn(ToFloat<T>::cvt(src[i]) * inverse)));
    }
  }
}

template <typename T, typename IndexType>
__global__ __launch_bounds__(kWriteThreads) void StoreKVInt8Kernel(
    const T* __restrict__ key, const T* __restrict__ value, const IndexType* __restrict__ indices,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, int heads, int head_dim, int64_t key_stride, int64_t value_stride,
    int64_t cache_row_stride, bool vectorized) {
  const int64_t token = blockIdx.x;
  const int64_t slot = static_cast<int64_t>(__ldg(indices + token));
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;

  const T* key_row = key + token * key_stride;
  const T* value_row = value + token * value_stride;
  int8_t* k_row = k_cache + slot * cache_row_stride;
  int8_t* v_row = v_cache + slot * cache_row_stride;
  float* k_scale_row = k_scales + slot * heads;
  float* v_scale_row = v_scales + slot * heads;

  for (int head = warp; head < heads; head += warps) {
    QuantizeRowInt8(key_row + static_cast<int64_t>(head) * head_dim,
                    k_row + static_cast<int64_t>(head) * head_dim, k_scale_row + head, head_dim,
                    lane, vectorized);
    QuantizeRowInt8(value_row + static_cast<int64_t>(head) * head_dim,
                    v_row + static_cast<int64_t>(head) * head_dim, v_scale_row + head, head_dim,
                    lane, vectorized);
  }
}

// ---------------------------------------------------------------------------
// Attention side: paged decode over the int8 (or 16-bit control) cache.
// ---------------------------------------------------------------------------

constexpr int kAttnThreads = 128;
constexpr int kAttnWarps = kAttnThreads / 32;

//: KV rows staged per pipeline stage.  Warmed-up measurements on the 4060 put
//: the int8 and fp16 paths at the same optimum (16 rows, 2 stages): the int8
//: kernel issues roughly the same number of instructions per row, so shrinking
//: its tiles only adds pipeline overhead.
template <typename CacheT, int kHeadDim>
constexpr int kTileRows = (kHeadDim >= 256) ? 8 : 16;

constexpr int kStages = 2;

//: Elements of the cache row owned by one lane (head_dim / 32).
template <int kHeadDim>
constexpr int kLanesPerRow = kHeadDim / 32;

//: 16-byte chunks per cache row.
template <typename CacheT, int kHeadDim>
constexpr int kVecsPerRow = kHeadDim * static_cast<int>(sizeof(CacheT)) / 16;

//: Dynamic shared memory owned by one warp (all arrays 16-byte aligned).
template <typename CacheT, int kHeadDim>
constexpr int PerWarpSmemBytes() {
  constexpr int kRows = kTileRows<CacheT, kHeadDim>;
  constexpr int kStagesCount = kStages;
  constexpr int kTileBytes = kStagesCount * kRows * kHeadDim * static_cast<int>(sizeof(CacheT));
  constexpr int kScaleBytes = kStagesCount * kRows * static_cast<int>(sizeof(float));
  constexpr int kSlotBytes = kRows * static_cast<int>(sizeof(int32_t));
  return 2 * kTileBytes + 2 * kScaleBytes + kSlotBytes;
}

//: Load `kLanesPerRow` cache elements from a row (16B-aligned smem) as floats.
template <typename CacheT, int kL>
__device__ __forceinline__ void LoadRowFloats(const CacheT* __restrict__ src, float* out) {
  CacheT values[kL];
  memcpy(values, src, sizeof(CacheT) * kL);
#pragma unroll
  for (int i = 0; i < kL; ++i) {
    out[i] = ToFloat<CacheT>::cvt(values[i]);
  }
}

//: Per-(work item, sequence split) online-softmax state: the fp32 accumulators
//: in lane-major order followed by the running max and sum of the split.
template <int kHeadDim, int kGroup>
constexpr int SplitStateStride() {
  return kGroup * (32 * (kHeadDim / 32) + 2);
}

//: Merge `splits` partial online-softmax states into the attention output.
template <typename T, int kHeadDim, int kGroup>
__global__ __launch_bounds__(kAttnThreads) void CombineAttentionSplitsKernel(
    const float* __restrict__ workspace, T* __restrict__ out, int splits, int items_total,
    int items_per_req, int q_heads, int q_item_stride) {
  constexpr int kLanes = kLanesPerRow<kHeadDim>;
  constexpr int kStride = SplitStateStride<kHeadDim, kGroup>();
  constexpr int kAccFloats = kGroup * 32 * kLanes;
  const int lane = threadIdx.x & 31;
  const int item = blockIdx.x * kAttnWarps + (threadIdx.x >> 5);
  if (item >= items_total) {
    return;
  }
  const int request = item / items_per_req;
  const int q0 = (item - request * items_per_req) * q_item_stride;
  const float* const item_state = workspace + static_cast<int64_t>(item) * splits * kStride;
  T* const out_row =
      out + (static_cast<int64_t>(request) * q_heads + q0) * kHeadDim + lane * kLanes;

#pragma unroll
  for (int g = 0; g < kGroup; ++g) {
    float merged_max = -FLT_MAX;
    for (int s = 0; s < splits; ++s) {
      merged_max = fmaxf(merged_max, item_state[s * kStride + kAccFloats + g]);
    }
    float merged_sum = 0.0f;
    float accumulator[kLanes] = {};
    for (int s = 0; s < splits; ++s) {
      const float* const state = item_state + s * kStride;
      const float weight = __expf(state[kAccFloats + g] - merged_max);
      merged_sum = fmaf(state[kAccFloats + kGroup + g], weight, merged_sum);
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        accumulator[i] = fmaf(state[g * 32 * kLanes + lane * kLanes + i], weight, accumulator[i]);
      }
    }
    const float inverse = merged_sum > 0.0f ? 1.0f / merged_sum : 0.0f;
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
      out_row[g * kHeadDim + i] = FromFloat<T>::cvt(accumulator[i] * inverse);
    }
  }
}

template <typename T, typename CacheT, int kHeadDim, int kGroup>
__global__ __launch_bounds__(kAttnThreads) void PagedDecodeAttentionKernel(
    const T* __restrict__ q, const CacheT* __restrict__ k_cache,
    const CacheT* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens, T* __restrict__ out,
    float* __restrict__ workspace, int kv_heads, int q_heads,
    int page_size, int max_pages, int64_t q_row_stride, int items_total, int items_per_req,
    int q_item_stride, int kv_item_stride, int splits, float softmax_scale) {
  constexpr bool kQuantized = sizeof(CacheT) == 1;
  constexpr int kRows = kTileRows<CacheT, kHeadDim>;
  constexpr int kStagesCount = kStages;
  constexpr int kLanes = kLanesPerRow<kHeadDim>;
  constexpr int kVecs = kVecsPerRow<CacheT, kHeadDim>;
  constexpr int kPerWarp = PerWarpSmemBytes<CacheT, kHeadDim>();
  static_assert(kVecs % 32 == 0 || 32 % kVecs == 0, "row chunk count must divide the warp");
  static_assert(sizeof(CacheT) * kHeadDim % 16 == 0, "cache rows must be 16-byte multiples");

  extern __shared__ __align__(16) int8_t smem[];
  constexpr int kTileBytes = kStagesCount * kRows * kHeadDim * static_cast<int>(sizeof(CacheT));
  int8_t* const warp_smem = smem + static_cast<int64_t>(threadIdx.x >> 5) * kPerWarp;
  int8_t* const k_tile = warp_smem;
  int8_t* const v_tile = k_tile + kTileBytes;
  float* const k_scale_tile = reinterpret_cast<float*>(warp_smem + 2 * kTileBytes);
  float* const v_scale_tile = k_scale_tile + kStagesCount * kRows;
  int32_t* const row_slot = reinterpret_cast<int32_t*>(v_scale_tile + kStagesCount * kRows);

  const int lane = threadIdx.x & 31;
  const int item = blockIdx.x * kAttnWarps + (threadIdx.x >> 5);
  const int split = blockIdx.y;
  if (item >= items_total) {
    return;
  }
  const int request = item / items_per_req;
  const int local = item - request * items_per_req;
  const int q0 = local * q_item_stride;
  const int kv_head = local * kv_item_stride;
  const int seq_len = static_cast<int>(__ldg(seq_lens + request));
  const int64_t k_row_stride = static_cast<int64_t>(kv_heads) * kHeadDim;

  // This warp owns rows [row_begin, row_end) of the request's sequence; with
  // `splits == 1` that is the whole sequence and the output is written directly.
  // Chunks are rounded up to whole tiles, which keeps every split's row range
  // tile-aligned without the host having to read `seq_lens` back from the GPU.
  const int per_split = (seq_len + splits - 1) / splits;
  const int chunk_rows = ((per_split + kRows - 1) / kRows) * kRows;
  const int row_begin = split * chunk_rows;
  const int row_end = min(row_begin + chunk_rows, seq_len);
  const int first_tile = row_begin / kRows;
  const int num_tiles =
      row_end > row_begin ? (row_end + kRows - 1) / kRows - first_tile : 0;

  // q 只保证行内连续（模型把融合 qkv 的切分视图直接传进来），写回的 out 则必须紧凑
  // （由 Python 包装按 shape 分配）⇒ 载入与写回各用各的行步长。
  const int64_t q_base = static_cast<int64_t>(request) * q_row_stride +
                         static_cast<int64_t>(q0) * kHeadDim +
                         static_cast<int64_t>(lane) * kLanes;
  const int64_t out_base = (static_cast<int64_t>(request) * q_heads + q0) * kHeadDim +
                           static_cast<int64_t>(lane) * kLanes;

  float qf[kGroup][kLanes];
#pragma unroll
  for (int g = 0; g < kGroup; ++g) {
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
      qf[g][i] = ToFloat<T>::cvt(q[q_base + static_cast<int64_t>(g) * kHeadDim + i]);
    }
  }

  // Stage `tile` into `stage`: K/V rows through cp.async, the per-(token,head)
  // scales through 4-byte cp.async, and the logical row -> slot map for the
  // tile.  Rows at or past `seq_len` are never issued, so the cache bytes past
  // the sequence are never touched (they may hold uninitialized garbage).
  auto issue_tile = [&](int tile, int stage) {
    const int global_tile = first_tile + tile;
    const int t0 = global_tile * kRows;
    const int rows = min(kRows, row_end - t0);
    if (rows <= 0) {
      return;
    }
    if (lane < rows) {
      const int t = t0 + lane;
      const int page = t / page_size;
      const int offset = t - page * page_size;
      row_slot[lane] = static_cast<int32_t>(__ldg(page_table + request * max_pages + page)) *
                           page_size +
                       offset;
    }
    __syncwarp();
    const int64_t stage_bytes =
        static_cast<int64_t>(stage) * kRows * kHeadDim * static_cast<int>(sizeof(CacheT));
    int8_t* const k_stage_tile = k_tile + stage_bytes;
    int8_t* const v_stage_tile = v_tile + stage_bytes;
    const int8_t* const k_cache_bytes = reinterpret_cast<const int8_t*>(k_cache);
    const int8_t* const v_cache_bytes = reinterpret_cast<const int8_t*>(v_cache);
    // Byte offset of this warp's KV head inside a cache row; the lane's own
    // element slice belongs to the compute phase, not to the 16-byte chunks.
    const int64_t cache_head_bytes =
        static_cast<int64_t>(kv_head) * kHeadDim * static_cast<int>(sizeof(CacheT));
    for (int i = lane; i < rows * kVecs; i += 32) {
      const int r = i / kVecs;
      const int v = i - r * kVecs;
      const int64_t row_bytes =
          static_cast<int64_t>(row_slot[r]) * k_row_stride * static_cast<int>(sizeof(CacheT));
      const int64_t row_offset =
          static_cast<int64_t>(r) * kHeadDim * static_cast<int>(sizeof(CacheT)) + v * 16;
      __pipeline_memcpy_async(k_stage_tile + row_offset,
                              k_cache_bytes + row_bytes + cache_head_bytes + v * 16, 16);
      __pipeline_memcpy_async(v_stage_tile + row_offset,
                              v_cache_bytes + row_bytes + cache_head_bytes + v * 16, 16);
    }
    if constexpr (kQuantized) {
      for (int r = lane; r < rows; r += 32) {
        const int64_t scale_index = static_cast<int64_t>(row_slot[r]) * kv_heads + kv_head;
        __pipeline_memcpy_async(k_scale_tile + static_cast<int64_t>(stage) * kRows + r,
                                k_scales + scale_index, 4);
        __pipeline_memcpy_async(v_scale_tile + static_cast<int64_t>(stage) * kRows + r,
                                v_scales + scale_index, 4);
      }
    }
  };

  float acc_o[kGroup][kLanes];
  float running_max[kGroup];
  float running_sum[kGroup];
#pragma unroll
  for (int g = 0; g < kGroup; ++g) {
    running_max[g] = -FLT_MAX;
    running_sum[g] = 0.0f;
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
      acc_o[g][i] = 0.0f;
    }
  }

  // Prime `kStagesCount - 1` tiles ahead; every iteration then commits exactly
  // one group (an empty one at the tail) so a single wait depth drains the tile
  // being computed while keeping the rest in flight.
#pragma unroll
  for (int prime = 0; prime < kStagesCount - 1; ++prime) {
    if (prime < num_tiles) {
      issue_tile(prime, prime % kStagesCount);
    }
    __pipeline_commit();
  }

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int stage = tile % kStagesCount;
    const int ahead = tile + kStagesCount - 1;
    if (ahead < num_tiles) {
      issue_tile(ahead, ahead % kStagesCount);
    }
    __pipeline_commit();
    __pipeline_wait_prior(kStagesCount - 1);
    __syncwarp();

    const CacheT* k_stage = reinterpret_cast<const CacheT*>(
        k_tile + static_cast<int64_t>(stage) * kRows * kHeadDim * sizeof(CacheT));
    const CacheT* v_stage = reinterpret_cast<const CacheT*>(
        v_tile + static_cast<int64_t>(stage) * kRows * kHeadDim * sizeof(CacheT));
    const float* k_scales_stage = k_scale_tile + static_cast<int64_t>(stage) * kRows;
    const float* v_scales_stage = v_scale_tile + static_cast<int64_t>(stage) * kRows;

    const int rows = min(kRows, row_end - (first_tile + tile) * kRows);
    // Two rows in flight: the warp-wide reductions and the exp chain of one row
    // cover the dependency stalls of the other.
#pragma unroll 2
    for (int r = 0; r < rows; ++r) {
      const CacheT* k_row = k_stage + r * kHeadDim + static_cast<int64_t>(lane) * kLanes;
      float kf[kLanes];
      LoadRowFloats<CacheT, kLanes>(k_row, kf);
      float dot[kGroup];
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kLanes; ++i) {
          partial = fmaf(qf[g][i], kf[i], partial);
        }
        dot[g] = WarpSum(partial);
      }

      const CacheT* v_row = v_stage + r * kHeadDim + static_cast<int64_t>(lane) * kLanes;
      float vf[kLanes];
      LoadRowFloats<CacheT, kLanes>(v_row, vf);

      const float k_scale = kQuantized ? k_scales_stage[r] : 1.0f;
      const float v_scale = kQuantized ? v_scales_stage[r] : 1.0f;
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const float score = dot[g] * k_scale * softmax_scale;
        const float new_max = fmaxf(running_max[g], score);
        const float alpha = __expf(running_max[g] - new_max);
        const float probability = __expf(score - new_max);
        const float scaled_probability = probability * v_scale;
        running_max[g] = new_max;
        running_sum[g] = running_sum[g] * alpha + probability;
#pragma unroll
        for (int i = 0; i < kLanes; ++i) {
          acc_o[g][i] = fmaf(acc_o[g][i], alpha, scaled_probability * vf[i]);
        }
      }
    }
  }

  if (splits == 1) {
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
      const float inverse = running_sum[g] > 0.0f ? 1.0f / running_sum[g] : 0.0f;
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        out[out_base + static_cast<int64_t>(g) * kHeadDim + i] =
            FromFloat<T>::cvt(acc_o[g][i] * inverse);
      }
    }
    return;
  }

  // Sequence split: hand the online-softmax state to the merge kernel.
  constexpr int kAccFloats = kGroup * 32 * kLanes;
  float* const state =
      workspace + (static_cast<int64_t>(item) * splits + split) * SplitStateStride<kHeadDim, kGroup>();
#pragma unroll
  for (int g = 0; g < kGroup; ++g) {
#pragma unroll
    for (int i = 0; i < kLanes; ++i) {
      state[g * 32 * kLanes + lane * kLanes + i] = acc_o[g][i];
    }
  }
  if (lane < kGroup) {
    state[kAccFloats + lane] = running_max[lane];
    state[kAccFloats + kGroup + lane] = running_sum[lane];
  }
}

struct AttentionShape {
  int requests;
  int q_heads;
  int kv_heads;
  int head_dim;
  int group;
  int page_size;
  int max_pages;
  int64_t q_row_stride;
  int items_per_req;
  int q_item_stride;
  int kv_item_stride;
  int splits;
  float softmax_scale;
};

template <typename T, typename CacheT, int kHeadDim, int kGroup>
void LaunchAttentionGroup(const AttentionShape& shape, const void* q, const void* k_cache,
                          const void* v_cache, const void* k_scales, const void* v_scales,
                          const void* page_table, const void* seq_lens, void* out, void* workspace,
                          cudaStream_t stream) {
  const bool fused = kGroup == shape.group;
  const int items_per_req = fused ? shape.kv_heads : shape.q_heads;
  const int q_stride = fused ? kGroup : 1;
  const int kv_stride = fused ? 1 : shape.group;
  const int items_total = shape.requests * items_per_req;
  const int smem_bytes = kAttnWarps * PerWarpSmemBytes<CacheT, kHeadDim>();
  auto* kernel = &PagedDecodeAttentionKernel<T, CacheT, kHeadDim, kGroup>;
  if (smem_bytes > 48 * 1024) {
    TVM_FFI_CHECK_CUDA_ERROR(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }
  const int blocks = (items_total + kAttnWarps - 1) / kAttnWarps;
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(shape.splits));
  kernel<<<grid, kAttnThreads, smem_bytes, stream>>>(
      static_cast<const T*>(q), static_cast<const CacheT*>(k_cache),
      static_cast<const CacheT*>(v_cache), static_cast<const float*>(k_scales),
      static_cast<const float*>(v_scales), static_cast<const int32_t*>(page_table),
      static_cast<const int32_t*>(seq_lens), static_cast<T*>(out),
      static_cast<float*>(workspace), shape.kv_heads, shape.q_heads, shape.page_size,
      shape.max_pages, shape.q_row_stride, items_total, items_per_req, q_stride, kv_stride,
      shape.splits, shape.softmax_scale);

  if (shape.splits > 1) {
    CombineAttentionSplitsKernel<T, kHeadDim, kGroup>
        <<<blocks, kAttnThreads, 0, stream>>>(static_cast<const float*>(workspace),
                                              static_cast<T*>(out), shape.splits, items_total,
                                              items_per_req, shape.q_heads, q_stride);
  }
}

template <typename T, typename CacheT>
bool LaunchAttention(const AttentionShape& shape, const void* q, const void* k_cache,
                     const void* v_cache, const void* k_scales, const void* v_scales,
                     const void* page_table, const void* seq_lens, void* out, void* workspace,
                     cudaStream_t stream) {
  const int group = shape.group;
#define MINIINFER_ATTN_GROUP(DIM)                                                                 \
  if (group == 2) {                                                                               \
    LaunchAttentionGroup<T, CacheT, DIM, 2>(shape, q, k_cache, v_cache, k_scales, v_scales,       \
                                            page_table, seq_lens, out, workspace, stream);        \
  } else if (group == 4) {                                                                        \
    LaunchAttentionGroup<T, CacheT, DIM, 4>(shape, q, k_cache, v_cache, k_scales, v_scales,       \
                                            page_table, seq_lens, out, workspace, stream);        \
  } else {                                                                                        \
    LaunchAttentionGroup<T, CacheT, DIM, 1>(shape, q, k_cache, v_cache, k_scales, v_scales,       \
                                            page_table, seq_lens, out, workspace, stream);        \
  }
  switch (shape.head_dim) {
    case 64:
      MINIINFER_ATTN_GROUP(64);
      return true;
    case 128:
      MINIINFER_ATTN_GROUP(128);
      return true;
    case 256:
      MINIINFER_ATTN_GROUP(256);
      return true;
    default:
      break;
  }
#undef MINIINFER_ATTN_GROUP
  return false;
}

// ---------------------------------------------------------------------------
// Attention side: paged causal *extend* over the int8 cache.
//
// One CTA owns a window of `kQRows` consecutive rows of the packed query tensor
// (`qo_indptr` packs the batch without padding, so a window may straddle request
// boundaries) and one head item: a KV head when the GQA group matches the
// instantiated group, otherwise a single query head.  The CTA walks its window
// in maximal same-request runs; a run is scanned with a *single* pass over the
// request's K/V pages, its `run_rows * kGroup` (query row, query head) pairs all
// reading the same shared-memory tile.  That sharing is what keeps the traffic
// at one prefix per pair group instead of one prefix per query row.
//
// A run's KV upper bound is the position of its deepest row, so rows past the
// causal diagonal are never staged, and the tile that straddles the diagonal
// applies the per-row mask (`kv_pos <= pos(row)`); the frame around it is
// unmasked.  `head_dim / 32` elements per lane, `WarpSum` across the warp and
// fp32 online softmax follow the decode kernel exactly.
// ---------------------------------------------------------------------------

//: (query row, query head) pairs a warp keeps live in registers.  The pairs of a
//: run are scored against one shared pass over the K/V pages, so this is the
//: K/V sharing factor of the tiling; it is bounded by the fp32 q/accumulator
//: fragments (`2 * head_dim / 32 + 2` registers per pair per lane).  The values
//: below are measured optima on the 4060: the warp-reduction-heavy inner loop
//: buys more from the occupancy a small fragment set leaves than it loses from
//: the shorter sharing, so the sharing factor stays modest (12-24 pairs per CTA).
template <int kHeadDim>
constexpr int kExtendPairsPerWarp = (kHeadDim >= 256) ? 6 : ((kHeadDim <= 64) ? 4 : 3);

//: Per-warp live state of one run: the query fragments, the fp32 output
//: accumulator, the online-softmax statistics and the causal position of every
//: owned pair.  Indices must stay compile-time constants (every loop over the
//: slots or the lanes is fully unrolled) so the arrays live in registers.
template <int kHeadDim>
struct ExtendPairState {
  static constexpr int kLanes = kLanesPerRow<kHeadDim>;
  static constexpr int kSlots = kExtendPairsPerWarp<kHeadDim>;
  float q[kSlots][kLanes];
  float acc[kSlots][kLanes];
  float row_max[kSlots];
  float row_sum[kSlots];
  int mask_pos[kSlots];
  int warp;
  int pairs;
};

//: Physical slot of the logical KV row `kv_pos` of the request's page table.
//: `kv_pos` stays below the sequence length, so the reserved page 0 is never
//: addressed.
__device__ __forceinline__ int64_t ExtendSlotOf(const int32_t* __restrict__ pages, int kv_pos,
                                                int page_size) {
  const int page = kv_pos / page_size;
  return static_cast<int64_t>(__ldg(pages + page)) * page_size + (kv_pos - page * page_size);
}

//: Index of the request owning global query row `row`.  `qo_indptr` is
//: non-decreasing, so the upper bound also skips empty requests.
__device__ __forceinline__ int ExtendRequestOfRow(const int32_t* __restrict__ qo_indptr,
                                                  int requests, int64_t row) {
  int lo = 0;  // invariant: qo_indptr[lo] <= row
  int hi = requests;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (static_cast<int64_t>(__ldg(qo_indptr + mid)) <= row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

//: Score one K/V tile against every pair the warp owns.  `kMask` selects the
//: diagonal tile: there each pair drops the KV rows past its own causal
//: position, while fully-below tiles skip the comparison entirely.
template <bool kMask, int kHeadDim>
__device__ __forceinline__ void ExtendScanTile(ExtendPairState<kHeadDim>& state,
                                               const int8_t* __restrict__ k_stage,
                                               const int8_t* __restrict__ v_stage,
                                               const float* __restrict__ k_scale_stage,
                                               const float* __restrict__ v_scale_stage,
                                               int rows_loaded, int t0, int lane,
                                               float softmax_scale) {
  constexpr int kLanes = ExtendPairState<kHeadDim>::kLanes;
  constexpr int kSlots = ExtendPairState<kHeadDim>::kSlots;
#pragma unroll 2
  for (int r = 0; r < rows_loaded; ++r) {
    const int64_t element = static_cast<int64_t>(r) * kHeadDim + lane * kLanes;
    float kf[kLanes];
    LoadRowFloats<int8_t, kLanes>(k_stage + element, kf);
    float vf[kLanes];
    LoadRowFloats<int8_t, kLanes>(v_stage + element, vf);
    const int kv_pos = t0 + r;
    const float k_scale = k_scale_stage[r] * softmax_scale;
    const float v_scale = v_scale_stage[r];
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
      if (state.warp + s * kAttnWarps >= state.pairs) {
        continue;
      }
      if (kMask && kv_pos > state.mask_pos[s]) {
        continue;
      }
      float partial = 0.0f;
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        partial = fmaf(state.q[s][i], kf[i], partial);
      }
      const float score = WarpSum(partial) * k_scale;
      const float next_max = fmaxf(state.row_max[s], score);
      const float alpha = __expf(state.row_max[s] - next_max);
      const float probability = __expf(score - next_max);
      state.row_max[s] = next_max;
      state.row_sum[s] = state.row_sum[s] * alpha + probability;
      const float scaled = probability * v_scale;
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        state.acc[s][i] = fmaf(state.acc[s][i], alpha, scaled * vf[i]);
      }
    }
  }
}

template <typename T, int kHeadDim, int kGroup>
__global__ __launch_bounds__(kAttnThreads) void PagedExtendAttentionInt8Kernel(
    const T* __restrict__ q, const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ seq_lens,
    T* __restrict__ out, int total_q, int requests, int kv_heads, int q_heads, int group,
    int page_size, int max_pages, int64_t q_row_stride, float softmax_scale) {
  constexpr int kRows = kTileRows<int8_t, kHeadDim>;
  constexpr int kStagesCount = kStages;
  constexpr int kLanes = kLanesPerRow<kHeadDim>;
  constexpr int kVecs = kVecsPerRow<int8_t, kHeadDim>;
  constexpr int kSlots = kExtendPairsPerWarp<kHeadDim>;
  constexpr int kQRows = kAttnWarps * kSlots / kGroup;
  static_assert(kQRows >= 1, "the CTA window must hold at least one query row");
  static_assert(kAttnWarps * kSlots % kGroup == 0, "pairs must divide over the GQA group");
  static_assert(kVecs % 32 == 0 || 32 % kVecs == 0, "row chunk count must divide the warp");

  __shared__ __align__(16) int8_t k_tile[kStagesCount * kRows * kHeadDim];
  __shared__ __align__(16) int8_t v_tile[kStagesCount * kRows * kHeadDim];
  __shared__ float k_scale_tile[kStagesCount * kRows];
  __shared__ float v_scale_tile[kStagesCount * kRows];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int item = blockIdx.y;
  const int q_head_base = item * kGroup;
  // Fused (`kGroup == group`): one item per KV head.  Otherwise the CTA owns a
  // single query head of an arbitrary group.
  const int kv_head = q_head_base / group;
  const int64_t out_row_stride = static_cast<int64_t>(q_heads) * kHeadDim;
  const int64_t cache_row_stride = static_cast<int64_t>(kv_heads) * kHeadDim;
  const int64_t row_begin = static_cast<int64_t>(blockIdx.x) * kQRows;
  const int64_t row_end = min(row_begin + kQRows, static_cast<int64_t>(total_q));

  for (int64_t row = row_begin; row < row_end;) {
    const int request = ExtendRequestOfRow(qo_indptr, requests, row);
    const int64_t req_end = __ldg(qo_indptr + request + 1);
    const int64_t seg_end = min(row_end, req_end);
    const int seq_len = static_cast<int>(__ldg(seq_lens + request));
    // Absolute KV positions of the run's first and deepest query rows.
    const int pos_first = seq_len - static_cast<int>(req_end - row);
    const int pos_last = seq_len - static_cast<int>(req_end - seg_end + 1);
    const int pairs = static_cast<int>(seg_end - row) * kGroup;
    const int num_tiles = (pos_last + kRows) / kRows;
    const int32_t* const request_pages =
        page_table + static_cast<int64_t>(request) * max_pages;

    ExtendPairState<kHeadDim> state;
    state.warp = warp;
    state.pairs = pairs;
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
      const int pair = warp + s * kAttnWarps;
      state.row_max[s] = -FLT_MAX;
      state.row_sum[s] = 0.0f;
      state.mask_pos[s] = -1;
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        state.q[s][i] = 0.0f;
        state.acc[s][i] = 0.0f;
      }
      if (pair < pairs) {
        const int row_in_run = pair / kGroup;
        const int head = q_head_base + (pair - row_in_run * kGroup);
        const T* const q_src = q + (row + row_in_run) * q_row_stride +
                               static_cast<int64_t>(head) * kHeadDim + lane * kLanes;
#pragma unroll
        for (int i = 0; i < kLanes; ++i) {
          state.q[s][i] = ToFloat<T>::cvt(q_src[i]);
        }
        state.mask_pos[s] = pos_first + row_in_run;
      }
    }

    // Stage one K/V tile: all `kAttnThreads` threads split the 16-byte chunks
    // and the per-(slot, head) scales.  Rows past `pos_last` are never issued.
    auto issue_tile = [&](int tile, int stage) {
      const int t0 = tile * kRows;
      const int rows_loaded = min(kRows, pos_last + 1 - t0);
      if (rows_loaded <= 0) {
        return;
      }
      int8_t* const k_stage = k_tile + static_cast<int64_t>(stage) * kRows * kHeadDim;
      int8_t* const v_stage = v_tile + static_cast<int64_t>(stage) * kRows * kHeadDim;
      for (int i = threadIdx.x; i < rows_loaded * kVecs; i += kAttnThreads) {
        const int r = i / kVecs;
        const int chunk = i - r * kVecs;
        const int64_t slot = ExtendSlotOf(request_pages, t0 + r, page_size);
        const int64_t row_bytes =
            slot * cache_row_stride + static_cast<int64_t>(kv_head) * kHeadDim + chunk * 16;
        const int64_t dst = static_cast<int64_t>(r) * kHeadDim + chunk * 16;
        __pipeline_memcpy_async(k_stage + dst, k_cache + row_bytes, 16);
        __pipeline_memcpy_async(v_stage + dst, v_cache + row_bytes, 16);
      }
      for (int r = threadIdx.x; r < rows_loaded; r += kAttnThreads) {
        const int64_t scale_index =
            ExtendSlotOf(request_pages, t0 + r, page_size) * kv_heads + kv_head;
        __pipeline_memcpy_async(k_scale_tile + stage * kRows + r, k_scales + scale_index, 4);
        __pipeline_memcpy_async(v_scale_tile + stage * kRows + r, v_scales + scale_index, 4);
      }
    };

#pragma unroll
    for (int prime = 0; prime < kStagesCount - 1; ++prime) {
      if (prime < num_tiles) {
        issue_tile(prime, prime % kStagesCount);
      }
      __pipeline_commit();
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
      const int stage = tile % kStagesCount;
      const int ahead = tile + kStagesCount - 1;
      if (ahead < num_tiles) {
        issue_tile(ahead, ahead % kStagesCount);
      }
      __pipeline_commit();
      __pipeline_wait_prior(kStagesCount - 1);
      __syncthreads();

      const int t0 = tile * kRows;
      const int rows_loaded = min(kRows, pos_last + 1 - t0);
      const int8_t* const k_stage =
          k_tile + static_cast<int64_t>(stage) * kRows * kHeadDim;
      const int8_t* const v_stage =
          v_tile + static_cast<int64_t>(stage) * kRows * kHeadDim;
      const float* const k_scale_stage = k_scale_tile + static_cast<int64_t>(stage) * kRows;
      const float* const v_scale_stage = v_scale_tile + static_cast<int64_t>(stage) * kRows;
      if (t0 + rows_loaded - 1 <= pos_first) {
        ExtendScanTile<false>(state, k_stage, v_stage, k_scale_stage, v_scale_stage,
                              rows_loaded, t0, lane, softmax_scale);
      } else {
        ExtendScanTile<true>(state, k_stage, v_stage, k_scale_stage, v_scale_stage,
                             rows_loaded, t0, lane, softmax_scale);
      }
      __syncthreads();
    }
    // Drain the trailing (possibly empty) group before the next run reuses the
    // stages; the per-tile barrier above has already retired every read.
    __pipeline_wait_prior(0);

#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
      const int pair = warp + s * kAttnWarps;
      if (pair >= pairs) {
        continue;
      }
      const int row_in_run = pair / kGroup;
      const int head = q_head_base + (pair - row_in_run * kGroup);
      const float inverse = state.row_sum[s] > 0.0f ? 1.0f / state.row_sum[s] : 0.0f;
      T* const out_row = out + (row + row_in_run) * out_row_stride +
                         static_cast<int64_t>(head) * kHeadDim + lane * kLanes;
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        out_row[i] = FromFloat<T>::cvt(state.acc[s][i] * inverse);
      }
    }
    row = seg_end;
  }
}

struct AttentionExtendShape {
  int total_q;
  int requests;
  int q_heads;
  int kv_heads;
  int head_dim;
  int group;
  int page_size;
  int max_pages;
  int64_t q_row_stride;
  float softmax_scale;
};

template <typename T, int kHeadDim, int kGroup>
void LaunchExtendGroup(const AttentionExtendShape& shape, const void* q, const void* k_cache,
                       const void* v_cache, const void* k_scales, const void* v_scales,
                       const void* qo_indptr, const void* page_table, const void* seq_lens,
                       void* out, cudaStream_t stream) {
  constexpr int kQRows = kAttnWarps * kExtendPairsPerWarp<kHeadDim> / kGroup;
  const bool fused = kGroup == shape.group;
  const int items = fused ? shape.kv_heads : shape.q_heads;
  const int64_t blocks = (static_cast<int64_t>(shape.total_q) + kQRows - 1) / kQRows;
  if (blocks == 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(items));
  PagedExtendAttentionInt8Kernel<T, kHeadDim, kGroup><<<grid, kAttnThreads, 0, stream>>>(
      static_cast<const T*>(q), static_cast<const int8_t*>(k_cache),
      static_cast<const int8_t*>(v_cache), static_cast<const float*>(k_scales),
      static_cast<const float*>(v_scales), static_cast<const int32_t*>(qo_indptr),
      static_cast<const int32_t*>(page_table), static_cast<const int32_t*>(seq_lens),
      static_cast<T*>(out), shape.total_q, shape.requests, shape.kv_heads, shape.q_heads,
      shape.group, shape.page_size, shape.max_pages, shape.q_row_stride, shape.softmax_scale);
}

template <typename T>
bool LaunchExtendAttention(const AttentionExtendShape& shape, const void* q, const void* k_cache,
                           const void* v_cache, const void* k_scales, const void* v_scales,
                           const void* qo_indptr, const void* page_table, const void* seq_lens,
                           void* out, cudaStream_t stream) {
  const int group = shape.group;
#define MINIINFER_EXTEND_GROUP(DIM)                                                                \
  if (group == 2) {                                                                                \
    LaunchExtendGroup<T, DIM, 2>(shape, q, k_cache, v_cache, k_scales, v_scales, qo_indptr,         \
                                 page_table, seq_lens, out, stream);                               \
  } else if (group == 4) {                                                                         \
    LaunchExtendGroup<T, DIM, 4>(shape, q, k_cache, v_cache, k_scales, v_scales, qo_indptr,         \
                                 page_table, seq_lens, out, stream);                               \
  } else {                                                                                         \
    LaunchExtendGroup<T, DIM, 1>(shape, q, k_cache, v_cache, k_scales, v_scales, qo_indptr,         \
                                 page_table, seq_lens, out, stream);                               \
  }
  switch (shape.head_dim) {
    case 64:
      MINIINFER_EXTEND_GROUP(64);
      return true;
    case 128:
      MINIINFER_EXTEND_GROUP(128);
      return true;
    case 256:
      MINIINFER_EXTEND_GROUP(256);
      return true;
    default:
      break;
  }
#undef MINIINFER_EXTEND_GROUP
  return false;
}

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------

void StoreKVCacheInt8(ffi::TensorView k_cache, ffi::TensorView k_scales,
                      ffi::TensorView v_cache, ffi::TensorView v_scales,
                      ffi::TensorView indices, ffi::TensorView key, ffi::TensorView value) {
  const std::pair<ffi::TensorView, const char*> tensors[] = {
      {k_cache, "k_cache"}, {k_scales, "k_scales"}, {v_cache, "v_cache"},
      {v_scales, "v_scales"}, {indices, "indices"}, {key, "key"},
      {value, "value"}};
  for (const auto& [tensor, name] : tensors) {
    CheckCuda(tensor, name);
    CheckSameDevice(k_cache, tensor, "k_cache", name);
  }
  // 目标 cache / scales / indices 必须紧凑（内核按紧凑行步长写）；key/value 是模型融合
  // qkv 的切分视图，行间可以带 stride —— 行内连续即可，内核消费 `stride(0)`。
  CheckContiguous(k_cache, "k_cache");
  CheckContiguous(k_scales, "k_scales");
  CheckContiguous(v_cache, "v_cache");
  CheckContiguous(v_scales, "v_scales");
  CheckContiguous(indices, "indices");
  TVM_FFI_CHECK(key.ndim() == 3 && value.ndim() == 3, ValueError)
      << "store_kv_cache_int8: key/value must be [tokens, kv_heads, head_dim]";
  TVM_FFI_CHECK(indices.ndim() == 1, ValueError) << "store_kv_cache_int8: indices must be 1-D";
  CheckRowsContiguous(key, "key");
  CheckRowsContiguous(value, "value");

  const DLDataType key_dtype = key.dtype();
  const bool supported = key_dtype.lanes == 1 && key_dtype.bits == 16 &&
                         (key_dtype.code == kDLFloat || key_dtype.code == kDLBfloat);
  TVM_FFI_CHECK(supported, TypeError) << "store_kv_cache_int8: key/value must be fp16 or bf16";
  TVM_FFI_CHECK(SameDType(key, value), TypeError) << "store_kv_cache_int8: key/value dtype mismatch";
  const DLDataType cache_dtype = k_cache.dtype();
  TVM_FFI_CHECK(cache_dtype.code == kDLInt && cache_dtype.bits == 8 && cache_dtype.lanes == 1,
                TypeError)
      << "store_kv_cache_int8: k_cache/v_cache must be int8";
  const DLDataType scale_dtype = k_scales.dtype();
  TVM_FFI_CHECK(scale_dtype.code == kDLFloat && scale_dtype.bits == 32 && scale_dtype.lanes == 1,
                TypeError)
      << "store_kv_cache_int8: scales must be fp32";
  const DLDataType index_dtype = indices.dtype();
  TVM_FFI_CHECK(index_dtype.code == kDLInt && index_dtype.lanes == 1 &&
                    (index_dtype.bits == 32 || index_dtype.bits == 64),
                TypeError)
      << "store_kv_cache_int8: indices must be int32 or int64";

  const int64_t num_tokens = key.size(0);
  const int64_t heads = key.size(1);
  const int64_t head_dim = key.size(2);
  TVM_FFI_CHECK(value.size(0) == num_tokens && value.size(1) == heads && value.size(2) == head_dim,
                ValueError)
      << "store_kv_cache_int8: key and value must have the same shape";
  TVM_FFI_CHECK(indices.size(0) == num_tokens, ValueError)
      << "store_kv_cache_int8: indices must have one entry per token";
  TVM_FFI_CHECK(k_cache.ndim() == 3 && v_cache.ndim() == 3, ValueError)
      << "store_kv_cache_int8: caches must be [slots, kv_heads, head_dim]";
  TVM_FFI_CHECK(k_cache.size(0) == v_cache.size(0) && k_cache.size(1) == heads &&
                    k_cache.size(2) == head_dim && v_cache.size(1) == heads &&
                    v_cache.size(2) == head_dim,
                ValueError)
      << "store_kv_cache_int8: cache shape must match key/value rows";
  TVM_FFI_CHECK(k_scales.ndim() == 2 && v_scales.ndim() == 2, ValueError)
      << "store_kv_cache_int8: scales must be [slots, kv_heads]";
  TVM_FFI_CHECK(k_scales.size(0) == k_cache.size(0) && k_scales.size(1) == heads &&
                    v_scales.size(0) == k_cache.size(0) && v_scales.size(1) == heads,
                ValueError)
      << "store_kv_cache_int8: scale shape must match the cache";
  TVM_FFI_CHECK(heads > 0 && head_dim > 0 && k_cache.size(0) > 0, ValueError)
      << "store_kv_cache_int8: empty shapes are not supported";

  if (num_tokens == 0) {
    return;
  }
  TVM_FFI_CHECK(num_tokens <= static_cast<int64_t>(UINT32_MAX), ValueError)
      << "store_kv_cache_int8: too many tokens for a CUDA grid";
  TVM_FFI_CHECK(heads <= INT32_MAX && head_dim <= INT32_MAX, ValueError)
      << "store_kv_cache_int8: dimensions must fit in a 32-bit int";

  const uintptr_t key_align = reinterpret_cast<uintptr_t>(ConstDataPtr(key)) |
                              reinterpret_cast<uintptr_t>(ConstDataPtr(value));
  const bool vectorized = key_dtype.bits == 16 && head_dim % kVecElems<__half> == 0 &&
                          (key.stride(0) * 2) % 16 == 0 && (value.stride(0) * 2) % 16 == 0 &&
                          (key_align & 0xF) == 0 &&
                          (reinterpret_cast<uintptr_t>(DataPtr(k_cache)) & 0x7) == 0 &&
                          (reinterpret_cast<uintptr_t>(DataPtr(v_cache)) & 0x7) == 0;

  const ffi::CUDADeviceGuard guard(key.device().device_id);
  const cudaStream_t stream = GetCudaStream(key);
  const int64_t cache_row_stride = heads * head_dim;
  const auto launch = [&](auto index_tag) {
    using IndexType = decltype(index_tag);
    const int threads = static_cast<int>(std::min<int64_t>(kWriteThreads, 32 * heads));
    if (key.dtype().code == kDLFloat) {
      StoreKVInt8Kernel<__half, IndexType><<<static_cast<unsigned>(num_tokens), threads, 0, stream>>>(
          static_cast<const __half*>(ConstDataPtr(key)),
          static_cast<const __half*>(ConstDataPtr(value)),
          static_cast<const IndexType*>(ConstDataPtr(indices)),
          static_cast<int8_t*>(DataPtr(k_cache)), static_cast<int8_t*>(DataPtr(v_cache)),
          static_cast<float*>(DataPtr(k_scales)), static_cast<float*>(DataPtr(v_scales)),
          static_cast<int>(heads), static_cast<int>(head_dim), key.stride(0), value.stride(0),
          cache_row_stride, vectorized);
    } else {
      StoreKVInt8Kernel<__nv_bfloat16, IndexType>
          <<<static_cast<unsigned>(num_tokens), threads, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(ConstDataPtr(key)),
              static_cast<const __nv_bfloat16*>(ConstDataPtr(value)),
              static_cast<const IndexType*>(ConstDataPtr(indices)),
              static_cast<int8_t*>(DataPtr(k_cache)), static_cast<int8_t*>(DataPtr(v_cache)),
              static_cast<float*>(DataPtr(k_scales)), static_cast<float*>(DataPtr(v_scales)),
              static_cast<int>(heads), static_cast<int>(head_dim), key.stride(0), value.stride(0),
              cache_row_stride, vectorized);
    }
  };
  if (index_dtype.bits == 32) {
    launch(int32_t{});
  } else {
    launch(int64_t{});
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

// Shared validation/dispatch for the paged decode attention.
void AttentionDispatch(ffi::TensorView q, ffi::TensorView k_cache, ffi::TensorView v_cache,
                       ffi::TensorView k_scales, ffi::TensorView v_scales,
                       ffi::TensorView page_table, ffi::TensorView seq_lens, ffi::TensorView out,
                       ffi::TensorView workspace, int64_t page_size, double softmax_scale,
                       int64_t splits, bool quantized) {
  const std::pair<ffi::TensorView, const char*> tensors[] = {
      {k_cache, "k_cache"}, {v_cache, "v_cache"}, {page_table, "page_table"},
      {seq_lens, "seq_lens"}, {out, "out"}};
  for (const auto& [tensor, name] : tensors) {
    CheckCuda(tensor, name);
    CheckContiguous(tensor, name);
  }
  // q 允许行间带 stride（融合 qkv 的切分视图）：行内连续即可；out 仍必须紧凑。
  CheckCuda(q, "q");
  CheckRowsContiguous(q, "q");
  for (const auto& [tensor, name] : tensors) {
    CheckSameDevice(q, tensor, "q", name);
  }
  if (quantized) {
    CheckCuda(k_scales, "k_scales");
    CheckContiguous(k_scales, "k_scales");
    CheckCuda(v_scales, "v_scales");
    CheckContiguous(v_scales, "v_scales");
    CheckSameDevice(q, k_scales, "q", "k_scales");
    CheckSameDevice(q, v_scales, "q", "v_scales");
  }

  TVM_FFI_CHECK(q.ndim() == 3 && out.ndim() == 3, ValueError)
      << "attention_kv: q/out must be [requests, q_heads, head_dim]";
  TVM_FFI_CHECK(SameDType(q, out), TypeError) << "attention_kv: q and out must share a dtype";
  const DLDataType q_dtype = q.dtype();
  TVM_FFI_CHECK(q_dtype.lanes == 1 && q_dtype.bits == 16 &&
                    (q_dtype.code == kDLFloat || q_dtype.code == kDLBfloat),
                TypeError)
      << "attention_kv: q/out must be fp16 or bf16";
  TVM_FFI_CHECK(out.size(0) == q.size(0) && out.size(1) == q.size(1) && out.size(2) == q.size(2),
                ValueError)
      << "attention_kv: out must have the same shape as q";
  TVM_FFI_CHECK(k_cache.ndim() == 3 && v_cache.ndim() == 3, ValueError)
      << "attention_kv: caches must be [slots, kv_heads, head_dim]";
  TVM_FFI_CHECK(k_cache.size(0) == v_cache.size(0) && k_cache.size(1) == v_cache.size(1) &&
                    k_cache.size(2) == v_cache.size(2),
                ValueError)
      << "attention_kv: k_cache and v_cache must have the same shape";
  const DLDataType cache_dtype = k_cache.dtype();
  TVM_FFI_CHECK(SameDType(v_cache, k_cache), TypeError)
      << "attention_kv: k_cache and v_cache must share a dtype";
  if (quantized) {
    TVM_FFI_CHECK(cache_dtype.code == kDLInt && cache_dtype.bits == 8 && cache_dtype.lanes == 1,
                  TypeError)
        << "attention_kv_int8: k_cache/v_cache must be int8";
    const DLDataType scale_dtype = k_scales.dtype();
    TVM_FFI_CHECK(scale_dtype.code == kDLFloat && scale_dtype.bits == 32 &&
                      scale_dtype.lanes == 1 && SameDType(v_scales, k_scales),
                  TypeError)
        << "attention_kv_int8: scales must be fp32 and share a dtype";
  } else {
    TVM_FFI_CHECK(SameDType(k_cache, q), TypeError)
        << "attention_kv_f16: the cache must share the query dtype";
  }
  TVM_FFI_CHECK(page_table.ndim() == 2 && page_table.size(0) == q.size(0), ValueError)
      << "attention_kv: page_table must be [requests, max_pages]";
  const DLDataType page_dtype = page_table.dtype();
  TVM_FFI_CHECK(page_dtype.code == kDLInt && page_dtype.bits == 32 && page_dtype.lanes == 1,
                TypeError)
      << "attention_kv: page_table must be int32";
  TVM_FFI_CHECK(seq_lens.ndim() == 1 && seq_lens.size(0) == q.size(0), ValueError)
      << "attention_kv: seq_lens must be [requests]";
  const DLDataType len_dtype = seq_lens.dtype();
  TVM_FFI_CHECK(len_dtype.code == kDLInt && len_dtype.bits == 32 && len_dtype.lanes == 1, TypeError)
      << "attention_kv: seq_lens must be int32";

  const int64_t requests = q.size(0);
  const int64_t q_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_heads = k_cache.size(1);
  TVM_FFI_CHECK(k_cache.size(2) == head_dim, ValueError)
      << "attention_kv: cache head_dim must match the query";
  TVM_FFI_CHECK(page_size > 0, ValueError) << "attention_kv: page_size must be positive";
  TVM_FFI_CHECK(requests > 0 && q_heads > 0 && kv_heads > 0, ValueError)
      << "attention_kv: empty request/head dimensions are not supported";
  TVM_FFI_CHECK(q_heads % kv_heads == 0, ValueError)
      << "attention_kv: q_heads must be a multiple of kv_heads";
  TVM_FFI_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, ValueError)
      << "attention_kv: head_dim must be one of 64, 128, 256";
  if (quantized) {
    TVM_FFI_CHECK(k_scales.ndim() == 2 && k_scales.size(0) == k_cache.size(0) &&
                      k_scales.size(1) == kv_heads && v_scales.size(0) == k_cache.size(0) &&
                      v_scales.size(1) == kv_heads,
                  ValueError)
        << "attention_kv_int8: scales must be [slots, kv_heads]";
  }
  TVM_FFI_CHECK(requests * q_heads <= INT32_MAX && k_cache.size(0) * kv_heads * head_dim <=
                                                     static_cast<int64_t>(INT32_MAX) * 32,
                ValueError)
      << "attention_kv: shapes must fit in a 32-bit int";

  const int64_t group = q_heads / kv_heads;
  const int64_t items_total = requests * kv_heads;
  // Sequence splitting buys parallelism at small batch, where a handful of
  // (request, kv_head) items cannot fill the device, and shortens each warp's
  // serial chain at large batch.  The page-table width bounds the sequence
  // length (so a request whose table is wide but whose sequence is short is not
  // split into empty work), and the item count provides an occupancy floor.
  // Measured optima on the 4060 land at roughly 128-256 rows per split.
  const int64_t from_length = (page_table.size(1) + 7) / 8;
  const int64_t from_occupancy = (96 + items_total - 1) / items_total;
  int64_t effective_splits = splits;
  if (effective_splits <= 0) {
    effective_splits = std::max(from_length, from_occupancy);
  }
  effective_splits = std::min<int64_t>(64, std::max<int64_t>(1, effective_splits));
  TVM_FFI_CHECK(effective_splits >= 1 && effective_splits <= 1024, ValueError)
      << "attention_kv: splits must be in [1, 1024]";
  if (effective_splits > 1) {
    CheckCuda(workspace, "workspace");
    CheckContiguous(workspace, "workspace");
    CheckSameDevice(q, workspace, "q", "workspace");
    const DLDataType ws_dtype = workspace.dtype();
    TVM_FFI_CHECK(ws_dtype.code == kDLFloat && ws_dtype.bits == 32 && ws_dtype.lanes == 1,
                  TypeError)
        << "attention_kv: workspace must be fp32";
    const int64_t state_stride = group * (32 * (head_dim / 32) + 2);
    TVM_FFI_CHECK(workspace.numel() >= items_total * effective_splits * state_stride, ValueError)
        << "attention_kv: workspace needs " << items_total * effective_splits * state_stride
        << " fp32 elements";
  }

  AttentionShape shape;
  shape.requests = static_cast<int>(requests);
  shape.q_heads = static_cast<int>(q_heads);
  shape.kv_heads = static_cast<int>(kv_heads);
  shape.head_dim = static_cast<int>(head_dim);
  shape.group = static_cast<int>(group);
  shape.page_size = static_cast<int>(page_size);
  shape.max_pages = static_cast<int>(page_table.size(1));
  shape.q_row_stride = static_cast<int64_t>(q.stride(0));
  shape.items_per_req = 0;
  shape.q_item_stride = 0;
  shape.kv_item_stride = 0;
  shape.splits = static_cast<int>(effective_splits);
  shape.softmax_scale =
      softmax_scale > 0.0 ? static_cast<float>(softmax_scale)
                          : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  void* const workspace_ptr = effective_splits > 1 ? DataPtr(workspace) : nullptr;
  const ffi::CUDADeviceGuard guard(q.device().device_id);
  const cudaStream_t stream = GetCudaStream(q);
  const bool launched =
      q.dtype().code == kDLFloat
          ? (quantized ? LaunchAttention<__half, int8_t>(shape, ConstDataPtr(q),
                                                         ConstDataPtr(k_cache),
                                                         ConstDataPtr(v_cache),
                                                         ConstDataPtr(k_scales),
                                                         ConstDataPtr(v_scales),
                                                         ConstDataPtr(page_table),
                                                         ConstDataPtr(seq_lens), DataPtr(out),
                                                         workspace_ptr, stream)
                       : LaunchAttention<__half, __half>(shape, ConstDataPtr(q),
                                                         ConstDataPtr(k_cache),
                                                         ConstDataPtr(v_cache), nullptr, nullptr,
                                                         ConstDataPtr(page_table),
                                                         ConstDataPtr(seq_lens), DataPtr(out),
                                                         workspace_ptr, stream))
          : (quantized ? LaunchAttention<__nv_bfloat16, int8_t>(
                             shape, ConstDataPtr(q), ConstDataPtr(k_cache), ConstDataPtr(v_cache),
                             ConstDataPtr(k_scales), ConstDataPtr(v_scales),
                             ConstDataPtr(page_table), ConstDataPtr(seq_lens), DataPtr(out),
                             workspace_ptr, stream)
                       : LaunchAttention<__nv_bfloat16, __nv_bfloat16>(
                             shape, ConstDataPtr(q), ConstDataPtr(k_cache), ConstDataPtr(v_cache),
                             nullptr, nullptr, ConstDataPtr(page_table), ConstDataPtr(seq_lens),
                             DataPtr(out), workspace_ptr, stream));
  TVM_FFI_CHECK(launched, ValueError) << "attention_kv: unsupported head_dim";
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

void AttentionKVInt8(ffi::TensorView q, ffi::TensorView k_cache, ffi::TensorView v_cache,
                     ffi::TensorView k_scales, ffi::TensorView v_scales,
                     ffi::TensorView page_table, ffi::TensorView seq_lens, ffi::TensorView out,
                     ffi::TensorView workspace, int64_t page_size, double softmax_scale,
                     int64_t splits) {
  AttentionDispatch(q, k_cache, v_cache, k_scales, v_scales, page_table, seq_lens, out, workspace,
                    page_size, softmax_scale, splits, /*quantized=*/true);
}

void AttentionKVF16(ffi::TensorView q, ffi::TensorView k_cache, ffi::TensorView v_cache,
                    ffi::TensorView page_table, ffi::TensorView seq_lens, ffi::TensorView out,
                    ffi::TensorView workspace, int64_t page_size, double softmax_scale,
                    int64_t splits) {
  // The fp16/bf16 control kernel has no scale planes; the cache views stand in
  // for the (unused) scale arguments.
  AttentionDispatch(q, k_cache, v_cache, k_cache, v_cache, page_table, seq_lens, out, workspace,
                    page_size, softmax_scale, splits, /*quantized=*/false);
}

// Validation and dispatch for the paged causal extend attention.
void AttentionKVInt8Extend(ffi::TensorView q, ffi::TensorView k_cache, ffi::TensorView v_cache,
                           ffi::TensorView k_scales, ffi::TensorView v_scales,
                           ffi::TensorView qo_indptr, ffi::TensorView page_table,
                           ffi::TensorView seq_lens, ffi::TensorView out, int64_t page_size,
                           double softmax_scale) {
  const std::pair<ffi::TensorView, const char*> tensors[] = {
      {k_cache, "k_cache"},
      {v_cache, "v_cache"},
      {k_scales, "k_scales"},
      {v_scales, "v_scales"},
      {qo_indptr, "qo_indptr"},
      {page_table, "page_table"},
      {seq_lens, "seq_lens"},
      {out, "out"}};
  for (const auto& [tensor, name] : tensors) {
    CheckCuda(tensor, name);
    CheckContiguous(tensor, name);
  }
  // q 允许行间带 stride（融合 qkv 的切分视图）：行内连续即可；out 仍必须紧凑。
  CheckCuda(q, "q");
  CheckRowsContiguous(q, "q");
  for (const auto& [tensor, name] : tensors) {
    CheckSameDevice(q, tensor, "q", name);
  }

  TVM_FFI_CHECK(q.ndim() == 3 && out.ndim() == 3, ValueError)
      << "attention_kv_int8_extend: q/out must be [total_q, q_heads, head_dim]";
  TVM_FFI_CHECK(SameDType(q, out), TypeError)
      << "attention_kv_int8_extend: q and out must share a dtype";
  const DLDataType q_dtype = q.dtype();
  TVM_FFI_CHECK(q_dtype.lanes == 1 && q_dtype.bits == 16 &&
                    (q_dtype.code == kDLFloat || q_dtype.code == kDLBfloat),
                TypeError)
      << "attention_kv_int8_extend: q/out must be fp16 or bf16";
  TVM_FFI_CHECK(out.size(0) == q.size(0) && out.size(1) == q.size(1) && out.size(2) == q.size(2),
                ValueError)
      << "attention_kv_int8_extend: out must have the same shape as q";
  TVM_FFI_CHECK(k_cache.ndim() == 3 && v_cache.ndim() == 3, ValueError)
      << "attention_kv_int8_extend: caches must be [slots, kv_heads, head_dim]";
  TVM_FFI_CHECK(k_cache.size(0) == v_cache.size(0) && k_cache.size(1) == v_cache.size(1) &&
                    k_cache.size(2) == v_cache.size(2),
                ValueError)
      << "attention_kv_int8_extend: k_cache and v_cache must have the same shape";
  const DLDataType cache_dtype = k_cache.dtype();
  TVM_FFI_CHECK(SameDType(v_cache, k_cache), TypeError)
      << "attention_kv_int8_extend: k_cache and v_cache must share a dtype";
  TVM_FFI_CHECK(cache_dtype.code == kDLInt && cache_dtype.bits == 8 && cache_dtype.lanes == 1,
                TypeError)
      << "attention_kv_int8_extend: k_cache/v_cache must be int8";
  const DLDataType scale_dtype = k_scales.dtype();
  TVM_FFI_CHECK(scale_dtype.code == kDLFloat && scale_dtype.bits == 32 &&
                    scale_dtype.lanes == 1 && SameDType(v_scales, k_scales),
                TypeError)
      << "attention_kv_int8_extend: scales must be fp32 and share a dtype";
  TVM_FFI_CHECK(page_table.ndim() == 2, ValueError)
      << "attention_kv_int8_extend: page_table must be [requests, max_pages]";
  const DLDataType page_dtype = page_table.dtype();
  TVM_FFI_CHECK(page_dtype.code == kDLInt && page_dtype.bits == 32 && page_dtype.lanes == 1,
                TypeError)
      << "attention_kv_int8_extend: page_table must be int32";
  TVM_FFI_CHECK(seq_lens.ndim() == 1 && seq_lens.size(0) == page_table.size(0), ValueError)
      << "attention_kv_int8_extend: seq_lens must be [requests]";
  const DLDataType len_dtype = seq_lens.dtype();
  TVM_FFI_CHECK(len_dtype.code == kDLInt && len_dtype.bits == 32 && len_dtype.lanes == 1,
                TypeError)
      << "attention_kv_int8_extend: seq_lens must be int32";
  const DLDataType ptr_dtype = qo_indptr.dtype();
  TVM_FFI_CHECK(qo_indptr.ndim() == 1 && qo_indptr.size(0) == page_table.size(0) + 1, ValueError)
      << "attention_kv_int8_extend: qo_indptr must be [requests + 1]";
  TVM_FFI_CHECK(ptr_dtype.code == kDLInt && ptr_dtype.bits == 32 && ptr_dtype.lanes == 1,
                TypeError)
      << "attention_kv_int8_extend: qo_indptr must be int32";

  const int64_t requests = page_table.size(0);
  const int64_t total_q = q.size(0);
  const int64_t q_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_heads = k_cache.size(1);
  TVM_FFI_CHECK(k_cache.size(2) == head_dim, ValueError)
      << "attention_kv_int8_extend: cache head_dim must match the query";
  TVM_FFI_CHECK(page_size > 0, ValueError)
      << "attention_kv_int8_extend: page_size must be positive";
  TVM_FFI_CHECK(page_table.size(1) > 0, ValueError)
      << "attention_kv_int8_extend: page_table needs at least one page per request";
  TVM_FFI_CHECK(q_heads > 0 && kv_heads > 0, ValueError)
      << "attention_kv_int8_extend: empty head dimensions are not supported";
  TVM_FFI_CHECK(q_heads % kv_heads == 0, ValueError)
      << "attention_kv_int8_extend: q_heads must be a multiple of kv_heads";
  TVM_FFI_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, ValueError)
      << "attention_kv_int8_extend: head_dim must be one of 64, 128, 256";
  TVM_FFI_CHECK(k_scales.ndim() == 2 && k_scales.size(0) == k_cache.size(0) &&
                    k_scales.size(1) == kv_heads && v_scales.size(0) == k_cache.size(0) &&
                    v_scales.size(1) == kv_heads,
                ValueError)
      << "attention_kv_int8_extend: scales must be [slots, kv_heads]";
  TVM_FFI_CHECK(requests >= 0 && q_heads <= 65535 && total_q <= INT32_MAX, ValueError)
      << "attention_kv_int8_extend: shapes must fit in the launch configuration";
  TVM_FFI_CHECK(requests > 0 || total_q == 0, ValueError)
      << "attention_kv_int8_extend: a non-empty query batch needs at least one request";
  // The pipeline moves 16-byte cache rows and 4-byte scales through cp.async.
  const uintptr_t cache_align = reinterpret_cast<uintptr_t>(ConstDataPtr(k_cache)) |
                                reinterpret_cast<uintptr_t>(ConstDataPtr(v_cache));
  TVM_FFI_CHECK((cache_align & 0xF) == 0, ValueError)
      << "attention_kv_int8_extend: the int8 caches must be 16-byte aligned";
  const uintptr_t scale_align = reinterpret_cast<uintptr_t>(ConstDataPtr(k_scales)) |
                                reinterpret_cast<uintptr_t>(ConstDataPtr(v_scales));
  TVM_FFI_CHECK((scale_align & 0x3) == 0, ValueError)
      << "attention_kv_int8_extend: the scales must be 4-byte aligned";
  if (total_q == 0) {
    return;
  }

  AttentionExtendShape shape;
  shape.total_q = static_cast<int>(total_q);
  shape.requests = static_cast<int>(requests);
  shape.q_heads = static_cast<int>(q_heads);
  shape.kv_heads = static_cast<int>(kv_heads);
  shape.head_dim = static_cast<int>(head_dim);
  shape.group = static_cast<int>(q_heads / kv_heads);
  shape.page_size = static_cast<int>(page_size);
  shape.max_pages = static_cast<int>(page_table.size(1));
  shape.q_row_stride = static_cast<int64_t>(q.stride(0));
  shape.softmax_scale =
      softmax_scale > 0.0 ? static_cast<float>(softmax_scale)
                          : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  const ffi::CUDADeviceGuard guard(q.device().device_id);
  const cudaStream_t stream = GetCudaStream(q);
  const bool launched =
      q.dtype().code == kDLFloat
          ? LaunchExtendAttention<__half>(shape, ConstDataPtr(q), ConstDataPtr(k_cache),
                                          ConstDataPtr(v_cache), ConstDataPtr(k_scales),
                                          ConstDataPtr(v_scales), ConstDataPtr(qo_indptr),
                                          ConstDataPtr(page_table), ConstDataPtr(seq_lens),
                                          DataPtr(out), stream)
          : LaunchExtendAttention<__nv_bfloat16>(
                shape, ConstDataPtr(q), ConstDataPtr(k_cache), ConstDataPtr(v_cache),
                ConstDataPtr(k_scales), ConstDataPtr(v_scales), ConstDataPtr(qo_indptr),
                ConstDataPtr(page_table), ConstDataPtr(seq_lens), DataPtr(out), stream);
  TVM_FFI_CHECK(launched, ValueError) << "attention_kv_int8_extend: unsupported head_dim";
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(store_kv_cache_int8, StoreKVCacheInt8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attention_kv_int8, AttentionKVInt8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attention_kv_int8_extend, AttentionKVInt8Extend);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attention_kv_f16, AttentionKVF16);

}  // namespace miniinfer::kernel
