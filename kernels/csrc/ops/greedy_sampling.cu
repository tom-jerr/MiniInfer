#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cub/block/block_reduce.cuh>

#include "../common.h"

namespace miniinfer::kernel {
namespace {
constexpr int kThreads = 256;
constexpr int kTile = 4096;

struct Candidate {
  float value;
  int token;
  int bad;
  int padding;
};
struct Select {
  __device__ Candidate operator()(Candidate a, Candidate b) const {
    const int bad = a.bad | b.bad;
    if (b.value > a.value || (b.value == a.value && b.token < a.token))
      a = b;
    a.bad = bad;
    return a;
  }
};

__device__ int64_t Receipt(Candidate result) {
  return !result.bad && isfinite(result.value) ? result.token : -1;
}

template <typename T>
__global__ void GreedyTiles(const T* logits, Candidate* scratch, int64_t* output, int vocab, int64_t stride,
                            int tiles) {
  const int row = blockIdx.x / tiles;
  const int tile = blockIdx.x % tiles;
  Candidate best{-INFINITY, INT_MAX, 0, 0};
  const int start = tile * kTile;
  for (int offset = threadIdx.x; offset < kTile && offset < vocab - start; offset += kThreads) {
    const int token = start + offset;
    const float value = static_cast<float>(logits[row * stride + token]);
    const bool bad = isnan(value) || value == INFINITY;
    best = Select{}(best, Candidate{isnan(value) ? -INFINITY : value, token, bad, 0});
  }
  using Reduce = cub::BlockReduce<Candidate, kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  const Candidate result = Reduce(storage).Reduce(best, Select{});
  if (threadIdx.x == 0) {
    if (tiles == 1)
      output[row] = Receipt(result);
    else
      scratch[static_cast<int64_t>(row) * tiles + tile] = result;
  }
}

__global__ void GreedyFinish(const Candidate* scratch, int64_t* output, int tiles) {
  Candidate best{-INFINITY, INT_MAX, 0, 0};
  for (int tile = threadIdx.x; tile < tiles; tile += kThreads)
    best = Select{}(best, scratch[static_cast<int64_t>(blockIdx.x) * tiles + tile]);
  using Reduce = cub::BlockReduce<Candidate, kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  const Candidate result = Reduce(storage).Reduce(best, Select{});
  if (threadIdx.x == 0)
    output[blockIdx.x] = Receipt(result);
}

void CheckInt64(const ffi::TensorView& tensor, const char* name) {
  const auto dtype = tensor.dtype();
  TVM_FFI_CHECK(dtype.code == kDLInt && dtype.bits == 64 && dtype.lanes == 1, TypeError) << name << " must be int64";
}

template <typename T>
void LaunchGreedy(const ffi::TensorView& logits, Candidate* scratch, int64_t* output, int tiles, cudaStream_t stream) {
  GreedyTiles<<<logits.size(0) * tiles, kThreads, 0, stream>>>(static_cast<const T*>(ConstDataPtr(logits)), scratch,
                                                               output, logits.size(1), logits.stride(0), tiles);
  if (tiles > 1)
    GreedyFinish<<<logits.size(0), kThreads, 0, stream>>>(scratch, output, tiles);
}

template <typename Slot>
__global__ void ScatterFuture(int64_t* future, const Slot* slots, const int64_t* sampled, int64_t n, int64_t size,
                              int64_t slot_stride, int64_t token_stride, int64_t vocab) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < n) {
    const int64_t slot = slots[row * slot_stride];
    const int64_t token = sampled[row * token_stride];
    if (slot >= 0 && slot < size)
      future[slot] = min(max(token, int64_t{0}), vocab - 1);
  }
}
}  // namespace

void CheckedGreedy(ffi::TensorView logits, ffi::TensorView scratch, ffi::TensorView output) {
  CheckCuda(logits, "logits");
  CheckSameDevice(logits, scratch, "logits", "scratch");
  CheckSameDevice(logits, output, "logits", "output");
  TVM_FFI_CHECK(logits.ndim() == 2 && logits.size(1) > 0 && logits.size(1) <= INT_MAX && logits.size(0) <= INT_MAX,
                ValueError)
      << "invalid greedy logits shape";
  TVM_FFI_CHECK(logits.stride(1) == 1 && logits.stride(0) >= 0, ValueError)
      << "greedy logits must be contiguous within each row";
  CheckContiguous(scratch, "scratch");
  CheckContiguous(output, "output");
  CheckInt64(output, "output");
  TVM_FFI_CHECK(output.ndim() == 1 && output.size(0) == logits.size(0), ValueError)
      << "greedy output must have one int64 per row";
  const int tiles = (logits.size(1) + kTile - 1) / kTile;
  TVM_FFI_CHECK(logits.size(0) * tiles <= INT_MAX, ValueError) << "greedy tile grid is too large";
  const auto scratch_dtype = scratch.dtype();
  TVM_FFI_CHECK(scratch_dtype.code == kDLUInt && scratch_dtype.bits == 8 && scratch_dtype.lanes == 1 &&
                    scratch.numel() >= logits.size(0) * tiles * sizeof(Candidate) &&
                    reinterpret_cast<uintptr_t>(DataPtr(scratch)) % alignof(Candidate) == 0,
                ValueError)
      << "greedy scratch must hold one candidate per row/tile";
  const auto dtype = logits.dtype();
  TVM_FFI_CHECK(dtype.lanes == 1 && ((dtype.code == kDLFloat && (dtype.bits == 16 || dtype.bits == 32)) ||
                                     (dtype.code == kDLBfloat && dtype.bits == 16)),
                TypeError)
      << "greedy logits must be fp16, bf16 or fp32";
  if (!logits.size(0))
    return;
  ffi::CUDADeviceGuard guard(logits.device().device_id);
  const auto stream = GetCudaStream(logits);
  auto* temporary = static_cast<Candidate*>(DataPtr(scratch));
  auto* result = static_cast<int64_t*>(DataPtr(output));
  if (dtype.code == kDLBfloat)
    LaunchGreedy<__nv_bfloat16>(logits, temporary, result, tiles, stream);
  else if (dtype.bits == 16)
    LaunchGreedy<__half>(logits, temporary, result, tiles, stream);
  else
    LaunchGreedy<float>(logits, temporary, result, tiles, stream);
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

void SafeScatterFuture(ffi::TensorView future, ffi::TensorView slots, ffi::TensorView sampled, int64_t vocab) {
  CheckCuda(future, "future");
  CheckSameDevice(future, slots, "future", "slots");
  CheckSameDevice(future, sampled, "future", "sampled");
  CheckInt64(future, "future");
  CheckInt64(sampled, "sampled");
  CheckContiguous(future, "future");
  TVM_FFI_CHECK(future.ndim() == 1 && slots.ndim() == 1 && sampled.ndim() == 1 && slots.size(0) == sampled.size(0) &&
                    vocab > 0 && slots.stride(0) >= 0 && sampled.stride(0) >= 0,
                ValueError)
      << "invalid future scatter shape, stride or vocabulary";
  const auto dtype = slots.dtype();
  TVM_FFI_CHECK(dtype.code == kDLInt && dtype.lanes == 1 && (dtype.bits == 32 || dtype.bits == 64), TypeError)
      << "slots must be int32/int64";
  const int64_t n = sampled.size(0);
  TVM_FFI_CHECK(n <= INT_MAX, ValueError) << "too many future slots";
  if (!n)
    return;
  ffi::CUDADeviceGuard guard(future.device().device_id);
  const auto stream = GetCudaStream(future);
  auto* target = static_cast<int64_t*>(DataPtr(future));
  const auto* source = static_cast<const int64_t*>(ConstDataPtr(sampled));
  if (dtype.bits == 32)
    ScatterFuture<<<(n + 127) / 128, 128, 0, stream>>>(target, static_cast<const int32_t*>(ConstDataPtr(slots)), source,
                                                       n, future.size(0), slots.stride(0), sampled.stride(0), vocab);
  else
    ScatterFuture<<<(n + 127) / 128, 128, 0, stream>>>(target, static_cast<const int64_t*>(ConstDataPtr(slots)), source,
                                                       n, future.size(0), slots.stride(0), sampled.stride(0), vocab);
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}
}  // namespace miniinfer::kernel

TVM_FFI_DLL_EXPORT_TYPED_FUNC(checked_greedy, miniinfer::kernel::CheckedGreedy);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(safe_scatter_future, miniinfer::kernel::SafeScatterFuture);
