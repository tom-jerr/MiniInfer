// INT8-weight linear layer (W8A16): out = x @ (w_int8 * scale)^T.
//
// Weights are stored per output channel as int8 with an fp16 scale, which halves
// the weight bytes a decode step has to stream (and is what makes a 4B model fit
// an 8 GB card at all).  Activations stay fp16/bf16: the reduction accumulates in
// fp32 and the per-channel scale is applied once on the accumulator, so the
// kernel needs no int8 tensor-core atom and keeps the same numerics as a
// dequantize-then-GEMM reference.
//
// One thread owns ``kCols`` output columns and walks them with 16-byte int8 loads
// (16 elements per load), reusing each weight vector across the ``kRows`` rows of
// its block; activations are staged in shared memory per K chunk.  Row blocks
// beyond ``kRows`` are covered by gridDim.y, so any M works with the same
// instantiations.

#include "../common.h"

#include <cstdint>
#include <cuda_fp16.h>

#include <cutlass/bfloat16.h>

namespace miniinfer::kernel {
namespace {

constexpr int kHeadThreads = 128;
constexpr int kChunkVecs = 32;  // uint4 (8 halves) units staged per K chunk
constexpr int kMaxRows = 32;

// y[m, c] = scales[c] * sum_k x[m, k] * w[c, k],  w in int8.
template <class Element, int kRows, int kCols>
__global__ __launch_bounds__(kHeadThreads) void GemvInt8Kernel(
    const uint4* __restrict__ x, const int4* __restrict__ w, const Element* __restrict__ scales,
    Element* __restrict__ y, int m, int n, int k) {
  __shared__ uint4 xs[kRows * kChunkVecs];
  const int lane = threadIdx.x;
  const int k_vecs8 = k / 8;    // uint4 (8 halves) per activation row
  const int k_vecs16 = k / 16;  // int4 per weight row
  const int row0 = blockIdx.y * kRows;
  const int rows = min(kRows, m - row0);
  const int col0 = (blockIdx.x * kHeadThreads + lane) * kCols;
  const bool active = col0 < n;
  const bool full_cols = col0 + kCols <= n;

  float acc[kCols][kRows];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      acc[c][r] = 0.0f;
    }
  }

  const int chunks = (k_vecs8 + kChunkVecs - 1) / kChunkVecs;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int kb = chunk * kChunkVecs;
    const int chunk_vecs = min(kChunkVecs, k_vecs8 - kb);
    for (int i = lane; i < rows * chunk_vecs; i += kHeadThreads) {
      const int r = i / chunk_vecs;
      const int c = i % chunk_vecs;
      xs[r * kChunkVecs + c] = x[static_cast<int64_t>(row0 + r) * k_vecs8 + kb + c];
    }
    __syncthreads();
    // Two 16-byte activation vectors per step == 16 int8 per weight vector.
    for (int k0 = 0; k0 + 2 <= chunk_vecs; k0 += 2) {
      int4 w_vec[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (full_cols || col0 + c < n) {
          w_vec[c] = w[static_cast<int64_t>(col0 + c) * k_vecs16 + (kb + k0) / 2];
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r < rows) {
          const uint4 x0 = xs[r * kChunkVecs + k0];
          const uint4 x1 = xs[r * kChunkVecs + k0 + 1];
          // The staged vectors hold Element values (fp16 or bf16), not halves.
          const Element* x_lo = reinterpret_cast<const Element*>(&x0);
          const Element* x_hi = reinterpret_cast<const Element*>(&x1);
          float x_vals[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            x_vals[i] = static_cast<float>(x_lo[i]);
            x_vals[i + 8] = static_cast<float>(x_hi[i]);
          }
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            if (full_cols || col0 + c < n) {
              const int8_t* wq = reinterpret_cast<const int8_t*>(&w_vec[c]);
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                acc[c][r] = fmaf(x_vals[i], static_cast<float>(wq[i]), acc[c][r]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // K not divisible by the chunk width: fold the tail in elementwise.
  const int tail_start = (k_vecs8) * 8;
  if (tail_start < k) {
    const Element* x_elem = reinterpret_cast<const Element*>(x);
    const int8_t* w_elem = reinterpret_cast<const int8_t*>(w);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r < rows) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (full_cols || col0 + c < n) {
            float dot = 0.0f;
            for (int kk = tail_start; kk < k; ++kk) {
              dot = fmaf(static_cast<float>(x_elem[static_cast<int64_t>(row0 + r) * k + kk]),
                         static_cast<float>(w_elem[static_cast<int64_t>(col0 + c) * k + kk]), dot);
            }
            acc[c][r] += dot;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (r < rows) {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (active && (full_cols || col0 + c < n)) {
          const float scale = static_cast<float>(scales[col0 + c]);
          y[static_cast<int64_t>(row0 + r) * n + col0 + c] =
              static_cast<Element>(acc[c][r] * scale);
        }
      }
    }
  }
}

struct Int8Plan {
  int rows;
  int cols;
};

constexpr Int8Plan Int8GemvPlan(int64_t m) {
  return m <= 1 ? Int8Plan{1, 4}
       : m <= 2 ? Int8Plan{2, 4}
       : m <= 4 ? Int8Plan{4, 4}
       : m <= 8 ? Int8Plan{8, 2}
       : m <= 16 ? Int8Plan{16, 2}
       : Int8Plan{kMaxRows, 2};
}

template <class Element>
void LaunchGemvInt8(const void* x, const void* w, const void* scales, void* y, int64_t m, int64_t n,
                    int64_t k, cudaStream_t stream) {
  const auto* x_vecs = static_cast<const uint4*>(x);
  const auto* w_vecs = static_cast<const int4*>(w);
  const auto* scale_ptr = static_cast<const Element*>(scales);
  auto* out = static_cast<Element*>(y);
  const int rows = static_cast<int>(m);
  const int ni = static_cast<int>(n);
  const int ki = static_cast<int>(k);
  const Int8Plan plan = Int8GemvPlan(m);
  const dim3 grid(static_cast<unsigned>((n + kHeadThreads * plan.cols - 1) /
                                        (kHeadThreads * plan.cols)),
                  static_cast<unsigned>((m + plan.rows - 1) / plan.rows));
#define MINIINFER_INT8_LAUNCH(kRows, kCols)                                                     \
  GemvInt8Kernel<Element, kRows, kCols><<<grid, kHeadThreads, 0, stream>>>(x_vecs, w_vecs,       \
                                                                           scale_ptr, out, rows, \
                                                                           ni, ki)
  switch (plan.rows) {
    case 1:
      MINIINFER_INT8_LAUNCH(1, 4);
      break;
    case 2:
      MINIINFER_INT8_LAUNCH(2, 4);
      break;
    case 4:
      MINIINFER_INT8_LAUNCH(4, 4);
      break;
    case 8:
      MINIINFER_INT8_LAUNCH(8, 2);
      break;
    case 16:
      MINIINFER_INT8_LAUNCH(16, 2);
      break;
    default:
      MINIINFER_INT8_LAUNCH(kMaxRows, 2);
      break;
  }
#undef MINIINFER_INT8_LAUNCH
}

void GemmInt8(ffi::TensorView x, ffi::TensorView w, ffi::TensorView scales, ffi::TensorView out) {
  const std::pair<ffi::TensorView, const char*> tensors[] = {{x, "x"},
                                                             {w, "w"},
                                                             {scales, "scales"},
                                                             {out, "out"}};
  for (const auto& [tensor, name] : tensors) {
    CheckCuda(tensor, name);
    CheckContiguous(tensor, name);
  }
  CheckSameDevice(x, w, "x", "w");
  CheckSameDevice(x, out, "x", "out");
  TVM_FFI_CHECK(x.ndim() == 2 && w.ndim() == 2 && out.ndim() == 2, ValueError)
      << "gemm_int8: x/w/out must be 2-D";
  TVM_FFI_CHECK(w.dtype().code == kDLInt && w.dtype().bits == 8 && w.dtype().lanes == 1, TypeError)
      << "gemm_int8: w must be int8";
  TVM_FFI_CHECK(scales.ndim() == 1 && scales.size(0) == w.size(0) && SameDType(scales, out),
                ValueError)
      << "gemm_int8: scales must be [N] and share the activation dtype";
  TVM_FFI_CHECK(SameDType(x, out) && (x.dtype().bits == 16), TypeError)
      << "gemm_int8: x/out must be fp16 or bf16";
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n = w.size(0);
  TVM_FFI_CHECK(w.size(1) == k && out.size(0) == m && out.size(1) == n, ValueError)
      << "gemm_int8: expected x[M,K] @ w[N,K]^T -> out[M,N]";
  TVM_FFI_CHECK(k % 16 == 0 && n % 8 == 0 && m > 0 && n > 0 && k > 0, ValueError)
      << "gemm_int8: K must be a multiple of 16 and N of 8";
  TVM_FFI_CHECK(m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX, ValueError)
      << "gemm_int8: dimensions must fit in a 32-bit int";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(ConstDataPtr(x)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(ConstDataPtr(w)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(DataPtr(out)) % 16 == 0,
                ValueError)
      << "gemm_int8: operands must be 16-byte aligned";

  const ffi::CUDADeviceGuard guard(x.device().device_id);
  const cudaStream_t stream = GetCudaStream(x);
  const void* x_ptr = ConstDataPtr(x);
  const void* w_ptr = ConstDataPtr(w);
  const void* scale_ptr = ConstDataPtr(scales);
  void* out_ptr = DataPtr(out);
  if (x.dtype().code == kDLFloat) {
    LaunchGemvInt8<half>(x_ptr, w_ptr, scale_ptr, out_ptr, m, n, k, stream);
  } else {
    TVM_FFI_CHECK(x.dtype().code == kDLBfloat, TypeError) << "gemm_int8: unsupported dtype";
    LaunchGemvInt8<cutlass::bfloat16_t>(x_ptr, w_ptr, scale_ptr, out_ptr, m, n, k, stream);
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_int8, GemmInt8);

}  // namespace miniinfer::kernel
