// Linear-layer GEMM for the dense model path: out = x @ w^T (+ nothing).
//
// ``w`` is the nn.Linear weight, [N, K] row-major, so the reduction axis is the
// contiguous one.  Two kernels cover the two regimes an LLM step actually has:
//
//   * ``GemvKernel``  - decode-sized M.  Only the weight matters for bandwidth,
//     so each thread owns a few columns, walks them with 16-byte vectors and
//     reuses every vector across all M activations (an outer product); the
//     activations themselves are staged in shared memory.
//   * ``TiledGemm``   - the rest.  A CUTLASS 3.x collective (SM80 cp.async
//     multistage, SM80_16x8x16 tensor-core atom) with a BF16/FP16 dispatch and
//     residue tiles, so prefill shapes need no padding.
//
// The host entry picks between them; ``kernels/ops.py`` only validates shapes.

#include "../common.h"

#include <cstdint>

#include <cute/tensor.hpp>

#include <cutlass/bfloat16.h>
#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/collective/collective_mma.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/half.h>

namespace miniinfer::kernel {
namespace {

using namespace cute;

// ---------------------------------------------------------------------------
// Decode regime: block-tiled GEMV with the activations staged in shared memory.
// ---------------------------------------------------------------------------

// Upper bound for the GEMV instantiations; the host picks the exact cutoff.
constexpr int kMaxGemvRows = 64;
constexpr int kGemvThreads = 128;
constexpr int kGemvVec = 8;  // 2-byte elements per 16-byte vector

// y[m, c] = sum_k w[c, k] * x[m, k] for a decode-sized M.
//
// A decode GEMM is a bandwidth problem: the weight is the only large tensor and
// must be read exactly once, so each thread owns ``kCols`` weight columns and
// walks them with 16-byte loads.  The activations are reused ``kCols`` times per
// weight vector, so they are staged in shared memory per K-chunk instead of
// being re-read through L1.  ``kRows`` unrolls the row loop into independent
// accumulators, which keeps the FMA pipes busy at batch 1.
//
// All pointers are typed as 16-byte vectors: nvcc will only emit LDG.128/LDS.128
// for a type whose alignment it can trust, and the strided offsets built from a
// runtime ``k`` are exactly such a case.  Every index below is in vector units.
template <class Element, int kRows, int kCols>
__global__ __launch_bounds__(kGemvThreads) void GemvKernel(const uint4* __restrict__ x,
                                                           const uint4* __restrict__ w,
                                                           Element* __restrict__ y, int m, int n,
                                                           int k) {
  // K vectors staged per shared-memory pass.  kMaxGemvRows rows of this many
  // 16-byte vectors must stay inside the 48 KiB static shared-memory budget:
  // 64 * 32 * 16 B = 32 KiB.
  constexpr int kChunkVecs = 32;
  __shared__ uint4 xs[kRows * kChunkVecs];

  const int lane = threadIdx.x;
  const int k_vecs = k / kGemvVec;
  const int col0 = (blockIdx.x * kGemvThreads + lane) * kCols;
  // Threads past the last column still stage activations and hit the barriers;
  // returning early here would leave __syncthreads() without all participants.
  const bool active = col0 < n;
  const bool full_cols = col0 + kCols <= n;
  const uint4* __restrict__ w_row = w + static_cast<int64_t>(col0) * k_vecs;

  float acc[kCols][kRows];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      acc[c][r] = 0.0f;
    }
  }

  const int chunks = (k_vecs + kChunkVecs - 1) / kChunkVecs;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int kb = chunk * kChunkVecs;
    const int chunk_vecs = min(kChunkVecs, k_vecs - kb);
    for (int i = lane; i < kRows * chunk_vecs; i += kGemvThreads) {
      const int r = i / chunk_vecs;
      const int c = i % chunk_vecs;
      if (r < m) {
        xs[r * kChunkVecs + c] = x[static_cast<int64_t>(r) * k_vecs + kb + c];
      }
    }
    __syncthreads();
    for (int k0 = 0; k0 < chunk_vecs; ++k0) {
      uint4 w_vec[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (full_cols || col0 + c < n) {
          w_vec[c] = w_row[static_cast<int64_t>(c) * k_vecs + kb + k0];
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r < m) {
          const uint4 x_vec = xs[r * kChunkVecs + k0];
          const Element* xv = reinterpret_cast<const Element*>(&x_vec);
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            if (full_cols || col0 + c < n) {
              const Element* wv = reinterpret_cast<const Element*>(&w_vec[c]);
#pragma unroll
              for (int i = 0; i < kGemvVec; ++i) {
                acc[c][r] = fmaf(static_cast<float>(xv[i]), static_cast<float>(wv[i]), acc[c][r]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // K not divisible by the vector width: fold the remainder in elementwise.
  for (int k0 = k_vecs * kGemvVec; k0 < k; ++k0) {
    const Element* x_elem = reinterpret_cast<const Element*>(x);
    const Element* w_elem = reinterpret_cast<const Element*>(w);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r < m) {
        const float xv = static_cast<float>(x_elem[static_cast<int64_t>(r) * k + k0]);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (full_cols || col0 + c < n) {
            acc[c][r] = fmaf(
                xv, static_cast<float>(w_elem[static_cast<int64_t>(col0 + c) * k + k0]), acc[c][r]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (r < m) {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (active && (full_cols || col0 + c < n)) {
          y[static_cast<int64_t>(r) * n + col0 + c] = static_cast<Element>(acc[c][r]);
        }
      }
    }
  }
}

// Columns each thread owns, and rows per template instantiation.  Few rows leave
// little ILP inside one thread, so those use more columns; many rows already
// fill the FMA pipes and save registers by narrowing to one column.
struct GemvShape {
  int rows;
  int cols;
};

constexpr GemvShape GemvPlan(int64_t m) {
  return m <= 1 ? GemvShape{1, 4}
       : m <= 2 ? GemvShape{2, 4}
       : m <= 4 ? GemvShape{4, 4}
       : m <= 8 ? GemvShape{8, 2}
       : m <= 16 ? GemvShape{16, 2}
       : m <= 32 ? GemvShape{32, 2}
       : GemvShape{kMaxGemvRows, 1};
}

template <class Element>
void LaunchGemv(const void* x, const void* w, void* y, int64_t m, int64_t n, int64_t k,
                cudaStream_t stream) {
  const auto* x_vecs = static_cast<const uint4*>(x);
  const auto* w_vecs = static_cast<const uint4*>(w);
  auto* y_ptr = static_cast<Element*>(y);
  const int rows = static_cast<int>(m);
  const int ni = static_cast<int>(n);
  const int ki = static_cast<int>(k);
  const GemvShape plan = GemvPlan(m);
  const unsigned grid =
      static_cast<unsigned>((n + kGemvThreads * plan.cols - 1) / (kGemvThreads * plan.cols));
#define MINIINFER_GEMV_LAUNCH(kRows, kCols) \
  GemvKernel<Element, kRows, kCols><<<grid, kGemvThreads, 0, stream>>>(x_vecs, w_vecs, y_ptr, rows, ni, ki)
  switch (plan.rows) {
    case 1:
      MINIINFER_GEMV_LAUNCH(1, 4);
      break;
    case 2:
      MINIINFER_GEMV_LAUNCH(2, 4);
      break;
    case 4:
      MINIINFER_GEMV_LAUNCH(4, 4);
      break;
    case 8:
      MINIINFER_GEMV_LAUNCH(8, 2);
      break;
    case 16:
      MINIINFER_GEMV_LAUNCH(16, 2);
      break;
    case 32:
      MINIINFER_GEMV_LAUNCH(32, 2);
      break;
    default:
      MINIINFER_GEMV_LAUNCH(kMaxGemvRows, 1);
      break;
  }
#undef MINIINFER_GEMV_LAUNCH
}

// ---------------------------------------------------------------------------
// Prefill regime: CUTLASS 3.x collective, SM80 cp.async mainloop.
// ---------------------------------------------------------------------------

// SM80 has no CollectiveBuilder, so the atoms are explicit.  ``Element`` is the
// operand type; accumulation is always FP32.
template <class Element, class MmaAtom>
struct TiledConfig {
  using Accumulator = float;
  using ProblemShape = Shape<int, int, int, int>;  // M, N, K, batch
  using TileShape = Shape<_128, _128, _32>;
  using DispatchPolicy = cutlass::gemm::MainloopSm80CpAsync<3>;

  using TiledMma = TiledMMA<MMA_Atom<MmaAtom>, Layout<Shape<_2, _2, _1>>, Tile<_32, _32, _16>>;

  // A is row-major (M, K): 32 K-elements (64B) per swizzled row.
  using SmemLayoutAtomA = decltype(composition(
      Swizzle<2, 3, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}));
  using GmemTiledCopyA = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _8>>{}));
  using SmemCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  // B is the nn.Linear weight [N, K], also reduction-major, so it uses the same
  // smem atom / LDSM shape as A; only the gmem copy differs, because a B tile is
  // (N, K) with the K mode contiguous instead of (M, K).
  using SmemLayoutAtomB = decltype(composition(
      Swizzle<2, 3, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}));
  using GmemTiledCopyB = decltype(make_tiled_copy(
      Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, Element>{},
      Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _8>>{}));
  using SmemCopyAtomB = Copy_Atom<SM75_U32x4_LDSM_N, Element>;

  using StrideA = cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>;      // (K, 1)
  using StrideB = cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor>;   // (1, K)
  using StrideC = cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      DispatchPolicy, TileShape, Element, StrideA, Element, StrideB, TiledMma, GmemTiledCopyA,
      SmemLayoutAtomA, SmemCopyAtomA, cute::identity, GmemTiledCopyB, SmemLayoutAtomB,
      SmemCopyAtomB, cute::identity>;

  using EpilogueOp =
      cutlass::epilogue::thread::LinearCombination<Element, 1, Accumulator, float>;
  using CollectiveEpilogue = cutlass::epilogue::collective::DefaultEpilogue<
      Element, StrideC, StrideC, EpilogueOp, cutlass::gemm::EpilogueDefault>;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <class Element, class MmaAtom>
void LaunchTiled(const void* x, const void* w, void* out, int64_t m, int64_t n, int64_t k,
                 cudaStream_t stream) {
  using Cfg = TiledConfig<Element, MmaAtom>;
  const auto* x_ptr = static_cast<const Element*>(x);
  const auto* w_ptr = static_cast<const Element*>(w);
  auto* out_ptr = static_cast<Element*>(out);

  const int64_t kn = k * n;
  const typename Cfg::ProblemShape problem{static_cast<int>(m), static_cast<int>(n),
                                           static_cast<int>(k), 1};
  const typename Cfg::StrideA stride_a{int64_t(k), _1{}, m * k};
  const typename Cfg::StrideB stride_b{int64_t(k), _1{}, kn};
  const typename Cfg::StrideC stride_c{int64_t(n), _1{}, m * n};

  typename Cfg::Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {x_ptr, stride_a, w_ptr, stride_b},
      {{1.0f, 0.0f}, out_ptr, stride_c, out_ptr, stride_c}};

  const cutlass::Status status = Cfg::Gemm::can_implement(arguments);
  TVM_FFI_CHECK(status == cutlass::Status::kSuccess, ValueError)
      << "gemm: unsupported problem (" << m << "x" << n << "x" << k
      << "): " << cutlassGetStatusString(status);
  typename Cfg::Gemm operation;
  const cutlass::Status launched = operation(arguments, nullptr, stream);
  TVM_FFI_CHECK(launched == cutlass::Status::kSuccess, RuntimeError)
      << "gemm: launch failed: " << cutlassGetStatusString(launched);
}

void CheckGemmTensor(const ffi::TensorView& tensor, const char* name) {
  CheckCuda(tensor, name);
  CheckContiguous(tensor, name);
  TVM_FFI_CHECK(tensor.ndim() == 2, ValueError) << name << " must be 2-D";
}

void Gemm(ffi::TensorView x, ffi::TensorView w, ffi::TensorView out, int64_t gemv_max_rows) {
  CheckGemmTensor(x, "x");
  CheckGemmTensor(w, "w");
  CheckGemmTensor(out, "out");
  CheckSameDevice(x, w, "x", "w");
  CheckSameDevice(x, out, "x", "out");
  TVM_FFI_CHECK(SameDType(x, w) && SameDType(x, out), TypeError)
      << "gemm: x, w and out must share one dtype";
  TVM_FFI_CHECK(DTypeBytes(x) == 2, TypeError)
      << "gemm: only fp16/bf16 operands are supported";

  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n = w.size(0);
  TVM_FFI_CHECK(w.size(1) == k && out.size(0) == m && out.size(1) == n, ValueError)
      << "gemm: expected x[M,K] @ w[N,K]^T -> out[M,N]";
  TVM_FFI_CHECK((k % 8) == 0 && (n % 8) == 0, ValueError)
      << "gemm: K and N must be multiples of 8 for 128-bit vector traffic";
  TVM_FFI_CHECK(m > 0 && n > 0 && k > 0, ValueError) << "gemm: empty problem";
  TVM_FFI_CHECK(m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX, ValueError)
      << "gemm: dimensions must fit in a 32-bit int";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(ConstDataPtr(x)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(ConstDataPtr(w)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(DataPtr(out)) % 16 == 0,
                ValueError)
      << "gemm: operands must be 16-byte aligned";

  const DLDataType dtype = x.dtype();
  const bool is_fp16 = dtype.code == kDLFloat && dtype.bits == 16;
  const bool is_bf16 = dtype.code == kDLBfloat && dtype.bits == 16;

  const ffi::CUDADeviceGuard guard(x.device().device_id);
  const cudaStream_t stream = GetCudaStream(x);
  const void* x_ptr = ConstDataPtr(x);
  const void* w_ptr = ConstDataPtr(w);
  void* out_ptr = DataPtr(out);

  if (m <= gemv_max_rows) {
    if (is_fp16) {
      LaunchGemv<half>(x_ptr, w_ptr, out_ptr, m, n, k, stream);
    } else {
      TVM_FFI_CHECK(is_bf16, TypeError) << "gemm: unsupported dtype";
      LaunchGemv<cutlass::bfloat16_t>(x_ptr, w_ptr, out_ptr, m, n, k, stream);
    }
  } else if (is_fp16) {
    LaunchTiled<cutlass::half_t, SM80_16x8x16_F32F16F16F32_TN>(x_ptr, w_ptr, out_ptr, m, n, k,
                                                               stream);
  } else {
    TVM_FFI_CHECK(is_bf16, TypeError) << "gemm: unsupported dtype";
    LaunchTiled<cutlass::bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN>(x_ptr, w_ptr, out_ptr, m, n,
                                                                     k, stream);
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm, Gemm);

}  // namespace miniinfer::kernel
