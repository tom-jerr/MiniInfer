// W8A16 "dequant inside the kernel" linear layer:
//   out[M,N] = x[M,K](fp16/bf16) @ (w_int8[N,K] * w_scale[N])^T
//
// This is the tensor-core counterpart of ``gemm_int8`` (which is a bandwidth
// GEMV and only pays off at decode-sized M).  A prefill GEMM with int8 weights
// has to keep the weights packed on the way in and hand the tensor core fp16
// operands, so the B tile is staged in shared memory as int8 (cp.async, ZFILL),
// converted to the activation dtype with the per-output-channel scale folded in,
// and only then fed to the usual fp16/bf16 m16n8k16 atoms.  Folding the scale
// into the conversion keeps the epilogue free of any dequant bookkeeping.
//
// The target shapes are lm_head / qkv style problems (K = hidden, N = vocab or
// 3 * heads * head_dim) at prefill M; decode-sized M is better served by the
// existing W8A16 GEMV, which ``kernels/ops.py`` picks below its row threshold.
//
// Cost model: the conversion is one multiply + one convert per weight element
// per CTA, amortized over ``kBlkM`` rows, and the weight traffic is halved
// relative to an fp16 weight GEMM.

#include "../common.h"

#include <cstdint>

#include <cute/tensor.hpp>

#include <cutlass/bfloat16.h>
#include <cutlass/half.h>

namespace miniinfer::kernel {
namespace {

using namespace cute;

constexpr int kBlkM = 128;
constexpr int kBlkN = 128;
constexpr int kBlkK = 16;  // one m16n8k16 k-step per stage
constexpr int kPipes = 3;
constexpr int kThreads = 128;
// Shared-memory row pitch, in elements.  A pitch of (kBlkK + 8) fp16 elements
// is 16 bytes past a full row, which spreads the eight 16-byte rows of an LDSM
// matrix over all 32 bank groups; the int8 staging tile uses the same trick.
constexpr int kStrideA = kBlkK + 8;
constexpr int kStrideBq = kBlkK + 16;
constexpr int kStrideBh = kBlkK + 8;

template <class Element>
struct DequantSharedStorage {
  Element a[kPipes * kBlkM * kStrideA];
  int8_t bq[kPipes * kBlkN * kStrideBq];
  Element bh[kPipes * kBlkN * kStrideBh];
  Element scale[kBlkN];
};

template <class Element>
__global__ __launch_bounds__(kThreads) void DequantGemmKernel(const Element* __restrict__ A,
                                                              const int8_t* __restrict__ Bq,
                                                              const Element* __restrict__ w_scale,
                                                              Element* __restrict__ C, int M, int N,
                                                              int K) {
  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<DequantSharedStorage<Element>*>(smem_raw);

  auto sA_layout = make_layout(make_shape(Int<kBlkM>{}, Int<kBlkK>{}, Int<kPipes>{}),
                               make_stride(Int<kStrideA>{}, Int<1>{}, Int<kBlkM * kStrideA>{}));
  auto sBq_layout = make_layout(make_shape(Int<kBlkN>{}, Int<kBlkK>{}, Int<kPipes>{}),
                                make_stride(Int<kStrideBq>{}, Int<1>{}, Int<kBlkN * kStrideBq>{}));
  auto sBh_layout = make_layout(make_shape(Int<kBlkN>{}, Int<kBlkK>{}, Int<kPipes>{}),
                                make_stride(Int<kStrideBh>{}, Int<1>{}, Int<kBlkN * kStrideBh>{}));
  Tensor sA = make_tensor(make_smem_ptr(smem.a), sA_layout);
  Tensor sBq = make_tensor(make_smem_ptr(smem.bq), sBq_layout);
  Tensor sBh = make_tensor(make_smem_ptr(smem.bh), sBh_layout);

  const auto cta_tiler = make_shape(Int<kBlkM>{}, Int<kBlkN>{}, Int<kBlkK>{});
  const auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));
  Tensor mB = make_tensor(make_gmem_ptr(Bq), make_shape(N, K), make_stride(K, Int<1>{}));
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});

  // One 16-byte vector per thread per k step: 8 elements for the activation
  // tile (2 vectors per row) and 16 for the int8 weight tile (1 per row).
  auto copy_a = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, Element>{},
                                Layout<Shape<_64, _2>, Stride<_2, _1>>{}, Layout<Shape<_1, _8>>{});
  auto copy_b = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, int8_t>{},
                                Layout<Shape<_128, _1>>{}, Layout<Shape<_1, _16>>{});
  auto thr_copy_a = copy_a.get_slice(threadIdx.x);
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tAsA = thr_copy_a.partition_D(sA);
  auto thr_copy_b = copy_b.get_slice(threadIdx.x);
  Tensor tBgB = thr_copy_b.partition_S(gB);
  Tensor tBsBq = thr_copy_b.partition_D(sBq);

  if (threadIdx.x < kBlkN) {
    const int n = blockIdx.y * kBlkN + threadIdx.x;
    smem.scale[threadIdx.x] = n < N ? w_scale[n] : Element(0);
  }

  const int k_tiles = (K + kBlkK - 1) / kBlkK;
  Tensor cA = make_identity_tensor(make_shape(M, K));
  Tensor cB = make_identity_tensor(make_shape(N, K));
  Tensor tAcA = thr_copy_a.partition_S(local_tile(cA, cta_tiler, cta_coord, Step<_1, X, _1>{}));
  Tensor tBcB = thr_copy_b.partition_S(local_tile(cB, cta_tiler, cta_coord, Step<X, _1, _1>{}));
  auto cA0 = tAcA(_, _, _, 0);
  auto cAL = tAcA(_, _, _, k_tiles - 1);
  auto cB0 = tBcB(_, _, _, 0);
  auto cBL = tBcB(_, _, _, k_tiles - 1);
  Tensor tApA = make_tensor<bool>(shape(cA0));
  Tensor tApA_tail = make_tensor<bool>(shape(cA0));
  Tensor tBpB = make_tensor<bool>(shape(cB0));
  Tensor tBpB_tail = make_tensor<bool>(shape(cB0));
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(cA0); ++i) {
    tApA(i) = get<0>(cA0(i)) < M;
    tApA_tail(i) = (get<0>(cAL(i)) < M) && (get<1>(cAL(i)) + 8 <= K);
  }
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(cB0); ++i) {
    tBpB(i) = get<0>(cB0(i)) < N;
    tBpB_tail(i) = (get<0>(cBL(i)) < N) && (get<1>(cBL(i)) + 16 <= K);
  }

  using MmaAtomF16 = SM80_16x8x16_F32F16F16F32_TN;
  using MmaAtomBf16 = SM80_16x8x16_F32BF16BF16F32_TN;
  // Select on bf16 being *absent* rather than fp16 being present: ``half`` and
  // ``cutlass::half_t`` are distinct types, in and out of CUTLASS.
  using Atom =
      std::conditional_t<std::is_same_v<Element, cutlass::bfloat16_t>, MmaAtomBf16, MmaAtomF16>;
  using TiledMma = TiledMMA<MMA_Atom<Atom>, Layout<Shape<_2, _2, _1>>, Tile<_32, _32, _16>>;
  TiledMma mma{};
  ThrMMA thr_mma = mma.get_thread_slice(threadIdx.x);
  Tensor gC = local_tile(make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(N, Int<1>{})),
                         cta_tiler, cta_coord, Step<_1, _1, X>{});
  Tensor tCgC = thr_mma.partition_C(gC);
  Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));
  Tensor tCrB = thr_mma.partition_fragment_B(sBh(_, _, 0));
  Tensor tCrD = thr_mma.make_fragment_C(tCgC);
  clear(tCrD);

  using SmemAtom = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  TiledCopy s2r_a = make_tiled_copy_A(SmemAtom{}, mma);
  ThrCopy s2r_thr_a = s2r_a.get_slice(threadIdx.x);
  Tensor tXsA = s2r_thr_a.partition_S(sA);
  Tensor tXrA = s2r_thr_a.retile_D(tCrA);
  TiledCopy s2r_b = make_tiled_copy_B(SmemAtom{}, mma);
  ThrCopy s2r_thr_b = s2r_b.get_slice(threadIdx.x);
  Tensor tXsB = s2r_thr_b.partition_S(sBh);
  Tensor tXrB = s2r_thr_b.retile_D(tCrB);

  auto issue = [&](int ktile, int pipe) {
    if (ktile == k_tiles - 1) {
      copy_if(copy_a, tApA_tail, tAgA(_, _, _, ktile), tAsA(_, _, _, pipe));
      copy_if(copy_b, tBpB_tail, tBgB(_, _, _, ktile), tBsBq(_, _, _, pipe));
    } else {
      copy_if(copy_a, tApA, tAgA(_, _, _, ktile), tAsA(_, _, _, pipe));
      copy_if(copy_b, tBpB, tBgB(_, _, _, ktile), tBsBq(_, _, _, pipe));
    }
  };

  // int8 tile -> activation-dtype tile with the column scale folded in.  Every
  // thread converts a whole 16-byte chunk through registers, so the shared
  // memory traffic stays vectorized (LDS.128 + 2x STS.128) and the conversion
  // overlaps with the other resident CTA instead of stalling this one.
  constexpr int kConvChunks = kBlkN * kBlkK / 16;
  auto convert = [&](int pipe) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = threadIdx.x; i < kConvChunks; i += kThreads) {
      const int n = i / (kBlkK / 16);
      const int kc = i % (kBlkK / 16);
      const int8_t* src = &smem.bq[pipe * kBlkN * kStrideBq + n * kStrideBq + kc * 16];
      Element* dst = &smem.bh[pipe * kBlkN * kStrideBh + n * kStrideBh + kc * 16];
      const float scale = static_cast<float>(smem.scale[n]);
      const int4 packed = *reinterpret_cast<const int4*>(src);
      const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
      alignas(16) Element vals[16];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 16; ++j) {
        vals[j] = static_cast<Element>(static_cast<float>(bytes[j]) * scale);
      }
      reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(vals)[0];
      reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(vals)[1];
    }
  };

  int k_tile_count = k_tiles;
  int k_tile_next = 0;
  CUTE_UNROLL
  for (int pipe = 0; pipe < kPipes - 1; ++pipe) {
    issue(k_tile_next, pipe);
    cp_async_fence();
    --k_tile_count;
    if (k_tile_count > 0) {
      ++k_tile_next;
    }
  }

  int pipe_read = 0;
  int pipe_write = kPipes - 1;
  auto K_BLOCK_MAX = size<2>(tCrA);
  Tensor tXsA_p = tXsA(_, _, _, pipe_read);
  Tensor tXsB_p = tXsB(_, _, _, pipe_read);

  if (K_BLOCK_MAX > 1) {
    cp_async_wait<kPipes - 2>();
    __syncthreads();
    convert(pipe_read);
    __syncthreads();
    copy(SmemAtom{}, tXsA_p(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
    copy(SmemAtom{}, tXsB_p(_, _, Int<0>{}), tXrB(_, _, Int<0>{}));
  }

  CUTE_NO_UNROLL
  while (k_tile_count > -(kPipes - 1)) {
    CUTE_UNROLL
    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        tXsA_p = tXsA(_, _, _, pipe_read);
        tXsB_p = tXsB(_, _, _, pipe_read);
        cp_async_wait<kPipes - 2>();
        __syncthreads();
        convert(pipe_read);
        __syncthreads();
      }
      auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
      copy(SmemAtom{}, tXsA_p(_, _, k_block_next), tXrA(_, _, k_block_next));
      copy(SmemAtom{}, tXsB_p(_, _, k_block_next), tXrB(_, _, k_block_next));
      if (k_block == 0) {
        issue(k_tile_next, pipe_write);
        cp_async_fence();
        --k_tile_count;
        if (k_tile_count > 0) {
          ++k_tile_next;
        }
        pipe_write = pipe_read;
        pipe_read = (pipe_read == kPipes - 1) ? 0 : pipe_read + 1;
      }
      gemm(mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrD);
    }
  }

  Tensor cC = make_identity_tensor(make_shape(M, N));
  Tensor gCc = local_tile(cC, cta_tiler, cta_coord, Step<_1, _1, X>{});
  Tensor tCcC = thr_mma.partition_C(gCc);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrD); ++i) {
    auto coord = tCcC(i);
    const int m = int(get<0>(coord));
    const int n = int(get<1>(coord));
    if (m < M && n < N) {
      tCgC(i) = static_cast<Element>(tCrD(i));
    }
  }
}

template <class Element>
void LaunchDequant(const void* x, const void* w, const void* scales, void* out, int64_t m, int64_t n,
                   int64_t k, cudaStream_t stream) {
  auto kernel = DequantGemmKernel<Element>;
  const int smem_size = sizeof(DequantSharedStorage<Element>);
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
  const dim3 grid(static_cast<unsigned>((m + kBlkM - 1) / kBlkM),
                  static_cast<unsigned>((n + kBlkN - 1) / kBlkN));
  kernel<<<grid, kThreads, smem_size, stream>>>(
      static_cast<const Element*>(x), static_cast<const int8_t*>(w),
      static_cast<const Element*>(scales), static_cast<Element*>(out), static_cast<int>(m),
      static_cast<int>(n), static_cast<int>(k));
}

void GemmDequant(ffi::TensorView x, ffi::TensorView w, ffi::TensorView scales,
                 ffi::TensorView out) {
  const std::pair<ffi::TensorView, const char*> tensors[] = {
      {x, "x"}, {w, "w"}, {scales, "scales"}, {out, "out"}};
  for (const auto& [tensor, name] : tensors) {
    CheckCuda(tensor, name);
    CheckContiguous(tensor, name);
  }
  CheckSameDevice(x, w, "x", "w");
  CheckSameDevice(x, out, "x", "out");
  TVM_FFI_CHECK(x.ndim() == 2 && w.ndim() == 2 && out.ndim() == 2, ValueError)
      << "gemm_dequant: x/w/out must be 2-D";
  TVM_FFI_CHECK(w.dtype().code == kDLInt && w.dtype().bits == 8 && w.dtype().lanes == 1, TypeError)
      << "gemm_dequant: w must be int8";
  TVM_FFI_CHECK(scales.ndim() == 1 && scales.size(0) == w.size(0) && SameDType(scales, out),
                ValueError)
      << "gemm_dequant: scales must be [N] and share the activation dtype";
  TVM_FFI_CHECK(SameDType(x, out) && x.dtype().bits == 16 &&
                    (x.dtype().code == kDLFloat || x.dtype().code == kDLBfloat),
                TypeError)
      << "gemm_dequant: x/out must be fp16 or bf16";
  const int64_t m = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n = w.size(0);
  TVM_FFI_CHECK(w.size(1) == k && out.size(0) == m && out.size(1) == n, ValueError)
      << "gemm_dequant: expected x[M,K] @ w[N,K]^T -> out[M,N]";
  TVM_FFI_CHECK(k % 16 == 0 && m > 0 && n > 0 && k > 0, ValueError)
      << "gemm_dequant: K must be a multiple of 16 and M/N/K non-empty";
  TVM_FFI_CHECK(m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX, ValueError)
      << "gemm_dequant: dimensions must fit in a 32-bit int";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(ConstDataPtr(x)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(ConstDataPtr(w)) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(DataPtr(out)) % 16 == 0,
                ValueError)
      << "gemm_dequant: x, w and out must be 16-byte aligned";

  const ffi::CUDADeviceGuard guard(x.device().device_id);
  const cudaStream_t stream = GetCudaStream(x);
  const void* x_ptr = ConstDataPtr(x);
  const void* w_ptr = ConstDataPtr(w);
  const void* scales_ptr = ConstDataPtr(scales);
  void* out_ptr = DataPtr(out);
  if (x.dtype().code == kDLFloat) {
    LaunchDequant<half>(x_ptr, w_ptr, scales_ptr, out_ptr, m, n, k, stream);
  } else {
    TVM_FFI_CHECK(x.dtype().code == kDLBfloat, TypeError) << "gemm_dequant: unsupported dtype";
    LaunchDequant<cutlass::bfloat16_t>(x_ptr, w_ptr, scales_ptr, out_ptr, m, n, k, stream);
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaGetLastError());
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_dequant, GemmDequant);

}  // namespace miniinfer::kernel
