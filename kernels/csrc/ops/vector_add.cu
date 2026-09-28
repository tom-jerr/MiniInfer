#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

#include "../common.h"

namespace miniinfer::kernel {

namespace {

template <typename T>
__global__ void VectorAddKernel(const T* __restrict__ lhs, const T* __restrict__ rhs,
                                T* __restrict__ output, int64_t numel) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    output[i] = lhs[i] + rhs[i];
  }
}

template <typename T>
void LaunchVectorAdd(ffi::TensorView output, ffi::TensorView lhs, ffi::TensorView rhs,
                     cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int blocks =
      static_cast<int>(std::min<int64_t>((lhs.numel() + kThreads - 1) / kThreads, 65535));
  VectorAddKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T*>(ConstDataPtr(lhs)),
                                                   static_cast<const T*>(ConstDataPtr(rhs)),
                                                   static_cast<T*>(DataPtr(output)), lhs.numel());
}

}  // namespace

void VectorAdd(ffi::TensorView output, ffi::TensorView lhs, ffi::TensorView rhs) {
  CheckCuda(output, "output");
  CheckCuda(lhs, "lhs");
  CheckCuda(rhs, "rhs");
  CheckContiguous(output, "output");
  CheckContiguous(lhs, "lhs");
  CheckContiguous(rhs, "rhs");
  CheckSameDevice(output, lhs, "output", "lhs");
  CheckSameDevice(output, rhs, "output", "rhs");
  TVM_FFI_CHECK(output.numel() == lhs.numel() && lhs.numel() == rhs.numel(), ValueError)
      << "output, lhs, and rhs must contain the same number of elements";
  TVM_FFI_CHECK(SameDType(output, lhs) && SameDType(lhs, rhs), TypeError)
      << "output, lhs, and rhs must have the same dtype";
  if (lhs.numel() == 0) {
    return;
  }

  ffi::CUDADeviceGuard guard(lhs.device().device_id);
  const cudaStream_t stream = GetCudaStream(lhs);
  const DLDataType dtype = lhs.dtype();
  if (dtype.code == kDLFloat && dtype.bits == 16 && dtype.lanes == 1) {
    LaunchVectorAdd<half>(output, lhs, rhs, stream);
  } else if (dtype.code == kDLBfloat && dtype.bits == 16 && dtype.lanes == 1) {
    LaunchVectorAdd<__nv_bfloat16>(output, lhs, rhs, stream);
  } else if (dtype.code == kDLFloat && dtype.bits == 32 && dtype.lanes == 1) {
    LaunchVectorAdd<float>(output, lhs, rhs, stream);
  } else {
    TVM_FFI_THROW(TypeError) << "vector_add supports float16, bfloat16, and float32";
  }
  TVM_FFI_CHECK_CUDA_ERROR(cudaPeekAtLastError());
}

}  // namespace miniinfer::kernel

TVM_FFI_DLL_EXPORT_TYPED_FUNC(vector_add, miniinfer::kernel::VectorAdd);
