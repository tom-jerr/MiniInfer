#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

namespace miniinfer::kernel {

namespace ffi = tvm::ffi;

inline void CheckCuda(const ffi::TensorView& tensor, const char* name) {
  TVM_FFI_CHECK(tensor.device().device_type == kDLCUDA, ValueError)
      << name << " must be a CUDA tensor";
}

inline void CheckContiguous(const ffi::TensorView& tensor, const char* name) {
  TVM_FFI_CHECK(tensor.IsContiguous(), ValueError) << name << " must be contiguous";
}

inline void CheckRowsContiguous(const ffi::TensorView& tensor, const char* name) {
  int64_t expected_stride = 1;
  for (int dim = tensor.ndim() - 1; dim >= 1; --dim) {
    TVM_FFI_CHECK(tensor.stride(dim) == expected_stride, ValueError)
        << name << " must be contiguous within each row";
    expected_stride *= tensor.size(dim);
  }
  TVM_FFI_CHECK(tensor.stride(0) >= expected_stride, ValueError)
      << name << " rows must not overlap";
}

inline void CheckSameDevice(const ffi::TensorView& lhs, const ffi::TensorView& rhs,
                            const char* lhs_name, const char* rhs_name) {
  TVM_FFI_CHECK(lhs.device().device_type == rhs.device().device_type &&
                    lhs.device().device_id == rhs.device().device_id,
                ValueError)
      << lhs_name << " and " << rhs_name << " must be on the same device";
}

inline void* DataPtr(const ffi::TensorView& tensor) {
  return static_cast<void*>(static_cast<char*>(tensor.data_ptr()) + tensor.byte_offset());
}

inline const void* ConstDataPtr(const ffi::TensorView& tensor) {
  return static_cast<const void*>(static_cast<const char*>(tensor.data_ptr()) +
                                  tensor.byte_offset());
}

inline cudaStream_t GetCudaStream(const ffi::TensorView& tensor) {
  return reinterpret_cast<cudaStream_t>(
      TVMFFIEnvGetStream(tensor.device().device_type, tensor.device().device_id));
}

inline bool SameDType(const ffi::TensorView& lhs, const ffi::TensorView& rhs) {
  const DLDataType a = lhs.dtype();
  const DLDataType b = rhs.dtype();
  return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

inline int64_t DTypeBytes(const ffi::TensorView& tensor) {
  const DLDataType dtype = tensor.dtype();
  TVM_FFI_CHECK(dtype.lanes == 1 && dtype.bits > 0 && dtype.bits % 8 == 0, TypeError)
      << "only byte-aligned scalar dtypes are supported";
  return dtype.bits / 8;
}

}  // namespace miniinfer::kernel
