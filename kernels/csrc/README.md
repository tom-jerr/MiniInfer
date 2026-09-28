# MiniInfer TVM-FFI CUDA kernels

这里的 CUDA 算子通过 [Apache TVM-FFI](https://tvm.apache.org/ffi/) 导出，不再依赖
`torch/extension.h`、pybind11 或特定 Python ABI。PyTorch tensor 在 FFI 边界通过 DLPack
零拷贝转换，CUDA kernel 从宿主环境取得当前 stream，因此兼容 MiniInfer 的多 stream 和
CUDA Graph 路径。

## 构建

```bash
./kernels/csrc/build.sh
```

产物为 `kernels/lib/libminiinfer_kernels.so`。也可以直接运行：

```bash
python kernels/build.py
```

## 调用

```python
from kernels import store_kv_cache

store_kv_cache(key_cache, value_cache, indices, key, value)
```

`MHAKVCacheStorage.set_kv_buffer()` 已直接绑定此函数。旧的
`kernels.triton.store.store_kv_cache` 导入路径保留为兼容别名，但同样调用 CUDA 实现。

## 添加算子

1. 在 `ops/` 中实现接收 `tvm::ffi::TensorView` 的 C++/CUDA 函数。
2. 用 `TVM_FFI_DLL_EXPORT_TYPED_FUNC` 导出符号。
3. 将源文件加入 `kernels/build.py`。
4. 在 `kernels/ops.py` 添加薄封装；输出 tensor 应由 Python 侧预分配。

CUDA 算子必须在入口校验 device、dtype、shape 和 layout，并通过
`TVMFFIEnvGetStream` 使用调用方的当前 stream。

## Qwen3-0.6B KV benchmark

模型的 KV 行形状为 `[8, 128]`，默认以 bfloat16 测试 decode batch 和 prefill token 数：

```bash
python benchmark/bench_store_kv_cache.py
python benchmark/profile_store_kv_cache.py --tokens 4096 --implementation cuda
```

带宽 roofline、CUPTI 结果及调优取舍见
[`docs/store_kv_cache_TVM_FFI_CUDA.md`](../../docs/store_kv_cache_TVM_FFI_CUDA.md)。
