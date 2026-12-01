#pragma once

// Driver API functions whose signature changed in CUDA 13.
// Allows building with CUDA 12.x (needed for GPUs older than Turing, e.g. Pascal),
// see CURAST_LEGACY_GPU in CMakeLists.txt. With CUDA 13 these are plain forwards.

#include <cstddef>
#include "cuda.h"

#if CUDA_VERSION < 12080
	#error "CuRast needs CUDA 12.8 or newer (cuMemcpyBatchAsync)"
#endif

inline CUresult cuCompatCtxCreate(CUcontext* ctx, unsigned int flags, CUdevice device){
#if CUDA_VERSION >= 13000
	CUctxCreateParams creationParams = {};
	return cuCtxCreate(ctx, &creationParams, flags, device);
#else
	return cuCtxCreate(ctx, flags, device);
#endif
}

inline CUresult cuCompatMemcpyBatchAsync(
	CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
	CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
	CUstream stream
){
#if CUDA_VERSION >= 13000
	return cuMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream);
#else
	size_t failIdx = 0;
	return cuMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, &failIdx, stream);
#endif
}
