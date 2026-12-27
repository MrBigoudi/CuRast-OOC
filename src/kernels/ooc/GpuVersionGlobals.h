#pragma once

#include "./GpuVersionInterface.h"
#include "./RenderInterface.h"
extern __device__ CGlobalVariables globalVariables;

struct CMemoryAllocator;
extern __device__ CMemoryAllocator globalAllocator;

/// Render cache and level of detail state (see RenderInterface.h)
extern __device__ CRenderCache renderCache;
