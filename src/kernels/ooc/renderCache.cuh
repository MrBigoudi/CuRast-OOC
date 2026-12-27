#pragma once

// Render cache (see RenderInterface.h): pages and entries
//
// Both pools are LIFO stacks of free indices with an atomic top, like `CAllocatorPool': any number of
// threads may pop at once (the eviction pass, the commits of the uploads) or push at once (the
// maintenance), but never pop and push in the same kernel. A failed pop gives its decrement back, so
// concurrent pops never take the same element
//
// An entry is only modified by one thread at a time: one block handles one node in the eviction pass
// and in the commits (thread 0 reserves, every thread copies, thread 0 publishes the new counts after a
// __syncthreads), and the kernels run in order on the same stream

__device__ __forceinline__ uint32_t renderPopIndex(uint32_t* stack, uint32_t* top, uint32_t capacity){
    const uint32_t position = __nv_atomic_fetch_sub(top, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    if(position == 0 || position > capacity){
        __nv_atomic_fetch_add(top, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        return RENDER_INVALID;
    }
    return stack[position - 1];
}

__device__ __forceinline__ void renderPushIndex(uint32_t* stack, uint32_t* top, uint32_t index){
    const uint32_t position = __nv_atomic_fetch_add(top, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    stack[position] = index;
}

__device__ __forceinline__ uint32_t renderPopPage(){
    return renderPopIndex(renderCache.freePages, &renderCache.nbFreePages, renderCache.maxNbPages);
}
__device__ __forceinline__ void renderPushPage(uint32_t page){
    renderPushIndex(renderCache.freePages, &renderCache.nbFreePages, page);
}

/// Page `k' of the points / voxels of entry `entry'
__device__ __forceinline__ uint32_t& renderEntryPointPage(uint32_t entry, uint32_t k){
    return renderCache.entryPages[uint64_t(entry) * renderCache.pagesPerEntry + k];
}
__device__ __forceinline__ uint32_t& renderEntryVoxelPage(uint32_t entry, uint32_t k){
    return renderCache.entryPages[uint64_t(entry) * renderCache.pagesPerEntry + renderCache.pointPagesPerEntry + k];
}

__device__ __forceinline__ CPackedPoint* renderPagePoints(uint32_t page){
    return reinterpret_cast<CPackedPoint*>(renderCache.pages + uint64_t(page) * RENDER_PAGE_BYTES);
}
__device__ __forceinline__ CVoxel* renderPageVoxels(uint32_t page){
    return reinterpret_cast<CVoxel*>(renderCache.pages + uint64_t(page) * RENDER_PAGE_BYTES);
}

/// Address of the stored point / voxel `index' of an entry (its page must be allocated)
__device__ __forceinline__ CPackedPoint* renderEntryPoint(uint32_t entry, uint32_t index){
    return renderPagePoints(renderEntryPointPage(entry, index / RENDER_POINTS_PER_PAGE)) + (index % RENDER_POINTS_PER_PAGE);
}
__device__ __forceinline__ CVoxel* renderEntryVoxel(uint32_t entry, uint32_t index){
    return renderPageVoxels(renderEntryVoxelPage(entry, index / RENDER_VOXELS_PER_PAGE)) + (index % RENDER_VOXELS_PER_PAGE);
}

/// True if the entry holds the whole stored part of its node (`nb_*_stored' elements)
__device__ __forceinline__ bool renderEntryIsComplete(uint32_t entry, uint32_t nb_points_stored, uint32_t nb_voxels_stored){
    if(nb_points_stored == 0 && nb_voxels_stored == 0){ return true; }
    if(entry == RENDER_INVALID){ return false; }
    const CRenderEntry& e = renderCache.entries[entry];
    return e.nb_points >= nb_points_stored && e.nb_voxels >= nb_voxels_stored;
}

/// A new (empty) entry for `node', or RENDER_INVALID if none is left. Single thread per node
__device__ __forceinline__ uint32_t renderAllocEntry(CIdAABB node, uint32_t last_used){
    const uint32_t entry = renderPopIndex(renderCache.freeEntries, &renderCache.nbFreeEntries, renderCache.maxNbEntries);
    if(entry == RENDER_INVALID){ return RENDER_INVALID; }
    CRenderEntry e = {};
    e.node = node;
    e.nb_points = 0;
    e.nb_voxels = 0;
    e.nb_point_pages = 0;
    e.nb_voxel_pages = 0;
    e.last_used = last_used;
    renderCache.entries[entry] = e;
    renderCache.entryOfNode[node] = entry;
    return entry;
}

/// Single thread: make room in `entry' for `nb_points' points after its first `first_point' ones and
/// `nb_voxels' voxels after its first `first_voxel' ones (the pages are allocated; the counts are only
/// published by `renderPublishAppend', once the elements are written). The counts are reduced to what
/// fits (pages left, capacity of an entry). Returns false if nothing can be appended
__device__ __forceinline__ bool renderReserveAppend(uint32_t entry,
    uint32_t first_point, uint32_t& nb_points, uint32_t first_voxel, uint32_t& nb_voxels
){
    CRenderEntry& e = renderCache.entries[entry];

    // Points
    nb_points = (first_point >= renderCache.maxPointsPerEntry) ? 0u : min(nb_points, renderCache.maxPointsPerEntry - first_point);
    if(nb_points > 0){
        const uint32_t needed = (first_point + nb_points + RENDER_POINTS_PER_PAGE - 1u) / RENDER_POINTS_PER_PAGE;
        uint32_t allocated = e.nb_point_pages;
        while(allocated < needed){
            const uint32_t page = renderPopPage();
            if(page == RENDER_INVALID){ break; }
            renderEntryPointPage(entry, allocated) = page;
            allocated++;
        }
        e.nb_point_pages = uint16_t(allocated);
        const uint32_t capacity = allocated * RENDER_POINTS_PER_PAGE;
        nb_points = (capacity > first_point) ? min(nb_points, capacity - first_point) : 0u;
    }

    // Voxels
    nb_voxels = (first_voxel >= renderCache.maxVoxelsPerEntry) ? 0u : min(nb_voxels, renderCache.maxVoxelsPerEntry - first_voxel);
    if(nb_voxels > 0){
        const uint32_t needed = (first_voxel + nb_voxels + RENDER_VOXELS_PER_PAGE - 1u) / RENDER_VOXELS_PER_PAGE;
        uint32_t allocated = e.nb_voxel_pages;
        while(allocated < needed){
            const uint32_t page = renderPopPage();
            if(page == RENDER_INVALID){ break; }
            renderEntryVoxelPage(entry, allocated) = page;
            allocated++;
        }
        e.nb_voxel_pages = uint16_t(allocated);
        const uint32_t capacity = allocated * RENDER_VOXELS_PER_PAGE;
        nb_voxels = (capacity > first_voxel) ? min(nb_voxels, capacity - first_voxel) : 0u;
    }
    return nb_points > 0 || nb_voxels > 0;
}

/// Single thread, after every thread of the block wrote the elements reserved by `renderReserveAppend'
__device__ __forceinline__ void renderPublishAppend(uint32_t entry, uint32_t new_nb_points, uint32_t new_nb_voxels){
    CRenderEntry& e = renderCache.entries[entry];
    e.nb_points = max(e.nb_points, new_nb_points);
    e.nb_voxels = max(e.nb_voxels, new_nb_voxels);
}

/// Pages allocated by an entry
__device__ __forceinline__ uint32_t renderEntryNbPages(uint32_t entry){
    if(entry == RENDER_INVALID){ return 0u; }
    const CRenderEntry& e = renderCache.entries[entry];
    return uint32_t(e.nb_point_pages) + uint32_t(e.nb_voxel_pages);
}
