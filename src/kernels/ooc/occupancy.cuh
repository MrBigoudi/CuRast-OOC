#pragma once

// Occupancy of the inner nodes: two-level brick map (see `COccupancyMap' in GpuVersionInterface.h)
//
//   cell (x, y, z) in [0, 128)^3
//     slot  = (x >> 3) + 16 * ((y >> 3) + 16 * (z >> 3))   -> map->slots[slot]: brick index or empty
//     bit   = (x & 7)  +  8 * ((y & 7)  +  8 * (z & 7))    -> bricks[index].words[bit >> 5], bit & 31
//
// Installing a brick (the first cell of a brick): its slot is claimed first (EMPTY -> PENDING, one
// compare-and-swap), and only the claimer pops a brick and publishes it (or EMPTY again if the pool is
// empty). So a slot never costs more than one brick, however many warps want it at the same instant
// (when a batch reaches a new region, every warp walking down the octree asks for the same slots of all
// the nodes on its path: the old allocate-then-CAS scheme popped one brick per warp there, and the losers'
// bricks were only given back at the next eviction pass, or lost when they overflowed the returned list)
//  - the lanes of a warp asking for the same slot elect one leader
//  - a leader that finds the slot PENDING waits for it, but only after every claim of its own warp is
//    published (`active.sync()'), and a claimer publishes without waiting for anything: the slot is held
//    by a lane of another warp that is about to publish. Safe without independent thread scheduling
//    (Pascal: a lane never waits for a lane of its own warp)
//  - no brick left in the pool: the cell is not recorded (`OccupancyNotRecorded'), the caller drops the
//    voxel and flags the node (`CFlagHasIncompleteVoxels': its children are drawn instead). No error
// PENDING never outlives a kernel (a claimer publishes before it returns)
//
// The bricks are zero in their pool, so a brick is usable as soon as its index is visible

#include "../warp_compat.cuh"

enum COccupancyResult : uint32_t {
    OccupancyNewlySet = 0,     // the cell was empty: the caller creates its voxel
    OccupancyAlreadySet = 1,   // the cell already has a voxel
    OccupancyNotRecorded = 2,  // no brick available: the voxel is dropped
};

__device__ __forceinline__ COccupancyBrick* occupancyBrick(uint32_t brick_index){
    return globalAllocator.bricksAllocator->allocated_memory + brick_index;
}

/// Brick of a slot, installed if the slot is empty; OCCUPANCY_EMPTY_SLOT if no brick is available
__device__ __forceinline__ uint32_t occupancyGetOrInstallBrick(COccupancyMap* map, uint32_t slot){
    uint32_t* entry = &map->slots[slot];
    const uint32_t brick = __nv_atomic_load_n(entry, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    if(brick < OCCUPANCY_PENDING_SLOT){ return brick; }

    // Empty or being installed: the lanes of this warp asking for the same slot share one leader
    auto active = cooperative_groups::coalesced_threads();
    auto group = warp_compat::labeled_partition(active, reinterpret_cast<uint64_t>(entry));
    uint32_t installed = OCCUPANCY_PENDING_SLOT;
    if(group.thread_rank() == 0){
        // Claim the slot: the only thread that pops a brick for it
        const uint32_t previous = atomicCAS(entry, OCCUPANCY_EMPTY_SLOT, OCCUPANCY_PENDING_SLOT);
        if(previous == OCCUPANCY_EMPTY_SLOT){
            COccupancyBrick* fresh = globalAllocator.bricksAllocator->tryAllocate();
            installed = fresh
                ? static_cast<uint32_t>(fresh - globalAllocator.bricksAllocator->allocated_memory)
                : OCCUPANCY_EMPTY_SLOT;   // pool empty: the slot is free again (a later sample retries)
            __nv_atomic_store_n(entry, installed, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        } else {
            installed = previous;         // installed, or claimed by another warp (PENDING)
        }
    }
    // Every claim of this warp is published before any of its lanes waits for another warp's
    active.sync();
    if(group.thread_rank() == 0){
        while(installed == OCCUPANCY_PENDING_SLOT){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
            installed = __nv_atomic_load_n(entry, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }
    return group.shfl(installed, 0);
}

/// Mark a cell of a node's occupancy (any thread, any number of threads at once)
__device__ __forceinline__ COccupancyResult occupancyTestAndSet(COccupancyMap* map, const glm::uvec3& cell){
    const uint32_t brick = occupancyGetOrInstallBrick(map, COccupancyMap::slotOf(cell));
    if(brick == OCCUPANCY_EMPTY_SLOT){
        __nv_atomic_add(&globalVariables.nbOccupancyCellsDropped, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        return OccupancyNotRecorded;
    }
    const uint32_t bit = COccupancyMap::bitOf(cell);
    uint32_t* word = &occupancyBrick(brick)->words[bit >> 5];
    const uint32_t mask = 1u << (bit & 31u);
    // Cheap test first: most cells hit by the points of an update are already occupied
    if(__nv_atomic_load_n(word, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE) & mask){ return OccupancyAlreadySet; }
    const uint32_t old = __nv_atomic_fetch_or(word, mask, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    return (old & mask) ? OccupancyAlreadySet : OccupancyNewlySet;
}

/// Give every brick of a map back to the pool (zeroed) and empty its slots, with the threads of a block
/// (`thread_id' among `nb_threads'). Only in a kernel that does not pop bricks. The map itself is then
/// given back by `CMemoryAllocator::delOccupancyGrid'
__device__ __forceinline__ void occupancyReleaseBricks(COccupancyMap* map, uint32_t thread_id, uint32_t nb_threads){
    for(uint32_t slot = thread_id; slot < OCCUPANCY_MAP_SLOTS; slot += nb_threads){
        const uint32_t brick = map->slots[slot];
        if(brick >= OCCUPANCY_PENDING_SLOT){ continue; }   // empty (PENDING never outlives a kernel)
        COccupancyBrick* pooled = occupancyBrick(brick);
        for(uint32_t w = 0; w < OCCUPANCY_BRICK_WORDS; w++){ pooled->words[w] = 0u; }
        globalAllocator.bricksAllocator->deallocate(pooled);
        map->slots[slot] = OCCUPANCY_EMPTY_SLOT;
    }
}
