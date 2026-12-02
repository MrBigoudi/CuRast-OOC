#pragma once

// Occupancy of the inner nodes: two-level brick map (see `COccupancyMap' in GpuVersionInterface.h)
//
//   cell (x, y, z) in [0, 128)^3
//     slot  = (x >> 3) + 16 * ((y >> 3) + 16 * (z >> 3))   -> map->slots[slot]: brick index or empty
//     bit   = (x & 7)  +  8 * ((y & 7)  +  8 * (z & 7))    -> bricks[index].words[bit >> 5], bit & 31
//
// Lock-free: no thread ever waits for another one (Pascal has no independent thread scheduling, a lane
// spinning on a lock held by a lane of its own warp would hang). The only event that needs care is the
// first cell of a brick: the brick is installed with one compare-and-swap of its slot
//  - the lanes of a warp asking for the same slot elect one leader (one brick popped per warp)
//  - two warps installing the same slot at once: the loser takes the winner's brick, and its own (still
//    zero) goes to `occupancyReturnedBricks', given back to the pool by `kernel_occupancy_flush_returned'
//    (a pool is never pushed to in a kernel that pops from it)
//  - no brick left in the pool: the cell is not recorded (`OccupancyNotRecorded'), the caller drops the
//    voxel and flags the node (`CFlagHasIncompleteVoxels': its children are drawn instead). No error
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

/// A brick installed by another warp first: its own goes back to the pool later (never lost silently)
__device__ __forceinline__ void occupancyReturnBrick(uint32_t brick_index){
    const uint32_t position = __nv_atomic_fetch_add(&globalVariables.nbOccupancyReturnedBricks, 1u,
        __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    if(position < globalVariables.maxNbOccupancyReturnedBricks){
        globalVariables.occupancyReturnedBricks[position] = brick_index;
    } else {
        __nv_atomic_add(&globalVariables.nbOccupancyBricksLeaked, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    }
}

/// Brick of a slot, installed if the slot is empty; OCCUPANCY_EMPTY_SLOT if no brick is available
__device__ __forceinline__ uint32_t occupancyGetOrInstallBrick(COccupancyMap* map, uint32_t slot){
    uint32_t* entry = &map->slots[slot];
    const uint32_t brick = __nv_atomic_load_n(entry, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    if(brick != OCCUPANCY_EMPTY_SLOT){ return brick; }

    // First cell of the brick: the lanes of this warp installing the same slot share one brick
    auto active = cooperative_groups::coalesced_threads();
    auto group = warp_compat::labeled_partition(active, reinterpret_cast<uint64_t>(entry));
    uint32_t installed = OCCUPANCY_EMPTY_SLOT;
    if(group.thread_rank() == 0){
        COccupancyBrick* fresh = globalAllocator.bricksAllocator->tryAllocate();
        if(fresh){
            const uint32_t fresh_index = static_cast<uint32_t>(fresh - globalAllocator.bricksAllocator->allocated_memory);
            const uint32_t previous = atomicCAS(entry, OCCUPANCY_EMPTY_SLOT, fresh_index);
            if(previous == OCCUPANCY_EMPTY_SLOT){
                installed = fresh_index;
            } else {
                installed = previous;              // another warp was first
                occupancyReturnBrick(fresh_index);
            }
        } else {
            // Pool empty: another warp may have installed it meanwhile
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
        if(brick == OCCUPANCY_EMPTY_SLOT){ continue; }
        COccupancyBrick* pooled = occupancyBrick(brick);
        for(uint32_t w = 0; w < OCCUPANCY_BRICK_WORDS; w++){ pooled->words[w] = 0u; }
        globalAllocator.bricksAllocator->deallocate(pooled);
        map->slots[slot] = OCCUPANCY_EMPTY_SLOT;
    }
}
