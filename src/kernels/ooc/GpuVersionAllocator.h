#pragma once

#include "./GpuVersionInterface.h"
#include "./GpuVersionGlobals.h"

enum AllocatorId {
    ChunkAllocator,
    OccupancyGridAllocator,
    OctreeNodeAllocator,
    OccupancyBrickAllocator,
};



/// A pre-allocated pool of elements
template <typename T>
struct CAllocatorPool {
    /// The pool capacity
    const uint32_t CAPACITY;
    const AllocatorId ALLOCATOR_ID;

    /// A pointer to the contiguous pre-allocated memory
    T* allocated_memory = nullptr;
    /// The stack of free indices
    uint32_t* free_stack;
    /// The atomic pointer to the top of the stack 
    uint32_t free_top;

    /// The actual number of allocated elements
    uint32_t nb_allocated_elements = 0;
    
#ifdef __CUDACC__
    // Pop from stack
    __device__ T* allocate() {
        uint32_t stack_pos = __nv_atomic_fetch_sub(&free_top, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        if(stack_pos == 0 || stack_pos > CAPACITY) {
            switch(ALLOCATOR_ID){
                case ChunkAllocator:
                    printf("ERROR: can't allocate more `Chunk' elements\n");
                    customAssert();
                case OccupancyGridAllocator:
                    printf("ERROR: can't allocate more `OccupancyGrid' elements\n");
                    customAssert();
                case OctreeNodeAllocator:
                    printf("ERROR: can't allocate more `OctreeNode' elements\n");
                    customAssert();
                case OccupancyBrickAllocator:
                    printf("ERROR: can't allocate more `OccupancyBrick' elements\n");
                    customAssert();
            }
        }
        uint32_t idx = free_stack[stack_pos - 1];
        __nv_atomic_add(&nb_allocated_elements, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        return &allocated_memory[idx];
    }

    /// Pop from the stack, or nullptr when it is empty (no error: the caller degrades). Like
    /// `allocate', never in the same kernel as `deallocate' (the stack is not safe for both at once):
    /// a failed pop gives its decrement back, so concurrent pops never take the same element
    __device__ T* tryAllocate() {
        uint32_t stack_pos = __nv_atomic_fetch_sub(&free_top, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        if(stack_pos == 0 || stack_pos > CAPACITY) {
            __nv_atomic_add(&free_top, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            return nullptr;
        }
        uint32_t idx = free_stack[stack_pos - 1];
        __nv_atomic_add(&nb_allocated_elements, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        return &allocated_memory[idx];
    }

    // Push back into stack
    __device__ void deallocate(T* ptr) {
        uint32_t idx = (uint32_t)(ptr - allocated_memory);
        uint32_t stack_pos = __nv_atomic_fetch_add(&free_top, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        free_stack[stack_pos] = idx;
        __nv_atomic_sub(&nb_allocated_elements, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    }
#endif //__CUDACC__
};




struct CMemoryAllocator {
    /// The chunk allocator: point chunks and voxel chunks share it (see `CChunk')
    CAllocatorPool<CChunk>* chunksAllocator = nullptr;
    /// The occupancy map allocator (one 16 KB top table per inner node, see `COccupancyMap')
    CAllocatorPool<COccupancyMap>* gridsAllocator = nullptr;
    /// The occupancy bricks (64 bytes each), shared by every map
    CAllocatorPool<COccupancyBrick>* bricksAllocator = nullptr;
    /// The Node allocator
    CAllocatorPool<COctreeNode>* nodesAllocator = nullptr;

    ////////////////////////////////////////////////////////////
    ////////////////////////// CHUNKS //////////////////////////
    ////////////////////////////////////////////////////////////

#ifdef __CUDACC__

    /// Allocate a new chunk of points / voxels (an empty chunk, the last of its list)
    template <typename TChunk>
    __device__ TChunk* newChunk(bool will_update_metrics = true){
        // UI values
        if(will_update_metrics){
            __nv_atomic_add(&globalVariables.nbNewChunksThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalNewChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.currentNbChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }

        TChunk* new_chunk = reinterpret_cast<TChunk*>(chunksAllocator->allocate());
        new_chunk->size = 0;
        new_chunk->next = nullptr;
        return new_chunk;
    }
    __device__ CPointChunk* newPointChunk(bool will_update_metrics = true){
        return newChunk<CPointChunk>(will_update_metrics);
    }
    __device__ CVoxelChunk* newVoxelChunk(bool will_update_metrics = true){
        return newChunk<CVoxelChunk>(will_update_metrics);
    }

    /// Deallocate a chunk and all the chunks after it
    template <typename TChunk>
    __device__ void delChunk(TChunk* chunk, bool will_update_metrics = true){
        if(!chunk){return;}

        // Get the chunks to deallocate
        TChunk* cur_chunk = chunk;
        while(cur_chunk){
            TChunk* next = cur_chunk->next;
            cur_chunk->next = nullptr;
            cur_chunk->size = 0;
            chunksAllocator->deallocate(asPoolChunk(cur_chunk));
            cur_chunk = next;

            // UI values
            if(will_update_metrics){
                __nv_atomic_add(&globalVariables.nbDeletedChunksThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                __nv_atomic_add(&globalVariables.nbTotalDeletedChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                __nv_atomic_sub(&globalVariables.currentNbChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            }
        }
    }
    /// Deallocate a single chunk (not the ones after it)
    template <typename TChunk>
    __device__ void delChunkSingle(TChunk* chunk, bool will_update_metrics = true){
        if(!chunk){return;}

        chunk->next = nullptr;
        chunk->size = 0;
        chunksAllocator->deallocate(asPoolChunk(chunk));

        // UI values
        if(will_update_metrics){
            __nv_atomic_add(&globalVariables.nbDeletedChunksThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalDeletedChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_sub(&globalVariables.currentNbChunks, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }



    ////////////////////////////////////////////////////////////
    ////////////////////////// GRIDS ///////////////////////////
    ////////////////////////////////////////////////////////////
    
    /// A new occupancy map (every slot empty: pool invariant), or nullptr when the pool is empty: the
    /// caller leaves the node without occupancy and flags its voxels incomplete (no error)
    __device__ COccupancyMap* newOccupancyGrid(bool will_update_metrics = true){
        COccupancyMap* map = gridsAllocator->tryAllocate();
        // UI values
        if(map && will_update_metrics){
            __nv_atomic_add(&globalVariables.nbNewGridsThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalNewGrids, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.currentNbGrids, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
        return map;
    }

    /// Give an occupancy map back to its pool. Its bricks must have been released first (every slot
    /// empty, see `occupancyReleaseBricks'): the pool only holds empty maps
    __device__ void delOccupancyGrid(COccupancyMap* grid, bool will_update_metrics = true){
        if(!grid){return;}

        // UI values
        if(will_update_metrics){
            __nv_atomic_add(&globalVariables.nbDeletedGridsThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalDeletedGrids, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_sub(&globalVariables.currentNbGrids, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
        gridsAllocator->deallocate(grid);
    }



    ////////////////////////////////////////////////////////////
    ////////////////////////// NODES ///////////////////////////
    ////////////////////////////////////////////////////////////
    
    /// Allocate a new node
    __device__ COctreeNode* newOctreeNode(CIdAABB aabb_index, bool will_update_metrics = true){
        // UI values
        if(will_update_metrics){
            __nv_atomic_add(&globalVariables.nbNewNodesThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalNewNodes, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
        COctreeNode* node = nodesAllocator->allocate();
        new (node) COctreeNode();
        node->aabb_index = aabb_index;
        return node;
    }


    /// Deallocate a node
    __device__ void delOctreeNode(COctreeNode* node, bool node_only, bool will_update_metrics = true){
        if(!node){return;}

        // UI values
        if(will_update_metrics){
            __nv_atomic_add(&globalVariables.nbDeletedNodesThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_add(&globalVariables.nbTotalDeletedNodes, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }

        delChunk(node->points, will_update_metrics);
        node->points = nullptr;
        delChunk(node->voxels, will_update_metrics);
        node->voxels = nullptr;
        delOccupancyGrid(node->occupancy, will_update_metrics);
        node->occupancy = nullptr;

        for(uint32_t i=0; i<8; i++){
            if(!node_only){
                delOctreeNode(node->children[i], false, will_update_metrics);
            }
            node->children[i] = nullptr;
        }

        node->aabb_index = CINVALID_ID;
        node->points_counter = 0;
        node->voxels_counter = 0;
        node->points_stored = 0;
        node->points_last_stored = 0;
        node->voxels_last_stored = 0;
        node->voxels_stored = 0;
        node->children_ids = 0;
        node->level = 0;
        node->cur_id = 0;
        node->flags = 0;

        nodesAllocator->deallocate(node);
    }
    
#endif // __CUDACC__

};