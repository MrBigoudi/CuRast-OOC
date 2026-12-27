#include "utils.cuh"

// To define them only once
__device__ CGlobalVariables globalVariables;
__device__ CMemoryAllocator globalAllocator;
__device__ CRenderCache renderCache;


/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
extern "C" __global__
void kernel_init_global_buffers(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    for(uint32_t i = thread_id; i < globalVariables.maxNbConcurrentNodes; i += nb_threads){
        globalVariables.relationshipMap[i] = CGlobalVariables::Relationship();
        globalVariables.nodesFlags[i] = 0;
    }
    for(uint32_t i = thread_id; i < globalVariables.maxNbResidentNodes; i += nb_threads){
        globalVariables.packedNodes[i] = nullptr;
    }
    for(uint32_t i = thread_id; i < globalVariables.maxNbGridsToInit; i += nb_threads){
        globalVariables.gridsToInitExchangedIndex[i] = -1;
    }

    for(uint32_t i = thread_id; i < globalVariables.maxNbBatches; i += nb_threads){
        globalVariables.batchesAddedMask[i] = BatchHandled;
        globalVariables.batchesToAddCounts[i] = 0;
    }

    for(uint32_t i = thread_id; i < globalVariables.updatesCacheSize; i += nb_threads){
        globalVariables.updatesCache[i] = CINVALID_ID;
    }


    if(thread_id == 0){
        // Create the main octree
        CIdAABB id = createNewNodeId();
        globalVariables.mainOctree = globalAllocator.newOctreeNode(id);
        globalVariables.packedNodes[0] = globalVariables.mainOctree;
        globalVariables.mainOctree->cur_id = 0;
        globalVariables.curNbNodes = 1;

        printf("Max nb batches: %d\n", globalVariables.maxNbBatches);
    }
}























/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
/// Each thread is filling independently it's own bounding box before combining all of them
extern "C" __global__
void kernel_init_octree_part_1_aabb_measuring(){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    uint32_t first_point = block_id * nb_threads_per_block + thread_id;
    uint32_t step = nb_blocks * nb_threads_per_block;

    // if(block_id == 0 && thread_id == 0){
    //     printf("kernel_init_octree_part_1_aabb_measuring\n");
    // }

    __shared__ float shBlockMinX;
    __shared__ float shBlockMinY;
    __shared__ float shBlockMinZ;
    __shared__ float shBlockMaxX;
    __shared__ float shBlockMaxY;
    __shared__ float shBlockMaxZ;

    // Thread level AABB
    CAABB tmp_aabb = CAABB();
    bool is_init = false;

    if(thread_id == 0){ 
        shBlockMinX = shBlockMinY = shBlockMinZ =  INFINITY;
        shBlockMaxX = shBlockMaxY = shBlockMaxZ = -INFINITY; 
    }
    __syncthreads();

    for(uint32_t batch = 0; batch < globalVariables.maxNbBatches; batch++){
        if(globalVariables.batchesAddedMask[batch] != BatchToHandle){continue;}
        
        CPoint* new_points = globalVariables.batchesToAddPoints[batch];
        uint32_t nb_new_points = globalVariables.batchesToAddCounts[batch];

#ifdef ASSERT_ENABLED
        if(nb_new_points > globalVariables.maxBatchSize){
            printf("ERROR: On init, batch size exceeded the limit: %d / %d\n", 
                nb_new_points, globalVariables.maxBatchSize
            );
            customAssert();
        }
#endif


        for(uint32_t i = first_point; i < nb_new_points; i += step){
            CPoint& point = new_points[i];
            if(!is_init){
                globalVariables.isInitialised = true;
                tmp_aabb.mins = new_points[i].position;
                tmp_aabb.maxs = new_points[i].position;
                is_init = true;
                continue;
            }

            tmp_aabb.maxs.x = max(tmp_aabb.maxs.x, point.position.x);
            tmp_aabb.maxs.y = max(tmp_aabb.maxs.y, point.position.y);
            tmp_aabb.maxs.z = max(tmp_aabb.maxs.z, point.position.z);
            tmp_aabb.mins.x = min(tmp_aabb.mins.x, point.position.x);
            tmp_aabb.mins.y = min(tmp_aabb.mins.y, point.position.y);
            tmp_aabb.mins.z = min(tmp_aabb.mins.z, point.position.z);
        }
    }

    // Block level AABB
    atomicMinFloatRelaxedOrderBlockScope(
        &shBlockMinX,
        tmp_aabb.mins.x
    );
    atomicMinFloatRelaxedOrderBlockScope(
        &shBlockMinY,
        tmp_aabb.mins.y
    );
    atomicMinFloatRelaxedOrderBlockScope(
        &shBlockMinZ,
        tmp_aabb.mins.z
    );
    atomicMaxFloatRelaxedOrderBlockScope(
        &shBlockMaxX,
        tmp_aabb.maxs.x
    );
    atomicMaxFloatRelaxedOrderBlockScope(
        &shBlockMaxY,
        tmp_aabb.maxs.y
    );
    atomicMaxFloatRelaxedOrderBlockScope(
        &shBlockMaxZ,
        tmp_aabb.maxs.z
    );
    __syncthreads();

    // Grid level AABB
    if(thread_id == 0 && shBlockMinX <= shBlockMaxX){
        atomicMinFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.x,
            shBlockMinX
        );
        atomicMinFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.y,
            shBlockMinY
        );
        atomicMinFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.z,
            shBlockMinZ
        );
        atomicMaxFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.x,
            shBlockMaxX
        );
        atomicMaxFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.y,
            shBlockMaxY
        );
        atomicMaxFloatRelaxedOrderDeviceScope(
            &globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.z,
            shBlockMaxZ
        );
    }
}


/// Run on a single thread
/// Initialise the bounding volume of the root from the host instead of measuring the first points:
/// the union of the header bounding boxes of the first dropped files (see
/// `GpuVersion::proposeInitialAABB'). `kernel_init_octree_part_2_refining' then adds its margin and
/// makes it cubic. Points outside of it (inaccurate headers) are handled by the bottom-up update.
extern "C" __global__
void kernel_init_octree_part_1_from_bounds(
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z
){
    CAABB& aabb = globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb;
    aabb.mins = vec3(min_x, min_y, min_z);
    aabb.maxs = vec3(max_x, max_y, max_z);
    globalVariables.isInitialised = true;
}


/// Run on a single thread
extern "C" __global__
void kernel_init_octree_part_2_refining(){
    // printf("kernel_init_octree_part_2_refining\n");

    // Margin against floating point issues, on every side: 1% of the largest side, plus the float
    // precision at these coordinates (the points are converted to float from their LAS coordinates)
    // (it used to be `mins -= epsilon * mins': a length times the coordinates, which made the root
    // far too large away from the origin, and shrank it on the sides with negative coordinates)
    vec3 size = globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.getSize();
    float epsilon = 0.01f * fmaxf(fmaxf(size.x, size.y), fmaxf(size.z, 1e-3f));
    {
        CAABB& aabb = globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb;
        const vec3 abs_maxs = {fabsf(aabb.maxs.x), fabsf(aabb.maxs.y), fabsf(aabb.maxs.z)};
        const vec3 abs_mins = {fabsf(aabb.mins.x), fabsf(aabb.mins.y), fabsf(aabb.mins.z)};
        const vec3 magnitude = max(abs_maxs, abs_mins);
        const vec3 margin = vec3(epsilon) + 1e-6f * magnitude;
        aabb.mins -= margin;
        aabb.maxs += margin;
    }

    // Make it cubic
    size = globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.getSize();
    vec3 half_sizes_x = 0.5f * (vec3(size.x) - size);
    vec3 half_sizes_y = 0.5f * (vec3(size.y) - size);
    vec3 half_sizes_z = 0.5f * (vec3(size.z) - size);
    if(size.x > size.y){
        if(size.x > size.z){
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.y -= half_sizes_x.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.y += half_sizes_x.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.z -= half_sizes_x.z;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.z += half_sizes_x.z;
        } else {
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.y -= half_sizes_z.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.y += half_sizes_z.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.x -= half_sizes_z.x;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.x += half_sizes_z.x;
        }
    } else {
        if(size.y > size.z){
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.x -= half_sizes_y.x;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.x += half_sizes_y.x;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.z -= half_sizes_y.z;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.z += half_sizes_y.z;
        } else {
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.y -= half_sizes_z.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.y += half_sizes_z.y;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.mins.x -= half_sizes_z.x;
            globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb.maxs.x += half_sizes_z.x;
        }
    }

    // UI values
    globalVariables.nbNewNodesThisUpdate = 1;
    globalVariables.nbTotalNewNodes = 1;
}


/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
/// Each block is filling its assigned grids
/// Each thread in a block is filling it's assigned coordinates in the current grid
extern "C" __global__
void kernel_fill_new_grids(){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    // if(block_id == 0 && thread_id == 0){
    //     printf("kernel_fill_new_grids\n");
    // }

    for(uint32_t node_id = block_id; node_id < globalVariables.nbGridsToInit; node_id += nb_blocks){
        COctreeNode* node = globalVariables.gridsToInit[node_id];
        uint32_t exchanged_index = globalVariables.gridsToInitExchangedIndex[node_id];
        COccupancyMap* occupancy = node->occupancy;
        
#ifdef ASSERT_ENABLED
        if(!occupancy){
            printf("ERROR: at this point the occupancy grid should have been created\n");
            customAssert();
        }
#endif

        // A new map is empty (pool invariant): nothing to clear. Refill it from the cells of the
        // voxels the host sent (at most a slot of them)
        if(exchanged_index != -1){
            const CVoxel* loaded_voxels = globalVariables.exchangedLoadedVoxels[exchanged_index];
            const uint32_t nb_voxels = min(node->voxels_last_stored,
                globalVariables.maxNbVoxelsChunksPerExchangedNode * OocSimLodSettings::NB_VOXELS_PER_CHUNK);
            bool has_dropped = false;
            for(uint32_t index_id = thread_id; index_id < nb_voxels; index_id += nb_threads_per_block){
                if(occupancyTestAndSet(occupancy, loaded_voxels[index_id].getCell()) == OccupancyNotRecorded){
                    has_dropped = true;
                }
            }
            // No brick left for some cells: a later point may add a second voxel in such a cell, the
            // node is flagged incomplete (its children are drawn)
            if(has_dropped){
                globalVariables.setFlagSync(node->aabb_index, CFlagHasIncompleteVoxels);
            }
        }
    }
}