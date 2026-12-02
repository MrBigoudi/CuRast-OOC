#include "utils.cuh"


extern "C" __global__
void kernel_update_updates_cache_part_1_counting(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    // if(thread_id == 0){
    //     printf("kernel_update_updates_cache_part_1_counging\n");
    // }

    // Count updated children
    for(uint32_t node_index = thread_id; node_index < globalVariables.curNbNodes; node_index += nb_threads){
        COctreeNode* node = globalVariables.packedNodes[node_index];
        if(!node->isUpdated()){continue;}

        uint8_t nb_updated_children = 0;
        for(uint32_t i=0; i<8; i++){
            if(node->children[i] && node->children[i]->isUpdated()){
                nb_updated_children++;
            }
        }
        globalVariables.temporaryIdBuffer[node->aabb_index] = uint32_t(nb_updated_children);
        node->setCounterFlag(nb_updated_children);
    }
    
    globalVariables.nbOrderedNodes = 0;
}

extern "C" __global__
void kernel_update_updates_cache_part_2_sorting(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    // if(thread_id == 0){
    //     printf("kernel_update_updates_cache_part_2_sorting\n");
    // }

    // Loop to add nodes
    for(uint32_t node_index = thread_id; node_index < globalVariables.curNbNodes; node_index += nb_threads){
        COctreeNode* node = globalVariables.packedNodes[node_index];
        CIdAABB cur_id = node->aabb_index;
        if(!node->isUpdated()){continue;}
        
        globalVariables.setFlagSync(cur_id, CFlagWillBeInUpdatesCache);
        if(node->getCounterFlag() != 0){continue;}

        while(true){
            uint32_t position = __nv_atomic_fetch_add(
                &globalVariables.nbOrderedNodes, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE
            );
            globalVariables.temporaryIdBuffer2[position] = cur_id;

            CIdAABB parent_id = globalVariables.relationshipMap[cur_id].parent;
            if(parent_id == CINVALID_ID){break;}

            uint32_t old_counter = __nv_atomic_fetch_sub(
                &globalVariables.temporaryIdBuffer[parent_id], 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE
            );

#ifdef ASSERT_ENABLED
            if(old_counter == 0){
                printf("ERROR: cache-ordering counter underflow for parent %d of node %d\n", parent_id, cur_id);
                customAssert();
            }
#endif

            // Continue only if I was the last child to update the parent
            if(old_counter != 1){break;}
            cur_id = parent_id;
        }
    }

    uint32_t cache_size = globalVariables.updatesCacheSize;
    // Flag new elements that will be in the cache
    for(uint32_t i = thread_id; i < cache_size; i += nb_threads){
        CIdAABB old_id = globalVariables.updatesCache[i];
        if(old_id == CINVALID_ID){break;}
        globalVariables.unsetFlagSync(old_id, CFlagIsInUpdatesCache);
    }
}

/// TODO: make the prefix scan parallel
/// Run on a single thread
extern "C" __global__
void kernel_update_updates_cache_part_3_prefix_sum(){
    // printf("kernel_update_updates_cache_part_3_prefix_sum\n");

    uint32_t nb_ordered_nodes = globalVariables.nbOrderedNodes;
    uint32_t cache_size = globalVariables.updatesCacheSize;
    uint32_t loop_cap = min(nb_ordered_nodes, cache_size);
    uint32_t scan_cpt = loop_cap;

    if(scan_cpt < cache_size){
        // Prefix scan
        for(uint32_t i = 0; i < cache_size; i++){
            CIdAABB cur_id = globalVariables.updatesCache[i];
            if(cur_id == CINVALID_ID){break;} // Reached the end of the current cache
            if(!globalVariables.willBeInUpdatesCache(cur_id)){
                globalVariables.setFlag(cur_id, CFlagIsInUpdatesCache);
                globalVariables.updatesCache[cache_size + scan_cpt] = cur_id;
                scan_cpt++;
                if(scan_cpt == cache_size){break;}
            }
        }

        // Move non duplicates at the end of the cache
        for(uint32_t i = loop_cap; i < scan_cpt; i++){
            CIdAABB cur_id = globalVariables.updatesCache[cache_size + i];
            globalVariables.updatesCache[i] = cur_id;
        }
    }

    // Move new nodes at the beginning of the cache
    for(uint32_t i = 0; i < loop_cap; i++){
        uint32_t buffer_position = nb_ordered_nodes - i - 1;
        CIdAABB cur_id = globalVariables.temporaryIdBuffer2[buffer_position];
        globalVariables.setFlag(cur_id, CFlagIsInUpdatesCache);
        globalVariables.updatesCache[i] = cur_id;
    }
}



/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
extern "C" __global__
void kernel_prepare_store_part_1_filling_buffers(){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    // if(block_id == 0 && thread_id == 0){
    //     printf("kernel_prepare_store_part_1_filling_buffers\n");
    // }

    const uint32_t MAX_NB_VOXELS = globalVariables.maxNbVoxelsChunksPerExchangedNode * OocSimLodSettings::NB_VOXELS_PER_CHUNK;
    __shared__ uint32_t shExchangedIndex;
    // Copy of the node kept drawable after this pass (see `CGlobalVariables::retainedEvictedNodes')
    __shared__ bool shIsRetained;
    __shared__ uint32_t shRetainPointsOffset;
    __shared__ uint32_t shRetainNbPoints;
    __shared__ uint32_t shRetainVoxelsOffset;
    __shared__ uint32_t shRetainNbVoxels;

    for(uint32_t node_index = block_id; node_index < globalVariables.curNbNodes; node_index += nb_blocks){

        COctreeNode* node = globalVariables.packedNodes[node_index];

#ifdef ASSERT_ENABLED
        if(!node){
            printf("At this point, no node should be null\n");
            customAssert();
        }
#endif

        CIdAABB aabb_index = node->aabb_index;
        bool is_in_cache = globalVariables.isInUpdatesCache(aabb_index);
        // Unset all the flags except the isInUpdatesCache flag
        if(thread_id == 0){ // Only one thread per block
            node->flags = 0;
            uint32_t clear_mask = (uint32_t(!is_in_cache) << CFlagIsInUpdatesCache)
                | (0x01 << CFlagToLoad)
                | (0x01 << CFlagWillBeInUpdatesCache)
            ;
            globalVariables.setFlagsSync(aabb_index, ~clear_mask);
        }

        if(!is_in_cache){
            __syncthreads(); // Needed to sync after break
            if(thread_id == 0){
                shExchangedIndex = __nv_atomic_fetch_add(&globalVariables.nbNodesExchanged, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                globalVariables.setFlag(aabb_index, CFlagWillBeStored);
                if(shExchangedIndex >= globalVariables.maxNbNodesExchanged){
                    globalVariables.isDoneStoring = false;
                }
            }
            __syncthreads(); // Needed to sync before break condition

            if(shExchangedIndex >= globalVariables.maxNbNodesExchanged){
                break; // To avoid skipping thread sync
            }

            // Storing node properties
            globalVariables.exchangedAABBIndices[shExchangedIndex] = aabb_index;
            globalVariables.exchangedAABBParentsIndices[shExchangedIndex] = globalVariables.relationshipMap[aabb_index].parent;

            const CAABB aabb = globalVariables.relationshipMap[aabb_index].aabb;
            globalVariables.exchangedAABBs[shExchangedIndex] = aabb;
            globalVariables.exchangedChildrenIds[shExchangedIndex] = node->children_ids;
            globalVariables.exchangedPointsCounters[shExchangedIndex] = (node->points_counter - node->points_last_stored);
            globalVariables.exchangedVoxelsCounters[shExchangedIndex] = min(MAX_NB_VOXELS, node->voxels_counter);

            // Snapshot of the slot, to keep drawing the node from the exchange buffers after its
            // deletion (the next load overwrites `exchangedAABBIndices' and the counters above, not
            // the points / voxels buffers): see `kernel_draw_evicted_nodes'
            globalVariables.evictedNodesIds[shExchangedIndex] = aabb_index;
            globalVariables.evictedNodesNbPoints[shExchangedIndex] = (node->points_counter - node->points_last_stored);
            globalVariables.evictedNodesNbVoxels[shExchangedIndex] = min(MAX_NB_VOXELS, node->voxels_counter);

            // Only one thread: these are non-atomic read-modify-writes (they used to run on every
            // thread of the block, so the counters were increased several times)
            if(thread_id == 0){
                CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[aabb_index];
                relationship.points_stored += (node->points_counter - node->points_last_stored);
                relationship.voxels_stored += min(MAX_NB_VOXELS, node->voxels_counter);

                // The host keeps min(maxPointsPerLeaf, sum of the voxels sent) voxels per node (their
                // cells are the occupancy of the node), and only MAX_NB_VOXELS can be sent at once:
                // beyond that, the voxels (and their cells) are lost for good, the node must be refined
                // instead
                if(node->voxels_counter > MAX_NB_VOXELS
                    || relationship.voxels_stored > globalVariables.maxPointsPerLeaf
                ){
                    globalVariables.setFlagSync(aabb_index, CFlagHasIncompleteVoxels);
                }
            }

            CPackedPoint* exchanged_points = globalVariables.exchangedPoints[shExchangedIndex];
            CVoxel* exchanged_voxels = globalVariables.exchangedVoxels[shExchangedIndex];

            // Storing node points: they are final in this node from now on (a node that splits later
            // keeps its stored points), so they are packed in its box here, once (see `CPackedPoint')
            CPointChunk* cur_chunk = node->points;
            uint32_t cur_point_index = thread_id;
            while(cur_chunk){
                for(uint32_t i = thread_id; i < cur_chunk->size; i += nb_threads_per_block){
                    const CPoint& cur_point = cur_chunk->points[i];
                    exchanged_points[cur_point_index] = CPackedPoint::encode(aabb, cur_point);
                    cur_point_index += nb_threads_per_block;
                }
                cur_chunk = cur_chunk->next;
            }

            // Storing node voxels (their cells are also the occupancy of the node: no grid indices)
            uint32_t base = 0;
            for(CVoxelChunk* c = node->voxels; c && base < MAX_NB_VOXELS; base += c->size, c = c->next){
                uint32_t n = min(c->size, MAX_NB_VOXELS - base);
                for(uint32_t i = thread_id; i < n; i += nb_threads_per_block){
                    exchanged_voxels[base + i] = c->voxels[i];
                }
            }

            // Keep a device copy of what the device was drawing of this node, so that it stays drawn
            // after the next pass overwrites the exchange buffers, until the published host
            // buffers show it (see `kernel_draw_evicted_nodes'). Only the nodes of the published cut
            // (large or cut, or created since it): the others are not drawn by the device anyway
            if(thread_id == 0){
                shIsRetained = false;
                const bool is_drawn = (aabb_index >= globalVariables.publishedNbNodes)
                    || globalVariables.getFlag(aabb_index, CFlagIsLargePublished)
                    || globalVariables.getFlag(aabb_index, CFlagIsCutPublished);
                const uint32_t nb_points = node->points_counter - node->points_last_stored;
                const uint32_t nb_voxels = min(MAX_NB_VOXELS, node->voxels_counter);
                if(is_drawn && (nb_points > 0 || nb_voxels > 0)){
                    // The host increments `evictionGeneration' once this pass is packed
                    const uint32_t generation = globalVariables.evictionGeneration + 1;
                    bool is_complete = false;
                    const uint32_t entry_index = __nv_atomic_fetch_add(&globalVariables.nbRetainedEvictedNodes, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                    if(entry_index < globalVariables.maxNbRetainedEvictedNodes){
                        const uint32_t points_offset = __nv_atomic_fetch_add(&globalVariables.nbRetainedEvictedPoints, nb_points, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                        const uint32_t voxels_offset = __nv_atomic_fetch_add(&globalVariables.nbRetainedEvictedVoxels, nb_voxels, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                        const bool points_fit = uint64_t(points_offset) + nb_points <= globalVariables.maxNbRetainedEvictedPoints;
                        const bool voxels_fit = uint64_t(voxels_offset) + nb_voxels <= globalVariables.maxNbRetainedEvictedVoxels;
                        is_complete = points_fit && voxels_fit;

                        // Always written (the entry index is taken): what does not fit is dropped
                        CEvictedRetainEntry entry = {};
                        entry.id = aabb_index;
                        entry.generation = generation;
                        entry.points_offset = points_offset;
                        entry.nb_points = points_fit ? nb_points : 0;
                        entry.voxels_offset = voxels_offset;
                        entry.nb_voxels = voxels_fit ? nb_voxels : 0;
                        globalVariables.retainedEvictedNodes[entry_index] = entry;

                        shIsRetained = (entry.nb_points > 0 || entry.nb_voxels > 0);
                        shRetainPointsOffset = points_offset;
                        shRetainNbPoints = entry.nb_points;
                        shRetainVoxelsOffset = voxels_offset;
                        shRetainNbVoxels = entry.nb_voxels;
                    }
                    if(!is_complete){
                        __nv_atomic_max(&globalVariables.retainOverflowGeneration, generation, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                    }
                }
            }
            __syncthreads(); // The exchange slot is complete and the retain decision is shared
            if(shIsRetained){
                CPackedPoint* retained_points = globalVariables.retainedEvictedPoints + shRetainPointsOffset;
                for(uint32_t i = thread_id; i < shRetainNbPoints; i += nb_threads_per_block){
                    retained_points[i] = exchanged_points[i];
                }
                CVoxel* retained_voxels = globalVariables.retainedEvictedVoxels + shRetainVoxelsOffset;
                for(uint32_t i = thread_id; i < shRetainNbVoxels; i += nb_threads_per_block){
                    retained_voxels[i] = exchanged_voxels[i];
                }
            }

            __syncthreads(); // Needed to sync before deletion
            // Occupancy bricks back to their pool, zeroed, by the whole block (no brick is popped in
            // this kernel); thread 0 then gives the emptied map back with the node
            if(node->occupancy){
                occupancyReleaseBricks(node->occupancy, thread_id, nb_threads_per_block);
            }
            __syncthreads();
            if(thread_id == 0){
                // UI values
                __nv_atomic_add(&globalVariables.nbStoredNodesThisUpdate, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                __nv_atomic_add(&globalVariables.nbTotalStoredNodes, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                // 64-bit counters: there is no 64-bit `atomicSub', adding the two's complement subtracts
                __nv_atomic_add(&globalVariables.currentNbPoints, 0ull - (uint64_t)node->points_stored, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                __nv_atomic_add(&globalVariables.currentNbVoxels, 0ull - (uint64_t)node->voxels_counter, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);

                // TODO: slow, refactor to let each thread delete a chunk
                // Deleting the node
                globalAllocator.delOctreeNode(node, true);
                globalVariables.packedNodes[node_index] = nullptr;
            }
            __syncthreads(); // Needed to sync after deletion

        }
    }
}



/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
extern "C" __global__
void kernel_prepare_store_part_2_resetting_children(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    // if(thread_id == 0){
    //     printf("kernel_prepare_store_part_2_resetting_children\n");
    // }

    for(uint32_t node_index = thread_id; node_index < globalVariables.curNbNodes; node_index += nb_threads){
        COctreeNode* node = globalVariables.packedNodes[node_index];
        if(!node){continue;}

        for(uint32_t i=0; i<8; i++){
            CIdAABB child_index = globalVariables.relationshipMap[node->aabb_index].children[i];

            if(child_index == CINVALID_ID){
                continue;
            }
            
            // if(!globalVariables.updatesCache->contains(child_index)){
            if(!globalVariables.isInUpdatesCache(child_index)){
                node->children[i] = nullptr;
                continue;
            }
        }

        // Check its points / voxels counters
        // Check if more than X% of the node's total points are available
        const float X_POINTS = 50.;
        uint32_t threshold_points = uint32_t(float(node->points_counter) * (X_POINTS * 0.01));
        uint32_t available_points = (node->points_counter - node->points_last_stored);
        if(available_points >= threshold_points){
            node->flagAsHavingEnoughPoints();
        }
        const float X_VOXELS = 50.;
        uint32_t threshold_voxels = uint32_t(float(node->voxels_counter + node->voxels_last_stored) * (X_VOXELS * 0.01));
        uint32_t available_voxels = node->voxels_counter;
        if(available_voxels >= threshold_voxels){
            node->flagAsHavingEnoughVoxels();
        }
    }
}





/// Run on a single thread
extern "C" __global__
void kernel_prepare_store_part_3_pack_nodes(){
    // Better packing strategy with children close to parents
    uint32_t nb_nodes = 0;
    uint32_t begin = 0;
    uint32_t end = globalVariables.curNbNodes-1;

    while(begin <= end){
        if(globalVariables.packedNodes[begin]){
            begin++;
            nb_nodes++;
        } else {
            COctreeNode* last_non_empty = globalVariables.packedNodes[end];
            while(!last_non_empty){
                end--;
                last_non_empty = globalVariables.packedNodes[end];
            }
            if(end==0){break;}
            if(end < begin){break;}

#ifdef ASSERT_ENABLED
            if(!last_non_empty){
                printf("ERROR: at this point a non empty node should have been found\n");
                customAssert();
            }
#endif

            globalVariables.packedNodes[begin] = last_non_empty;
            last_non_empty->cur_id = begin;
            globalVariables.packedNodes[end] = nullptr;
        }
    }

    globalVariables.curNbNodes = nb_nodes;
    globalVariables.octreeDepth = 0;
    globalVariables.batchesToAddBottomUpCount = 0;

    // Slots of this eviction pass (written by `kernel_prepare_store_part_1_filling_buffers'); when
    // nothing was evicted, the slots are untouched and the previous batch stays valid
    // (the host increments `evictionGeneration' under the same condition)
    const uint32_t nb_evicted = min(globalVariables.nbNodesExchanged, globalVariables.maxNbNodesExchanged);
    if(nb_evicted > 0){
        globalVariables.nbEvictedNodes = nb_evicted;
    }
}




/// Run on "MaxActiveBlocksPerMultiprocessor" cooperative blocks of size "Max block size"
extern "C" __global__
void kernel_prepare_store_part_4_updating_levels(){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    uint32_t first_point = block_id * nb_threads_per_block + thread_id;
    uint32_t step = nb_blocks * nb_threads_per_block;
    bool is_first = (block_id == 0 && thread_id == 0);

    // if(is_first){
    //     printf("kernel_prepare_store_part_3_updating_levels\n");
    // }

    for(uint32_t node_index = first_point; node_index < globalVariables.curNbNodes; node_index += step){
        // Reset the correct node levels
        // No need to sync "counterFlag" accesses because of this specific kernel
        COctreeNode* node = globalVariables.packedNodes[node_index];
        node->level = 0;
        node->resetCounterFlag();
    }

    // The number of grid.sync() should be the same for each thread in a cooperative group
    while(true){
        // Update all child levels
        for(uint32_t node_index = first_point; node_index < globalVariables.curNbNodes; node_index += step){
            COctreeNode* node = globalVariables.packedNodes[node_index];
            uint32_t new_child_level = node->getCounterFlag() + 1;
            // Update max depth
            __nv_atomic_max(&globalVariables.octreeDepth, new_child_level, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            for(uint32_t i=0; i<8; i++){
                CIdAABB child_id = globalVariables.relationshipMap[node->aabb_index].children[i];
                // if((child_id != CINVALID_ID) && globalVariables.updatesCache->contains(child_id)){
                if((child_id != CINVALID_ID) && globalVariables.isInUpdatesCache(child_id)){
                    
#ifdef ASSERT_ENABLED
                    if(!node->children[i]){
                        printf("ERROR: when updating the children levels, the child should exist\n");
                        customAssert();
                    }
#endif

                    node->children[i]->level = new_child_level;
                }
            }
        }
        grid.sync();

        // Fetch new node level
        bool is_updated = false;
        for(uint32_t node_index = first_point; node_index < globalVariables.curNbNodes; node_index += step){
            COctreeNode* node = globalVariables.packedNodes[node_index];
            uint32_t saved_level = node->getCounterFlag(); 
            if(saved_level < node->level){
                node->increaseCounterFlag();
                is_updated = true;
            }
        }

        if(is_updated){
            // Using batchesToAddBottomUpCount as a flag
            __nv_atomic_or(&globalVariables.batchesToAddBottomUpCount, true, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
        grid.sync();

        // Using batchesToAddBottomUpCount as a flag
        if(!__nv_atomic_load_n(&globalVariables.batchesToAddBottomUpCount, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE)){
            break;
        }
        grid.sync();

        if(is_first){
            // Using batchesToAddBottomUpCount as a flag
            globalVariables.batchesToAddBottomUpCount = false;
        }
    }

    globalVariables.batchesToAddBottomUpCount = 0;

    if(globalVariables.isDoneIterating
        && globalVariables.isDoneLoading
        && globalVariables.isDoneStoring // To run only on complete updates
        && block_id == 0 && thread_id == 0 // To run only once
    ){
        // UI values
        __nv_atomic_add(&globalVariables.nbTotalUpdates, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    }
}

/// Give the occupancy bricks lost by an installation race back to their pool (see occupancy.cuh). Launched
/// alone, before the eviction pass: no brick is popped meanwhile. One block
extern "C" __global__
void kernel_occupancy_flush_returned(){
    auto block = cg::this_thread_block();
    const uint32_t thread_id = block.thread_rank();
    const uint32_t nb_threads = block.num_threads();
    const uint32_t nb_returned = min(globalVariables.nbOccupancyReturnedBricks, globalVariables.maxNbOccupancyReturnedBricks);
    for(uint32_t i = thread_id; i < nb_returned; i += nb_threads){
        // Never written: still zero, as the pool wants it
        globalAllocator.bricksAllocator->deallocate(occupancyBrick(globalVariables.occupancyReturnedBricks[i]));
    }
    __syncthreads();
    if(thread_id == 0){
        globalVariables.nbOccupancyReturnedBricks = 0;
    }
}



/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
extern "C" __global__
void kernel_prepare_store_part_0_check_stored(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    for(uint32_t i = thread_id; i < globalVariables.totalNbNodes; i += nb_threads){
        if(globalVariables.willbeStored(i)){
            globalVariables.setFlag(i, CFlagHasBeenStored);
            globalVariables.unsetFlag(i, CFlagWillBeStored);
        }
    }
}



/// Empty the retained evicted nodes once every eviction generation is covered by the published host
/// rendering buffers (launched by the host when it publishes them). Single thread
extern "C" __global__
void kernel_reset_evicted_retain(){
    if(globalVariables.coveredEvictionGeneration < globalVariables.evictionGeneration){return;}
    globalVariables.nbRetainedEvictedNodes = 0;
    globalVariables.nbRetainedEvictedPoints = 0;
    globalVariables.nbRetainedEvictedVoxels = 0;
    globalVariables.retainOverflowGeneration = 0;
}



extern "C" __global__
void kernel_reset_batches(){
    // printf("kernel_reset_batches\n");
    for(uint32_t i=0; i<globalVariables.maxNbBatches; i++){
        if(globalVariables.batchesAddedMask[i] == BatchInUse){
            globalVariables.batchesAddedMask[i] = BatchHandled;
        }
    }
}