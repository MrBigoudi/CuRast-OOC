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
    uint32_t cache_size = globalVariables.updatesCacheSize;   // layout of the buffer

    // Occupancy bricks running low: keep fewer nodes (the eviction pass right after gives their bricks
    // back), so that the next updates find bricks for their voxels instead of dropping them (a dropped
    // voxel is lost for good: a rectangular hole in a coarse node). Back up slowly once they are plenty
    const CAllocatorPool<COccupancyBrick>* bricks = globalAllocator.bricksAllocator;
    const float bricks_used = float(bricks->nb_allocated_elements) / float(max(bricks->CAPACITY, 1u));
    uint32_t kept = globalVariables.updatesCacheKept;
    if(kept == 0 || kept > cache_size){ kept = cache_size; }
    const uint32_t min_kept = min(cache_size, 64u);
    if(bricks_used > 0.80f){
        kept = max(kept - max(kept / 8u, 1u), min_kept);
    } else if(bricks_used < 0.60f){
        kept = min(kept + max(kept / 16u, 1u), cache_size);
    }
    globalVariables.updatesCacheKept = kept;

    uint32_t loop_cap = min(nb_ordered_nodes, kept);
    uint32_t scan_cpt = loop_cap;

    if(scan_cpt < kept){
        // Prefix scan
        for(uint32_t i = 0; i < cache_size; i++){
            CIdAABB cur_id = globalVariables.updatesCache[i];
            if(cur_id == CINVALID_ID){break;} // Reached the end of the current cache
            if(!globalVariables.willBeInUpdatesCache(cur_id)){
                globalVariables.setFlag(cur_id, CFlagIsInUpdatesCache);
                globalVariables.updatesCache[cache_size + scan_cpt] = cur_id;
                scan_cpt++;
                if(scan_cpt == kept){break;}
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

    // The rest is empty (the cache may keep fewer nodes than before: the others are evicted)
    for(uint32_t i = max(scan_cpt, loop_cap); i < cache_size; i++){
        if(globalVariables.updatesCache[i] == CINVALID_ID){break;}
        globalVariables.updatesCache[i] = CINVALID_ID;
    }
}



/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
/// One block per resident node: the nodes leaving the updates cache are packed into the exchange
/// buffers (device -> host) and deleted. What they send to the host is also appended to their render
/// cache entry, on the device (see RenderInterface.h): a node drawn when it is evicted stays complete,
/// without any transfer
extern "C" __global__
void kernel_prepare_store_part_1_filling_buffers(){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    const uint32_t MAX_NB_VOXELS = globalVariables.maxNbVoxelsChunksPerExchangedNode * OocSimLodSettings::NB_VOXELS_PER_CHUNK;
    __shared__ uint32_t shExchangedIndex;
    __shared__ uint32_t shNbVoxels;          // voxels sent
    // Render cache entry receiving the same data (RENDER_INVALID: none)
    __shared__ uint32_t shEntry;
    __shared__ uint32_t shEntryFirstPoint;
    __shared__ uint32_t shEntryNbPoints;
    __shared__ uint32_t shEntryFirstVoxel;
    __shared__ uint32_t shEntryNbVoxels;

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

            const CAABB aabb = globalVariables.relationshipMap[aabb_index].aabb;

            // Only one thread: these are non-atomic read-modify-writes
            if(thread_id == 0){
                CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[aabb_index];

                // Points: every point of its chunks (all full but the last one)
                uint32_t nb_points = 0;
                for(const CPointChunk* c = node->points; c; c = c->next){ nb_points += c->size; }
                // Voxels: the host keeps at most `maxVoxelsPerNode' voxels per node, and at most
                // MAX_NB_VOXELS can be sent at once. The device counts exactly what it sends, so that
                // its stored counts always match the host data (the render cache relies on it).
                // The voxels beyond are lost for good (incomplete voxels: counted, see the overlay)
                const uint32_t voxels_room = (relationship.voxels_stored < globalVariables.maxVoxelsPerNode)
                    ? globalVariables.maxVoxelsPerNode - relationship.voxels_stored : 0u;
                const uint32_t nb_voxels = min(min(MAX_NB_VOXELS, node->voxels_counter), voxels_room);
                if(nb_voxels < node->voxels_counter){
                    globalVariables.setFlagSync(aabb_index, CFlagHasIncompleteVoxels);
                    atomicAdd(&renderCache.nbDroppedVoxels, node->voxels_counter - nb_voxels);
                }

                // Storing node properties
                globalVariables.exchangedAABBIndices[shExchangedIndex] = aabb_index;
                globalVariables.exchangedAABBParentsIndices[shExchangedIndex] = relationship.parent;
                globalVariables.exchangedAABBs[shExchangedIndex] = aabb;
                globalVariables.exchangedChildrenIds[shExchangedIndex] = node->children_ids;
                globalVariables.exchangedPointsCounters[shExchangedIndex] = nb_points;
                globalVariables.exchangedVoxelsCounters[shExchangedIndex] = nb_voxels;

                // Render cache: append what is sent to the entry of the node if it holds the whole stored
                // part so far (it stays complete), or create its entry if nothing was stored before and
                // the node was drawn recently (it would disappear from the screen otherwise). An entry not
                // drawn recently only grows while pages are plentiful (the drawn nodes come first)
                const uint32_t frame = renderCache.frame;
                const bool is_recent = renderCache.drawnFrameOfNode[aabb_index] + renderCache.recentFrames >= frame;
                uint32_t entry = renderCache.entryOfNode[aabb_index];
                bool can_append = false;
                if(entry != RENDER_INVALID){
                    const CRenderEntry& e = renderCache.entries[entry];
                    can_append = e.nb_points == relationship.points_stored
                        && e.nb_voxels == relationship.voxels_stored
                        && (is_recent || renderCache.nbFreePages > renderCache.lowWatermarkPages);
                } else if(is_recent && relationship.points_stored == 0 && relationship.voxels_stored == 0
                    && (nb_points > 0 || nb_voxels > 0)
                ){
                    entry = renderAllocEntry(aabb_index, renderCache.drawnFrameOfNode[aabb_index]);
                    can_append = (entry != RENDER_INVALID);
                }
                uint32_t entry_nb_points = nb_points;
                uint32_t entry_nb_voxels = nb_voxels;
                if(can_append){
                    can_append = renderReserveAppend(entry, relationship.points_stored, entry_nb_points,
                        relationship.voxels_stored, entry_nb_voxels);
                }
                shEntry = can_append ? entry : RENDER_INVALID;
                shEntryFirstPoint = relationship.points_stored;
                shEntryNbPoints = entry_nb_points;
                shEntryFirstVoxel = relationship.voxels_stored;
                shEntryNbVoxels = entry_nb_voxels;

                relationship.points_stored += nb_points;
                relationship.voxels_stored += nb_voxels;
                shNbVoxels = nb_voxels;
            }
            __syncthreads();

            CPackedPoint* exchanged_points = globalVariables.exchangedPoints[shExchangedIndex];
            CVoxel* exchanged_voxels = globalVariables.exchangedVoxels[shExchangedIndex];

            // Storing node points: they are final in this node from now on (a node that splits later
            // keeps its stored points), so they are packed in its box here, once (see `CPackedPoint')
            uint32_t base = 0;
            for(const CPointChunk* c = node->points; c; base += c->size, c = c->next){
                for(uint32_t i = thread_id; i < c->size; i += nb_threads_per_block){
                    exchanged_points[base + i] = CPackedPoint::encode(aabb, c->points[i]);
                }
            }

            // Storing node voxels (their cells are also the occupancy of the node: no grid indices)
            base = 0;
            for(const CVoxelChunk* c = node->voxels; c && base < shNbVoxels; base += c->size, c = c->next){
                const uint32_t n = min(c->size, shNbVoxels - base);
                for(uint32_t i = thread_id; i < n; i += nb_threads_per_block){
                    exchanged_voxels[base + i] = c->voxels[i];
                }
            }

            __syncthreads(); // The exchange slot is complete

            // Same data into the render cache entry (appended after its stored part)
            if(shEntry != RENDER_INVALID){
                for(uint32_t i = thread_id; i < shEntryNbPoints; i += nb_threads_per_block){
                    *renderEntryPoint(shEntry, shEntryFirstPoint + i) = exchanged_points[i];
                }
                for(uint32_t i = thread_id; i < shEntryNbVoxels; i += nb_threads_per_block){
                    *renderEntryVoxel(shEntry, shEntryFirstVoxel + i) = exchanged_voxels[i];
                }
            }

            __syncthreads(); // Needed to sync before deletion
            if(thread_id == 0 && shEntry != RENDER_INVALID){
                renderPublishAppend(shEntry, shEntryFirstPoint + shEntryNbPoints, shEntryFirstVoxel + shEntryNbVoxels);
            }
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



extern "C" __global__
void kernel_reset_batches(){
    // printf("kernel_reset_batches\n");
    for(uint32_t i=0; i<globalVariables.maxNbBatches; i++){
        if(globalVariables.batchesAddedMask[i] == BatchInUse){
            globalVariables.batchesAddedMask[i] = BatchHandled;
        }
    }
}