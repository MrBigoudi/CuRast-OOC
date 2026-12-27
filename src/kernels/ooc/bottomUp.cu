#include "utils.cuh"

/// Run on a single thread
extern "C" __global__
void kernel_bottom_up_update_part_0_flagging(){
    globalVariables.isUpdating = false;
    for(uint32_t batch = 0; batch < globalVariables.maxNbBatches; batch++){
        if(globalVariables.batchesAddedMask[batch] == BatchHandled){continue;}
#ifdef ASSERT_ENABLED
        if(globalVariables.batchesAddedMask[batch] == BatchInUse){
            printf("ERROR: at this point, all batches should be either to handle or handled\n");
            customAssert();
        }
#endif
        globalVariables.batchesAddedMask[batch] = BatchInUse;
        globalVariables.isUpdating = true;
    }
}

/// Run on floor("NB SMs" * "Max threads per SM" / "Max threads per block") blocks of size "Max threads per block"
/// Each thread is filling independently it's own counter before combining all of them
extern "C" __global__
void kernel_bottom_up_update_part_1_counting(){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    // A new update cycle starts and no loading is in progress: no node can legitimately still be
    // flagged `CFlagToLoad' (a loading sequence links every node it loads before it ends). Clear any
    // stale flag, so that a node can never be skipped by the loading forever
    for(uint32_t node_index = thread_id; node_index < globalVariables.totalNbNodes; node_index += nb_threads){
        if(globalVariables.getFlag(node_index, CFlagToLoad)){
            globalVariables.unsetFlagSync(node_index, CFlagToLoad);
        }
    }

    // if(nb_threads == 0){
    //     printf("kernel_bottom_up_update_part_1_counting\n");
    // }

    uint32_t nb_new_levels = 0;
    CNodePosition node_position = CFrontTopLeft;
    CAABB new_aabb = globalVariables.relationshipMap[globalVariables.mainOctree->aabb_index].aabb;

    for(uint32_t batch = 0; batch < globalVariables.maxNbBatches; batch++){
        if(globalVariables.batchesAddedMask[batch] != BatchInUse){continue;}

        CPoint* new_points = globalVariables.batchesToAddPoints[batch];
        uint32_t nb_new_points = globalVariables.batchesToAddCounts[batch];

#ifdef ASSERT_ENABLED
        if(nb_new_points > globalVariables.maxBatchSize){
            printf("ERROR: On bottom up update, batch size exceeded the limit: %d / %d\n", 
                nb_new_points, globalVariables.maxBatchSize
            );
            customAssert();
        }
#endif

        for(uint32_t i=thread_id; i<nb_new_points; i+=nb_threads){
            const CPoint& point = new_points[i];
            while(!new_aabb.contains(point.position)){
                nb_new_levels++;
                new_aabb.extend(node_position);
                updateNodePosition(node_position);
            }
        }

    }

    // Combine max new level per block
    __nv_atomic_max(
        &globalVariables.batchesToAddBottomUpCount,
        nb_new_levels,
        __NV_ATOMIC_RELAXED, 
        __NV_THREAD_SCOPE_DEVICE
    );
}


/// Sample a position of the child into the grid of the new parent, and add a voxel to the parent if
/// its cell was empty
__device__ void addNewVoxel(
    COctreeNode* new_parent,
    const CAABB& parent_aabb,
    const glm::vec3& position,
    uint32_t color
){
    // No occupancy (its pool was empty): no voxels, flagged incomplete when it was created
    if(!new_parent->occupancy){return;}

    // Sample voxel occupancy at this location
    CPoint point = {};
    point.position = position;
    point.color = color;
    COccupancyGrid::GridIndex index = COccupancyGrid::getCellIndices(parent_aabb, point);
    const COccupancyResult occupancy = occupancyTestAndSet(new_parent->occupancy, index.grid);
    if(occupancy == OccupancyAlreadySet){return;}
    if(occupancy == OccupancyNotRecorded){
        // No brick left: the voxel is dropped, the children are drawn instead
        globalVariables.setFlagSync(new_parent->aabb_index, CFlagHasIncompleteVoxels);
        return;
    }

    // Fill up voxels chunks (the occupancy is kept: it is the occupancy of the new parent)

    // Add voxel to voxels chunk list
    if(!new_parent->voxels){new_parent->voxels = globalAllocator.newVoxelChunk();}

    CVoxelChunk* parent_chunk_list = new_parent->voxels;
    while(parent_chunk_list->next){parent_chunk_list = parent_chunk_list->next;}

    if(parent_chunk_list->size == OocSimLodSettings::NB_VOXELS_PER_CHUNK){
        parent_chunk_list->next = globalAllocator.newVoxelChunk();
        parent_chunk_list = parent_chunk_list->next;
    }
    parent_chunk_list->voxels[parent_chunk_list->size] = CVoxel(index.grid, color);
    parent_chunk_list->size++;
    new_parent->voxels_counter++;
}

/// Voxels of the new parent from the points of its child
__device__ void addNewVoxelsFromPoints(
    COctreeNode* new_parent,
    const CAABB& parent_aabb,
    const CPointChunk* child_chunk_list
){
    while(child_chunk_list){
        for(uint32_t j=0; j<child_chunk_list->size; j++){
            const CPoint& point = child_chunk_list->points[j];
            addNewVoxel(new_parent, parent_aabb, point.position, point.color);
        }
        child_chunk_list = child_chunk_list->next;
    }
    new_parent->voxels_stored = new_parent->voxels_counter;
}

/// Voxels of the new parent from the voxels of its child (their position: the centre of their cell
/// in the child)
__device__ void addNewVoxelsFromVoxels(
    COctreeNode* new_parent,
    const CAABB& parent_aabb,
    const CAABB& child_aabb,
    const CVoxelChunk* child_chunk_list
){
    while(child_chunk_list){
        for(uint32_t j=0; j<child_chunk_list->size; j++){
            const CVoxel& voxel = child_chunk_list->voxels[j];
            addNewVoxel(new_parent, parent_aabb, voxel.getPosition(child_aabb), voxel.color);
        }
        child_chunk_list = child_chunk_list->next;
    }
    new_parent->voxels_stored = new_parent->voxels_counter;
}

/// Run on a single thread
extern "C" __global__
void kernel_bottom_up_update_part_2_instancing(){
    // printf("kernel_bottom_up_update_part_2_instancing\n");

    uint32_t nb_new_levels = globalVariables.batchesToAddBottomUpCount;

    // Bottom up update of the main octree
    COctreeNode* cur_child = globalVariables.mainOctree;
    CNodePosition node_position = CFrontTopLeft;

    for(uint32_t i=0; i<nb_new_levels; i++){
		// Create the new parent node
		CIdAABB parent_aabb_index = createNewNodeId();

        // printf("\n\n\n\n\n\n\nFrom bottom up: %d\n\n\n\n\n\n\n", parent_aabb_index);

		COctreeNode* new_parent = globalAllocator.newOctreeNode(parent_aabb_index);
		uint32_t node_index = globalVariables.curNbNodes;
        globalVariables.curNbNodes++;

#ifdef ASSERT_ENABLED
        if(node_index >= globalVariables.maxNbResidentNodes){
            printf("ERROR: Can't create more nodes in the bottom up update\n");
            customAssert();
        }
#endif

        globalVariables.packedNodes[node_index] = new_parent;
        new_parent->cur_id = node_index;

        // Create the new AABB
        CAABB new_parent_aabb = globalVariables.relationshipMap[cur_child->aabb_index].aabb;
		new_parent_aabb.extend(node_position);
        
        // Create the occupancy: empty (pool invariant), filled below by the voxels of the child and kept
        // (the dense grid used to be cleared afterwards by `kernel_fill_new_grids', which forgot these
        // cells). None left: no voxels for the new parent, flagged incomplete
		new_parent->occupancy = globalAllocator.newOccupancyGrid();
        if(!new_parent->occupancy){
            globalVariables.setFlagSync(parent_aabb_index, CFlagHasIncompleteVoxels);
        }

        new_parent->flagAsUpdated();
        cur_child->flagAsUpdated();
		new_parent->children[node_position] = cur_child;

		// Sample voxels to fill new occupancy grid
		addNewVoxelsFromPoints(new_parent, new_parent_aabb, cur_child->points);
		addNewVoxelsFromVoxels(new_parent, new_parent_aabb,
			globalVariables.relationshipMap[cur_child->aabb_index].aabb, cur_child->voxels);
		// Only the device part of the child is sampled: if it had evicted data (on the host), the voxels
		// of the new parent don't cover it. The renderer then refines the new parent as soon as possible
		// (its child is drawn instead of these voxels)
		const CGlobalVariables::Relationship& child_relationship = globalVariables.relationshipMap[cur_child->aabb_index];
		if(child_relationship.points_stored > 0 || child_relationship.voxels_stored > 0
			|| globalVariables.getFlag(cur_child->aabb_index, CFlagHasIncompleteVoxels)
		){
			globalVariables.setFlagSync(parent_aabb_index, CFlagHasIncompleteVoxels);
		}

		// Update the AABB maps
        globalVariables.relationshipMap[parent_aabb_index].aabb = new_parent_aabb;
		globalVariables.relationshipMap[parent_aabb_index].children[node_position] = cur_child->aabb_index;
        globalVariables.relationshipMap[cur_child->aabb_index].parent = parent_aabb_index;

		cur_child = new_parent;
		updateNodePosition(node_position);
	}

    globalVariables.mainOctree = cur_child;
    globalVariables.mainOctree->level = 0;
    globalVariables.batchesToAddBottomUpCount = 0;

    // Reset UI values
    globalVariables.nbNewPointsThisUpdate = 0;
    globalVariables.nbNewVoxelsThisUpdate = 0;
    globalVariables.nbNewNodesThisUpdate = nb_new_levels;
    globalVariables.nbLoadedNodesThisUpdate = 0;
    globalVariables.nbStoredNodesThisUpdate = 0;
    globalVariables.nbSplitNodesThisUpdate = 0;
    globalVariables.nbDeletedNodesThisUpdate = 0;
    globalVariables.nbDeletedChunksThisUpdate = 0;
    globalVariables.nbDeletedGridsThisUpdate = 0;
    globalVariables.nbNewChunksThisUpdate = 0;
    globalVariables.nbNewGridsThisUpdate = 0;
}