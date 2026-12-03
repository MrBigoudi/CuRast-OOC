#include "gpuVersion.h"
#include <bit>

#include "loader.h"
#include "outOfCore.h"

void HostStorageNode::init(){
    uint32_t node_count = OocSimLodSettings::LRU_CPU_CACHE_SIZE // Cache size
        + OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE    // Current update loaded node points
        + OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE    // Current update stored node points
    ;
    uint32_t data_count = OocSimLodSettings::MAX_POINTS_PER_LEAF;

    points_allocator_update.init(node_count, data_count);
    voxels_allocator_update.init(node_count, data_count);

    // The visibility nodes are no longer kept in pinned memory: they are streamed from disk
    // into regular RAM and only their rendered points / voxels are copied into the pinned
    // staging buffers `GpuVersion::visStaging*' (see `GpuVersion::visibilityUpdate')
    // -> the `*_allocator_visibility' pools stay empty (no Visibility HostStorageNode is created)
}

void HostStorageNode::destroy(){
    points_allocator_update.destroy();
    voxels_allocator_update.destroy();

    points_allocator_visibility.destroy();
    voxels_allocator_visibility.destroy();
}

void HostStorageNode::deallocate(){
    switch(owner) {
        case Update:
            points_allocator_update.deallocate(points);
            voxels_allocator_update.deallocate(voxels);
            break;
        case Visibility:
            points_allocator_visibility.deallocate(points);
            voxels_allocator_visibility.deallocate(voxels);
            break;
    }

    points = nullptr;
    voxels = nullptr;
}


HostStorageNode::HostStorageNode(const HostStorageNodeOwner& owner): owner(owner){
    switch(owner){
        case Update:
            points = points_allocator_update.allocate(owner);
            voxels = voxels_allocator_update.allocate(owner);
            break;
        case Visibility:
            points = points_allocator_visibility.allocate(owner);
            voxels = voxels_allocator_visibility.allocate(owner);
            break;
    }
}



#ifndef COPY_FROM_GPU
#define COPY_FROM_GPU(member, value, type)                                     \
    {                                                                          \
        const uint64_t pad =                                                   \
            reinterpret_cast<uintptr_t>(&(GpuVersion::hostStaging.member)) -   \
            reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);             \
        const CUdeviceptr src_device = GpuVersion::deviceStaging + pad;        \
        CURuntime::assertCudaSuccess(                                          \
            cuMemcpyDtoH(value, src_device, sizeof(type))                      \
        );                                                                     \
    }
#endif // COPY_FROM_GPU

#ifndef COPY_FROM_GPU_ASYNC
#define COPY_FROM_GPU_ASYNC(member, value, type)                               \
    {                                                                          \
        const uint64_t pad =                                                   \
            reinterpret_cast<uintptr_t>(&(GpuVersion::hostStaging.member)) -   \
            reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);             \
        const CUdeviceptr src_device = GpuVersion::deviceStaging + pad;        \
        CURuntime::assertCudaSuccess(                                          \
            cuMemcpyDtoHAsync(value, src_device, sizeof(type), 0)              \
        );                                                                     \
    }
#endif // COPY_FROM_GPU_ASYNC

#ifndef COPY_TO_GPU
#define COPY_TO_GPU(member, value, type)                                       \
    {                                                                          \
        const uint64_t pad =                                                   \
            reinterpret_cast<uintptr_t>(&(GpuVersion::hostStaging.member)) -   \
            reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);             \
        const CUdeviceptr dst_device = GpuVersion::deviceStaging + pad;        \
        CURuntime::assertCudaSuccess(                                          \
            cuMemcpyHtoD(dst_device, value, sizeof(type))                      \
        );                                                                     \
    }
#endif // COPY_TO_GPU

#ifndef COPY_TO_GPU_ASYNC
#define COPY_TO_GPU_ASYNC(member, value, type)                                 \
    {                                                                          \
        const uint64_t pad =                                                   \
            reinterpret_cast<uintptr_t>(&(GpuVersion::hostStaging.member)) -   \
            reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);             \
        const CUdeviceptr dst_device = GpuVersion::deviceStaging + pad;        \
        CURuntime::assertCudaSuccess(                                          \
            cuMemcpyHtoDAsync(dst_device, value, sizeof(type), 0)              \
        );                                                                     \
    }
#endif // COPY_TO_GPU_ASYNC

#ifndef COPY_TO_GPU_ASYNC_STREAM
#define COPY_TO_GPU_ASYNC_STREAM(member, value, type, stream)                  \
    {                                                                          \
        const uint64_t pad =                                                   \
            reinterpret_cast<uintptr_t>(&(GpuVersion::hostStaging.member)) -   \
            reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);             \
        const CUdeviceptr dst_device = GpuVersion::deviceStaging + pad;        \
        CURuntime::assertCudaSuccess(                                          \
            cuMemcpyHtoDAsync(dst_device, value, sizeof(type), stream)         \
        );                                                                     \
    }
#endif // COPY_TO_GPU_ASYNC_STREAM



void GpuVersion::initConstraints(CuRast* editor, CUcontext* context) {
    // Every node id ever created (relationship map, flags, visibility lists)
    hostStaging.maxNbConcurrentNodes = OocSimLodSettings::MAX_NB_NODES;
    // The resident nodes and their grids come from the pools: the buffers indexed by resident node
    // (`packedNodes', allocation plans, ...) or by grid to initialise only need their capacity
    hostStaging.maxNbResidentNodes = OocSimLodSettings::NB_ALLOCABLE_NODES;
    hostStaging.maxNbGridsToInit = OocSimLodSettings::NB_ALLOCABLE_GRIDS;
    // Bricks lost by installation races, given back before each eviction pass (a race needs two warps
    // installing the same brick at the same instant: a few per update at most)
    hostStaging.maxNbOccupancyReturnedBricks = 65'536;
    hostStaging.occupancyReturnedBricks = alloc<uint32_t>(hostStaging.maxNbOccupancyReturnedBricks);
    hostStaging.nbOccupancyReturnedBricks = 0;

    hostStaging.maxNbNodesExchanged = OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE;
    // The host keeps at most MAX_POINTS_PER_LEAF voxels per node (`storeNodes', `attach'): more
    // can never be exchanged usefully, whatever `MAX_NB_VOXELS_CHUNKS_TO_EXCHANGE' says
    hostStaging.maxNbVoxelsChunksPerExchangedNode = std::min(
        OocSimLodSettings::MAX_NB_VOXELS_CHUNKS_TO_EXCHANGE,
        (OocSimLodSettings::MAX_POINTS_PER_LEAF + OocSimLodSettings::NB_VOXELS_PER_CHUNK - 1) / OocSimLodSettings::NB_VOXELS_PER_CHUNK
    );

    // The host rendering buffers hold every budget: points of the cut nodes + points of the large nodes,
    // voxels of the cut nodes + side voxels (each budget is enforced separately, see `assign_quotas')
    hostStaging.maxNbRenderedPoints = OocSimLodSettings::MAX_NB_RENDERED_POINTS + OocSimLodSettings::MAX_NB_RENDERED_LARGE_POINTS;
    hostStaging.maxNbRenderedVoxels = OocSimLodSettings::MAX_NB_RENDERED_VOXELS + OocSimLodSettings::MAX_NB_RENDERED_SIDE_VOXELS;
    // One segment per node drawn from the host voxel buffers: at most one per node id, and a segment
    // holds at least one voxel
    hostStaging.maxNbRenderedVoxelSegments = std::max(1u, std::min(hostStaging.maxNbConcurrentNodes, hostStaging.maxNbRenderedVoxels));
    // Same for the points: their node gives their color in the "per node" / "per level" color modes
    hostStaging.maxNbRenderedPointSegments = std::max(1u, std::min(hostStaging.maxNbConcurrentNodes, hostStaging.maxNbRenderedPoints));

    // The budgets in use start at the capacities (the toolbar lowers them on demand)
    renderingBudgets.points = OocSimLodSettings::MAX_NB_RENDERED_POINTS;
    renderingBudgets.large_points = OocSimLodSettings::MAX_NB_RENDERED_LARGE_POINTS;
    renderingBudgets.voxels = OocSimLodSettings::MAX_NB_RENDERED_VOXELS;
    renderingBudgets.side_voxels = OocSimLodSettings::MAX_NB_RENDERED_SIDE_VOXELS;

    hostStaging.maxNbBatches = OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE;
    hostStaging.maxBatchSize = OocSimLodSettings::MAX_POINTS_PER_BATCHES;

    hostStaging.updatesCacheSize = OocSimLodSettings::LRU_UPDATES_CACHE_SIZE;

    hostStaging.maxNbSpilledPoints = OocSimLodSettings::MAX_NB_SPILLING_POINTS;
    // A spilling node is resident; its point chunks are full except its last one
    hostStaging.maxNbSpillingNodes = std::min(hostStaging.maxNbSpilledPoints, hostStaging.maxNbResidentNodes);
    hostStaging.maxNbSpillingChunks =
        (hostStaging.maxNbSpilledPoints + OocSimLodSettings::NB_POINTS_PER_CHUNK - 1) / OocSimLodSettings::NB_POINTS_PER_CHUNK
        + hostStaging.maxNbSpillingNodes;
    hostStaging.maxNbBacklogVoxels = OocSimLodSettings::MAX_NB_BACKLOG_VOXELS;
    hostStaging.maxPointsPerLeaf = OocSimLodSettings::MAX_POINTS_PER_LEAF;
}


void GpuVersion::initHostSide(CuRast* editor, CUcontext* context) {
    // Host side data
    exchangedPointsPointers = std::vector<CUdeviceptr>(hostStaging.maxNbNodesExchanged);
    exchangedVoxelsPointers = std::vector<CUdeviceptr>(hostStaging.maxNbNodesExchanged);
    exchangedLoadedVoxelsPointers = std::vector<CUdeviceptr>(hostStaging.maxNbNodesExchanged);
    batchesToAddPointsPointers = malloc(OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE * sizeof(CUdeviceptr));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&nbExchangedNodes, sizeof(uint32_t)));
    *(uint32_t*)nbExchangedNodes = 0;

    storedNodesMtx = std::vector<std::mutex>(hostStaging.maxNbConcurrentNodes);
    // Properties of the stored nodes (formerly one `.node' file per node), guarded by `storedNodesMtx'
    OctreeNodeSerializable::init(hostStaging.maxNbConcurrentNodes);

    CURuntime::assertCudaSuccess(cuEventCreate(&eventVisPreprocess, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventLoadingComplete, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventStoringComplete, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventVisibilityUpdateComplete, CU_EVENT_DISABLE_TIMING));

    hostCache = new CLRUCache(OocSimLodSettings::LRU_CPU_CACHE_SIZE);
    hostVisCache = new CLRUCache(OocSimLodSettings::LRU_VISIBILITY_CACHE_SIZE);
    parentsMap = std::vector<CIdAABB>(OocSimLodSettings::MAX_NB_NODES, CINVALID_ID);
    aabbsMap = std::vector<CAABB>(OocSimLodSettings::MAX_NB_NODES, CAABB());

    CURuntime::assertCudaSuccess(cuMemAllocHost(&isInitialised, sizeof(bool)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&isUpdating, sizeof(bool)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&isDoneLoading, sizeof(bool)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&isDoneStoring, sizeof(bool)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&isDoneIterating, sizeof(bool)));
    *(bool*)isInitialised = false;
    *(bool*)isUpdating = false;
    *(bool*)isDoneLoading = true;
    *(bool*)isDoneStoring = true;
    *(bool*)isDoneIterating = true;

    exchangedIds = allocHost<CIdAABB>(hostStaging.maxNbNodesExchanged);
    exchangedParentsIds = allocHost<CIdAABB>(hostStaging.maxNbNodesExchanged);
    exchangedAABBs = allocHost<CAABB>(hostStaging.maxNbNodesExchanged);
    exchangedChildrenIds = allocHost<uint32_t>(hostStaging.maxNbNodesExchanged);
    exchangedPointsCounters = allocHost<uint32_t>(hostStaging.maxNbNodesExchanged);
    exchangedVoxelsCounters = allocHost<uint32_t>(hostStaging.maxNbNodesExchanged);

    nbRenderedPoints = allocHost<uint32_t>(1);
    nbRenderedVoxels = allocHost<uint32_t>(1);

    nbRenderedPoints2 = allocHost<uint32_t>(1);
    nbRenderedVoxels2 = allocHost<uint32_t>(1);

    // The visible lists are not truncated anymore: they can hold every node (same size as on device)
    exchangedAABBIndicesVisPoints = allocHost<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    exchangedAABBIndicesVisVoxels = allocHost<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    exchangedPrioritiesVisPoints = allocHost<float>(hostStaging.maxNbConcurrentNodes);
    exchangedPrioritiesVisVoxels = allocHost<float>(hostStaging.maxNbConcurrentNodes);
    exchangedVisVoxelsChildMasks = allocHost<uint8_t>(hostStaging.maxNbConcurrentNodes);

    // Staging buffers for the rendered points / voxels (same capacity as the device buffers)
    visStagingPoints = static_cast<CPoint*>(allocHost<CPoint>(hostStaging.maxNbRenderedPoints));
    visStagingVoxels = static_cast<CVoxel*>(allocHost<CVoxel>(hostStaging.maxNbRenderedVoxels));
    visStagingVoxelSegments = static_cast<CVoxelSegment*>(allocHost<CVoxelSegment>(hostStaging.maxNbRenderedVoxelSegments));
    visStagingVoxelTiles = static_cast<uint32_t*>(allocHost<uint32_t>(
        (hostStaging.maxNbRenderedVoxels + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE + 1));
    visStagingNbVoxelSegments = static_cast<uint32_t*>(allocHost<uint32_t>(1));
    *visStagingNbVoxelSegments = 0;
    visStagingPointSegments = static_cast<CVoxelSegment*>(allocHost<CVoxelSegment>(hostStaging.maxNbRenderedPointSegments));
    visStagingPointTiles = static_cast<uint32_t*>(allocHost<uint32_t>(
        (hostStaging.maxNbRenderedPoints + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE + 1));
    visStagingNbPointSegments = static_cast<uint32_t*>(allocHost<uint32_t>(1));
    *visStagingNbPointSegments = 0;
    nbNodesExchangedVisPoints = allocHost<uint32_t>(1);
    nbNodesExchangedVisVoxels = allocHost<uint32_t>(1);
    curNbVisNode = allocHost<uint32_t>(1);


    MAX_NB_VOXELS = hostStaging.maxNbVoxelsChunksPerExchangedNode * OocSimLodSettings::NB_VOXELS_PER_CHUNK;
    HostStorageNode::init();
    GpuVersionUI::init();

    visibleNodes.resize(hostStaging.maxNbConcurrentNodes);
    visibleNodesOrdered.resize(hostStaging.maxNbConcurrentNodes);
}

void GpuVersion::initBuffers(CuRast* editor, CUcontext* context) {

    // Unbounded data
    hostStaging.relationshipMap = alloc<CGlobalVariables::Relationship>(hostStaging.maxNbConcurrentNodes);
    hostStaging.packedNodes = alloc<COctreeNode*>(hostStaging.maxNbResidentNodes);
    hostStaging.nodesFlags = alloc<uint32_t>(hostStaging.maxNbConcurrentNodes);


    // Exchangeable data
    hostStaging.exchangedAABBIndices = alloc<CIdAABB>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedAABBParentsIndices = alloc<CIdAABB>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedAABBs = alloc<CAABB>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedChildrenIds = alloc<uint32_t>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedPointsCounters = alloc<uint32_t>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedVoxelsCounters = alloc<uint32_t>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedPoints = alloc<CPackedPoint*>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedVoxels = alloc<CVoxel*>(hostStaging.maxNbNodesExchanged);
    hostStaging.exchangedLoadedVoxels = alloc<CVoxel*>(hostStaging.maxNbNodesExchanged);
    // Snapshot of the last eviction pass (a few KB), see `kernel_draw_evicted_nodes'
    hostStaging.evictedNodesIds = alloc<CIdAABB>(hostStaging.maxNbNodesExchanged);
    hostStaging.evictedNodesNbPoints = alloc<uint32_t>(hostStaging.maxNbNodesExchanged);
    hostStaging.evictedNodesNbVoxels = alloc<uint32_t>(hostStaging.maxNbNodesExchanged);
    static_assert(sizeof(CIdAABB) == sizeof(uint32_t), "evictedNodesIds is initialised with cuMemsetD32");
    CURuntime::assertCudaSuccess(cuMemsetD32((CUdeviceptr)hostStaging.evictedNodesIds, CINVALID_ID, hostStaging.maxNbNodesExchanged));
    CURuntime::assertCudaSuccess(cuMemsetD32((CUdeviceptr)hostStaging.evictedNodesNbPoints, 0, hostStaging.maxNbNodesExchanged));
    CURuntime::assertCudaSuccess(cuMemsetD32((CUdeviceptr)hostStaging.evictedNodesNbVoxels, 0, hostStaging.maxNbNodesExchanged));
    // Retained copies of the older evicted batches (see `CGlobalVariables::retainedEvictedNodes')
    hostStaging.maxNbRetainedEvictedNodes = OocSimLodSettings::EVICTION_RETAIN_NB_PASSES * hostStaging.maxNbNodesExchanged;
    hostStaging.maxNbRetainedEvictedPoints = std::max(1u, static_cast<uint32_t>(double(hostStaging.maxNbRenderedPoints) * OocSimLodSettings::EVICTION_RETAIN_BUDGET_FRACTION));
    hostStaging.maxNbRetainedEvictedVoxels = std::max(1u, static_cast<uint32_t>(double(hostStaging.maxNbRenderedVoxels) * OocSimLodSettings::EVICTION_RETAIN_BUDGET_FRACTION));
    hostStaging.nbRetainedEvictedNodes = 0;
    hostStaging.nbRetainedEvictedPoints = 0;
    hostStaging.nbRetainedEvictedVoxels = 0;
    hostStaging.retainOverflowGeneration = 0;
    hostStaging.retainedEvictedNodes = alloc<CEvictedRetainEntry>(hostStaging.maxNbRetainedEvictedNodes);
    hostStaging.retainedEvictedPoints = alloc<CPackedPoint>(hostStaging.maxNbRetainedEvictedPoints);
    hostStaging.retainedEvictedVoxels = alloc<CVoxel>(hostStaging.maxNbRetainedEvictedVoxels);
    for(uint32_t i=0; i<hostStaging.maxNbNodesExchanged; i++){
        uint64_t real_size = 0;

        CUdeviceptr new_ptr = 0;
        // MAX_POINTS_PER_LEAF points (whole chunks), packed (`CPackedPoint')
        const uint64_t nb_points_chunks = (OocSimLodSettings::MAX_POINTS_PER_LEAF + OocSimLodSettings::NB_POINTS_PER_CHUNK - 1)
            / OocSimLodSettings::NB_POINTS_PER_CHUNK;
        real_size = OocSimLodSettings::NB_POINTS_PER_CHUNK * nb_points_chunks * sizeof(CPackedPoint);
        totalAllocatedMemory += real_size;
        CURuntime::assertCudaSuccess(cuMemAlloc(&new_ptr, real_size));
        exchangedPointsPointers[i] = new_ptr;
        pointers.push_back(new_ptr);

        // Voxels of an evicted node (device -> host)
        real_size = uint64_t(OocSimLodSettings::NB_VOXELS_PER_CHUNK) * hostStaging.maxNbVoxelsChunksPerExchangedNode * sizeof(CVoxel);
        totalAllocatedMemory += real_size;
        CURuntime::assertCudaSuccess(cuMemAlloc(&new_ptr, real_size));
        exchangedVoxelsPointers[i] = new_ptr;
        pointers.push_back(new_ptr);

        // Voxels of a loaded node (host -> device), for the occupancy grid
        real_size = uint64_t(OocSimLodSettings::NB_VOXELS_PER_CHUNK) * hostStaging.maxNbVoxelsChunksPerExchangedNode * sizeof(CVoxel);
        totalAllocatedMemory += real_size;
        CURuntime::assertCudaSuccess(cuMemAlloc(&new_ptr, real_size));
        exchangedLoadedVoxelsPointers[i] = new_ptr;
        pointers.push_back(new_ptr);

        CURuntime::assertCudaSuccess(cuMemcpyHtoD(
            (CUdeviceptr)hostStaging.exchangedPoints,
            exchangedPointsPointers.data(),
            hostStaging.maxNbNodesExchanged * sizeof(CUdeviceptr)
        ));
        CURuntime::assertCudaSuccess(cuMemcpyHtoD(
            (CUdeviceptr)hostStaging.exchangedVoxels,
            exchangedVoxelsPointers.data(),
            hostStaging.maxNbNodesExchanged * sizeof(CUdeviceptr)
        ));
        CURuntime::assertCudaSuccess(cuMemcpyHtoD(
            (CUdeviceptr)hostStaging.exchangedLoadedVoxels,
            exchangedLoadedVoxelsPointers.data(),
            hostStaging.maxNbNodesExchanged * sizeof(CUdeviceptr)
        ));
    }

    hostStaging.gridsToInit = alloc<COctreeNode*>(hostStaging.maxNbGridsToInit);
    hostStaging.gridsToInitExchangedIndex = alloc<uint32_t>(hostStaging.maxNbGridsToInit);

    hostStaging.batchesAddedMask = alloc<uint32_t>(hostStaging.maxNbBatches);
    hostStaging.batchesToAddCounts = alloc<uint32_t>(hostStaging.maxNbBatches);
    hostStaging.batchesToAddPoints = alloc<CPoint*>(hostStaging.maxNbBatches);
    uint64_t real_size = hostStaging.maxBatchSize * sizeof(CPoint);
    for(uint32_t i=0; i<hostStaging.maxNbBatches; i++){
        totalAllocatedMemory += real_size;
        CUdeviceptr new_ptr = 0;
        CURuntime::assertCudaSuccess(cuMemAlloc(&new_ptr, real_size));
        ((CUdeviceptr*)(batchesToAddPointsPointers))[i] = new_ptr;
        pointers.push_back(new_ptr);
    }
    CURuntime::assertCudaSuccess(cuMemcpyHtoD(
        (CUdeviceptr)hostStaging.batchesToAddPoints,
        batchesToAddPointsPointers,
        hostStaging.maxNbBatches * sizeof(CUdeviceptr)
    ));


    // Lru caches
    hostStaging.updatesCache = alloc<CIdAABB>(hostStaging.updatesCacheSize * 2); // Times 2 for prefix scan
    hostStaging.exchangedAABBIndicesVisPoints = alloc<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedAABBIndicesVisPointsTmp = alloc<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedAABBIndicesVisPointsScreenSpaceSize = alloc<float>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedAABBIndicesVisVoxels = alloc<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedAABBIndicesVisVoxelsTmp = alloc<CIdAABB>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedAABBIndicesVisVoxelsScreenSpaceSize = alloc<float>(hostStaging.maxNbConcurrentNodes);
    hostStaging.visVoxChildMask = alloc<uint8_t>(hostStaging.maxNbConcurrentNodes);
    hostStaging.exchangedVisVoxelsChildMasks = alloc<uint8_t>(hostStaging.maxNbConcurrentNodes);

    hostStaging.renderedPoints = alloc<CPoint>(hostStaging.maxNbRenderedPoints);
    hostStaging.renderedVoxels = alloc<CVoxel>(hostStaging.maxNbRenderedVoxels);
    hostStaging.renderedPoints2 = alloc<CPoint>(hostStaging.maxNbRenderedPoints);
    hostStaging.renderedVoxels2 = alloc<CVoxel>(hostStaging.maxNbRenderedVoxels);
    // Node of every rendered voxel (see `CGlobalVariables::renderedVoxelSegments')
    const uint32_t nb_rendered_voxel_tiles = (hostStaging.maxNbRenderedVoxels + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE + 1;
    hostStaging.renderedVoxelSegments = alloc<CVoxelSegment>(hostStaging.maxNbRenderedVoxelSegments);
    hostStaging.renderedVoxelSegments2 = alloc<CVoxelSegment>(hostStaging.maxNbRenderedVoxelSegments);
    hostStaging.renderedVoxelTiles = alloc<uint32_t>(nb_rendered_voxel_tiles);
    hostStaging.renderedVoxelTiles2 = alloc<uint32_t>(nb_rendered_voxel_tiles);
    hostStaging.nbRenderedVoxelSegments = 0;
    hostStaging.nbRenderedVoxelSegments2 = 0;
    // Node of every rendered point (see `CGlobalVariables::renderedPointSegments')
    const uint32_t nb_rendered_point_tiles = (hostStaging.maxNbRenderedPoints + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE + 1;
    hostStaging.renderedPointSegments = alloc<CVoxelSegment>(hostStaging.maxNbRenderedPointSegments);
    hostStaging.renderedPointSegments2 = alloc<CVoxelSegment>(hostStaging.maxNbRenderedPointSegments);
    hostStaging.renderedPointTiles = alloc<uint32_t>(nb_rendered_point_tiles);
    hostStaging.renderedPointTiles2 = alloc<uint32_t>(nb_rendered_point_tiles);
    hostStaging.nbRenderedPointSegments = 0;
    hostStaging.nbRenderedPointSegments2 = 0;


    // Temporary buffers
    hostStaging.spilledPoints = alloc<CPoint>(hostStaging.maxNbSpilledPoints);
    hostStaging.spillingNodes = alloc<COctreeNode*>(hostStaging.maxNbSpillingNodes);
    hostStaging.spilledChunksCounter = alloc<uint32_t>(hostStaging.maxNbSpillingChunks);
    hostStaging.spillingChunks = alloc<CPointChunk*>(hostStaging.maxNbSpillingChunks);
    hostStaging.allocatedChunks = alloc<CChunk*>(OocSimLodSettings::NB_ALLOCABLE_CHUNKS);

    hostStaging.allocationPlans = alloc<CAllocationPlan>(hostStaging.maxNbResidentNodes);

    hostStaging.backlogVoxels = alloc<CVoxel>(hostStaging.maxNbBacklogVoxels);
    // Resident node indices (4 bytes) instead of node pointers (8 bytes)
    hostStaging.backlogVoxelsNodes = alloc<uint32_t>(hostStaging.maxNbBacklogVoxels);

    hostStaging.memoizedBatchPointsNodes = alloc<uint32_t>(hostStaging.maxNbBatches * hostStaging.maxBatchSize);
    hostStaging.memoizedSpilledPointsNodes = alloc<uint32_t>(hostStaging.maxNbSpilledPoints);

    hostStaging.temporaryIdBuffer = alloc<CIdAABB>(hostStaging.maxNbConcurrentNodes);    // by node id
    hostStaging.temporaryIdBuffer2 = alloc<CIdAABB>(hostStaging.maxNbResidentNodes);     // by resident node
    hostStaging.temporaryNodeBuffer = alloc<COctreeNode*>(hostStaging.maxNbNodesExchanged); // by exchanged node



    // Final allocation
    deviceStaging = prog->getGlobalsPointer("globalVariables");
    if (deviceStaging == 0) {
        throw std::runtime_error("globalVariables symbol not found");
    }
    CURuntime::assertCudaSuccess(cuMemcpyHtoD(deviceStaging, &hostStaging, sizeof(CGlobalVariables)));
}


void GpuVersion::initAllocators(CuRast* editor, CUcontext* context, CUstream* stream) {
    CMemoryAllocator hostStaging = {};

    hostStaging.chunksAllocator = allocAllocator<CChunk>(
        OocSimLodSettings::NB_ALLOCABLE_CHUNKS, AllocatorId::ChunkAllocator
    );
    // Occupancy brick maps (see `COccupancyMap'): the maps start with every slot empty, the bricks at 0
    hostStaging.gridsAllocator = allocAllocator<COccupancyMap>(
        OocSimLodSettings::NB_ALLOCABLE_GRIDS, AllocatorId::OccupancyGridAllocator, OCCUPANCY_EMPTY_SLOT
    );
    hostStaging.bricksAllocator = allocAllocator<COccupancyBrick>(
        OocSimLodSettings::NB_ALLOCABLE_OCCUPANCY_BRICKS, AllocatorId::OccupancyBrickAllocator, 0
    );
    hostStaging.nodesAllocator = allocAllocator<COctreeNode>(
        OocSimLodSettings::NB_ALLOCABLE_NODES, AllocatorId::OctreeNodeAllocator
    );

    CUdeviceptr global_allocator_ptr = prog->getGlobalsPointer("globalAllocator");
    if (global_allocator_ptr == 0) {
        throw std::runtime_error("globalAllocator symbol not found");
    }
    CURuntime::assertCudaSuccess(cuMemcpyHtoD(global_allocator_ptr, &hostStaging, sizeof(CMemoryAllocator)));
}






void GpuVersion::init(CuRast* editor, CUcontext* context) {
    prog = new CudaModularProgram({
        "./src/kernels/ooc/init.cu",
        "./src/kernels/ooc/bottomUp.cu",
        "./src/kernels/ooc/simlod.cu",
        "./src/kernels/ooc/caches.cu",
        "./src/kernels/ooc/render.cu"
    });

    // The modules are loaded now (code, static device data): measure the memory left again and derive
    // the buffer sizes from it (`init_default' always starts from the values of the toml file)
    if(OocSimLodSettings::DERIVE_AUTOMATIC_PROPERTIES){
        OocSimLodSettings::init_memory_properties();
        OocSimLodSettings::init_default();
    }

    CURuntime::assertCudaSuccess(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CURuntime::assertCudaSuccess(cuStreamCreate(&visStream, CU_STREAM_NON_BLOCKING));
    initConstraints(editor, context);
    initHostSide(editor, context);
    initBuffers(editor, context);
    initAllocators(editor, context, &stream);
    cudaDeviceSynchronize(); // Needed because of the batch copies in the init functions

    // size_t heap_size = 1024 * 1024 * 1024; // 1Gb for now
    // CURuntime::assertCudaSuccess(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, heap_size));

    // OptionalLaunchSettings launch_settings = {
    //     .gridsize  = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE,
    //     .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    // };

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };

    // prog->launch("kernel_init_global_allocators", {}, launch_settings);
    prog->launch("kernel_init_global_buffers", {}, launch_settings);
    LoaderGpuVersion::init();
}


void GpuVersion::destroy(CuRast *editor, CUcontext *context){
    // The detached threads use the host buffers freed below: the visibility workers (staging
    // buffers), the load / store deserialization threads and the host cache serialization thread
    // (host RAM nodes, freed by `HostStorageNode::destroy'). Wait for all of them
    while(!isDoneDeserializingForVisibility
        || !isDoneDeserializingForLoading
        || !isDoneDeserializingForStoring
        || !isDoneUpdatingHostCache
    ){
        std::this_thread::yield();
    }

    if(hostCache){delete(hostCache);}

    cudaDeviceSynchronize();
    for(CUdeviceptr& ptr : pointers){
        if(ptr){
            CURuntime::assertCudaSuccess(cuMemFree(ptr));
        }
    }
    free(batchesToAddPointsPointers);
    CURuntime::assertCudaSuccess(cuMemFreeHost(nbExchangedNodes));
    CURuntime::assertCudaSuccess(cuMemFreeHost(isDoneLoading));
    CURuntime::assertCudaSuccess(cuMemFreeHost(isDoneStoring));
    CURuntime::assertCudaSuccess(cuMemFreeHost(isDoneIterating));

    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedIds));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedParentsIds));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedAABBs));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedChildrenIds));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedPointsCounters));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedVoxelsCounters));

    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedAABBIndicesVisPoints));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedAABBIndicesVisVoxels));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedPrioritiesVisPoints));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedPrioritiesVisVoxels));
    CURuntime::assertCudaSuccess(cuMemFreeHost(exchangedVisVoxelsChildMasks));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingPoints));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingVoxels));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingVoxelSegments));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingVoxelTiles));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingNbVoxelSegments));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingPointSegments));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingPointTiles));
    CURuntime::assertCudaSuccess(cuMemFreeHost(visStagingNbPointSegments));

    CURuntime::assertCudaSuccess(cuMemFreeHost(nbRenderedPoints));
    CURuntime::assertCudaSuccess(cuMemFreeHost(nbRenderedVoxels));

    CURuntime::assertCudaSuccess(cuMemFreeHost(nbRenderedPoints2));
    CURuntime::assertCudaSuccess(cuMemFreeHost(nbRenderedVoxels2));


    CURuntime::assertCudaSuccess(cuEventDestroy(eventVisPreprocess));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventLoadingComplete));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventStoringComplete));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventVisibilityUpdateComplete));

    LoaderGpuVersion::destroy();
    // The host nodes waiting to be freed (`hostCacheToFree') are freed with their pools
    hostCacheToFree.clear();
    hostCacheToSerialise.clear();
    HostStorageNode::destroy();
    OctreeNodeSerializable::destroy();
    GpuVersionUI::destroy();

    cudaDeviceSynchronize();
    CURuntime::assertCudaSuccess(cuStreamDestroy(visStream));
    CURuntime::assertCudaSuccess(cuStreamDestroy(stream));
}













void GpuVersion::proposeInitialAABB(const glm::vec3& mins, const glm::vec3& maxs){
    const bool is_valid = std::isfinite(mins.x) && std::isfinite(mins.y) && std::isfinite(mins.z)
        && std::isfinite(maxs.x) && std::isfinite(maxs.y) && std::isfinite(maxs.z)
        && mins.x <= maxs.x && mins.y <= maxs.y && mins.z <= maxs.z;
    if(!is_valid){return;}

    // Only the first dropped files define it (later ones extend the root with the bottom-up update)
    std::lock_guard<std::mutex> lock(initialAABBMtx);
    if(hasInitialAABB){return;}
    initialAABBMins = mins;
    initialAABBMaxs = maxs;
    hasInitialAABB = true;
}


void GpuVersion::octreeUpdateInit(CuRast* editor, CUcontext* context){
    // OptionalLaunchSettings launch_settings = {
    //     .gridsize  = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE,
    //     .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    // };

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };

    // Root bounding volume: the header bounding boxes of the first dropped files when known
    // (available as soon as they are dropped, before any of their points), else measured from
    // the points of the first batches
    bool has_initial_aabb = false;
    glm::vec3 initial_mins = glm::vec3(0.0f);
    glm::vec3 initial_maxs = glm::vec3(0.0f);
    {
        std::lock_guard<std::mutex> lock(initialAABBMtx);
        has_initial_aabb = hasInitialAABB;
        initial_mins = initialAABBMins;
        initial_maxs = initialAABBMaxs;
    }
    if(has_initial_aabb){
        float min_x = initial_mins.x, min_y = initial_mins.y, min_z = initial_mins.z;
        float max_x = initial_maxs.x, max_y = initial_maxs.y, max_z = initial_maxs.z;
        OptionalLaunchSettings single_launch = {
            .gridsize = 1,
            .blocksize = 1
        };
        prog->launch("kernel_init_octree_part_1_from_bounds",
            {&min_x, &min_y, &min_z, &max_x, &max_y, &max_z}, single_launch
        );
        println("Octree root initialised from the file headers: ({}, {}, {}) - ({}, {}, {})",
            min_x, min_y, min_z, max_x, max_y, max_z
        );
    } else {
        prog->launch("kernel_init_octree_part_1_aabb_measuring", {}, launch_settings);
    }
    COPY_FROM_GPU(isInitialised, isInitialised, bool);
    if(!*(bool*)isInitialised){return;}

    launch_settings = {
        .gridsize = 1,
        .blocksize = 1
    };
    prog->launch("kernel_init_octree_part_2_refining", {}, launch_settings);
}














void GpuVersion::octreeUpdateBottomUp(CuRast* editor, CUcontext* context){
    // OptionalLaunchSettings launch_settings = {
    //     .gridsize  = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE,
    //     .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    // };

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };
    OptionalLaunchSettings single_launch = {
        .gridsize  = 1,
        .blocksize = 1
    };

    prog->launch("kernel_bottom_up_update_part_0_flagging", {}, single_launch);
    COPY_FROM_GPU(isUpdating, isUpdating, bool);
    if(!*(bool*)isUpdating){return;}
    prog->launch("kernel_bottom_up_update_part_1_counting", {}, launch_settings);
    prog->launch("kernel_bottom_up_update_part_2_instancing", {}, single_launch);
}













void GpuVersion::octreeUpdateFillNewGrids(CuRast* editor, CUcontext* context){
    uint32_t block_size = min(
        OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM,
        OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X
    );
    OptionalLaunchSettings launch_settings = {
        .gridsize = OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM,
        .blocksize = block_size
    };
    prog->launch("kernel_fill_new_grids", {}, launch_settings);
}







namespace {

/// Run `func(k)' for every k in [0, n) on at most `nb_threads' threads (the calling thread takes part)
template<typename Func>
void ioParallelFor(uint32_t n, uint32_t nb_threads, Func&& func){
    if(n == 0){return;}
    nb_threads = std::max(1u, std::min(nb_threads, n));
    std::atomic<uint32_t> next{0};
    auto work = [&](){
        for(uint32_t k = next.fetch_add(1); k < n; k = next.fetch_add(1)){
            func(k);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(nb_threads - 1);
    for(uint32_t t = 1; t < nb_threads; t++){ pool.emplace_back(work); }
    work();
    for(std::thread& t : pool){ t.join(); }
}

} // namespace

uint32_t GpuVersion::nbDiskIoThreads(){
    if(OocSimLodSettings::DISK_IO_THREADS > 0){ return OocSimLodSettings::DISK_IO_THREADS; }
    return std::clamp(std::thread::hardware_concurrency() / 4, 1u, 8u);
}

bool GpuVersion::isOctreeDoingDiskWork(){
    return !isDoneDeserializingForLoading || !isDoneDeserializingForStoring || !isDoneUpdatingHostCache;
}

void GpuVersion::octreeUpdateSimLODLoad(CuRast* editor, CUcontext* context){
    if(!hasStartedLoading){
        if(*(bool*)isDoneLoading){
            COPY_TO_GPU_ASYNC(nbNodesExchangedBeforeLoadComplete, &RESET, uint32_t);
        }
        *(bool*)isDoneLoading = true;
        COPY_TO_GPU_ASYNC(isDoneLoading, isDoneLoading, bool);
        COPY_TO_GPU_ASYNC(nbNodesExchanged, &RESET, uint32_t);

        // launch_settings = {
        //     .gridsize  = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE,
        //     .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        // };
        uint32_t block_size = 256;
        uint32_t grid_size =
            (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
            / block_size
        ;
        OptionalLaunchSettings launch_settings = {
            .gridsize  = grid_size,
            .blocksize = block_size
        };
        prog->launch("kernel_simlod_load_part_1_flagging", {}, launch_settings);
        COPY_FROM_GPU(isDoneLoading, isDoneLoading, bool);

        // Get the number of nodes to load
        COPY_FROM_GPU(nbNodesExchanged, nbExchangedNodes, uint32_t);
        nbNodesToLoad = min(*(uint32_t*)(nbExchangedNodes), hostStaging.maxNbNodesExchanged);
        if(nbNodesToLoad == 0){return;}
        // println("\n\nNb nodes to load: {}\n\n\n", nbNodesToLoad);

        // Get the ids of the nodes to load
        CURuntime::assertCudaSuccess(cuMemcpyDtoH(
            exchangedIds,
            (CUdeviceptr)hostStaging.exchangedAABBIndices,
            nbNodesToLoad * sizeof(CIdAABB)
        ));

        // Load from CPU cache
        CIdAABB* ids = static_cast<CIdAABB*>(exchangedIds);
        // Deserialise in parallel
        loadingToDeserialise = {};
        for(uint32_t i=0; i < nbNodesToLoad; i++){
            const CIdAABB& id = ids[i];
            hostCacheAdd(id);
            currentlyInUpdatesCache.insert(id);

            // TODO: to remove
            // (write-back host cache: a node may only be in host RAM, never written to disk yet)
            if(!storedNodes.contains(id) && !updateNodes.contains(id)){println("node {} is neither stored nor in host RAM; why is it here ??", id);}

            if(!updateNodes.contains(id)){
                // Set up from its metadata, nothing read: the device needs neither its stored points
                // (it only receives new points) nor anything else but its voxels
                std::shared_ptr<HostStorageNode> new_node = std::make_shared<HostStorageNode>(HostStorageNodeOwner::Update);
                OctreeNodeSerializable::attach(new_node.get(), id);
                updateNodes[id] = new_node;
            }
            // Its voxels rebuild its occupancy grid on the device: the ones only on disk are read
            // back (once: they stay in host RAM while the node is cached)
            if(updateNodes[id]->voxels_valid_from > 0){
                loadingToDeserialise.push_back(id);
            }
        }
        hasStartedLoading = true;

        if(!loadingToDeserialise.empty()){
            isDoneDeserializingForLoading = false;

            // In parallel: one node per thread at a time (the nodes are resolved here, on the main
            // thread which owns `updateNodes'; each node is only written by its own thread)
            std::vector<std::pair<CIdAABB, HostStorageNode*>> jobs = {};
            jobs.reserve(loadingToDeserialise.size());
            for(const CIdAABB& id : loadingToDeserialise){ jobs.push_back({id, updateNodes[id].get()}); }
            const uint32_t nb_threads = nbDiskIoThreads();
            std::thread deserialize_thread([jobs = std::move(jobs), nb_threads]() {
                ioParallelFor(static_cast<uint32_t>(jobs.size()), nb_threads, [&](uint32_t k){
                    OctreeNodeSerializable::readMissingVoxels(jobs[k].second, "From simlod load");
                });
                isDoneDeserializingForLoading = true;
            });
            deserialize_thread.detach();
            // Skip sending to device this frame; the next frame will pick it up
            return;
        }
    }
    hasStartedLoading = false;

    // The voxels read back are complete (the deserialisation thread is done): the voxel windows of
    // these nodes now start at 0 (main thread: the visibility update reads `*_valid_from' here too)
    for(const CIdAABB& id : loadingToDeserialise){
        updateNodes[id]->voxels_valid_from = 0;
    }

    // Send the nodes back to the device
    std::vector<CUdeviceptr> srcs_host = {
        (CUdeviceptr)exchangedChildrenIds,
        (CUdeviceptr)exchangedPointsCounters,
        (CUdeviceptr)exchangedVoxelsCounters
    };
    std::vector<CUdeviceptr> dsts_device = {
        (CUdeviceptr)hostStaging.exchangedChildrenIds,
        (CUdeviceptr)hostStaging.exchangedPointsCounters,
        (CUdeviceptr)hostStaging.exchangedVoxelsCounters
    };
    std::vector<uint64_t> sizes = {
        nbNodesToLoad * sizeof(uint32_t),
        nbNodesToLoad * sizeof(uint32_t),
        nbNodesToLoad * sizeof(uint32_t)
    };
    CIdAABB* ids = static_cast<CIdAABB*>(exchangedIds);

    for(uint32_t i = 0; i<nbNodesToLoad; i++){
        HostStorageNode* cur_node = updateNodes[ids[i]].get();
        static_cast<uint32_t*>(exchangedChildrenIds)[i] = cur_node->node.children_ids;
        static_cast<uint32_t*>(exchangedPointsCounters)[i] = cur_node->node.points_counter;
        static_cast<uint32_t*>(exchangedVoxelsCounters)[i] = cur_node->node.voxels_counter;

        // Send the voxels: their cells rebuild the occupancy grid of the node (`kernel_fill_new_grids')
        // (all of them are in host RAM: read back above if needed)
        if(cur_node->voxels_valid_from != 0){
            println("FATAL: simlodLoad, node {} lacks its first {} voxels in host RAM", ids[i], cur_node->voxels_valid_from);
            std::abort();
        }
        if(cur_node->node.voxels_counter > 0){
            srcs_host.push_back((CUdeviceptr)cur_node->voxels);
            dsts_device.push_back(exchangedLoadedVoxelsPointers[i]);
            uint32_t nb_voxels = min(cur_node->node.voxels_counter, MAX_NB_VOXELS);
            if(nb_voxels != cur_node->node.voxels_counter){
                println("WARN: Host side, simlodLoad too many voxels to send; some will be skipped\n");
            }
            sizes.push_back(uint64_t(nb_voxels) * sizeof(CVoxel));
        }
    }

    uint64_t nb_copies = sizes.size();
    CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
        dsts_device.data(), srcs_host.data(), sizes.data(), nb_copies,
        batchLoadingAttributes.data(),
        batchLoadingAttributesIndices.data(),
        batchLoadingAttributes.size(),
        stream
    ));
    CURuntime::assertCudaSuccess(cuEventRecord(eventLoadingComplete, stream));
    cudaStreamWaitEvent(0, eventLoadingComplete);

    OptionalLaunchSettings launch_settings = {
        .gridsize = OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE,
        // .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        .blocksize = 256
    };
    prog->launch("kernel_simlod_load_part_2_rebuilding_nodes", {}, launch_settings);
    octreeUpdateFillNewGrids(editor, context);
    prog->launch("kernel_simlod_load_part_3_rebuilding_children", {}, launch_settings);
}














void GpuVersion::octreeUpdateSimLODCountSplit(CuRast* editor, CUcontext* context){
    bool is_first_iteration = (*(bool*)isDoneIterating == true);
    *(bool*)isDoneIterating = false;
    COPY_TO_GPU(isDoneIterating, isDoneIterating, bool);

    // OptionalLaunchSettings launch_settings = {
    //     .gridsize = 0, // Not used with launchCoopertative
    //     // .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    //     .blocksize = 256
    // };
    // prog->launchCooperative("kernel_simlod_count_split", {}, launch_settings);

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };
    OptionalLaunchSettings single_launch = {
        .gridsize  = 1,
        .blocksize = 1
    };

    for(uint32_t i=0; i<OocSimLodSettings::MAX_NB_COUNT_SPLIT_ITERATION; i++){
        prog->launch("kernel_simlod_count_split_part_1_count", {&i, &is_first_iteration}, launch_settings);
        prog->launch("kernel_simlod_count_split_part_1_5_prefix_sum_1", {}, launch_settings);
        prog->launch("kernel_simlod_count_split_part_1_5_prefix_sum_2", {}, single_launch);
        prog->launch("kernel_simlod_count_split_part_2_split", {}, launch_settings);
        prog->launch("kernel_simlod_count_split_part_3_chunks_delete", {}, launch_settings);
        prog->launch("kernel_simlod_count_split_part_4_reset", {}, single_launch);
        COPY_FROM_GPU(isDoneIterating, isDoneIterating, bool);
        if(*(bool*)isDoneIterating){break;}
    }

}














void GpuVersion::octreeUpdateSimLODVoxelSampling(CuRast* editor, CUcontext* context){
    octreeUpdateFillNewGrids(editor, context);
    COPY_TO_GPU(nbGridsToInit, &RESET, uint32_t);

    if(!*(bool*)isDoneIterating){return;}

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };
    prog->launch("kernel_simlod_voxel_sampling", {}, launch_settings);
}












void GpuVersion::octreeUpdateSimLODInsertion(CuRast* editor, CUcontext* context){
    // OptionalLaunchSettings launch_settings = {
    //     .gridsize  = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE,
    //     .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    // };

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };

    prog->launch("kernel_simlod_insertion_part_1_1_chunks_allocations_plan", {}, launch_settings);
    prog->launch("kernel_simlod_insertion_part_1_2_chunks_allocations_alloc", {}, launch_settings);
    prog->launch("kernel_simlod_insertion_part_1_3_chunks_allocations_link", {}, launch_settings);
    prog->launch("kernel_simlod_insertion_part_2_filling", {}, launch_settings);
}















void GpuVersion::octreeUpdateSimLOD(CuRast* editor, CUcontext* context){
    if(*(bool*)isDoneIterating){
        octreeUpdateSimLODLoad(editor, context);
        // if(!isDoneDeserializingForLoading){return;}
        // The loaded nodes are only on the device once parts 2/3 are launched, which is
        // when `hasStartedLoading' goes back to false. `isDoneDeserializingForLoading'
        // only says the worker thread is done, and it can be done before we return here
        if(hasStartedLoading){return;}
    }

    if(*(bool*)isDoneLoading){
        octreeUpdateSimLODCountSplit(editor, context);
    }

    if(*(bool*)isDoneLoading){
        octreeUpdateSimLODVoxelSampling(editor, context);
    }

    if(*(bool*)isDoneLoading && *(bool*)isDoneIterating){
        octreeUpdateSimLODInsertion(editor, context);
    }
}















void GpuVersion::octreeUpdateCacheUpdate(CuRast* editor, CUcontext* context){
    if(!hasStartedStoring && !hasStartedSynchronisingEventInStoreNodes){
        COPY_TO_GPU(nbNodesExchanged, &RESET, uint32_t);
        uint32_t block_size = 256;
        uint32_t grid_size =
            (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
            / block_size
        ;
        OptionalLaunchSettings launch_settings = {
            .gridsize  = grid_size,
            .blocksize = block_size
        };
        OptionalLaunchSettings single_launch = {
            .gridsize  = 1,
            .blocksize = 1
        };
        if(*(bool*)isDoneStoring){
            prog->launch("kernel_update_updates_cache_part_1_counting", {}, launch_settings);
            prog->launch("kernel_update_updates_cache_part_2_sorting", {}, launch_settings);
            prog->launch("kernel_update_updates_cache_part_3_prefix_sum", {}, single_launch);
        }
        *(bool*)isDoneStoring = true;
        COPY_TO_GPU(isDoneStoring, isDoneStoring, bool);

        // The occupancy bricks lost by installation races go back to their pool first (alone: the
        // eviction below pushes bricks too, nothing pops them until the next update)
        prog->launch("kernel_occupancy_flush_returned", {}, OptionalLaunchSettings{.gridsize = 1, .blocksize = 256});
        prog->launch("kernel_prepare_store_part_0_check_stored", {}, launch_settings);
        prog->launch("kernel_prepare_store_part_1_filling_buffers", {}, launch_settings);
        prog->launch("kernel_prepare_store_part_2_resetting_children", {}, launch_settings);

        prog->launch("kernel_prepare_store_part_3_pack_nodes", {}, single_launch);
        launch_settings = {
            .gridsize = 0,
            // .blocksize = OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            .blocksize = 256,
        };
        prog->launchCooperative("kernel_prepare_store_part_4_updating_levels", {}, launch_settings);
        COPY_FROM_GPU(isDoneStoring, isDoneStoring, bool);

        COPY_FROM_GPU(nbNodesExchanged, nbExchangedNodes, uint32_t);
        nbNodesToStore = min(*(uint32_t*)(nbExchangedNodes), hostStaging.maxNbNodesExchanged);
        if(nbNodesToStore == 0){return;}

        // New eviction generation: `kernel_prepare_store_part_3_pack_nodes' has just recorded its
        // slots (same condition: at least one node evicted); the device draws them until the
        // published host rendering buffers show them
        evictionGenerationHost++;
        COPY_TO_GPU(evictionGeneration, &evictionGenerationHost, uint32_t);
        // Did this pass fit in the retained copies? If not, the next pass waits for its coverage
        {
            uint32_t overflow_generation = 0;
            COPY_FROM_GPU(retainOverflowGeneration, &overflow_generation, uint32_t);
            hasLastPassOverflowedRetain = (overflow_generation >= evictionGenerationHost);
        }
        // println("\n\nNb nodes to store: {}\n\n\n", nbNodesToStore);
    }

    storeNodes(nbNodesToStore);
}


void GpuVersion::storeNodes(uint32_t nb_nodes_to_store){
    if(!hasStartedStoring){
        if(!hasStartedSynchronisingEventInStoreNodes){
            std::vector<CUdeviceptr> srcs_device = {
                (CUdeviceptr)hostStaging.exchangedAABBIndices,
                (CUdeviceptr)hostStaging.exchangedPointsCounters,
                (CUdeviceptr)hostStaging.exchangedVoxelsCounters,
                (CUdeviceptr)hostStaging.exchangedAABBParentsIndices,
                (CUdeviceptr)hostStaging.exchangedChildrenIds,
                (CUdeviceptr)hostStaging.exchangedAABBs
            };
            std::vector<CUdeviceptr> dsts_host = {
                (CUdeviceptr)exchangedIds,
                (CUdeviceptr)exchangedPointsCounters,
                (CUdeviceptr)exchangedVoxelsCounters,
                (CUdeviceptr)exchangedParentsIds,
                (CUdeviceptr)exchangedChildrenIds,
                (CUdeviceptr)exchangedAABBs
            };
            std::vector<uint64_t> sizes = {
                nb_nodes_to_store * sizeof(CIdAABB),
                nb_nodes_to_store * sizeof(uint32_t),
                nb_nodes_to_store * sizeof(uint32_t),
                nb_nodes_to_store * sizeof(CIdAABB),
                nb_nodes_to_store * sizeof(uint32_t),
                nb_nodes_to_store * sizeof(CAABB)
            };

            // Wait for the node properties
            uint64_t nb_copies = sizes.size();
            CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
                dsts_host.data(), srcs_device.data(), sizes.data(), nb_copies,
                batchStoringAttributes.data(),
                batchStoringAttributesIndices.data(),
                batchStoringAttributes.size(),
                stream
            ));
            CURuntime::assertCudaSuccess(cuEventRecord(eventStoringComplete, stream));

            hasStartedSynchronisingEventInStoreNodes = true;
        }
        switch(cuEventQuery(eventStoringComplete)){
            case CUDA_SUCCESS:
                isDoneSynchronisingEventInStoreNodes = true;
                break;
            case CUDA_ERROR_NOT_READY:
                isDoneSynchronisingEventInStoreNodes = false;
                return;
            default:
                println("ERROR: store nodes failed to query event");
                throw(EXIT_FAILURE);
        }
        hasStartedSynchronisingEventInStoreNodes = false;

        CIdAABB* ids = static_cast<CIdAABB*>(exchangedIds);

        // Nothing is read: a node not in host RAM is set up from its metadata (`attach'), with an
        // empty RAM window the device data is appended to below. Its stored points and voxels stay
        // on disk: the octree update never needs them back, the visibility update reads them there
        storingToDeserialise = {};
        for(uint32_t i=0; i < nb_nodes_to_store; i++){
            const CIdAABB& id = ids[i];
            hostCacheAdd(id);
            currentlyInUpdatesCache.erase(id);
            // New, or about to receive the data of the device: checked by the next `updateHostCache'
            hostCacheDirtyIds.insert(id);

            if(!updateNodes.contains(id)){
                // Not in host RAM: either never stored, or entirely on disk (a node that left the
                // host cache is only taken out of `updateNodes' once written, see
                // `finishHostCacheWrite')
                std::shared_ptr<HostStorageNode> new_node = std::make_shared<HostStorageNode>(HostStorageNodeOwner::Update);
                OctreeNodeSerializable::attach(new_node.get(), id);
                updateNodes[id] = new_node;
            }
            // Receives the device->host copies below
            hostNodesNotReadable.insert(id);
        }

        hasStartedStoring = true;
    }
    hasStartedStoring = false;

    std::vector<CUdeviceptr> srcs_device = {};
    std::vector<CUdeviceptr> dsts_host = {};
    std::vector<uint64_t> sizes = {};
    CIdAABB* ids = static_cast<CIdAABB*>(exchangedIds);
    uint32_t* nbs_points = static_cast<uint32_t*>(exchangedPointsCounters);
    uint32_t* nbs_voxels = static_cast<uint32_t*>(exchangedVoxelsCounters);
    uint32_t* children_ids = static_cast<uint32_t*>(exchangedChildrenIds);
    CIdAABB* parents_ids = static_cast<CIdAABB*>(exchangedParentsIds);
    CAABB* aabbs = static_cast<CAABB*>(exchangedAABBs);

    for(uint32_t i=0; i < nb_nodes_to_store; i++){
        const CIdAABB& id = ids[i];

        // Update node properties
        HostStorageNode* cur_node = updateNodes[id].get();
        cur_node->node.children_ids = children_ids[i];

        // Update the CPU version of the relationship map
        parentsMap[id] = parents_ids[i];
        aabbsMap[id] = aabbs[i];
        currentlyInUpdatesCache.erase(id);
        hostCacheAdd(id);
        hostCacheDirtyIds.insert(id);   // its counters change below
        // Its counters run ahead of the device->host copies below: the visibility update keeps
        // reading its former prefix (`readable_*') until they are complete
        hostNodesNotReadable.insert(id);

        // Prepare to load points
        if(nbs_points[i] > 0){
            uint32_t old_counter = cur_node->node.points_counter;
            // The host buffers hold MAX_POINTS_PER_LEAF points: a larger copy would write past them
            if(uint64_t(old_counter) + nbs_points[i] > OocSimLodSettings::MAX_POINTS_PER_LEAF){
                println("FATAL: storeNodes, node {} would hold {} points, its host buffer holds {}",
                    id, uint64_t(old_counter) + nbs_points[i], OocSimLodSettings::MAX_POINTS_PER_LEAF
                );
                std::abort();
            }
            cur_node->node.points_counter += nbs_points[i];
            srcs_device.push_back(exchangedPointsPointers[i]);
            dsts_host.push_back((CUdeviceptr)(cur_node->points + old_counter));
            sizes.push_back(uint64_t(nbs_points[i]) * sizeof(CPackedPoint));   // packed by the device
        }

        // Prepare to load voxels (their cells are the occupancy grid of the node)
        if(nbs_voxels[i] > 0){
            uint32_t old_counter = cur_node->node.voxels_counter;
            uint32_t new_counter = old_counter + nbs_voxels[i];
            cur_node->node.voxels_counter = min(OocSimLodSettings::MAX_POINTS_PER_LEAF, new_counter);
            if(new_counter > OocSimLodSettings::MAX_POINTS_PER_LEAF){
                // These voxels (and so their occupancy cells) are dropped: the device has flagged the
                // node (`CFlagHasIncompleteVoxels') and draws its children instead. Printed once.
                static bool has_warned = false;
                if(!has_warned){
                    println("INFO: node {} has {} voxels but at most {} are stored per node; its children will be drawn instead of its voxels (further cases not reported)",
                        id, new_counter, OocSimLodSettings::MAX_POINTS_PER_LEAF
                    );
                    has_warned = true;
                }
            }
            uint32_t nb_voxels_to_load = cur_node->node.voxels_counter - old_counter;

            if(nb_voxels_to_load > 0){
                srcs_device.push_back(exchangedVoxelsPointers[i]);
                dsts_host.push_back((CUdeviceptr)(cur_node->voxels + old_counter));
                sizes.push_back(uint64_t(nb_voxels_to_load) * sizeof(CVoxel));
            }
        }
    }

    // Load the remaining data
    uint64_t nb_copies = sizes.size();
    if(nb_copies > 0){
        CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
            dsts_host.data(), srcs_device.data(), sizes.data(), nb_copies,
            batchStoringAttributes.data(),
            batchStoringAttributesIndices.data(),
            batchStoringAttributes.size(),
            stream
        ));
        CURuntime::assertCudaSuccess(cuEventRecord(eventStoringComplete, stream));
    }

    // The data of the last eviction generation is on its way to host RAM (complete once
    // `eventStoringComplete' is reached): record what each of its nodes must show in the host
    // rendering buffers before the device can stop drawing it (counts capped like the host reads)
    PendingEviction pending = {};
    pending.generation = evictionGenerationHost;
    lastEvictedNodes.clear();
    lastEvictedNodes.reserve(nb_nodes_to_store);
    for(uint32_t i = 0; i < nb_nodes_to_store; i++){
        const HostStorageNode* node = updateNodes[ids[i]].get();
        EvictedNodeRecord record = {};
        record.id = ids[i];
        record.nb_points = std::min(node->node.points_counter, OocSimLodSettings::MAX_POINTS_PER_LEAF);
        record.nb_voxels = std::min(node->node.voxels_counter, OocSimLodSettings::MAX_POINTS_PER_LEAF);
        lastEvictedNodes.push_back(record);
    }
    pending.records = lastEvictedNodes;
    pendingEvictions.push_back(std::move(pending));
    evictionGenerationStored = evictionGenerationHost;
}









float getScreenSpaceSize(const CAABB& aabb){
    const mat4 view = VKRenderer::view.view;
    const mat4 proj = VKRenderer::view.proj;
    const float fwidth = VKRenderer::width;
    const float fheight = VKRenderer::height;

    // compute node boundaries in screen space
    vec4 p000 = {aabb.mins.x, aabb.mins.y, aabb.mins.z, 1.0f};
    vec4 p001 = {aabb.mins.x, aabb.mins.y, aabb.maxs.z, 1.0f};
    vec4 p010 = {aabb.mins.x, aabb.maxs.y, aabb.mins.z, 1.0f};
    vec4 p011 = {aabb.mins.x, aabb.maxs.y, aabb.maxs.z, 1.0f};
    vec4 p100 = {aabb.maxs.x, aabb.mins.y, aabb.mins.z, 1.0f};
    vec4 p101 = {aabb.maxs.x, aabb.mins.y, aabb.maxs.z, 1.0f};
    vec4 p110 = {aabb.maxs.x, aabb.maxs.y, aabb.mins.z, 1.0f};
    vec4 p111 = {aabb.maxs.x, aabb.maxs.y, aabb.maxs.z, 1.0f};

    mat4 transform = proj * view;
    vec4 ndc000 = transform * p000;
    vec4 ndc001 = transform * p001;
    vec4 ndc010 = transform * p010;
    vec4 ndc011 = transform * p011;
    vec4 ndc100 = transform * p100;
    vec4 ndc101 = transform * p101;
    vec4 ndc110 = transform * p110;
    vec4 ndc111 = transform * p111;

    vec4 s000 = ((ndc000 / ndc000.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s001 = ((ndc001 / ndc001.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s010 = ((ndc010 / ndc010.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s011 = ((ndc011 / ndc011.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s100 = ((ndc100 / ndc100.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s101 = ((ndc101 / ndc101.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s110 = ((ndc110 / ndc110.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};
    vec4 s111 = ((ndc111 / ndc111.w) * 0.5f + 0.5f) * vec4{fwidth, fheight, 1.0f, 1.0f};

    auto min8 = [](float f0, float f1, float f2, float f3, 
        float f4, float f5, float f6, float f7
    ){
		float m0 = min(f0, f1);
		float m1 = min(f2, f3);
		float m2 = min(f4, f5);
		float m3 = min(f6, f7);
		float n0 = min(m0, m1);
		float n1 = min(m2, m3);
		return min(n0, n1);
	};

	auto max8 = [](float f0, float f1, float f2, float f3, 
        float f4, float f5, float f6, float f7
    ){
		float m0 = max(f0, f1);
		float m1 = max(f2, f3);
		float m2 = max(f4, f5);
		float m3 = max(f6, f7);
		float n0 = max(m0, m1);
		float n1 = max(m2, m3);
		return max(n0, n1);
	};

    float smin_x = min8(s000.x, s001.x, s010.x, s011.x, s100.x, s101.x, s110.x, s111.x);
    float smin_y = min8(s000.y, s001.y, s010.y, s011.y, s100.y, s101.y, s110.y, s111.y);
    float smax_x = max8(s000.x, s001.x, s010.x, s011.x, s100.x, s101.x, s110.x, s111.x);
    float smax_y = max8(s000.y, s001.y, s010.y, s011.y, s100.y, s101.y, s110.y, s111.y);

    float dx = smax_x - smin_x;
    float dy = smax_y - smin_y;

    return dx*dy;
}



namespace {

/// Max-min fair-share quotas (water filling)
/// Every node gets min(count, fair share), where the fair share is at least floor(budget / n):
/// a minimum of elements of every node is kept even when everything does not fit.
/// The rounding leftover is handed out to the truncated nodes; the sum never exceeds the budget.
std::vector<uint32_t> visWaterFillQuotas(const std::vector<uint32_t>& counts, uint32_t budget){
    const uint32_t n = static_cast<uint32_t>(counts.size());
    std::vector<uint32_t> quota(n, 0);
    if(n == 0 || budget == 0){ return quota; }

    std::vector<uint32_t> order(n);
    for(uint32_t i = 0; i < n; i++){ order[i] = i; }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b){
        return counts[a] < counts[b];
    });

    uint32_t remaining = budget;
    uint32_t remaining_nodes = n;
    for(uint32_t idx : order){
        const uint32_t fair_share = remaining / remaining_nodes;
        quota[idx] = std::min(counts[idx], fair_share);
        remaining -= quota[idx];
        remaining_nodes--;
    }

    // Hand out the rounding leftover (at most one extra element per truncated node)
    for(uint32_t i = n; i > 0 && remaining > 0; i--){
        const uint32_t idx = order[i - 1];
        if(quota[idx] < counts[idx]){
            quota[idx]++;
            remaining--;
        }
    }
    return quota;
}

/// `OocSimLodSettings::VIS_MIN_SHARE_FRACTION': fraction of the budget shared equally between every
/// visible node (guaranteed minimum per node). The rest goes to the nodes according to their distance
/// to the camera (see `VIS_DISTANCE_EXPONENT')
///
/// `OocSimLodSettings::VIS_DISTANCE_EXPONENT': distance weighting of the water filling:
/// weight = (d_closest / d_node)^VIS_DISTANCE_EXPONENT
/// d_node is the distance from the camera to the CENTER of the node, d_closest the smallest one
/// among the selected nodes (so the weights are in (0, 1] whatever the scene units)
/// The weight strictly decreases with the distance: among the nodes that do not get all their
/// points, a closer node always gets more points than a farther one
/// 1 = a node twice as far gets half the points, 2 = a quarter, ...
///
/// `OocSimLodSettings::VIS_DISTANCE_FLOOR_FRACTION': the distance is floored to this fraction of the
/// node diagonal (the camera can be at the center)

/// Device priorities <= this mark the entries of the secondary budgets (see part 3 in render.cu):
/// points of a large node (-(1 + screen area)) and side voxels of the out-of-view fallback
/// (-(1 + distance)); the entries of the cut nodes have a priority >= 0
constexpr float VIS_SECONDARY_PRIORITY_THRESHOLD = -0.5f;

/// Number of elements a node with `nb_elements' elements is expected to keep with `child_mask'
/// (the voxels are not counted per octant before reading them: an even spread is assumed; the
/// workers never write more than their quota, and fewer leave a gap that `append_segments' skips)
uint32_t visMaskedCountEstimate(uint32_t nb_elements, uint8_t child_mask){
    if(child_mask == 0){ return nb_elements; }
    const uint32_t nb_octants = static_cast<uint32_t>(__builtin_popcount(child_mask));
    return static_cast<uint32_t>((uint64_t(nb_elements) * nb_octants + 7u) / 8u);
}

/// Keep, in place, the first `nb_elements' voxels of `data' lying in the octants of `child_mask'
/// (same octant rule as the device, `CVoxel::getOctant'); returns how many are kept
uint32_t visKeepOctants(CVoxel* data, uint32_t nb_elements, uint8_t child_mask){
    if(child_mask == 0){ return nb_elements; }
    uint32_t kept = 0;
    for(uint32_t i = 0; i < nb_elements; i++){
        const uint32_t octant = static_cast<uint32_t>(data[i].getOctant());
        if(child_mask & (1u << octant)){
            if(kept != i){ data[kept] = data[i]; }
            kept++;
        }
    }
    return kept;
}

/// Floored distance from `position' to the center of `aabb'; negative if it can't be computed
double visNodeCenterDistance(const glm::vec3& position, const CAABB& aabb){
    if(!(aabb.mins.x <= aabb.maxs.x && aabb.mins.y <= aabb.maxs.y && aabb.mins.z <= aabb.maxs.z)){
        return -1.0;   // never filled
    }
    const double cx = 0.5 * (double(aabb.mins.x) + double(aabb.maxs.x));
    const double cy = 0.5 * (double(aabb.mins.y) + double(aabb.maxs.y));
    const double cz = 0.5 * (double(aabb.mins.z) + double(aabb.maxs.z));
    const double dx = double(position.x) - cx;
    const double dy = double(position.y) - cy;
    const double dz = double(position.z) - cz;
    const double sx = double(aabb.maxs.x) - double(aabb.mins.x);
    const double sy = double(aabb.maxs.y) - double(aabb.mins.y);
    const double sz = double(aabb.maxs.z) - double(aabb.mins.z);
    const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    const double diagonal = std::sqrt(sx * sx + sy * sy + sz * sz);
    const double floored = std::max(distance, OocSimLodSettings::VIS_DISTANCE_FLOOR_FRACTION * diagonal);
    return (std::isfinite(floored) && floored > 0.0) ? floored : -1.0;
}

/// Water-filling weights of the given nodes from their center distance to the camera
/// A node whose distance can't be computed (should not happen) is treated as the farthest one
std::vector<float> visDistanceWeights(const std::vector<CAABB>& aabbs, const glm::vec3& camera_pos){
    const uint32_t n = static_cast<uint32_t>(aabbs.size());
    std::vector<double> distances(n, -1.0);
    double closest = std::numeric_limits<double>::infinity();
    double farthest = 0.0;
    for(uint32_t i = 0; i < n; i++){
        distances[i] = visNodeCenterDistance(camera_pos, aabbs[i]);
        if(distances[i] > 0.0){
            closest = std::min(closest, distances[i]);
            farthest = std::max(farthest, distances[i]);
        }
    }

    std::vector<float> weights(n, 1.0f);
    if(!std::isfinite(closest)){ return weights; }   // no distance known: equal weights
    for(uint32_t i = 0; i < n; i++){
        const double d = (distances[i] > 0.0) ? distances[i] : farthest;
        weights[i] = static_cast<float>(std::pow(closest / d, OocSimLodSettings::VIS_DISTANCE_EXPONENT));
    }
    return weights;
}

/// Weighted quotas (the weights are the distance weights, see `visDistanceWeights')
///  1. `VIS_MIN_SHARE_FRACTION' of the budget is water-filled equally: every node keeps at least
///     min(count, floor(VIS_MIN_SHARE_FRACTION * budget / n)) elements
///  2. the rest is water-filled with the weights: every node that is not saturated gets
///     lambda * weight elements (the same lambda for all), and the nodes that need fewer than
///     that get all their elements
///  3. what is left (rounding, nodes with a zero weight) is water-filled equally
/// The quotas never exceed the counts and their sum never exceeds the budget; if everything fits,
/// everything is kept
std::vector<uint32_t> visPriorityQuotas(const std::vector<uint32_t>& counts,
    const std::vector<float>& priorities, uint32_t budget
){
    const uint32_t n = static_cast<uint32_t>(counts.size());
    if(n == 0 || budget == 0){ return std::vector<uint32_t>(n, 0); }

    // 1. Guaranteed minimum
    const uint32_t min_budget = static_cast<uint32_t>(double(budget) * OocSimLodSettings::VIS_MIN_SHARE_FRACTION);
    std::vector<uint32_t> quota = visWaterFillQuotas(counts, min_budget);
    uint64_t used = 0;
    for(uint32_t q : quota){ used += q; }
    uint64_t remaining = uint64_t(budget) - used;   // used <= min_budget <= budget

    // 2. Weighted water filling on what is not taken yet
    std::vector<uint32_t> order = {};
    std::vector<double> weights(n, 0.0);
    order.reserve(n);
    for(uint32_t i = 0; i < n; i++){
        const float p = (i < priorities.size()) ? priorities[i] : 0.0f;
        weights[i] = (std::isfinite(p) && p > 0.0f) ? double(p) : 0.0;
        if(weights[i] > 0.0 && quota[i] < counts[i]){ order.push_back(i); }
    }
    // Ascending residual / weight: the nodes saturating first are served first
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b){
        const double ra = double(counts[a] - quota[a]);
        const double rb = double(counts[b] - quota[b]);
        return ra * weights[b] < rb * weights[a];
    });
    // Suffix sums of the weights (avoids accumulating subtraction errors)
    std::vector<double> weights_left(order.size() + 1, 0.0);
    for(uint32_t k = static_cast<uint32_t>(order.size()); k > 0; k--){
        weights_left[k - 1] = weights_left[k] + weights[order[k - 1]];
    }
    for(uint32_t k = 0; k < order.size() && remaining > 0; k++){
        const uint32_t idx = order[k];
        const uint64_t residual = counts[idx] - quota[idx];
        const double share = double(remaining) * weights[idx] / weights_left[k];
        uint64_t q = (share >= double(residual)) ? residual : static_cast<uint64_t>(std::floor(share));
        q = std::min(q, remaining);
        quota[idx] += static_cast<uint32_t>(q);
        remaining -= q;
    }

    // 3. Leftover shared equally
    if(remaining > 0){
        std::vector<uint32_t> residuals(n);
        for(uint32_t i = 0; i < n; i++){ residuals[i] = counts[i] - quota[i]; }
        std::vector<uint32_t> extra = visWaterFillQuotas(residuals, static_cast<uint32_t>(remaining));
        for(uint32_t i = 0; i < n; i++){ quota[i] += extra[i]; }
    }
    return quota;
}

/// Random draw of the inside-out shuffle for element `index' of a node's file: only depends on
/// the seed (node, file) and the index (splitmix64), so that a prefix rebuilt from the file is
/// identical to the one built incrementally
inline uint64_t visShuffleDraw(uint64_t seed, uint64_t index){
    uint64_t z = seed * 0x9E3779B97F4A7C15ull + index + 0x632BE59BD9B4E5Full;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// Bring `cached' up to date with the first `nb_elements' elements of an append-only points / voxels
/// file, keeping (at least) the first `nb_wanted' elements of the permutation: `cached.data' holds
/// the first min(seen, keep) elements of a uniform random permutation of the first `seen' elements
/// of the file (inside-out Fisher-Yates: for element i, j = draw(i) % (i + 1), a[i] = a[j],
/// a[j] = element i; the positions below `keep' only ever receive new elements, so the ones beyond
/// it are dropped). Only the missing tail is read, unless the kept prefix must grow beyond what was
/// kept (then the file is read again from the start: same draws, same prefix, extended)
/// Returns the number of elements of the file processed (<= nb_elements if the file is shorter)
template <typename TElement>
uint32_t visSyncCachedFile(const std::string& filepath, uint32_t nb_elements, uint32_t nb_wanted,
    GpuVersion::VisRamCachedFile<TElement>& cached, uint64_t seed
){
    // Prefix to keep: about twice what is wanted (hysteresis: kept while it is at most 4 times)
    nb_wanted = std::min(nb_wanted, nb_elements);
    const uint32_t target = std::min(nb_elements, std::max(OocSimLodSettings::VIS_RAM_CACHE_MIN_KEEP,
        std::bit_ceil(std::max(1u, nb_wanted) * 2u)));
    // The files only grow: more elements seen than on disk can't happen; start over if it does
    if(cached.seen > nb_elements){ cached = {}; }
    if(target > cached.keep && cached.seen > cached.keep){
        // A longer prefix than kept: the dropped elements are needed, read again from the start
        cached = {};
    }
    if(target > cached.keep || cached.keep > 4u * target){
        cached.keep = target;
        if(cached.data.size() > cached.keep){
            cached.data.resize(cached.keep);   // a prefix of the prefix: still valid
            cached.data.shrink_to_fit();
        }
    }
    if(cached.seen == nb_elements){ return cached.seen; }

    std::ifstream file(filepath, std::ios::binary);
    if(!file.is_open()){ return cached.seen; }
    file.seekg(static_cast<std::streamoff>(uint64_t(cached.seen) * sizeof(TElement)));
    cached.data.reserve(std::min(nb_elements, cached.keep));

    // Read in blocks (most elements of a large file are dropped: never all of it in memory)
    constexpr uint32_t BLOCK = 65536;
    std::vector<TElement> block(std::min<uint32_t>(BLOCK, nb_elements - cached.seen));
    while(cached.seen < nb_elements){
        const uint32_t nb_to_read = std::min<uint32_t>(static_cast<uint32_t>(block.size()), nb_elements - cached.seen);
        file.read(reinterpret_cast<char*>(block.data()), static_cast<std::streamsize>(uint64_t(nb_to_read) * sizeof(TElement)));
        const uint32_t nb_read = static_cast<uint32_t>(uint64_t(std::max<std::streamsize>(file.gcount(), 0)) / sizeof(TElement));
        for(uint32_t k = 0; k < nb_read; k++){
            const uint64_t i = cached.seen;
            const uint64_t j = visShuffleDraw(seed, i) % (i + 1);
            if(i < cached.keep){
                cached.data.push_back(block[k]);
                if(j != i){ std::swap(cached.data[i], cached.data[j]); }
            } else if(j < cached.keep){
                cached.data[j] = block[k];
            }
            cached.seen++;
        }
        if(nb_read < nb_to_read){break;}   // shorter than expected
    }
    return cached.seen;
}

std::atomic<bool> visHasWarnedShortRead{false};

/// True if every host RAM node (`updateNodes') is complete right now: their counters can be trusted
/// (see `GpuVersion::refreshHostNodesReadableCounts'). Their buffers are written by:
///  - the load / store deserialization threads (they only fill freshly created nodes),
///  - the device->host copies of `storeNodes' (tracked by `eventStoringComplete'); their counters
///    are increased on the main thread BEFORE the copies complete.
/// The serialization thread of `updateHostCache' only reads them (and writes the `*_last_stored'
/// fields, not read by the visibility update); the buffers are only freed on the main thread, once
/// no visibility worker copies a host RAM node (`finishHostCacheWrite').
bool visCanReadUpdateNodes(){
    if(!GpuVersion::isDoneDeserializingForLoading || !GpuVersion::isDoneDeserializingForStoring){ return false; }
    if(GpuVersion::hasStartedSynchronisingEventInStoreNodes){ return false; }
    const CUresult res = cuEventQuery(GpuVersion::eventStoringComplete);
    if(res == CUDA_ERROR_NOT_READY){ return false; }
    CURuntime::assertCudaSuccess(res);
    return true;
}

/// Copy `quota' elements out of the first `nb_elements' of `src' into `dst' WITHOUT modifying `src'
/// (a host RAM node is append-only and may be read by the serialization thread): evenly strided
/// over the insertion order, deterministic, a smaller quota is close to a subset of a larger one
template <typename TElement>
uint32_t visCopyStridedSubset(const TElement* src, uint32_t nb_elements, uint32_t quota, TElement* dst){
    const uint32_t nb_to_copy = std::min(quota, nb_elements);
    if(nb_to_copy == 0){ return 0; }
    if(nb_to_copy == nb_elements){
        std::copy_n(src, nb_elements, dst);
        return nb_elements;
    }
    for(uint32_t j = 0; j < nb_to_copy; j++){
        dst[j] = src[uint32_t((uint64_t(j) * nb_elements) / nb_to_copy)];
    }
    return nb_to_copy;
}

/// Points: the same subset as `visCopyStridedSubset', decoded with the box of their node (the host
/// keeps them packed, the rendering buffers hold world positions)
uint32_t visDecodeStridedSubset(const CPackedPoint* src, uint32_t nb_elements, uint32_t quota,
    const CAABB& node_aabb, CPoint* dst
){
    const uint32_t nb_to_copy = std::min(quota, nb_elements);
    for(uint32_t j = 0; j < nb_to_copy; j++){
        const uint32_t i = (nb_to_copy == nb_elements) ? j : uint32_t((uint64_t(j) * nb_elements) / nb_to_copy);
        dst[j] = src[i].decode(node_aabb);
    }
    return nb_to_copy;
}

/// First pass: copy the RAM part of a task (elements [nb_*_on_disk, nb_*_on_disk + nb_*_in_ram) of
/// its host RAM node) at the start of its slots, WITHOUT modifying the node (it is append-only and
/// may be read by the serialisation thread meanwhile)
/// `scratch' is a per-worker buffer for the out-of-view fallback
void visCopyRamPart(GpuVersion::VisibilityTask& task, std::vector<CVoxel>& scratch){
    const HostStorageNode* src = task.update_node.get();
    task.points_written_ram = 0;
    task.voxels_written_ram = 0;
    if(!src){ return; }

    // Absolute indexing: element i of the node is at `points[i]' (the RAM window starts at or before
    // `nb_points_on_disk', see `resolve_source')
    task.points_written_ram = visDecodeStridedSubset(src->points + task.nb_points_on_disk, task.nb_points_in_ram,
        task.points_quota_ram, task.aabb, GpuVersion::visStagingPoints + task.points_offset
    );
    const CVoxel* ram_voxels = src->voxels + task.nb_voxels_on_disk;
    if(task.voxels_child_mask == 0){
        task.voxels_written_ram = visCopyStridedSubset(ram_voxels, task.nb_voxels_in_ram, task.voxels_quota_ram,
            GpuVersion::visStagingVoxels + task.voxels_offset
        );
    } else if(task.voxels_quota_ram > 0){
        // Out-of-view fallback: only the octants of the children outside the view (filtered into the
        // scratch buffer: the host RAM node is not modified)
        scratch.assign(ram_voxels, ram_voxels + task.nb_voxels_in_ram);
        const uint32_t nb_kept = visKeepOctants(scratch.data(), task.nb_voxels_in_ram, task.voxels_child_mask);
        task.voxels_written_ram = visCopyStridedSubset(scratch.data(), nb_kept, task.voxels_quota_ram,
            GpuVersion::visStagingVoxels + task.voxels_offset
        );
    }
}

/// Second pass: the disk part of a task (its first `nb_*_on_disk' elements): its RAM cache entry is
/// brought up to date with its files (only what they gained since the last visibility update is
/// read), then the rest of its quota is copied right after its RAM part
void visCopyDiskPart(GpuVersion::VisibilityTask& task){
    const uint32_t points_quota_disk = task.points_quota - task.points_quota_ram;
    const uint32_t voxels_quota_disk = task.voxels_quota - task.voxels_quota_ram;
    const bool wants_points = points_quota_disk > 0 && task.nb_points_on_disk > 0;
    const bool wants_voxels = voxels_quota_disk > 0 && task.nb_voxels_on_disk > 0;
    task.points_written = task.points_written_ram;
    task.voxels_written = task.voxels_written_ram;
    if(!wants_points && !wants_voxels){ return; }

    // The cache entry of the node (always set for these tasks; a local copy otherwise)
    GpuVersion::VisRamCacheEntry local_entry = {};
    GpuVersion::VisRamCacheEntry& entry = task.ram_cache_entry ? *task.ram_cache_entry : local_entry;

    const uint64_t seed = uint64_t(task.id) * 2654435761ull;
    uint32_t nb_points_read = 0;
    uint32_t nb_voxels_read = 0;
    {
        // The serialization thread writes these files under the same lock
        std::lock_guard<std::mutex> lock(GpuVersion::storedNodesMtx[task.id]);
        if(wants_points){
            nb_points_read = visSyncCachedFile(getChunkFilePath(task.id, false), task.nb_points_on_disk,
                points_quota_disk, entry.points, seed + 1u);
        }
        if(wants_voxels){
            // Out-of-view fallback: the voxels of some octants only, picked along the permutation:
            // every voxel may be needed
            const uint32_t nb_voxels_wanted = (task.voxels_child_mask == 0) ? voxels_quota_disk : task.nb_voxels_on_disk;
            nb_voxels_read = visSyncCachedFile(getChunkFilePath(task.id, true), task.nb_voxels_on_disk,
                nb_voxels_wanted, entry.voxels, seed + 2u);
        }
    }

    if((wants_points && nb_points_read < task.nb_points_on_disk)
        || (wants_voxels && nb_voxels_read < task.nb_voxels_on_disk)
    ){
        if(!visHasWarnedShortRead.exchange(true)){
            println("WARN: visibility update, node {} has less data on disk than expected (points {}/{}, voxels {}/{})",
                task.id, nb_points_read, task.nb_points_on_disk, nb_voxels_read, task.nb_voxels_on_disk
            );
        }
    }

    // The cached elements are a uniform random permutation: their first `quota' elements are a
    // uniform random subset (stable from one update to the next while the node does not change)
    // Written right after the RAM part: the elements of a task stay contiguous
    if(wants_points){
        // Packed in the cache (as in the file): decoded into the staging buffer
        const uint32_t nb = static_cast<uint32_t>(std::min<uint64_t>(points_quota_disk, entry.points.data.size()));
        CPoint* dst = GpuVersion::visStagingPoints + task.points_offset + task.points_written_ram;
        for(uint32_t i = 0; i < nb; i++){
            dst[i] = entry.points.data[i].decode(task.aabb);
        }
        task.points_written += nb;
    }
    if(wants_voxels){
        CVoxel* dst = GpuVersion::visStagingVoxels + task.voxels_offset + task.voxels_written_ram;
        const uint32_t nb_kept = static_cast<uint32_t>(entry.voxels.data.size());
        if(task.voxels_child_mask == 0){
            const uint32_t nb = std::min(voxels_quota_disk, nb_kept);
            std::copy_n(entry.voxels.data.data(), nb, dst);
            task.voxels_written += nb;
        } else {
            // Out-of-view fallback: only the octants of the children outside the view (the first
            // ones of the permutation lying in them: a uniform random subset of them)
            uint32_t nb = 0;
            for(uint32_t i = 0; i < nb_kept && nb < voxels_quota_disk; i++){
                const CVoxel& voxel = entry.voxels.data[i];
                const uint32_t octant = static_cast<uint32_t>(voxel.getOctant());
                if(task.voxels_child_mask & (1u << octant)){ dst[nb++] = voxel; }
            }
            task.voxels_written += nb;
        }
    }
}

/// Process every task of `GpuVersion::visibilityTasks' with a pool of workers, in two passes:
///  1. the RAM parts (memory copies only: the host cache can free the nodes it dropped as soon as
///     they are done, `visPendingUpdateNodeCopies'),
///  2. the disk parts, written after the RAM part of their task (known once pass 1 is complete)
void visRunTasks(uint32_t max_nb_workers){
    std::vector<GpuVersion::VisibilityTask>& tasks = GpuVersion::visibilityTasks;
    const uint32_t nb_tasks = static_cast<uint32_t>(tasks.size());
    if(nb_tasks == 0){ return; }

    std::vector<uint32_t> ram_tasks = {};
    for(uint32_t i = 0; i < nb_tasks; i++){ if(tasks[i].is_from_update_node){ ram_tasks.push_back(i); } }

    auto run_pass = [&](uint32_t nb_items, auto&& process){
        if(nb_items == 0){ return; }
        const uint32_t nb_workers = std::min(nb_items, std::max(1u, max_nb_workers));
        std::atomic<uint32_t> next = 0;
        auto work = [&](){
            std::vector<CVoxel> scratch = {};
            for(uint32_t k = next.fetch_add(1); k < nb_items; k = next.fetch_add(1)){
                process(k, scratch);
            }
        };
        if(nb_workers == 1){ work(); return; }
        std::vector<std::thread> workers;
        workers.reserve(nb_workers);
        for(uint32_t w = 0; w < nb_workers; w++){ workers.emplace_back(work); }
        for(std::thread& t : workers){ t.join(); }
    };

    // 1. RAM parts
    run_pass(static_cast<uint32_t>(ram_tasks.size()), [&](uint32_t k, std::vector<CVoxel>& scratch){
        GpuVersion::VisibilityTask& task = tasks[ram_tasks[k]];
        visCopyRamPart(task, scratch);
        task.update_node.reset();
        GpuVersion::visPendingUpdateNodeCopies.fetch_sub(1);
    });

    // 2. Disk parts (every task: it also sets the totals written)
    run_pass(nb_tasks, [&](uint32_t k, std::vector<CVoxel>&){
        visCopyDiskPart(tasks[k]);
    });
}

} // namespace



void GpuVersion::refreshHostNodesReadableCounts(){
    if(hostNodesNotReadable.empty()){return;}
    // Some node may be filled right now (deserialisation, device->host copy): its counters can't be
    // trusted yet. The readable counts stay where they are (a complete prefix) until the next call
    if(!visCanReadUpdateNodes()){return;}
    for(const CIdAABB id : hostNodesNotReadable){
        auto it = updateNodes.find(id);
        if(it == updateNodes.end() || !it->second){continue;}   // left host RAM since
        HostStorageNode& node = *it->second;
        node.readable_points = node.node.points_counter;
        node.readable_voxels = node.node.voxels_counter;
    }
    hostNodesNotReadable.clear();
}



/// Find the visible nodes (single pass, no node limit) and build the streaming tasks:
/// which nodes, how many points / voxels each one may write, and where in the staging buffers
GpuVersion::RenderingBudgets GpuVersion::clampedRenderingBudgets(){
    RenderingBudgets budgets = renderingBudgets;
    budgets.points = std::min(budgets.points, OocSimLodSettings::MAX_NB_RENDERED_POINTS);
    budgets.large_points = std::min(budgets.large_points, OocSimLodSettings::MAX_NB_RENDERED_LARGE_POINTS);
    budgets.voxels = std::min(budgets.voxels, OocSimLodSettings::MAX_NB_RENDERED_VOXELS);
    budgets.side_voxels = std::min(budgets.side_voxels, OocSimLodSettings::MAX_NB_RENDERED_SIDE_VOXELS);
    return budgets;
}

void GpuVersion::visibilityUpdateSort(CuRast* editor, CUcontext* context){
    visibilityTasks.clear();

    uint32_t block_size = 256;
    uint32_t grid_size =
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
        / block_size
    ;
    OptionalLaunchSettings launch_settings = {
        .gridsize  = grid_size,
        .blocksize = block_size
    };
    OptionalLaunchSettings launch_settings_coop = {
        .gridsize  = 0,
        .blocksize = 256
    };

    // Single pass: every node of the cut is kept, the budget is enforced on points / voxels instead
    renderingSettings.min_pixel_span = CuRastSettings::minPixelSpan;
    prog->launch("kernel_get_renderable_nodes_part_1_visibility", {&renderingTarget, &renderingSettings}, launch_settings);
    prog->launch("kernel_get_renderable_nodes_part_2_flagging_large", {&renderingTarget, &renderingSettings}, launch_settings);
    prog->launch("kernel_get_renderable_nodes_part_3_large_nodes", {&renderingTarget, &renderingSettings}, launch_settings);
    prog->launch("kernel_get_renderable_nodes_part_4_small_nodes", {&renderingTarget, &renderingSettings}, launch_settings);
    // Sort by screen space size on device side (also outputs the complete lists)
    prog->launchCooperative("kernel_get_renderable_nodes_part_5_reorder", {&renderingTarget, &renderingSettings}, launch_settings_coop);

    COPY_FROM_GPU(nbNodesExchangedVisPoints, nbNodesExchangedVisPoints, uint32_t);
    COPY_FROM_GPU(nbNodesExchangedVisVoxels, nbNodesExchangedVisVoxels, uint32_t);

    // The device lists (and the host copies) hold at most `maxNbConcurrentNodes' entries
    const uint32_t nb_vis_points = min(*(uint32_t*)nbNodesExchangedVisPoints, hostStaging.maxNbConcurrentNodes);
    const uint32_t nb_vis_voxels = min(*(uint32_t*)nbNodesExchangedVisVoxels, hostStaging.maxNbConcurrentNodes);
    *(uint32_t*)nbNodesExchangedVisPoints = nb_vis_points;
    *(uint32_t*)nbNodesExchangedVisVoxels = nb_vis_voxels;

    std::vector<CUdeviceptr> dsts_host = {};
    std::vector<CUdeviceptr> srcs_device = {};
    std::vector<uint64_t> sizes = {};

    // Ids and their priorities: `kernel_get_renderable_nodes_part_5_reorder' sorts both arrays
    // together, so entry i of the priorities belongs to entry i of the ids
    if(nb_vis_points > 0){
        dsts_host.push_back((CUdeviceptr)exchangedAABBIndicesVisPoints);
        srcs_device.push_back((CUdeviceptr)hostStaging.exchangedAABBIndicesVisPoints);
        sizes.push_back(sizeof(CIdAABB) * nb_vis_points);

        dsts_host.push_back((CUdeviceptr)exchangedPrioritiesVisPoints);
        srcs_device.push_back((CUdeviceptr)hostStaging.exchangedAABBIndicesVisPointsScreenSpaceSize);
        sizes.push_back(sizeof(float) * nb_vis_points);
    }
    if(nb_vis_voxels > 0){
        dsts_host.push_back((CUdeviceptr)exchangedAABBIndicesVisVoxels);
        srcs_device.push_back((CUdeviceptr)hostStaging.exchangedAABBIndicesVisVoxels);
        sizes.push_back(sizeof(CIdAABB) * nb_vis_voxels);

        dsts_host.push_back((CUdeviceptr)exchangedPrioritiesVisVoxels);
        srcs_device.push_back((CUdeviceptr)hostStaging.exchangedAABBIndicesVisVoxelsScreenSpaceSize);
        sizes.push_back(sizeof(float) * nb_vis_voxels);

        dsts_host.push_back((CUdeviceptr)exchangedVisVoxelsChildMasks);
        srcs_device.push_back((CUdeviceptr)hostStaging.exchangedVisVoxelsChildMasks);
        sizes.push_back(sizeof(uint8_t) * nb_vis_voxels);
    }

    // Nothing visible: no copy, but the rest still runs (empty tasks, eviction hand-over below)
    if(!sizes.empty()){
        CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
            dsts_host.data(), srcs_device.data(), sizes.data(), sizes.size(),
            batchStoringAttributes.data(),
            batchStoringAttributesIndices.data(),
            batchStoringAttributes.size(),
            visStream
        ));
        CURuntime::assertCudaSuccess(cuEventRecord(eventVisPreprocess, visStream));
        CURuntime::assertCudaSuccess(cuEventSynchronize(eventVisPreprocess));
    }

    // One task per distinct node; a node can be in both lists (points and voxels)
    // The elements of a node come from two places (the host cache is write-back, and the host RAM
    // copies only hold what is not on disk yet, see `HostStorageNode::*_valid_from'):
    //  - its first elements from its files (the counts published once they are written),
    //  - the following ones from its host RAM window (`updateNodes'): data received from the device
    //    since it entered host RAM, not written to disk yet
    // Every element of a node is always in one of both (a node only leaves host RAM once its window
    // is written and published, see `finishHostCacheWrite'), so what was drawn once stays drawable.
    // No memory is needed for the RAM part: it is copied straight into the staging buffers.
    struct VisSource {
        bool valid = false;                         // some data is available
        std::shared_ptr<const HostStorageNode> update_node = nullptr;   // set if a RAM part exists
        uint32_t disk_points = 0;
        uint32_t disk_voxels = 0;
        uint32_t ram_points = 0;                    // elements [disk_points, disk_points + ram_points)
        uint32_t ram_voxels = 0;
        uint32_t nb_points = 0;                     // disk + RAM
        uint32_t nb_voxels = 0;
    };
    // The host RAM windows are read up to their `readable_*' counts: complete and never written
    // again, whatever the device->host copies / voxel reads in progress do (they write after / before
    // them). A node may only exist in host RAM for a long time: it must stay readable while the
    // octree update does IO
    refreshHostNodesReadableCounts();
    // Deterministic within this call (nothing modifies `updateNodes', the readable counts or the
    // on-disk counters meanwhile: all of them are only written on the main thread), so a node in
    // both lists gets the same source for its points and its voxels
    auto resolve_source = [&](const CIdAABB& id) -> VisSource {
        VisSource source = {};
        auto disk_it = storedNodesVisibilityCounters.find(id);
        if(disk_it != storedNodesVisibilityCounters.end()){
            source.disk_points = std::min(disk_it->second.nb_points, OocSimLodSettings::MAX_POINTS_PER_LEAF);
            source.disk_voxels = std::min(disk_it->second.nb_voxels, OocSimLodSettings::MAX_POINTS_PER_LEAF);
        }

        auto ram_it = updateNodes.find(id);
        if(ram_it != updateNodes.end() && ram_it->second
            && ram_it->second->points && ram_it->second->voxels
        ){
            const std::shared_ptr<const HostStorageNode>& node = ram_it->second;
            const uint32_t readable_points = std::min(node->readable_points, OocSimLodSettings::MAX_POINTS_PER_LEAF);
            const uint32_t readable_voxels = std::min(node->readable_voxels, OocSimLodSettings::MAX_POINTS_PER_LEAF);
            // The RAM window continues the files: it starts at (or, voxels read back, before) the
            // published counts on disk. Anything else would leave a gap: RAM part not used
            if(node->points_valid_from <= source.disk_points && readable_points > source.disk_points){
                source.ram_points = readable_points - source.disk_points;
            }
            if(node->voxels_valid_from <= source.disk_voxels && readable_voxels > source.disk_voxels){
                source.ram_voxels = readable_voxels - source.disk_voxels;
            }
            if(source.ram_points > 0 || source.ram_voxels > 0){
                source.update_node = node;
            }
        }

        source.nb_points = source.disk_points + source.ram_points;
        source.nb_voxels = source.disk_voxels + source.ram_voxels;
        source.valid = (source.nb_points > 0 || source.nb_voxels > 0);
        return source;
    };

    std::unordered_map<CIdAABB, uint32_t> task_index = {};
    task_index.reserve(nb_vis_points + nb_vis_voxels);
    auto get_task = [&](const CIdAABB& id, const VisSource& source) -> VisibilityTask& {
        auto [it, inserted] = task_index.try_emplace(id, static_cast<uint32_t>(visibilityTasks.size()));
        if(inserted){
            VisibilityTask task = {};
            task.id = id;
            task.aabb = aabbsMap[id];   // set by `storeNodes' for every node with host data
            task.update_node = source.update_node;
            visibilityTasks.push_back(task);
        }
        return visibilityTasks[it->second];
    };

    {
        std::lock_guard<std::mutex> lock(storedNodesVisibilityMtx);
        for(uint32_t i = 0; i < nb_vis_voxels; i++){
            const CIdAABB id = ((CIdAABB*)(exchangedAABBIndicesVisVoxels))[i];
            const VisSource source = resolve_source(id);
            if(!source.valid || source.nb_voxels == 0){continue;}
            VisibilityTask& task = get_task(id, source);
            task.nb_voxels_on_disk = source.disk_voxels;
            task.nb_voxels_in_ram = source.ram_voxels;
            task.nb_voxels_total = source.nb_voxels;
            task.voxels_priority = ((float*)(exchangedPrioritiesVisVoxels))[i];
            task.voxels_child_mask = ((uint8_t*)(exchangedVisVoxelsChildMasks))[i];
        }
        for(uint32_t i = 0; i < nb_vis_points; i++){
            const CIdAABB id = ((CIdAABB*)(exchangedAABBIndicesVisPoints))[i];
            const VisSource source = resolve_source(id);
            if(!source.valid || source.nb_points == 0){continue;}
            VisibilityTask& task = get_task(id, source);
            task.nb_points_on_disk = source.disk_points;
            task.nb_points_in_ram = source.ram_points;
            task.nb_points_total = source.nb_points;
            task.points_priority = ((float*)(exchangedPrioritiesVisPoints))[i];
        }
        // The host RAM node is only kept by the tasks really copying a RAM part
        for(VisibilityTask& task : visibilityTasks){
            task.is_from_update_node = task.update_node && (task.nb_points_in_ram > 0 || task.nb_voxels_in_ram > 0);
            if(!task.is_from_update_node){ task.update_node.reset(); }
        }

        // Eviction hand-over: this update shows an evicted batch if every node of it can be read (from
        // host RAM or from disk) with at least the data it had when it reached host RAM. The covered
        // generations are a prefix: once these buffers are published (`updateVisCache'), the device
        // stops drawing them (exchange buffers for the last one, retained copies for the older ones).
        // The others stay drawn by the device (if a node is also drawn by these buffers meanwhile,
        // it is drawn twice with the same points: no visual change)
        // Every generation up to `evictionGenerationStored' is in `pendingEvictions' unless already
        // published as covered
        uint32_t covered_generation = evictionGenerationStored;
        for(const PendingEviction& pending : pendingEvictions){
            if(pending.generation > evictionGenerationStored){break;}
            bool is_covered = true;
            for(const EvictedNodeRecord& record : pending.records){
                if(record.nb_points == 0 && record.nb_voxels == 0){continue;}
                const VisSource source = resolve_source(record.id);
                if(!source.valid || source.nb_points < record.nb_points || source.nb_voxels < record.nb_voxels){
                    is_covered = false;
                    break;
                }
            }
            if(!is_covered){
                covered_generation = pending.generation - 1;
                break;
            }
        }
        visCoveredEvictionGeneration = std::max(covered_generation, publishedCoveredGeneration);
    }

    // Quotas and reserved slots in the staging buffers (the sum of the quotas fits the budget)
    // The device sort (screen space size) selected the nodes; the budget is shared between them
    // according to their distance to the camera: the closer, the more points / voxels
    // (`aabbsMap' is filled by `storeNodes' for every node sent to the host, so for every node on disk;
    // `renderingTarget' is the camera the kernels above used)
    const glm::vec3 camera_pos = renderingTarget.camera_pos;
    // Three separate budgets, each shared by its own entries only (a group never takes from another):
    //  - points of the cut nodes (`MAX_NB_RENDERED_POINTS') and voxels of the cut nodes
    //    (`MAX_NB_RENDERED_VOXELS'): device priority >= 0,
    //  - points of the large nodes (`MAX_NB_RENDERED_LARGE_POINTS'): priority -(1 + screen area),
    //  - side voxels of the out-of-view fallback (`MAX_NB_RENDERED_SIDE_VOXELS'): priority
    //    -(1 + distance).
    // The host buffers hold the sum of the budgets of their kind (see `initConstraints').
    // The offsets follow the task order (consecutive tasks stay contiguous: fewer copies)
    auto assign_quotas = [&](
        uint32_t VisibilityTask::* count_member, float VisibilityTask::* priority_member,
        uint32_t VisibilityTask::* quota_member, uint64_t VisibilityTask::* offset_member,
        bool is_voxels, uint32_t main_budget, uint32_t secondary_budget
    ){
        std::vector<uint32_t> task_ids[2] = {};   // 0: cut nodes, 1: large nodes (points) / side voxels
        std::vector<uint32_t> counts[2] = {};
        std::vector<CAABB> aabbs[2] = {};
        for(uint32_t i = 0; i < visibilityTasks.size(); i++){
            const VisibilityTask& task = visibilityTasks[i];
            if(task.*count_member == 0){continue;}
            const uint32_t count = is_voxels
                ? visMaskedCountEstimate(task.*count_member, task.voxels_child_mask)
                : task.*count_member;
            const uint32_t group = (task.*priority_member > VIS_SECONDARY_PRIORITY_THRESHOLD) ? 0 : 1;
            task_ids[group].push_back(i);
            counts[group].push_back(count);
            aabbs[group].push_back(aabbsMap[task.id]);
        }

        const std::vector<uint32_t> quotas_main = visPriorityQuotas(counts[0],
            visDistanceWeights(aabbs[0], camera_pos), main_budget);
        const std::vector<uint32_t> quotas_secondary = visPriorityQuotas(counts[1],
            visDistanceWeights(aabbs[1], camera_pos), secondary_budget);

        for(uint32_t k = 0; k < task_ids[0].size(); k++){ visibilityTasks[task_ids[0][k]].*quota_member = quotas_main[k]; }
        for(uint32_t k = 0; k < task_ids[1].size(); k++){ visibilityTasks[task_ids[1][k]].*quota_member = quotas_secondary[k]; }

        uint64_t offset = 0;
        for(VisibilityTask& task : visibilityTasks){
            if(task.*count_member == 0){continue;}
            task.*offset_member = offset;
            offset += task.*quota_member;
        }
    };

    // // TODO: temporary
    // auto assign_quotas = [&](
    //     uint32_t VisibilityTask::* count_member, float VisibilityTask::* priority_member,
    //     uint32_t VisibilityTask::* quota_member, uint64_t VisibilityTask::* offset_member,
    //     bool is_voxels, uint32_t budget
    // ){
    //     std::vector<uint32_t> task_ids[2] = {};   // 0: in view, 1: outside the view
    //     std::vector<uint32_t> counts[2] = {};
    //     std::vector<float> weights_in = {};       // screen-space area of the in-view entries
    //     std::vector<CAABB> aabbs_out = {};        // boxes of the out-of-view entries
    //     uint64_t outside_total = 0;
    //     for(uint32_t i = 0; i < visibilityTasks.size(); i++){
    //         const VisibilityTask& task = visibilityTasks[i];
    //         if(task.*count_member == 0){continue;}
    //         const uint32_t count = is_voxels
    //             ? visMaskedCountEstimate(task.*count_member, task.voxels_child_mask)
    //             : task.*count_member;
    //         const float priority = task.*priority_member;
    //         const uint32_t group = (priority > 0.0f) ? 0 : 1;
    //         task_ids[group].push_back(i);
    //         counts[group].push_back(count);
    //         if(group == 0){
    //             weights_in.push_back(priority);
    //         } else {
    //             aabbs_out.push_back(aabbsMap[task.id]);
    //             outside_total += count;
    //         }
    //     }

    //     const uint32_t reserve = static_cast<uint32_t>(std::min<uint64_t>(outside_total,
    //         static_cast<uint64_t>(double(budget) * VIS_OUT_OF_VIEW_BUDGET_FRACTION)));
    //     const std::vector<uint32_t> quotas_in = visPriorityQuotas(counts[0], weights_in, budget - reserve);
    //     uint64_t used = 0;
    //     for(uint32_t q : quotas_in){ used += q; }
    //     const std::vector<uint32_t> quotas_out = visPriorityQuotas(counts[1],
    //         visDistanceWeights(aabbs_out, camera_pos), static_cast<uint32_t>(uint64_t(budget) - used));

    //     for(uint32_t k = 0; k < task_ids[0].size(); k++){ visibilityTasks[task_ids[0][k]].*quota_member = quotas_in[k]; }
    //     for(uint32_t k = 0; k < task_ids[1].size(); k++){ visibilityTasks[task_ids[1][k]].*quota_member = quotas_out[k]; }

    //     uint64_t offset = 0;
    //     for(VisibilityTask& task : visibilityTasks){
    //         if(task.*count_member == 0){continue;}
    //         task.*offset_member = offset;
    //         offset += task.*quota_member;
    //     }
    // };


    // The budgets in use (toolbar sliders), never above the capacities of the staging buffers: the
    // offsets of the quotas stay within `maxNbRendered*' whatever the sliders say
    const RenderingBudgets budgets = clampedRenderingBudgets();
    assign_quotas(&VisibilityTask::nb_points_total, &VisibilityTask::points_priority,
        &VisibilityTask::points_quota, &VisibilityTask::points_offset, false,
        budgets.points, budgets.large_points);
    assign_quotas(&VisibilityTask::nb_voxels_total, &VisibilityTask::voxels_priority,
        &VisibilityTask::voxels_quota, &VisibilityTask::voxels_offset, true,
        budgets.voxels, budgets.side_voxels);

    // Share the quota of every task between its RAM part and its disk part, in proportion of their
    // sizes (the RAM part never gets more than it holds, the disk part gets the rest)
    auto split_quota = [](uint32_t quota, uint32_t nb_on_disk, uint32_t nb_in_ram) -> uint32_t {
        const uint64_t total = uint64_t(nb_on_disk) + nb_in_ram;
        if(quota == 0 || nb_in_ram == 0 || total == 0){ return 0; }
        uint64_t quota_ram = (uint64_t(quota) * nb_in_ram + total / 2) / total;
        quota_ram = std::min<uint64_t>(quota_ram, nb_in_ram);
        // What the disk part can't take goes to the RAM part (if it has room)
        const uint64_t quota_disk = std::min<uint64_t>(uint64_t(quota) - quota_ram, nb_on_disk);
        quota_ram = std::min<uint64_t>(uint64_t(quota) - quota_disk, nb_in_ram);
        return static_cast<uint32_t>(quota_ram);
    };
    for(VisibilityTask& task : visibilityTasks){
        task.points_quota_ram = split_quota(task.points_quota, task.nb_points_on_disk, task.nb_points_in_ram);
        task.voxels_quota_ram = split_quota(task.voxels_quota, task.nb_voxels_on_disk, task.nb_voxels_in_ram);
    }

    // RAM parts: copied by the visibility workers, before the disk parts (see `visRunTasks').
    // Their copy reads elements [nb_*_on_disk, nb_*_on_disk + nb_*_in_ram) of the host RAM windows
    // (up to their `readable_*' counts), complete and never modified afterwards:
    //  - the readable counts only catch up when no device->host copy or deserialisation is in
    //    progress (`refreshHostNodesReadableCounts'),
    //  - the copies only append after these elements (`storeNodes'),
    //  - the voxels read back for a load go before them ([0, voxels_valid_from)),
    //  - the buffers of the nodes that left the host cache are only freed once these copies are
    //    done (`finishHostCacheWrite' waits for `visPendingUpdateNodeCopies'), and `task.update_node'
    //    keeps the nodes themselves alive.
    {
        uint32_t nb_update_node_tasks = 0;
        for(const VisibilityTask& task : visibilityTasks){
            if(task.is_from_update_node){ nb_update_node_tasks++; }
        }
        visPendingUpdateNodeCopies = nb_update_node_tasks;
    }

    // RAM cache of the nodes read from disk: an entry per disk task, kept across visibility updates
    // (the workers of the previous update are done: this update only starts once they are)
    visRamCacheGeneration++;
    for(VisibilityTask& task : visibilityTasks){
        task.ram_cache_entry = nullptr;
        // Only the tasks with a disk part to read
        const bool has_points_disk_part = task.nb_points_on_disk > 0 && task.points_quota > task.points_quota_ram;
        const bool has_voxels_disk_part = task.nb_voxels_on_disk > 0 && task.voxels_quota > task.voxels_quota_ram;
        if(!has_points_disk_part && !has_voxels_disk_part){continue;}
        std::unique_ptr<VisRamCacheEntry>& entry = visRamCache[task.id];
        if(!entry){ entry = std::make_unique<VisRamCacheEntry>(); }
        entry->last_used = visRamCacheGeneration;
        task.ram_cache_entry = entry.get();
    }
    // Beyond its memory budget, the least recently used entries are freed (never the ones of this
    // update; they may still grow while the workers fill them: the budget is checked again next time)
    {
        auto entry_bytes = [](const VisRamCacheEntry& entry){
            return uint64_t(entry.points.data.capacity()) * sizeof(CPackedPoint)
                + uint64_t(entry.voxels.data.capacity()) * sizeof(CVoxel);
        };
        uint64_t total_bytes = 0;
        std::vector<std::pair<uint64_t, CIdAABB>> evictable = {};
        for(const auto& [id, entry] : visRamCache){
            total_bytes += entry_bytes(*entry);
            if(entry->last_used != visRamCacheGeneration){ evictable.push_back({entry->last_used, id}); }
        }
        if(total_bytes > OocSimLodSettings::VIS_RAM_CACHE_MAX_BYTES){
            std::sort(evictable.begin(), evictable.end());
            for(const auto& [last_used, id] : evictable){
                if(total_bytes <= OocSimLodSettings::VIS_RAM_CACHE_MAX_BYTES){break;}
                auto it = visRamCache.find(id);
                total_bytes -= entry_bytes(*it->second);
                visRamCache.erase(it);
            }
        }
    }
}

/// (unused; would also have to be restricted to the RAM windows of the node, `*_valid_from')
void GpuVersion::shuffleForRendering(HostStorageNode* node, CIdAABB id){
    std::minstd_rand rng(static_cast<uint32_t>(id) * 2654435761u + 1u);
    std::shuffle(node->points, node->points + node->node.points_counter, rng);
    std::shuffle(node->voxels, node->voxels + node->node.voxels_counter, rng);
}


/// Stream the visible nodes from disk into the rendering buffers
/// 1. (main thread) find the visible nodes and their quotas, see `visibilityUpdateSort'
/// 2. (workers) read each node into regular RAM, copy a random subset of its quota into the
///    pinned staging buffers, free it
/// 3. (main thread) one batched copy from the staging buffers to the write-side device buffers;
///    the device switches to them in `updateVisCache' once the copy is complete
void GpuVersion::visibilityUpdate(CuRast* editor, CUcontext* context){
    if(!hasStartedVisibilityUpdate){
        // The previous content must be published (the device reads it) and its copy complete
        // (the staging buffers are about to be overwritten) before starting a new one
        if(isVisibilityPublishPending){return;}
        CUresult res = cuEventQuery(eventVisibilityUpdateComplete);
        if(res == CUDA_ERROR_NOT_READY){return;}
        CURuntime::assertCudaSuccess(res);

        // Not while the octree update reads / writes node files (the reads of the workers would slow
        // it down), unless the rendering has not been updated for `VIS_MAX_PAUSE_SECONDS'
        const auto now = std::chrono::steady_clock::now();
        if(isOctreeDoingDiskWork()
            && std::chrono::duration<double>(now - lastVisibilityUpdateStart).count() < OocSimLodSettings::VIS_MAX_PAUSE_SECONDS
        ){return;}
        lastVisibilityUpdateStart = now;

        // Write into the buffer pair the device is NOT reading
        isUsingSecondRenderingBuffer = !isUsingSecondRenderingBuffer;

        visibilityUpdateSort(editor, context);
        hasStartedVisibilityUpdate = true;

        if(!visibilityTasks.empty()){
            const uint32_t max_nb_workers = std::max(1u, std::thread::hardware_concurrency() / 4);
            isDoneDeserializingForVisibility = false;
            // `visibilityTasks' and the staging buffers belong to the workers until
            // `isDoneDeserializingForVisibility' is true again
            std::thread coordinator([max_nb_workers](){
                visRunTasks(max_nb_workers);
                isDoneDeserializingForVisibility = true;
            });
            coordinator.detach();
            // The next frames will pick it up
            return;
        }
    }

    if(!isDoneDeserializingForVisibility){return;}
    hasStartedVisibilityUpdate = false;

    // Select the write-side buffers
    void* nb_rendered_points_host = isUsingSecondRenderingBuffer ? nbRenderedPoints2 : nbRenderedPoints;
    void* nb_rendered_voxels_host = isUsingSecondRenderingBuffer ? nbRenderedVoxels2 : nbRenderedVoxels;

    CUdeviceptr dst_rendered_points = isUsingSecondRenderingBuffer
        ? (CUdeviceptr)hostStaging.renderedPoints2
        : (CUdeviceptr)hostStaging.renderedPoints;
    CUdeviceptr dst_rendered_voxels = isUsingSecondRenderingBuffer
        ? (CUdeviceptr)hostStaging.renderedVoxels2
        : (CUdeviceptr)hostStaging.renderedVoxels;

    CUdeviceptr dst_nb_points = deviceStaging + (
        reinterpret_cast<uintptr_t>(isUsingSecondRenderingBuffer
            ? &hostStaging.nbRenderedPoints2
            : &hostStaging.nbRenderedPoints)
        - reinterpret_cast<uintptr_t>(&hostStaging)
    );
    CUdeviceptr dst_nb_voxels = deviceStaging + (
        reinterpret_cast<uintptr_t>(isUsingSecondRenderingBuffer
            ? &hostStaging.nbRenderedVoxels2
            : &hostStaging.nbRenderedVoxels)
        - reinterpret_cast<uintptr_t>(&hostStaging)
    );

    // Totals of what the workers really wrote (<= quotas <= budgets)
    uint64_t total_points = 0;
    uint64_t total_voxels = 0;
    uint64_t total_points_on_disk = 0;
    uint64_t total_voxels_on_disk = 0;
    for(const VisibilityTask& task : visibilityTasks){
        total_points += task.points_written;
        total_voxels += task.voxels_written;
        total_points_on_disk += task.nb_points_on_disk;
        total_voxels_on_disk += task.nb_voxels_on_disk;
    }
    *(uint32_t*)nb_rendered_points_host = static_cast<uint32_t>(total_points);
    *(uint32_t*)nb_rendered_voxels_host = static_cast<uint32_t>(total_voxels);

    GpuVersionUI::visNbNodes  = static_cast<uint32_t>(visibilityTasks.size());
    GpuVersionUI::visNbPoints = total_points;
    GpuVersionUI::visNbVoxels = total_voxels;

    std::vector<CUdeviceptr> srcs_host = {
        (CUdeviceptr)nb_rendered_points_host,
        (CUdeviceptr)nb_rendered_voxels_host
    };
    std::vector<CUdeviceptr> dsts_device = {
        dst_nb_points,
        dst_nb_voxels
    };
    std::vector<uint64_t> sizes = {
        sizeof(uint32_t),
        sizeof(uint32_t)
    };

    // The written elements are packed contiguously on the device. A node that wrote less than its
    // quota leaves a gap in the staging buffer: consecutive full slots are merged into one copy
    auto append_segments = [&]<typename TElement>(const TElement* staging, CUdeviceptr dst_base,
        uint64_t VisibilityTask::* offset_member, uint32_t VisibilityTask::* written_member
    ){
        uint64_t run_src = 0;
        uint64_t run_dst = 0;
        uint64_t run_len = 0;
        uint64_t dst_cursor = 0;
        auto flush = [&](){
            if(run_len == 0){return;}
            srcs_host.push_back((CUdeviceptr)(staging + run_src));
            dsts_device.push_back(dst_base + (CUdeviceptr)(run_dst * sizeof(TElement)));
            sizes.push_back(run_len * sizeof(TElement));
            run_len = 0;
        };
        for(const VisibilityTask& task : visibilityTasks){
            const uint64_t written = task.*written_member;
            if(written == 0){continue;}
            const uint64_t src = task.*offset_member;
            if(run_len > 0 && src == run_src + run_len){
                run_len += written;
            } else {
                flush();
                run_src = src;
                run_dst = dst_cursor;
                run_len = written;
            }
            dst_cursor += written;
        }
        flush();
    };
    append_segments(visStagingVoxels, dst_rendered_voxels, &VisibilityTask::voxels_offset, &VisibilityTask::voxels_written);
    append_segments(visStagingPoints, dst_rendered_points, &VisibilityTask::points_offset, &VisibilityTask::points_written);

    // Node of every packed voxel / point (`CGlobalVariables::renderedVoxelSegments' /
    // `renderedPointSegments'): the elements of a task are packed in the task order, as above, so its
    // segment starts where the previous ones end
    auto device_address = [&](const void* member){
        return deviceStaging + (reinterpret_cast<uintptr_t>(member) - reinterpret_cast<uintptr_t>(&hostStaging));
    };
    // Returns the number of elements covered by the segments (the elements of the tasks beyond the
    // segments, if that ever happened, are not drawn)
    auto append_node_segments = [&](
        uint32_t VisibilityTask::* written_member, uint32_t max_nb_segments,
        CVoxelSegment* staging_segments, uint32_t* staging_tiles, uint32_t* staging_nb_segments,
        uint32_t* nb_segments_member, uint32_t* nb_segments_member2,
        CVoxelSegment* device_segments, CVoxelSegment* device_segments2,
        uint32_t* device_tiles, uint32_t* device_tiles2
    ) -> uint32_t {
        uint32_t nb_segments = 0;
        uint64_t first = 0;
        for(const VisibilityTask& task : visibilityTasks){
            if(task.*written_member == 0){continue;}
            if(nb_segments >= max_nb_segments){break;}   // can't happen (one per node)
            staging_segments[nb_segments] = CVoxelSegment{static_cast<uint32_t>(first), task.id};
            nb_segments++;
            first += task.*written_member;
        }
        const uint32_t nb_elements = (nb_segments == 0) ? 0u : static_cast<uint32_t>(first);
        *staging_nb_segments = nb_segments;

        // Segment holding element t * RENDERED_VOXELS_TILE_SIZE, for every tile t
        const uint32_t nb_tiles = (nb_elements + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE;
        uint32_t segment = 0;
        for(uint32_t t = 0; t < nb_tiles; t++){
            const uint64_t tile_first = uint64_t(t) * RENDERED_VOXELS_TILE_SIZE;
            while(segment + 1 < nb_segments && staging_segments[segment + 1].first <= tile_first){ segment++; }
            staging_tiles[t] = segment;
        }

        srcs_host.push_back((CUdeviceptr)staging_nb_segments);
        dsts_device.push_back(device_address(isUsingSecondRenderingBuffer ? nb_segments_member2 : nb_segments_member));
        sizes.push_back(sizeof(uint32_t));
        if(nb_segments > 0){
            srcs_host.push_back((CUdeviceptr)staging_segments);
            dsts_device.push_back((CUdeviceptr)(isUsingSecondRenderingBuffer ? device_segments2 : device_segments));
            sizes.push_back(uint64_t(nb_segments) * sizeof(CVoxelSegment));
        }
        if(nb_tiles > 0){
            srcs_host.push_back((CUdeviceptr)staging_tiles);
            dsts_device.push_back((CUdeviceptr)(isUsingSecondRenderingBuffer ? device_tiles2 : device_tiles));
            sizes.push_back(uint64_t(nb_tiles) * sizeof(uint32_t));
        }
        return nb_elements;
    };
    // The voxels need their node for their position: those beyond the segments are not drawn
    *(uint32_t*)nb_rendered_voxels_host = append_node_segments(&VisibilityTask::voxels_written,
        hostStaging.maxNbRenderedVoxelSegments,
        visStagingVoxelSegments, visStagingVoxelTiles, visStagingNbVoxelSegments,
        &hostStaging.nbRenderedVoxelSegments, &hostStaging.nbRenderedVoxelSegments2,
        hostStaging.renderedVoxelSegments, hostStaging.renderedVoxelSegments2,
        hostStaging.renderedVoxelTiles, hostStaging.renderedVoxelTiles2);
    // The points only need it for their color (per node / per level modes): their count is unchanged
    append_node_segments(&VisibilityTask::points_written,
        hostStaging.maxNbRenderedPointSegments,
        visStagingPointSegments, visStagingPointTiles, visStagingNbPointSegments,
        &hostStaging.nbRenderedPointSegments, &hostStaging.nbRenderedPointSegments2,
        hostStaging.renderedPointSegments, hostStaging.renderedPointSegments2,
        hostStaging.renderedPointTiles, hostStaging.renderedPointTiles2);

    // // TODO: to remove
    // if(total_voxels < total_voxels_on_disk || total_points < total_points_on_disk){
    //     println("{} nodes, voxels: {} / {}, points: {} / {}",
    //         visibilityTasks.size(),
    //         total_voxels, total_voxels_on_disk,
    //         total_points, total_points_on_disk
    //     );
    // }

    // Send the data to the device
    CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
        dsts_device.data(), srcs_host.data(), sizes.data(), sizes.size(),
        batchLoadingAttributes.data(),
        batchLoadingAttributesIndices.data(),
        batchLoadingAttributes.size(),
        visStream
    ));
    CURuntime::assertCudaSuccess(cuEventRecord(eventVisibilityUpdateComplete, visStream));
    isVisibilityPublishPending = true;
}


void GpuVersion::hostCacheAdd(CIdAABB id){
    const CIdAABB evicted = hostCache->add(id);
    if(evicted != CINVALID_ID){
        hostCacheEvictedIds.push_back(evicted);
    }
}


void GpuVersion::updateHostCache(){
    if(!isDoneUpdatingHostCache){return;}
    // The last write must be published (and its nodes freed) before the next one is prepared
    if(!finishHostCacheWrite()){return;}
    // (The visibility workers may still be copying host RAM nodes: no buffer is freed here anymore,
    // only in `finishHostCacheWrite', which waits for them)
    if(!isDoneDeserializingForLoading
        || !isDoneDeserializingForStoring
        || !isDoneSynchronisingEventInStoreNodes
    ){return;}

    if(!hasStartedSynchronisingStoringCompleteEvent){
        // Nothing changed since the last pass: nothing to write or free
        if(hostCacheEvictedIds.empty() && hostCacheDirtyIds.empty()){return;}

        hostCacheToSerialise = {};

        // Only the nodes whose state may have changed since the last pass (it used to scan every host
        // RAM node, every frame): a node only leaves `hostCache' through an eviction of
        // `hostCacheAdd', and only gains data through `storeNodes'
        // Write-back: only the nodes leaving the host cache are written (what they gained since they
        // were last written). They stay in `updateNodes' meanwhile, readable by the visibility update
        // (the octree update, which could modify them, waits for the write: `isDoneUpdatingHostCache')
        std::unordered_set<CIdAABB> dropped = {};
        auto drop = [&](std::unordered_map<CIdAABB, std::shared_ptr<HostStorageNode>>::iterator it){
            if(!dropped.insert(it->first).second){return;}   // listed twice (evicted twice)
            hostCacheToSerialise.push_back(it->second);
        };

        // 1. Evicted from the host cache
        for(const CIdAABB id : hostCacheEvictedIds){
            if(hostCache->contains(id)){
                // Added back since: still cached, nothing to do
                continue;
            }
            auto it = updateNodes.find(id);
            if(it == updateNodes.end()){continue;}   // not in host RAM anymore
            hostCacheDirtyIds.erase(id);
            drop(it);
        }
        hostCacheEvictedIds.clear();

        // 2. Created or written by `storeNodes': written later, when they leave the host cache
        for(const CIdAABB id : hostCacheDirtyIds){
            auto it = updateNodes.find(id);
            if(it == updateNodes.end()){continue;}
            if(!hostCache->contains(id)){
                // Not expected (evictions are handled above), same outcome as the former scan
                drop(it);
            }
        }
        hostCacheDirtyIds.clear();

        hasStartedSynchronisingStoringCompleteEvent = true;
    }

    switch(cuEventQuery(eventStoringComplete)){
        case CUDA_SUCCESS:
            isDoneSynchronisingStoringCompleteEvent = true;
            break;
        case CUDA_ERROR_NOT_READY:
            isDoneSynchronisingStoringCompleteEvent = false;
            return;
        default:
            println("ERROR: update host cache failed to query event");
            throw(EXIT_FAILURE);
    }
    hasStartedSynchronisingStoringCompleteEvent = false;

    if(hostCacheToSerialise.empty()){return;}
    isDoneUpdatingHostCache = false;
    // Published and freed by `finishHostCacheWrite' (main thread) once the thread is done
    isHostCacheWritePending = true;

    std::thread update_host_cache_thread([]()  {
            serialiseHostCacheNodes();
            isDoneUpdatingHostCache = true;
        }
    );
    update_host_cache_thread.detach();

}


void GpuVersion::serialiseHostCacheNodes(){
    // Write the files, keeping the counters each node was written with
    // In parallel: every node has its own files and its own lock (`hostCacheToSerialise' holds each
    // node once). Only reads the host nodes (and writes their `*_last_stored' fields): the visibility
    // workers may copy them meanwhile, the octree update waits for this write
    hostCacheWrittenCounters.assign(hostCacheToSerialise.size(), StoredNodeCounters{});
    ioParallelFor(static_cast<uint32_t>(hostCacheToSerialise.size()), nbDiskIoThreads(), [&](uint32_t k){
        const std::shared_ptr<HostStorageNode>& node = hostCacheToSerialise[k];
        const CIdAABB id = node->node.aabb_index;
        std::lock_guard<std::mutex> lock(storedNodesMtx[id]);
        OctreeNodeSerializable::serialize(node);
        hostCacheWrittenCounters[k] = StoredNodeCounters{node->node.points_counter, node->node.voxels_counter};
    });
    // Nothing is published nor freed here: `finishHostCacheWrite' does it on the main thread
}


bool GpuVersion::finishHostCacheWrite(){
    if(isHostCacheWritePending){
        if(!isDoneUpdatingHostCache){return false;}

        // 1. Publish the written nodes for the visibility update (their data is on disk now)
        {
            std::lock_guard<std::mutex> lock(storedNodesVisibilityMtx);
            for(uint32_t k = 0; k < hostCacheToSerialise.size(); k++){
                const CIdAABB id = hostCacheToSerialise[k]->node.aabb_index;
                storedNodesVisibilityCopy.insert(id);
                storedNodesVisibilityCounters[id] = hostCacheWrittenCounters[k];
            }
        }
        for(const std::shared_ptr<HostStorageNode>& node : hostCacheToSerialise){
            if(storedNodes.insert(node->node.aabb_index).second){
                nbStoredNodesInVisibility.fetch_add(1);
            }
        }

        // 2. Only then take them out of host RAM: from now on they are read from disk (visibility)
        //    or deserialised again (octree update)
        for(std::shared_ptr<HostStorageNode>& node : hostCacheToSerialise){
            const CIdAABB id = node->node.aabb_index;
            auto it = updateNodes.find(id);
            const bool is_this_node = (it != updateNodes.end()) && (it->second == node);
            // Back in the host cache meanwhile (not expected: the octree update waits for the write):
            // still the host RAM copy of the node, kept
            if(is_this_node && hostCache->contains(id)){continue;}
            if(is_this_node){ updateNodes.erase(it); }
            hostCacheToFree.push_back(node);
        }

        hostCacheToSerialise.clear();
        hostCacheWrittenCounters.clear();
        isHostCacheWritePending = false;
    }

    // 3. Give their buffers back to the pinned allocators once no visibility worker can be copying
    //    them: a visibility update that started before step 2 may still hold them in its tasks; the
    //    ones started after can't see them anymore (not in `updateNodes')
    if(!hostCacheToFree.empty()){
        if(visPendingUpdateNodeCopies.load() > 0){return false;}
        for(std::shared_ptr<HostStorageNode>& node : hostCacheToFree){
            node->deallocate();
        }
        hostCacheToFree.clear();
    }
    return true;
}


bool GpuVersion::isWaitingForEvictionCoverage(){
    // Only before a new eviction pass (a pass in progress must finish)
    if(hasStartedStoring || hasStartedSynchronisingEventInStoreNodes){ return false; }
    if(evictionGenerationHost <= publishedCoveredGeneration){ return false; }
    // The older batches stay drawn from their retained copies: only wait when the last pass did not
    // fit in them (it would be lost once the exchange buffers are overwritten)
    if(!hasLastPassOverflowedRetain){ return false; }

    const auto now = std::chrono::steady_clock::now();
    if(!isCacheUpdateDeferred){
        cacheUpdateDeferredSince = now;
        return true;
    }
    const double waited = std::chrono::duration<double>(now - cacheUpdateDeferredSince).count();
    if(waited < OocSimLodSettings::MAX_EVICTION_COVERAGE_WAIT_SECONDS){ return true; }

    static bool has_warned = false;
    if(!has_warned){
        has_warned = true;
        println("WARN: eviction pass {} not covered by the rendering buffers after {:.1f} s, evicting anyway",
            evictionGenerationHost, waited
        );
    }
    return false;
}


void GpuVersion::updateVisCache(){
    // Nothing to publish while the workers are filling the staging buffers
    if(!isDoneDeserializingForVisibility || hasStartedVisibilityUpdate){return;}
    if(!isDoneSortingVisibleNodes || hasStartedSortingVisibleNodes){return;}

    // Only switch the device to the new buffers once their copy is complete
    switch(cuEventQuery(eventVisibilityUpdateComplete)){
        case CUDA_SUCCESS:
            isDoneUpdatingVisCache = true;
            if(isVisibilityPublishPending){
                COPY_TO_GPU(isUsingSecondRenderingBuffer, &isUsingSecondRenderingBuffer, bool);
                // From now on the device draws these buffers: it can stop drawing the evicted batch
                // they cover (see `kernel_draw_evicted_nodes')
                COPY_TO_GPU(coveredEvictionGeneration, &visCoveredEvictionGeneration, uint32_t);
                publishedCoveredGeneration = visCoveredEvictionGeneration;
                while(!pendingEvictions.empty() && pendingEvictions.front().generation <= publishedCoveredGeneration){
                    pendingEvictions.pop_front();
                }
                // Every generation covered: the retained copies can be reused (checked on the device too)
                if(publishedCoveredGeneration >= evictionGenerationHost){
                    hasLastPassOverflowedRetain = false;
                    prog->launch("kernel_reset_evicted_retain", {}, OptionalLaunchSettings{ .gridsize = 1, .blocksize = 1 });
                }
                // The device renderers switch to the cut of these buffers at the same time
                // (`CFlagIs*Host' still hold it: the next visibility update only starts now)
                {
                    uint32_t block_size = 256;
                    uint32_t grid_size =
                        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
                        / block_size
                    ;
                    OptionalLaunchSettings launch_settings = {
                        .gridsize  = grid_size,
                        .blocksize = block_size
                    };
                    prog->launch("kernel_publish_host_cut", {}, launch_settings);
                }
                isVisibilityPublishPending = false;
            }
            break;
        case CUDA_ERROR_NOT_READY:
            isDoneUpdatingVisCache = false;
            return;
        default:
            println("ERROR: update visibility cache failed to query event");
            throw(EXIT_FAILURE);
    }
}





void GpuVersion::updateOctree(CuRast* editor, CUcontext* context){
    if(isTakingScreenshots){return;}
	cuCtxSetCurrent(*context);

    GpuVersionUI::lastUpdateStart = high_resolution_clock::now();
    if(GpuVersionUI::nbTotalUpdates == 0){
        GpuVersionUI::firstUpdateStart = GpuVersionUI::lastUpdateStart;
    }
    LoaderGpuVersion::run(editor, context);

    // Publish / free the nodes of the last host cache write before anything reads `updateNodes'
    // (visibility) or modifies it (octree update). Until it is done, no host node is created or
    // modified: the written nodes are still in `updateNodes' and their buffers in the pinned pools
    const bool is_host_cache_write_finished = finishHostCacheWrite();

    if(isDoneUpdatingVisCache
        && isDoneDeserializingForVisibility 
        && isDoneSortingVisibleNodes
        && *(bool*)isInitialised
    ){
        GpuVersion::visibilityUpdate(editor, context);
    }

    // if(!isDoneUpdatingHostCache){println("stall updating host cache");}
    // if(!isDoneSynchronisingStoringCompleteEvent){println("stall receiving nodes");}
    // if(!isDoneDeserializingForLoading){println("stall deserializing for load");}
    // if(!isDoneDeserializingForStoring){println("stall deserializing for store");}

    if(!isDoneUpdatingHostCache
        || !is_host_cache_write_finished
        || !isDoneSynchronisingStoringCompleteEvent
        || !isDoneDeserializingForLoading
        || !isDoneDeserializingForStoring
    ){return;}

    if(!hasStartedStoring && isDoneSynchronisingEventInStoreNodes && !hasStartedLoading){
        // Only run the initialisation kernel once
        if(!*(bool*)isInitialised){
            octreeUpdateInit(editor, context);
            if(!*(bool*)isInitialised){return;}
        }

        // Only run the bottom up kernels if nothing else is stalling
        // (nor while the cache update of the update in progress is held back)
        if(*(bool*)isDoneLoading && *(bool*)isDoneStoring && *(bool*)isDoneIterating && !isCacheUpdateDeferred){
            octreeUpdateBottomUp(editor, context);
        }
    }

    if(*(bool*)isUpdating){
        // While the cache update is held back, the SimLOD iteration is complete: running it again
        // would start a new iteration on the same batches
        if(!hasStartedStoring && isDoneSynchronisingEventInStoreNodes && *(bool*)isDoneStoring && !isCacheUpdateDeferred){
            octreeUpdateSimLOD(editor, context);
            if(hasStartedLoading){return;}
            // if(!isDoneDeserializingForLoading){return;}
        }

        if(!hasStartedLoading && *(bool*)isDoneLoading && *(bool*)isDoneIterating){
            // A new eviction pass would overwrite the exchange buffers the device still draws the last
            // evicted batch from (see `kernel_draw_evicted_nodes'): wait until published host
            // buffers show that batch (the visibility updates keep running above)
            if(isWaitingForEvictionCoverage()){
                isCacheUpdateDeferred = true;
                return;
            }
            isCacheUpdateDeferred = false;
            octreeUpdateCacheUpdate(editor, context);
            if(!isDoneDeserializingForStoring){return;}
        }

        if(!hasStartedStoring && isDoneSynchronisingEventInStoreNodes && !hasStartedLoading){
            if(*(bool*)isDoneLoading && *(bool*)isDoneStoring && *(bool*)isDoneIterating){
                OptionalLaunchSettings launch_settings = {
                    .gridsize = 1,
                    .blocksize = 1
                };
                prog->launch("kernel_reset_batches", {}, launch_settings);
                // The inserted batches are `BatchHandled' now: read the mask back right after this
                // kernel (asynchronously), their device slots are free from the next frame on
                LoaderGpuVersion::onBatchesReset();
            }

            GpuVersionUI::update();
        }
    }
}


void GpuVersion::renderOctree(RenderTarget& target){
    // renderingSettings.debug_lod_to_render = CuRastSettings::debugLodToRender;
    renderingSettings.debug_lod_to_render = -1;
    renderingSettings.draw_every_x_points = (CuRastSettings::debugLodToRender <= 0) ? 1 : uint32_t(CuRastSettings::debugLodToRender);
    renderingSettings.color_mode = static_cast<uint32_t>(std::clamp(CuRastSettings::colorMode, 0, int(ColorModeCount) - 1));
    renderingSettings.min_pixel_span = CuRastSettings::minPixelSpan;
    renderingSettings.voxels_nb_points_per_axis = uint32_t(CuRastSettings::voxelsPointsPerAxis);
    renderingSettings.use_multiscale = CuRastSettings::useMultiScale;

    renderingTarget.view = target.view;
    renderingTarget.proj = target.proj;
    renderingTarget.camera_pos = target.cameraPos;
    renderingTarget.width = target.width;
    renderingTarget.height = target.height;

    uint64_t offset = 0; // in units of uint64_t elements (8 bytes each)
    for(uint32_t level = 0; level < CRenderingSettings::NB_PYRAMID_LEVELS; level++){
        renderingTarget.framebuffers[level] = target.framebuffer + offset;
        renderingTarget.colorbuffers[level] = target.colorbuffer + offset;
        uint32_t w = target.width >> level;
        uint32_t h = target.height >> level;
        offset += w * h;
    }

    // Render nodes
    {
        // uint32_t block_size = min(
        //     OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM,
        //     OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X
        // );
        // OptionalLaunchSettings launch_settings = {
        //     .gridsize = OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM,
        //     .blocksize = block_size
        // };
        uint32_t block_size = 256;
        uint32_t grid_size =
            (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1)
            / block_size
        ;
        OptionalLaunchSettings launch_settings = {
            .gridsize  = grid_size,
            .blocksize = block_size
        };

        // Render bounding boxes
        if(CuRastSettings::showBoundingBoxes){
            prog->launch("kernel_render_bounding_boxes", {&renderingTarget, &renderingSettings}, launch_settings);
        }

        prog->launch("kernel_visibility_pass", {&renderingTarget, &renderingSettings}, launch_settings);
        // prog->launch("kernel_replace_unloaded_nodes", {&renderingTarget, &renderingSettings}, launch_settings);
        // Voxels drawn as camera-facing squares (see `drawSplat' in render.cu)
        float voxel_splat_scale = OocSimLodSettings::VOXEL_SPLAT_SCALE;
        uint32_t voxel_splat_max_pixels = OocSimLodSettings::VOXEL_SPLAT_MAX_PIXELS;
        prog->launch("kernel_draw_visibility_cache", {&renderingTarget, &renderingSettings, &voxel_splat_scale, &voxel_splat_max_pixels}, launch_settings);
        prog->launch("kernel_draw_evicted_nodes", {&renderingTarget, &renderingSettings, &voxel_splat_scale, &voxel_splat_max_pixels}, launch_settings);
        prog->launch("kernel_draw_octree_large", {&renderingTarget, &renderingSettings, &voxel_splat_scale, &voxel_splat_max_pixels}, launch_settings);
        prog->launch("kernel_draw_octree_small", {&renderingTarget, &renderingSettings, &voxel_splat_scale, &voxel_splat_max_pixels}, launch_settings);

        // Batches sent to the device but not inserted yet (drawn until the update inserting them ends)
        if(OocSimLodSettings::DRAW_PENDING_BATCHES){
            uint32_t pending_max_points = OocSimLodSettings::PENDING_BATCHES_MAX_POINTS;
            prog->launch("kernel_draw_pending_batches", {&renderingTarget, &renderingSettings, &pending_max_points}, launch_settings);
        }

        // Loaded batches in view still waiting on the host for a device slot (drawn until sent)
        if(LoaderGpuVersion::previewDevicePoints){
            LoaderPreviewCounts preview_counts = {};
            if(LoaderGpuVersion::previewDrawCounts(preview_counts)){
                CPoint* preview_points = LoaderGpuVersion::previewDevicePoints;
                uint32_t preview_points_per_region = LoaderGpuVersion::previewPointsPerRegion;
                uint32_t preview_nb_regions = static_cast<uint32_t>(LoaderGpuVersion::previewRegions.size());
                prog->launch("kernel_draw_preview_batches", {
                    &renderingTarget, &renderingSettings,
                    &preview_points, &preview_points_per_region, &preview_nb_regions, &preview_counts
                }, launch_settings);
            }
            LoaderGpuVersion::previewRecordDrawn();
        }

        // Chunk points of the drops being read, until the octree draws them (progressive overview,
        // see `LoaderGpuVersion::initOverview'): the preview kernel with a single region
        if(LoaderGpuVersion::overviewDevicePoints){
            uint64_t overview_first = 0;
            uint32_t overview_nb_points = 0;
            if(LoaderGpuVersion::overviewDrawRange(overview_first, overview_nb_points)){
                CPoint* overview_points = LoaderGpuVersion::overviewDevicePoints + overview_first;
                uint32_t overview_nb_regions = 1;
                LoaderPreviewCounts overview_counts = {};
                overview_counts.counts[0] = overview_nb_points;
                prog->launch("kernel_draw_preview_batches", {
                    &renderingTarget, &renderingSettings,
                    &overview_points, &overview_nb_points, &overview_nb_regions, &overview_counts
                }, launch_settings);
            }
            LoaderGpuVersion::overviewRecordDrawn();
        }

        // Overview surface: the triangles of the chunk points whose regular batches are not all inserted
        // yet (see `LoaderGpuVersion::initMesh'). Whole warps: the block size is a multiple of 32
        if(LoaderGpuVersion::meshDeviceVertices){
            uint32_t mesh_nb_triangles = LoaderGpuVersion::meshDrawCount();
            if(mesh_nb_triangles > 0){
                const COverviewMeshVertex* mesh_vertices = LoaderGpuVersion::meshDeviceVertices;
                const COverviewMeshTriangle* mesh_triangles = LoaderGpuVersion::meshDeviceTriangles;
                const uint32_t* mesh_inserted_bits = LoaderGpuVersion::meshDeviceBits;
                uint32_t mesh_nb_batch_ids = LoaderGpuVersion::meshBatchIdCapacity;
                float mesh_depth_bias = OocSimLodSettings::OVERVIEW_MESH_DEPTH_BIAS;
                prog->launch("kernel_draw_overview_mesh", {
                    &renderingTarget, &renderingSettings,
                    &mesh_vertices, &mesh_triangles, &mesh_nb_triangles,
                    &mesh_inserted_bits, &mesh_nb_batch_ids, &mesh_depth_bias
                }, launch_settings);
            }
            LoaderGpuVersion::meshRecordDrawn();
        }
    }

    updateHostCache();
    updateVisCache();
}




void GpuVersionUI::init() {
    CURuntime::assertCudaSuccess(cuMemAllocHost((void**)&pinnedStats, sizeof(UIStats)));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventStatsReady, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuStreamCreate(&uiStream, CU_STREAM_NON_BLOCKING));
}

void GpuVersionUI::destroy() {
    CURuntime::assertCudaSuccess(cuMemFreeHost(pinnedStats));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventStatsReady));
    CURuntime::assertCudaSuccess(cuStreamDestroy(uiStream));
}

// `UIStats' is filled by a raw copy of the UI block of `CGlobalVariables' (from `nbTotalPoints' on):
// every field must sit at the same offset in both, with the same size
#define UI_STATS_MIRRORS(field) \
    static_assert(offsetof(CGlobalVariables, field) - offsetof(CGlobalVariables, nbTotalPoints) \
        == offsetof(GpuVersionUI::UIStats, field), "UIStats::" #field " is not at the same place as in CGlobalVariables"); \
    static_assert(sizeof(CGlobalVariables::field) == sizeof(GpuVersionUI::UIStats::field), \
        "UIStats::" #field " does not have the same size as in CGlobalVariables");
UI_STATS_MIRRORS(nbTotalPoints)
UI_STATS_MIRRORS(nbTotalVoxels)
UI_STATS_MIRRORS(currentNbPoints)
UI_STATS_MIRRORS(currentNbVoxels)
UI_STATS_MIRRORS(nbNewPointsThisUpdate)
UI_STATS_MIRRORS(nbNewVoxelsThisUpdate)
UI_STATS_MIRRORS(nbTotalUpdates)
UI_STATS_MIRRORS(curNbNodes)
UI_STATS_MIRRORS(currentNbChunks)
UI_STATS_MIRRORS(currentNbGrids)
UI_STATS_MIRRORS(nbTotalNewNodes)
UI_STATS_MIRRORS(nbTotalNewGrids)
UI_STATS_MIRRORS(nbTotalNewChunks)
UI_STATS_MIRRORS(nbTotalDeletedNodes)
UI_STATS_MIRRORS(nbTotalDeletedGrids)
UI_STATS_MIRRORS(nbTotalDeletedChunks)
UI_STATS_MIRRORS(nbTotalLoadedNodes)
UI_STATS_MIRRORS(nbTotalSplitNodes)
UI_STATS_MIRRORS(nbTotalStoredNodes)
UI_STATS_MIRRORS(nbNewNodesThisUpdate)
UI_STATS_MIRRORS(nbLoadedNodesThisUpdate)
UI_STATS_MIRRORS(nbStoredNodesThisUpdate)
UI_STATS_MIRRORS(nbSplitNodesThisUpdate)
UI_STATS_MIRRORS(nbDeletedNodesThisUpdate)
UI_STATS_MIRRORS(nbDeletedChunksThisUpdate)
UI_STATS_MIRRORS(nbDeletedGridsThisUpdate)
UI_STATS_MIRRORS(nbNewChunksThisUpdate)
UI_STATS_MIRRORS(nbNewGridsThisUpdate)
static_assert(offsetof(CGlobalVariables, nbTotalPoints) % alignof(GpuVersionUI::UIStats) == 0,
    "the UI block of CGlobalVariables must start aligned like UIStats");
static_assert(offsetof(CGlobalVariables, nbNewGridsThisUpdate) + sizeof(uint32_t)
    <= offsetof(CGlobalVariables, nbTotalPoints) + sizeof(GpuVersionUI::UIStats),
    "UIStats must cover the whole UI block");
#undef UI_STATS_MIRRORS

void GpuVersionUI::kickoffStatsCopy(){
    // Single batched async copy of all UI fields into pinned memory
    // The fields must be contiguous in CGlobalVariables for this to work (checked above); the
    // block starts at its first field, `nbTotalPoints'
    const uint64_t pad = reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging.nbTotalPoints)
                       - reinterpret_cast<uintptr_t>(&GpuVersion::hostStaging);
    CURuntime::assertCudaSuccess(cuMemcpyDtoHAsync(
        pinnedStats,
        GpuVersion::deviceStaging + pad,
        sizeof(UIStats),
        uiStream
    ));

    CURuntime::assertCudaSuccess(cuEventRecord(eventStatsReady, uiStream));
    statsCopyInFlight = true;
}

void GpuVersionUI::update() {
    if(statsCopyInFlight){
        CUresult res = cuEventQuery(eventStatsReady);
        if(res == CUDA_ERROR_NOT_READY){ 
            return;
        }
        CURuntime::assertCudaSuccess(res);
        statsCopyInFlight = false;

        if(lastNbTotalUpdates == pinnedStats->nbTotalUpdates){ 
            kickoffStatsCopy();
            return;
        }

        std::chrono::time_point<std::chrono::high_resolution_clock> now = high_resolution_clock::now();

        lastNbTotalUpdates       = pinnedStats->nbTotalUpdates;
        nbTotalUpdates           = pinnedStats->nbTotalUpdates;
        currentNbNodes           = pinnedStats->curNbNodes;
        currentNbChunks          = pinnedStats->currentNbChunks;
        currentNbGrids           = pinnedStats->currentNbGrids;
        currentNbPoints          = pinnedStats->currentNbPoints;
        currentNbVoxels          = pinnedStats->currentNbVoxels;
        nbTotalPoints            = pinnedStats->nbTotalPoints;
        nbTotalVoxels            = pinnedStats->nbTotalVoxels;
        nbTotalNewNodes          = pinnedStats->nbTotalNewNodes;
        nbTotalNewGrids          = pinnedStats->nbTotalNewGrids;
        nbTotalNewChunks         = pinnedStats->nbTotalNewChunks;
        nbTotalDeletedNodes      = pinnedStats->nbTotalDeletedNodes;
        nbTotalDeletedGrids      = pinnedStats->nbTotalDeletedGrids;
        nbTotalDeletedChunks     = pinnedStats->nbTotalDeletedChunks;
        nbTotalLoadedNodes       = pinnedStats->nbTotalLoadedNodes;
        nbTotalSplitNodes        = pinnedStats->nbTotalSplitNodes;
        nbTotalStoredNodes       = pinnedStats->nbTotalStoredNodes;
        nbNewPointsThisUpdate    = pinnedStats->nbNewPointsThisUpdate;
        nbNewVoxelsThisUpdate    = pinnedStats->nbNewVoxelsThisUpdate;
        nbNewNodesThisUpdate     = pinnedStats->nbNewNodesThisUpdate;
        nbLoadedNodesThisUpdate  = pinnedStats->nbLoadedNodesThisUpdate;
        nbStoredNodesThisUpdate  = pinnedStats->nbStoredNodesThisUpdate;
        nbSplitNodesThisUpdate   = pinnedStats->nbSplitNodesThisUpdate;
        nbDeletedNodesThisUpdate = pinnedStats->nbDeletedNodesThisUpdate;
        nbDeletedChunksThisUpdate= pinnedStats->nbDeletedChunksThisUpdate;
        nbDeletedGridsThisUpdate = pinnedStats->nbDeletedGridsThisUpdate;
        nbNewChunksThisUpdate    = pinnedStats->nbNewChunksThisUpdate;
        nbNewGridsThisUpdate     = pinnedStats->nbNewGridsThisUpdate;

        // Works for the 32-bit and the 64-bit statistics (the value is converted to their type)
        auto updateStats = [](auto value, auto& minValue, auto& maxValue, auto& avgValue) {
            using T = std::remove_reference_t<decltype(minValue)>;
            const T v = static_cast<T>(value);
            if(nbTotalUpdates == 1){
                minValue = v; maxValue = v; avgValue = v;
            } else {
                minValue = std::min(minValue, v);
                maxValue = std::max(maxValue, v);
                // Running mean in floating point: avg * (n - 1) can overflow 64 bits for 64-bit counters
                avgValue = static_cast<T>(
                    (static_cast<double>(avgValue) * (nbTotalUpdates - 1) + static_cast<double>(v)) / nbTotalUpdates
                );
            }
        };

        updateStats(nbNewPointsThisUpdate,    minNbNewPointsPerUpdate,    maxNbNewPointsPerUpdate,    avgNbNewPointsPerUpdate);
        updateStats(nbNewVoxelsThisUpdate,    minNbNewVoxelsPerUpdate,    maxNbNewVoxelsPerUpdate,    avgNbNewVoxelsPerUpdate);
        updateStats(nbNewNodesThisUpdate,     minNbNewNodesPerUpdate,     maxNbNewNodesPerUpdate,     avgNbNewNodesPerUpdate);
        updateStats(nbLoadedNodesThisUpdate,  minNbLoadedNodesPerUpdate,  maxNbLoadedNodesPerUpdate,  avgNbLoadedNodesPerUpdate);
        updateStats(nbStoredNodesThisUpdate,  minNbStoredNodesPerUpdate,  maxNbStoredNodesPerUpdate,  avgNbStoredNodesPerUpdate);
        updateStats(nbSplitNodesThisUpdate,   minNbSplitNodesPerUpdate,   maxNbSplitNodesPerUpdate,   avgNbSplitNodesPerUpdate);
        updateStats(nbDeletedNodesThisUpdate, minNbDeletedNodesPerUpdate, maxNbDeletedNodesPerUpdate, avgNbDeletedNodesPerUpdate);
        updateStats(nbDeletedChunksThisUpdate,minNbDeletedChunksPerUpdate,maxNbDeletedChunksPerUpdate,avgNbDeletedChunksPerUpdate);
        updateStats(nbDeletedGridsThisUpdate, minNbDeletedGridsPerUpdate, maxNbDeletedGridsPerUpdate, avgNbDeletedGridsPerUpdate);
        updateStats(nbNewChunksThisUpdate,    minNbNewChunksPerUpdate,    maxNbNewChunksPerUpdate,    avgNbNewChunksPerUpdate);
        updateStats(nbNewGridsThisUpdate,     minNbNewGridsPerUpdate,     maxNbNewGridsPerUpdate,     avgNbNewGridsPerUpdate);

        uint64_t total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - firstUpdateStart
        ).count();
        const uint64_t cur_updates_per_seconds = static_cast<uint64_t>(
            1000.0 * static_cast<uint64_t>(nbTotalUpdates) / total_duration
        );
        updateStats(cur_updates_per_seconds, minNbUpdatesPerSecond, maxNbUpdatesPerSecond, avgNbUpdatesPerSecond);
    }

    if(!statsCopyInFlight){
        kickoffStatsCopy();
    }
}



















void GpuVersion::tryToCenterTarget(){
    if(!CuRastSettings::tryToCenterTarget){return;}

    // Get the bounding box of the scene
    CUdeviceptr main_octree = 0;
    CIdAABB main_id = CINVALID_ID;
    CGlobalVariables::Relationship main_relationship = {};
    COPY_FROM_GPU(mainOctree, &main_octree, CUdeviceptr);
    COctreeNode tmp = {};
    const uint64_t pad =
        reinterpret_cast<uintptr_t>(&(tmp.aabb_index)) -
        reinterpret_cast<uintptr_t>(&tmp);
    CUdeviceptr src_device = main_octree + pad;
    CURuntime::assertCudaSuccess(
        cuMemcpyDtoH(&main_id, src_device, sizeof(CIdAABB))
    );
    src_device = reinterpret_cast<CUdeviceptr>(hostStaging.relationshipMap)
        + static_cast<CUdeviceptr>(main_id * sizeof(CGlobalVariables::Relationship))
    ;
    CURuntime::assertCudaSuccess(
        cuMemcpyDtoH(&main_relationship, src_device, sizeof(CGlobalVariables::Relationship))
    );
    CAABB main_aabb = main_relationship.aabb;

    glm::dvec3 center = glm::dvec3((main_aabb.mins + main_aabb.maxs) * 0.5f);
    double diagonal = double(glm::length(main_aabb.maxs - main_aabb.mins));

    Runtime::controls->target = center;
    Runtime::controls->radius = CuRastSettings::tryToCenterTargetDiagonal * diagonal;
    Runtime::controls->update();

    CuRastSettings::tryToCenterTarget = false;
}




/// For another project
void GpuVersion::takeRandomScreenShots(){
    static const uint32_t NB_RESOLUTIONS = 4;
    static const uint32_t NB_SCREENSHOTS = 256;
    static const uint32_t NB_TOTAL_SCREENSHOTS = NB_SCREENSHOTS * NB_RESOLUTIONS * 2;

    // How far the camera sphere's radius can range, relative to the AABB diagonal.
    const double MIN_RADIUS_FACTOR = 0.;
    const double MAX_RADIUS_FACTOR = 1.;
    const double TWO_PI = 6.283185307179586;

    static bool oldSettingsIsLeftDown = false;
    static double oldSettingsScroll = 0;
    static double oldSettingsPosX = 0;
    static double oldSettingsPosY = 0;
    static uint32_t oldSettingsNbPointsPerAxis = 0;
    static vec4 oldSettingsBackgroundColor = {};
    static double oldSettingsYaw = 0;
    static double oldSettingsPitch = 0;
    static double oldSettingsRadius = 0;
    static glm::dvec3 oldSettingsTarget = {};

    static uint32_t screenshotCounter = NB_TOTAL_SCREENSHOTS;
    static bool buttonWasPressed = false;

    // Camera + background shared within one (perturbed, target) pair.
    static double pairYaw = 0;
    static double pairPitch = 0;
    static double pairRadius = 0;
    static vec4 pairBg = {};

    static CAABB mainAABB = {};

    static uint32_t old_width = VKRenderer::width;
    static uint32_t old_height = VKRenderer::height;

    static uint32_t INITIAL_ID = 1024;

    // Begin screenshots
    if(CuRastSettings::bruteForceRendering && !buttonWasPressed){
        buttonWasPressed = true;
        screenshotCounter = 0;

        // Save old settings
        oldSettingsBackgroundColor = CuRastSettings::background;
        oldSettingsIsLeftDown      = Runtime::controls->isLeftDown;
        oldSettingsScroll          = Runtime::mouseEvents.wheel_y;
        oldSettingsPosX            = Runtime::mouseEvents.pos_x;
        oldSettingsPosY            = Runtime::mouseEvents.pos_y;
        oldSettingsYaw             = Runtime::controls->yaw;
        oldSettingsPitch           = Runtime::controls->pitch;
        oldSettingsRadius          = Runtime::controls->radius;
        oldSettingsTarget          = Runtime::controls->target;

        // // Get the bounding box of the scene
        // CUdeviceptr main_octree = 0;
        // CIdAABB main_id = CINVALID_ID;
        // CGlobalVariables::Relationship main_relationship = {};
        // COPY_FROM_GPU(mainOctree, &main_octree, CUdeviceptr);
        // COctreeNode tmp = {};
        // const uint64_t pad =
        //     reinterpret_cast<uintptr_t>(&(tmp.aabb_index)) -
        //     reinterpret_cast<uintptr_t>(&tmp);
        // CUdeviceptr src_device = main_octree + pad;
        // CURuntime::assertCudaSuccess(
        //     cuMemcpyDtoH(&main_id, src_device, sizeof(CIdAABB))
        // );
        // src_device = reinterpret_cast<CUdeviceptr>(hostStaging.relationshipMap)
        //     + static_cast<CUdeviceptr>(main_id * sizeof(CGlobalVariables::Relationship))
        // ;
        // CURuntime::assertCudaSuccess(
        //     cuMemcpyDtoH(&main_relationship, src_device, sizeof(CGlobalVariables::Relationship))
        // );
        // mainAABB = main_relationship.aabb;

        for(auto& [id, node] : GpuVersion::updateNodes){
            // Only the RAM window of the node (its first points are on disk only)
            const CAABB node_aabb = GpuVersion::aabbsMap[id];
            for(uint32_t i = node->points_valid_from; i < node->node.points_counter; i++){
                const CPoint point = node->points[i].decode(node_aabb);
                mainAABB.mins.x = min(mainAABB.mins.x, point.position.x);
                mainAABB.mins.y = min(mainAABB.mins.y, point.position.y);
                mainAABB.mins.z = min(mainAABB.mins.z, point.position.z);
                mainAABB.maxs.x = max(mainAABB.maxs.x, point.position.x);
                mainAABB.maxs.y = max(mainAABB.maxs.y, point.position.y);
                mainAABB.maxs.z = max(mainAABB.maxs.z, point.position.z);
            }
        }

        // println("HOST: .mins = ({}, {}, {}), .maxs = ({}, {}, {})",
        //     mainAABB.mins.x, mainAABB.mins.y, mainAABB.mins.z,
        //     mainAABB.maxs.x, mainAABB.maxs.y, mainAABB.maxs.z
        // );
        // throw(EXIT_FAILURE);

        for(int i = INITIAL_ID; i <= 10'000'000; i++){
			fs::create_directories("./screenshots");
			std::string path = format("./screenshots/id_{}_res_{}x{}_perturbed.png",
                i, VKRenderer::width, VKRenderer::height
            );
            INITIAL_ID = i;
			if(!fs::exists(path)) break;
		}


        GpuVersion::isTakingScreenshots = true;
    }

    // Reset after screenshots are done
    if(buttonWasPressed && screenshotCounter == NB_TOTAL_SCREENSHOTS){
        Runtime::controls->isLeftDown = oldSettingsIsLeftDown;
        Runtime::mouseEvents.wheel_y  = oldSettingsScroll;
        Runtime::mouseEvents.pos_x    = oldSettingsPosX;
        Runtime::mouseEvents.pos_y    = oldSettingsPosY;
        CuRastSettings::background    = oldSettingsBackgroundColor;

        Runtime::controls->yaw    = oldSettingsYaw;
        Runtime::controls->pitch  = oldSettingsPitch;
        Runtime::controls->radius = oldSettingsRadius;
        Runtime::controls->target = oldSettingsTarget;
        Runtime::controls->update();

        buttonWasPressed = false;
        CuRastSettings::bruteForceRendering = false;

        VKRenderer::width = old_width;
        VKRenderer::height = old_height;

        GpuVersion::isTakingScreenshots = false;
    }

    // If screenshots
    if(screenshotCounter < NB_TOTAL_SCREENSHOTS){
        fs::create_directories("./screenshots");

        // We drive yaw/pitch/radius directly now, so no fake dragging needed,
        // and zero out any leftover real scroll so it can't sneak a zoom in
        // on a frame while we wait for the screenshot request to be handled.
        Runtime::controls->isLeftDown = false;
        Runtime::mouseEvents.wheel_x = 0;
        Runtime::mouseEvents.wheel_y = 0;

        vec3 aabbMin = mainAABB.mins;
        vec3 aabbMax = mainAABB.maxs;
        glm::dvec3 center = glm::dvec3((aabbMin + aabbMax) * 0.5f);
        double diagonal = double(glm::length(aabbMax - aabbMin));

        uint32_t pairId = screenshotCounter / (2*NB_RESOLUTIONS) + INITIAL_ID;

        if(screenshotCounter % (2*NB_RESOLUTIONS) == 0){
            // First half of the pair: roll a fresh random sphere radius and a
            // random position on that sphere, plus a random background. This
            // camera gets reused by the matching "target" shot right after it.
            double u1 = double(rand()) / double(RAND_MAX);
            double u2 = double(rand()) / double(RAND_MAX);
            double u3 = double(rand()) / double(RAND_MAX);

            double radiusFactor = MIN_RADIUS_FACTOR + u1 * (MAX_RADIUS_FACTOR - MIN_RADIUS_FACTOR);
            pairRadius = radiusFactor * diagonal;

            pairYaw = u2 * TWO_PI;
            // uniform sampling on the sphere surface (avoids bunching near the poles)
            pairPitch = std::asin(2.0 * u3 - 1.0);

            // pairBg.r = float(double(rand()) / double(RAND_MAX));
            // pairBg.g = float(double(rand()) / double(RAND_MAX));
            // pairBg.b = float(double(rand()) / double(RAND_MAX));
            pairBg.r = 1.0f;
            pairBg.g = 1.0f;
            pairBg.b = 1.0f;
            pairBg.a = 1.0f;

            Runtime::controls->target = center;
            Runtime::controls->radius = pairRadius;
            Runtime::controls->yaw    = pairYaw;
            Runtime::controls->pitch  = pairPitch;
            Runtime::controls->update();

            randomOffset = 1 + rand();

            VKRenderer::width = old_width;
            VKRenderer::height = old_height;
            CuRastSettings::background = pairBg;

            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_perturbed.png",
                    pairId,
                    VKRenderer::width, VKRenderer::height
                )
            );

        } else if(screenshotCounter % (2*NB_RESOLUTIONS) == NB_RESOLUTIONS) {
            // Second half of the pair: ground-truth shot, same camera and
            // background as the perturbed shot above — only voxelsPointsPerAxis differs.
            Runtime::controls->target = center;
            Runtime::controls->radius = pairRadius;
            Runtime::controls->yaw    = pairYaw;
            Runtime::controls->pitch  = pairPitch;
            Runtime::controls->update();

            randomOffset = 0;

            VKRenderer::width = old_width;
            VKRenderer::height = old_height;
            CuRastSettings::background = pairBg;

            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_target.png",
                    pairId,
                    VKRenderer::width, VKRenderer::height
                )
            );
        } else if(screenshotCounter % (2*NB_RESOLUTIONS) < NB_RESOLUTIONS) {
            VKRenderer::width = (old_width >> (screenshotCounter % (2*NB_RESOLUTIONS)));
            VKRenderer::height = (old_height >> (screenshotCounter % (2*NB_RESOLUTIONS)));
            CuRastSettings::background = pairBg;

            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_perturbed.png",
                    pairId,
                    VKRenderer::width, VKRenderer::height
                )
            );
        } else if(screenshotCounter % (2*NB_RESOLUTIONS) > NB_RESOLUTIONS) {
            VKRenderer::width = (old_width >> (screenshotCounter % NB_RESOLUTIONS));
            VKRenderer::height = (old_height >> (screenshotCounter % NB_RESOLUTIONS));
            CuRastSettings::background = pairBg;

            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_target.png",
                    pairId,
                    VKRenderer::width, VKRenderer::height
                )
            );
        }

        screenshotCounter++;
    }
}


















/// For another project
void GpuVersion::takeSingleScreenShot(){
    static uint32_t NB_SCREENSHOTS = 4;
    static uint32_t NB_TOTAL_SCREENSHOTS = NB_SCREENSHOTS * 2;

    static bool oldSettingsIsLeftDown = false;
    static double oldSettingsScroll = 0;
    static double oldSettingsPosX = 0;
    static double oldSettingsPosY = 0;
    static double oldSettingsYaw = 0;
    static double oldSettingsPitch = 0;
    static double oldSettingsRadius = 0;
    static glm::dvec3 oldSettingsTarget = {};

    static uint32_t screenshotCounter = NB_TOTAL_SCREENSHOTS;
    static bool buttonWasPressed = false;

    static uint32_t old_width = VKRenderer::width;
    static uint32_t old_height = VKRenderer::height;

    static uint32_t cpt = 0;
    static std::vector<int32_t> density = {};

    static uint32_t INITIAL_ID = 0;
    static int32_t old_lod = -1;

    // Begin screenshots
    if(CuRastSettings::bruteForceRendering && !buttonWasPressed){
        buttonWasPressed = true;
        screenshotCounter = 0;

        oldSettingsIsLeftDown      = Runtime::controls->isLeftDown;
        oldSettingsScroll          = Runtime::mouseEvents.wheel_y;
        oldSettingsPosX            = Runtime::mouseEvents.pos_x;
        oldSettingsPosY            = Runtime::mouseEvents.pos_y;
        oldSettingsYaw             = Runtime::controls->yaw;
        oldSettingsPitch           = Runtime::controls->pitch;
        oldSettingsRadius          = Runtime::controls->radius;
        oldSettingsTarget          = Runtime::controls->target;
        old_lod                    = CuRastSettings::debugLodToRender;

        for(int i = INITIAL_ID; i <= 10'000'000; i++){
            fs::create_directories("./screenshots");
            std::string path = format("./screenshots/id_{}_res_{}x{}_target.png",
                i, VKRenderer::width, VKRenderer::height
            );
            INITIAL_ID = i;
            if(!fs::exists(path)) break;
        }

        NB_SCREENSHOTS = CuRastSettings::lastScreenshotValue - CuRastSettings::firstScreenshotValue + 1;
        NB_TOTAL_SCREENSHOTS = NB_SCREENSHOTS * 2; // just perturbed + target per id
        density.resize(NB_SCREENSHOTS);
        std::iota(density.begin(), density.end(), CuRastSettings::firstScreenshotValue);

        CuRastSettings::useMultiScale = true;
        GpuVersion::isTakingScreenshots = true;
        cpt = 0;
    }

    // Reset after screenshots are done
    if(buttonWasPressed && screenshotCounter == NB_TOTAL_SCREENSHOTS){
        Runtime::controls->isLeftDown = oldSettingsIsLeftDown;
        Runtime::mouseEvents.wheel_y  = oldSettingsScroll;
        Runtime::mouseEvents.pos_x    = oldSettingsPosX;
        Runtime::mouseEvents.pos_y    = oldSettingsPosY;
        CuRastSettings::debugLodToRender = old_lod;

        Runtime::controls->yaw    = oldSettingsYaw;
        Runtime::controls->pitch  = oldSettingsPitch;
        Runtime::controls->radius = oldSettingsRadius;
        Runtime::controls->target = oldSettingsTarget;
        Runtime::controls->update();

        VKRenderer::width  = old_width;
        VKRenderer::height = old_height;

        CuRastSettings::useMultiScale       = false;
        CuRastSettings::bruteForceRendering = false;
        GpuVersion::isTakingScreenshots     = false;
        buttonWasPressed = false;
    }

    if(screenshotCounter < NB_TOTAL_SCREENSHOTS){
        fs::create_directories("./screenshots");

        Runtime::controls->isLeftDown = false;
        Runtime::mouseEvents.wheel_x  = 0;
        Runtime::mouseEvents.wheel_y  = 0;

        Runtime::controls->yaw    = oldSettingsYaw;
        Runtime::controls->pitch  = oldSettingsPitch;
        Runtime::controls->radius = oldSettingsRadius;
        Runtime::controls->target = oldSettingsTarget;
        Runtime::controls->update();

        VKRenderer::width  = old_width;
        VKRenderer::height = old_height;

        uint32_t pairId   = screenshotCounter / 2 + INITIAL_ID;
        bool isPerturbed  = (screenshotCounter % 2 == 0);

        if(isPerturbed){
            CuRastSettings::debugLodToRender = int32_t(1 << density[cpt]);
            cpt++;
            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_perturbed.png",
                    pairId, old_width, old_height)
            );
        } else {
            CuRastSettings::debugLodToRender = -1;
            CuRastSettings::requestScreenshot = std::make_shared<string>(
                format("./screenshots/id_{}_res_{}x{}_target.png",
                    pairId, old_width, old_height)
            );
        }

        screenshotCounter++;
    }
}


std::string GpuVersion::getGpuMemoryUsage() {
    cudaDeviceSynchronize();

    // https://forums.developer.nvidia.com/t/best-way-to-report-memory-consumption-in-cuda/21042
    uint64_t free_byte, total_byte = 0;
    double free_db, total_db, used_db = 0.;

    CURuntime::assertCudaSuccess(cuMemGetInfo(&free_byte, &total_byte));
    free_db = (double)free_byte; total_db = (double)total_byte; used_db = total_db - free_db;
    free_db /= (1024 * 1024); total_db /= (1024 * 1024); used_db /= (1024 * 1024);
    return format("    Total: {:L} Mb\n    InUse: {:L} Mb\n    Available: {:L} Mb",
        total_db, used_db, free_db
    );
}

std::string GpuVersion::formatMemSize(uint64_t size_bytes, uint32_t pad){
    uint64_t nb_bytes = size_bytes;
    uint64_t nb_tbs = uint64_t(floor(nb_bytes / 1'024 / 1'024 / 1'024 / 1'024));
    nb_tbs = clamp(nb_tbs, uint64_t(0), uint64_t(999));
    nb_bytes -= nb_tbs * 1'024 * 1'024 * 1'024 * 1'024;
    uint64_t nb_gbs = uint64_t(floor(nb_bytes / 1'024 / 1'024 / 1'024));
    nb_gbs = clamp(nb_gbs, uint64_t(0), uint64_t(999));
    nb_bytes -= nb_gbs * 1'024 * 1'024 * 1'024;
    uint64_t nb_mbs = uint64_t(floor(nb_bytes / 1'024 / 1'024));
    nb_mbs = clamp(nb_mbs, uint64_t(0), uint64_t(999));
    nb_bytes -= nb_mbs * 1'024 * 1'024;
    uint64_t nb_kbs = uint64_t(floor(nb_bytes / 1'024));
    nb_kbs = clamp(nb_kbs, uint64_t(0), uint64_t(999));
    nb_bytes -= nb_kbs * 1'024;
    nb_bytes = clamp(nb_bytes, uint64_t(0), uint64_t(999));

    std::string pad_tbs = std::string(max(int32_t(pad - 20), 0), ' ');
    std::string pad_gbs = std::string(max(int32_t(pad - 15), 0), ' ');
    std::string pad_mbs = std::string(max(int32_t(pad - 10), 0), ' ');
    std::string pad_kbs = std::string(max(int32_t(pad - 5), 0), ' ');
    std::string pad_bs  = std::string(max(int32_t(pad), 0), ' ');
    if(nb_tbs){return format("{}{:3L}T {:3L}G {:3L}M {:3L}k {:3L}b", pad_tbs, nb_tbs, nb_gbs, nb_mbs, nb_kbs, nb_bytes);}
    if(nb_gbs){return format("{}{:3L}G {:3L}M {:3L}k {:3L}b", pad_gbs, nb_gbs, nb_mbs, nb_kbs, nb_bytes);}
    if(nb_mbs){return format("{}{:3L}M {:3L}k {:3L}b", pad_mbs, nb_mbs, nb_kbs, nb_bytes);}
    if(nb_kbs){return format("{}{:3L}k {:3L}b", pad_kbs, nb_kbs, nb_bytes);}
    return format("{}{:3L}b", pad_bs, nb_bytes);
}