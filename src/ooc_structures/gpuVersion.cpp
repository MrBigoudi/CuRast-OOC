#include "gpuVersion.h"
#include <bit>

#include "loader.h"
#include "outOfCore.h"
#include "renderer.h"

void HostStorageNode::init(){
    uint32_t node_count = OocSimLodSettings::LRU_CPU_CACHE_SIZE // Cache size
        + OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE    // Current update loaded node points
        + OocSimLodSettings::MAX_NB_NODES_TO_EXCHANGE    // Current update stored node points
    ;
    // MAX_POINTS_PER_LEAF points, MAX_VOXELS_PER_NODE voxels (an inner node may need many more voxels)
    points_allocator_update.init(node_count, OocSimLodSettings::MAX_POINTS_PER_LEAF);
    voxels_allocator_update.init(node_count, OocSimLodSettings::MAX_VOXELS_PER_NODE);
}

void HostStorageNode::destroy(){
    points_allocator_update.destroy();
    voxels_allocator_update.destroy();
}

void HostStorageNode::deallocate(){
    switch(owner) {
        case Update:
            points_allocator_update.deallocate(points);
            voxels_allocator_update.deallocate(voxels);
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
    // Every node id ever created (relationship map, flags, per node arrays of the renderer)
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
    // The host keeps at most MAX_VOXELS_PER_NODE voxels per node (`storeNodes', `attach'): more
    // can never be exchanged usefully, whatever `MAX_NB_VOXELS_CHUNKS_TO_EXCHANGE' says
    hostStaging.maxNbVoxelsChunksPerExchangedNode = std::min(
        OocSimLodSettings::MAX_NB_VOXELS_CHUNKS_TO_EXCHANGE,
        (OocSimLodSettings::MAX_VOXELS_PER_NODE + OocSimLodSettings::NB_VOXELS_PER_CHUNK - 1) / OocSimLodSettings::NB_VOXELS_PER_CHUNK
    );

    hostStaging.maxNbBatches = OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE;
    hostStaging.maxBatchSize = OocSimLodSettings::MAX_POINTS_PER_BATCHES;

    hostStaging.updatesCacheSize = OocSimLodSettings::LRU_UPDATES_CACHE_SIZE;
    hostStaging.updatesCacheKept = OocSimLodSettings::LRU_UPDATES_CACHE_SIZE;

    hostStaging.maxNbSpilledPoints = OocSimLodSettings::MAX_NB_SPILLING_POINTS;
    // A spilling node is resident; its point chunks are full except its last one
    hostStaging.maxNbSpillingNodes = std::min(hostStaging.maxNbSpilledPoints, hostStaging.maxNbResidentNodes);
    hostStaging.maxNbSpillingChunks =
        (hostStaging.maxNbSpilledPoints + OocSimLodSettings::NB_POINTS_PER_CHUNK - 1) / OocSimLodSettings::NB_POINTS_PER_CHUNK
        + hostStaging.maxNbSpillingNodes;
    hostStaging.maxNbBacklogVoxels = OocSimLodSettings::MAX_NB_BACKLOG_VOXELS;
    hostStaging.maxPointsPerLeaf = OocSimLodSettings::MAX_POINTS_PER_LEAF;
    hostStaging.maxVoxelsPerNode = OocSimLodSettings::MAX_VOXELS_PER_NODE;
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

    CURuntime::assertCudaSuccess(cuEventCreate(&eventLoadingComplete, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventStoringComplete, CU_EVENT_DISABLE_TIMING));

    hostCache = new CLRUCache(OocSimLodSettings::LRU_CPU_CACHE_SIZE);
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

    MAX_NB_VOXELS = hostStaging.maxNbVoxelsChunksPerExchangedNode * OocSimLodSettings::NB_VOXELS_PER_CHUNK;
    HostStorageNode::init();
    GpuVersionUI::init();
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

        // Voxels of an evicted node (device -> host, and appended to its render cache entry)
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
        "./src/kernels/ooc/render.cu",
        "./src/kernels/ooc/framebuffer.cu"
    });

    // The modules are loaded now (code, static device data): measure the memory left again and derive
    // the buffer sizes from it (`init_default' always starts from the values of the toml file)
    if(OocSimLodSettings::DERIVE_AUTOMATIC_PROPERTIES){
        OocSimLodSettings::init_memory_properties();
        OocSimLodSettings::init_default();
    }

    CURuntime::assertCudaSuccess(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    initConstraints(editor, context);
    initHostSide(editor, context);
    initBuffers(editor, context);
    initAllocators(editor, context, &stream);
    OctreeRenderer::init();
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
    // The detached threads use the host buffers freed below: the streaming readers of the renderer
    // (upload staging, host RAM nodes), the load / store deserialization threads and the host cache
    // serialization thread (host RAM nodes, freed by `HostStorageNode::destroy'). Wait for all of them
    OctreeRenderer::waitForReaders();
    while(!isDoneDeserializingForLoading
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

    CURuntime::assertCudaSuccess(cuEventDestroy(eventLoadingComplete));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventStoringComplete));

    OctreeRenderer::destroy();
    LoaderGpuVersion::destroy();
    // The host nodes waiting to be freed (`hostCacheToFree') are freed with their pools
    hostCacheToFree.clear();
    hostCacheToSerialise.clear();
    HostStorageNode::destroy();
    OctreeNodeSerializable::destroy();
    GpuVersionUI::destroy();

    cudaDeviceSynchronize();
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
    // these nodes now start at 0 (main thread: the renderer streaming reads `*_valid_from' here too)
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
    // The spilled points are in their leaves now: no longer drawn from the spilled buffer
    prog->launch("kernel_simlod_insertion_part_3_done", {}, OptionalLaunchSettings{.gridsize = 1, .blocksize = 1});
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
        // The eviction pass also appends the evicted data to the render cache entries (see RenderInterface.h)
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
        // (the nodes drawn stay drawn: the eviction pass appended their data to the render cache)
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
        // on disk: the octree update never needs them back, the renderer streaming reads them there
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
        // Its counters run ahead of the device->host copies below: the renderer streaming keeps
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
            cur_node->node.voxels_counter = min(OocSimLodSettings::MAX_VOXELS_PER_NODE, new_counter);
            if(new_counter > OocSimLodSettings::MAX_VOXELS_PER_NODE){
                // Not expected: the device never sends more voxels than the host keeps (it caps them
                // itself, so that its stored counts match the host data, see the eviction pass).
                // These voxels (and so their occupancy cells) are dropped. Printed once.
                static bool has_warned = false;
                if(!has_warned){
                    println("INFO: node {} has {} voxels but at most {} are stored per node; its children will be drawn instead of its voxels (further cases not reported)",
                        id, new_counter, OocSimLodSettings::MAX_VOXELS_PER_NODE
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

}









/// True if every host RAM node (`updateNodes') is complete right now: their counters can be trusted
/// (see `GpuVersion::refreshHostNodesReadableCounts'). Their buffers are written by:
///  - the load / store deserialization threads (they only fill freshly created nodes),
///  - the device->host copies of `storeNodes' (tracked by `eventStoringComplete'); their counters
///    are increased on the main thread BEFORE the copies complete.
/// The serialization thread of `updateHostCache' only reads them (and writes the `*_last_stored'
/// fields, not read by the renderer streaming); the buffers are only freed on the main thread, once
/// no streaming reader copies a host RAM node (`finishHostCacheWrite').
bool GpuVersion::canReadUpdateNodes(){
    if(!isDoneDeserializingForLoading || !isDoneDeserializingForStoring){ return false; }
    if(hasStartedSynchronisingEventInStoreNodes){ return false; }
    const CUresult res = cuEventQuery(eventStoringComplete);
    if(res == CUDA_ERROR_NOT_READY){ return false; }
    CURuntime::assertCudaSuccess(res);
    return true;
}


void GpuVersion::refreshHostNodesReadableCounts(){
    if(hostNodesNotReadable.empty()){return;}
    // Some node may be filled right now (deserialisation, device->host copy): its counters can't be
    // trusted yet. The readable counts stay where they are (a complete prefix) until the next call
    if(!canReadUpdateNodes()){return;}
    for(const CIdAABB id : hostNodesNotReadable){
        auto it = updateNodes.find(id);
        if(it == updateNodes.end() || !it->second){continue;}   // left host RAM since
        HostStorageNode& node = *it->second;
        node.readable_points = node.node.points_counter;
        node.readable_voxels = node.node.voxels_counter;
    }
    hostNodesNotReadable.clear();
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
    // (The streaming readers may still be copying host RAM nodes: no buffer is freed here anymore,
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
        // were last written). They stay in `updateNodes' meanwhile, readable by the renderer streaming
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
    // node once). Only reads the host nodes (and writes their `*_last_stored' fields): the streaming
    // readers may copy them meanwhile, the octree update waits for this write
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

        // 1. Publish the written nodes for the renderer streaming (their data is on disk now)
        {
            std::lock_guard<std::mutex> lock(storedNodesDiskMtx);
            for(uint32_t k = 0; k < hostCacheToSerialise.size(); k++){
                const CIdAABB id = hostCacheToSerialise[k]->node.aabb_index;
                storedNodesDiskCounters[id] = hostCacheWrittenCounters[k];
            }
        }
        for(const std::shared_ptr<HostStorageNode>& node : hostCacheToSerialise){
            storedNodes.insert(node->node.aabb_index);
        }

        // 2. Only then take them out of host RAM: from now on they are read from disk (renderer)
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

    // 3. Give their buffers back to the pinned allocators once no streaming reader can be copying
    //    them: an upload prepared before step 2 may still hold them in its tasks; the ones prepared
    //    after can't see them anymore (not in `updateNodes')
    if(!hostCacheToFree.empty()){
        if(streamPendingUpdateNodeCopies.load() > 0){return false;}
        for(std::shared_ptr<HostStorageNode>& node : hostCacheToFree){
            node->deallocate();
        }
        hostCacheToFree.clear();
    }
    return true;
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
    // (renderer streaming) or modifies it (octree update). Until it is done, no host node is created
    // or modified: the written nodes are still in `updateNodes' and their buffers in the pinned pools
    const bool is_host_cache_write_finished = finishHostCacheWrite();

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
        if(*(bool*)isDoneLoading && *(bool*)isDoneStoring && *(bool*)isDoneIterating){
            octreeUpdateBottomUp(editor, context);
        }
    }

    if(*(bool*)isUpdating){
        if(!hasStartedStoring && isDoneSynchronisingEventInStoreNodes && *(bool*)isDoneStoring){
            octreeUpdateSimLOD(editor, context);
            if(hasStartedLoading){return;}
            // if(!isDoneDeserializingForLoading){return;}
        }

        if(!hasStartedLoading && *(bool*)isDoneLoading && *(bool*)isDoneIterating){
            // The nodes drawn never wait for the eviction: their data is appended to the render cache
            // by the eviction pass itself (see RenderInterface.h)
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
    // Level of detail, render cache, streaming and the points not inserted yet (see renderer.cpp)
    OctreeRenderer::render(target);
    updateHostCache();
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
            // background as the perturbed shot above.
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