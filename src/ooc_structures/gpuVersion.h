#pragma once

#include "CuRast.h"
#include "../kernels/ooc/GpuVersionInterface.h"
#include "../kernels/ooc/GpuVersionAllocator.h"

#include <list>
#include <unordered_set>

struct LoaderGpuVersion;
struct HostStorageNode;

/// The LRU caches for the nodes
/// https://www.geeksforgeeks.org/dsa/lru-cache-implementation-using-double-linked-lists/ + ChatGPT
struct CLRUCache {
	const uint32_t CACHE_SIZE;
    std::list<CIdAABB> cache;
    std::unordered_map<CIdAABB, std::list<CIdAABB>::iterator> cache_map;

    CLRUCache(uint32_t cache_size) : CACHE_SIZE(cache_size) {
        cache_map.reserve(CACHE_SIZE);
    }

    CIdAABB add(const CIdAABB& aabb_index) {
        // Already present: make it most recently used
        auto map_it = cache_map.find(aabb_index);

        if(map_it != cache_map.end()){
            cache.splice(cache.begin(), cache, map_it->second);
            return CINVALID_ID;
        }

        CIdAABB removed = CINVALID_ID;
        // Evict least recently used
        if (cache_map.size() >= CACHE_SIZE) {
            auto lru_it = std::prev(cache.end());
            removed = *lru_it;
            cache_map.erase(removed);
            cache.erase(lru_it);
        }

        // Add as most recently used
        cache.push_front(aabb_index);
        cache_map[aabb_index] = cache.begin();
        return removed;
    }

    bool contains(const CIdAABB& aabb_index) {
        return cache_map.contains(aabb_index);
    }

    uint32_t getSize() const {
        return static_cast<uint32_t>(cache_map.size());
    }

    void remove(const CIdAABB& aabb_index){
        // Already present: remove it
        auto map_it = cache_map.find(aabb_index);
        if(map_it != cache_map.end()){
            cache.erase(map_it->second);
            cache_map.erase(aabb_index);
        }
    }
};


struct GpuVersionUI {
    static inline uint32_t lastNbTotalUpdates = 0;
    static inline uint32_t nbTotalUpdates = 0;

    // Current update values
    static inline uint64_t nbNewPointsThisUpdate = 0;
	static inline uint64_t nbNewVoxelsThisUpdate = 0;
	static inline uint32_t nbNewNodesThisUpdate = 0;
	static inline uint32_t nbLoadedNodesThisUpdate = 0;
	static inline uint32_t nbStoredNodesThisUpdate = 0;
	static inline uint32_t nbSplitNodesThisUpdate = 0;
	static inline uint32_t nbDeletedNodesThisUpdate = 0;
	static inline uint32_t nbDeletedChunksThisUpdate = 0;
	static inline uint32_t nbDeletedGridsThisUpdate = 0;
	static inline uint32_t nbNewChunksThisUpdate = 0;
	static inline uint32_t nbNewGridsThisUpdate = 0;

    // Values
    static inline uint32_t currentNbNodes = 0;
	static inline uint32_t currentNbChunks = 0;
	static inline uint32_t currentNbGrids = 0;
    static inline uint64_t currentNbPoints = 0;
    static inline uint64_t currentNbVoxels = 0;

    static inline uint64_t nbTotalPoints = 0;
    static inline uint64_t nbTotalVoxels = 0;
    static inline uint32_t nbTotalNewNodes = 0;
    static inline uint32_t nbTotalNewGrids = 0;
    static inline uint32_t nbTotalNewChunks = 0;
    static inline uint32_t nbTotalDeletedNodes = 0;
    static inline uint32_t nbTotalDeletedGrids = 0;
    static inline uint32_t nbTotalDeletedChunks = 0;
    static inline uint32_t nbTotalLoadedNodes = 0;
    static inline uint32_t nbTotalSplitNodes = 0;
    static inline uint32_t nbTotalStoredNodes = 0;

    // Flow rates
    static inline uint64_t maxNbNewPointsPerUpdate = 0;
    static inline uint64_t minNbNewPointsPerUpdate = 0;
    static inline uint64_t avgNbNewPointsPerUpdate = 0;

    static inline uint64_t maxNbNewVoxelsPerUpdate = 0;
    static inline uint64_t minNbNewVoxelsPerUpdate = 0;
    static inline uint64_t avgNbNewVoxelsPerUpdate = 0;

    static inline uint32_t maxNbNewNodesPerUpdate = 0;
    static inline uint32_t minNbNewNodesPerUpdate = 0;
    static inline uint32_t avgNbNewNodesPerUpdate = 0;

    static inline uint32_t maxNbNewGridsPerUpdate = 0;
    static inline uint32_t minNbNewGridsPerUpdate = 0;
    static inline uint32_t avgNbNewGridsPerUpdate = 0;

    static inline uint32_t maxNbNewChunksPerUpdate = 0;
    static inline uint32_t minNbNewChunksPerUpdate = 0;
    static inline uint32_t avgNbNewChunksPerUpdate = 0;

    static inline uint32_t maxNbLoadedNodesPerUpdate = 0;
    static inline uint32_t minNbLoadedNodesPerUpdate = 0;
    static inline uint32_t avgNbLoadedNodesPerUpdate = 0;

    static inline uint32_t maxNbStoredNodesPerUpdate = 0;
    static inline uint32_t minNbStoredNodesPerUpdate = 0;
    static inline uint32_t avgNbStoredNodesPerUpdate = 0;

    static inline uint32_t maxNbSplitNodesPerUpdate = 0;
    static inline uint32_t minNbSplitNodesPerUpdate = 0;
    static inline uint32_t avgNbSplitNodesPerUpdate = 0;

    static inline uint32_t maxNbDeletedNodesPerUpdate = 0;
    static inline uint32_t minNbDeletedNodesPerUpdate = 0;
    static inline uint32_t avgNbDeletedNodesPerUpdate = 0;

    static inline uint32_t maxNbDeletedGridsPerUpdate = 0;
    static inline uint32_t minNbDeletedGridsPerUpdate = 0;
    static inline uint32_t avgNbDeletedGridsPerUpdate = 0;

    static inline uint32_t maxNbDeletedChunksPerUpdate = 0;
    static inline uint32_t minNbDeletedChunksPerUpdate = 0;
    static inline uint32_t avgNbDeletedChunksPerUpdate = 0;

    static inline uint32_t maxNbUpdatesPerSecond = 0;
    static inline uint32_t minNbUpdatesPerSecond = 0;
    static inline uint32_t avgNbUpdatesPerSecond = 0;


    // Timers
    static inline std::chrono::time_point<std::chrono::high_resolution_clock> lastUpdateStart;
    static inline std::chrono::time_point<std::chrono::high_resolution_clock> firstUpdateStart;

    /// Mirror of the UI block of `CGlobalVariables' (same order, same types; checked in gpuVersion.cpp)
    struct UIStats {
        uint64_t nbTotalPoints;
        uint64_t nbTotalVoxels;
        uint64_t currentNbPoints;
        uint64_t currentNbVoxels;
        uint64_t nbNewPointsThisUpdate;
        uint64_t nbNewVoxelsThisUpdate;
        uint32_t nbTotalUpdates;
        uint32_t curNbNodes;
        uint32_t currentNbChunks;
        uint32_t currentNbGrids;
        uint32_t nbTotalNewNodes;
        uint32_t nbTotalNewGrids;
        uint32_t nbTotalNewChunks;
        uint32_t nbTotalDeletedNodes;
        uint32_t nbTotalDeletedGrids;
        uint32_t nbTotalDeletedChunks;
        uint32_t nbTotalLoadedNodes;
        uint32_t nbTotalSplitNodes;
        uint32_t nbTotalStoredNodes;
        uint32_t nbNewNodesThisUpdate;
        uint32_t nbLoadedNodesThisUpdate;
        uint32_t nbStoredNodesThisUpdate;
        uint32_t nbSplitNodesThisUpdate;
        uint32_t nbDeletedNodesThisUpdate;
        uint32_t nbDeletedChunksThisUpdate;
        uint32_t nbDeletedGridsThisUpdate;
        uint32_t nbNewChunksThisUpdate;
        uint32_t nbNewGridsThisUpdate;
    };
    static inline UIStats* pinnedStats = nullptr;
    static inline CUevent eventStatsReady;
    static inline bool statsCopyInFlight = false;
    static inline CUstream uiStream;

    static void update();
    static void init();
    static void destroy();
    static void kickoffStatsCopy();
};






struct GpuVersion {
	static inline CudaModularProgram* prog = nullptr;
    static inline CGlobalVariables hostStaging = {};
    static inline CUdeviceptr deviceStaging = 0;
    static inline CUstream stream;
    static inline uint64_t totalAllocatedMemory = 0;
    static inline bool isTakingScreenshots = false;
	static inline bool mainLoopIsTerminating = false;
	static std::string getGpuMemoryUsage();
	static std::string formatMemSize(uint64_t size_bytes, uint32_t pad = 0);

    static inline std::vector<CIdAABB> parentsMap = {};
    static inline std::vector<CAABB> aabbsMap = {};

    
    // CPU cache
    /// The host cache is write-back: a node is written to disk only when it leaves `hostCache' (and
    /// only what it gained since it was last written). While it is in the cache, its host RAM copy
    /// (`updateNodes') is the reference: the octree update and the renderer streaming read it there
    /// (see `finishHostCacheWrite' and `refreshHostNodesReadableCounts' below)
    static inline CLRUCache* hostCache = nullptr;
    static inline std::unordered_map<CIdAABB, std::shared_ptr<HostStorageNode>> updateNodes = {};
    static void updateHostCache();
    /// `hostCache->add', recording the id it evicts (see `hostCacheEvictedIds')
    static void hostCacheAdd(CIdAABB id);
    /// What `updateHostCache' has to look at (main thread only), instead of every host RAM node:
    /// the ids evicted from `hostCache' since its last pass (written and freed if they are not back
    /// in it), and the nodes created or written by `storeNodes' since (only checked to still be in
    /// the cache: write-back, a node is not written while it is cached)
    static inline std::vector<CIdAABB> hostCacheEvictedIds = {};
    static inline std::unordered_set<CIdAABB> hostCacheDirtyIds = {};
    /// Write `hostCacheToSerialise' (the nodes leaving the host cache) and record what was written in
    /// `hostCacheWrittenCounters'. Runs on its own thread; it publishes nothing and frees nothing:
    /// the main thread does it afterwards (`finishHostCacheWrite')
    static void serialiseHostCacheNodes();
    static inline std::atomic<bool> isDoneUpdatingHostCache = true;

    // Stored nodes
    static inline std::unordered_set<CIdAABB> storedNodes = {}; 
    static inline std::unordered_set<CIdAABB> currentlyInUpdatesCache = {}; 
    /// One per node id: guards the files of the node (written by `serialiseHostCacheNodes', read by the
    /// octree update and by the renderer streaming) and its `OctreeNodeSerializable::metadata'
    static inline std::vector<std::mutex> storedNodesMtx = {};
    static inline std::mutex storedNodesDiskMtx;

    /// Number of points / voxels written on disk for each stored node
    /// Only published once the data is entirely written (protected by `storedNodesDiskMtx')
    /// The files are append-only, so these many elements can always be read from them afterwards
    struct StoredNodeCounters {
        uint32_t nb_points = 0;
        uint32_t nb_voxels = 0;
    };
    static inline std::unordered_map<CIdAABB, StoredNodeCounters> storedNodesDiskCounters = {};

    /// Counters written by the last `serialiseHostCacheNodes', in the order of `hostCacheToSerialise'
    static inline std::vector<StoredNodeCounters> hostCacheWrittenCounters = {};
    /// A write of `hostCacheToSerialise' was started and not finished on the main thread yet
    static inline bool isHostCacheWritePending = false;
    /// Nodes that left the host cache and were written: their buffers are given back to the pinned
    /// allocators once no streaming reader copies a host RAM node anymore (`streamPendingUpdateNodeCopies')
    static inline std::vector<std::shared_ptr<HostStorageNode>> hostCacheToFree = {};
    /// Main thread. Once the write thread is done: publish the written nodes for the renderer
    /// streaming (on-disk counters, `storedNodes'), take them out of `updateNodes' (in that order: a
    /// node is always readable from RAM or from disk), and free their buffers as soon as no
    /// streaming reader can be reading them
    /// Returns true when nothing is left to do (the octree update may create host nodes again)
    static bool finishHostCacheWrite();

    /// Host RAM nodes whose counters may be ahead of their `readable_*' counts (main thread only):
    /// created for a deserialisation, or receiving device data (`storeNodes')
    static inline std::unordered_set<CIdAABB> hostNodesNotReadable = {};
    /// Main thread: when no deserialisation and no device->host copy is in progress
    /// (`canReadUpdateNodes'), every host RAM node is complete: its `readable_*' counts catch up
    static void refreshHostNodesReadableCounts();
    /// True if every host RAM node is complete right now (see `refreshHostNodesReadableCounts')
    static bool canReadUpdateNodes();

    /// Host RAM nodes (`updateNodes') the streaming readers of the renderer still have to copy into
    /// their upload staging (they copy them first, see renderer.cpp). The buffers of the nodes that left
    /// the host cache are only freed once it is 0 (`finishHostCacheWrite')
    static inline std::atomic<uint32_t> streamPendingUpdateNodeCopies{0};

    /// Threads reading / writing the node files of the octree update (deserialisation for loading and
    /// storing, serialisation of the host cache): `OocSimLodSettings::DISK_IO_THREADS', 0 = automatic
    /// (a quarter of the cores, 1 to 8)
    static uint32_t nbDiskIoThreads();

    static inline std::vector<CUdeviceptr> exchangedPointsPointers = {};
	static inline std::vector<CUdeviceptr> exchangedVoxelsPointers = {};
	static inline std::vector<CUdeviceptr> exchangedLoadedVoxelsPointers = {};
	static inline void* batchesToAddPointsPointers = nullptr;
    static inline void* nbExchangedNodes = nullptr;
    static inline uint32_t curNbNodes = 0;
    static inline const uint32_t RESET = 0;

    static inline void* isDoneLoading = nullptr;
    static inline void* isDoneStoring = nullptr;
    static inline void* isDoneIterating = nullptr;
    static inline bool firstBatchSent = false;
    static inline void* isInitialised = nullptr;
    static inline void* isUpdating = nullptr;

    static inline std::atomic<bool> isDoneDeserializingForLoading = true;
    static inline bool hasStartedLoading = false;
    static inline uint32_t nbNodesToLoad = 0;
    static inline std::vector<CIdAABB> loadingToDeserialise = {};
    static inline std::atomic<bool> isDoneDeserializingForStoring = true;
    static inline bool hasStartedStoring = false;
    static inline uint32_t nbNodesToStore = 0;
    static inline std::vector<CIdAABB> storingToDeserialise = {};
    static inline bool isDoneSynchronisingStoringCompleteEvent = true;
    static inline bool hasStartedSynchronisingStoringCompleteEvent = false;
    /// Nodes leaving the host cache, written by `serialiseHostCacheNodes' (they stay in `updateNodes'
    /// until `finishHostCacheWrite')
    static inline std::vector<std::shared_ptr<HostStorageNode>> hostCacheToSerialise = {};
    static inline bool isDoneSynchronisingEventInStoreNodes = true;
    static inline bool hasStartedSynchronisingEventInStoreNodes = false;

    static inline void* exchangedIds = nullptr;
    static inline void* exchangedParentsIds = nullptr;
    static inline void* exchangedChildrenIds = nullptr;
    static inline void* exchangedAABBs = nullptr;
    static inline void* exchangedPointsCounters = nullptr;
    static inline void* exchangedVoxelsCounters = nullptr;

    static inline uint32_t randomOffset = 0;


    static inline CUevent eventLoadingComplete;
    static inline std::vector<CUmemcpyAttributes> batchLoadingAttributes = {
        CUmemcpyAttributes {
            .srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            .srcLocHint = {CU_MEM_LOCATION_TYPE_HOST},
            .dstLocHint = {CU_MEM_LOCATION_TYPE_DEVICE},
            .flags = CU_MEMCPY_FLAG_DEFAULT
        }
    };
    static inline std::vector<uint64_t> batchLoadingAttributesIndices = {0};

    static inline CUevent eventStoringComplete;
    static inline std::vector<CUmemcpyAttributes> batchStoringAttributes = {
        CUmemcpyAttributes {
            .srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            .srcLocHint = {CU_MEM_LOCATION_TYPE_DEVICE},
            .dstLocHint = {CU_MEM_LOCATION_TYPE_HOST},
            .flags = CU_MEMCPY_FLAG_DEFAULT
        }
    };
    static inline std::vector<uint64_t> batchStoringAttributesIndices = {0};
    static void storeNodes(uint32_t nb_nodes_to_store);
    static inline uint32_t MAX_NB_VOXELS = 0;

    static inline std::thread* updateHostCacheComplete = nullptr;



    /// Initialises everything needed on device memory
    static void init(CuRast* editor, CUcontext* context);
    static void destroy(CuRast* editor, CUcontext* context);
    static void updateOctree(CuRast* editor, CUcontext* context);
    /// Draw the octree and the points not inserted yet (see renderer.cpp)
    static void renderOctree(RenderTarget& target);

    /// For another project
    static void takeRandomScreenShots();
    static void takeSingleScreenShot();
    static void tryToCenterTarget();

    friend LoaderGpuVersion;

    template<typename T>
    static T* alloc(uint32_t size){
        CUdeviceptr new_ptr = 0;
        uint64_t real_size = size * sizeof(T);
        totalAllocatedMemory += real_size;
        CURuntime::assertCudaSuccess(cuMemAlloc(&new_ptr, real_size));
        pointers.push_back(new_ptr);
        return reinterpret_cast<T*>(new_ptr);
    }

    template<typename T>
    static void* allocHost(uint32_t size){
        void* new_ptr = nullptr;
        uint64_t real_size = size * sizeof(T);
        CURuntime::assertCudaSuccess(cuMemAllocHost(&new_ptr, real_size));
        return new_ptr;
    }

    /// Initial bounding volume of the octree root: the union of the header bounding boxes of the first
    /// dropped files, proposed by the loader before any of their batches is queued. Only the first
    /// proposal is kept; `octreeUpdateInit' uses it instead of measuring the first points
    static inline std::mutex initialAABBMtx;
    static inline bool hasInitialAABB = false;
    static inline glm::vec3 initialAABBMins = glm::vec3(0.0f);
    static inline glm::vec3 initialAABBMaxs = glm::vec3(0.0f);
    static void proposeInitialAABB(const glm::vec3& mins, const glm::vec3& maxs);

    private:
        static void octreeUpdateInit(CuRast* editor, CUcontext* context);
        static void octreeUpdateBottomUp(CuRast* editor, CUcontext* context);
        static void octreeUpdateSimLOD(CuRast* editor, CUcontext* context);
        static void octreeUpdateSimLODLoad(CuRast* editor, CUcontext* context);
        static void octreeUpdateSimLODCountSplit(CuRast* editor, CUcontext* context);
        static void octreeUpdateSimLODVoxelSampling(CuRast* editor, CUcontext* context);
        static void octreeUpdateSimLODInsertion(CuRast* editor, CUcontext* context);
        static void octreeUpdateCacheUpdate(CuRast* editor, CUcontext* context);
        static void octreeUpdateFillNewGrids(CuRast* editor, CUcontext* context);


        static inline std::vector<CUdeviceptr> pointers = {};
        static void initConstraints(CuRast* editor, CUcontext* context);
        static void initHostSide(CuRast* editor, CUcontext* context);
        static void initBuffers(CuRast* editor, CUcontext* context);
        static void initAllocators(CuRast* editor, CUcontext* context, CUstream* stream);


        /// `fill_word' >= 0: every 32-bit word of the pool memory is set to it (the occupancy pools hold
        /// empty maps / zero bricks, see `COccupancyMap')
        template<typename T>
        static CAllocatorPool<T>* allocAllocator(uint32_t size, AllocatorId type, int64_t fill_word = -1){
            uint64_t real_size = 0;

            CUdeviceptr allocator_ptr = 0;
            real_size = sizeof(CAllocatorPool<T>);
            totalAllocatedMemory += real_size;
            CURuntime::assertCudaSuccess(cuMemAlloc(&allocator_ptr, real_size));
            pointers.push_back(allocator_ptr);

            uint64_t alignment   = alignof(T);
            uint64_t aligned_size = sizeof(T) + ((alignment - (sizeof(T) % alignment)) % alignment);
            CUdeviceptr pool_ptr = 0;
            real_size = (uint64_t)size * aligned_size;
            totalAllocatedMemory += real_size;
            CURuntime::assertCudaSuccess(cuMemAlloc(&pool_ptr, real_size));
            pointers.push_back(pool_ptr);
            if(fill_word >= 0){
                CURuntime::assertCudaSuccess(cuMemsetD32(pool_ptr, static_cast<uint32_t>(fill_word), real_size / sizeof(uint32_t)));
            }

            CUdeviceptr stack_ptr = 0;
            real_size = (uint64_t)size * sizeof(uint32_t);
            totalAllocatedMemory += real_size;
            CURuntime::assertCudaSuccess(cuMemAlloc(&stack_ptr, real_size));
            pointers.push_back(stack_ptr);

            std::vector<uint32_t> stack_host(size);
            for(uint32_t i = 0; i < size; i++) {
                stack_host[i] = i;   // slot i owns &memory[i]
            }
            CURuntime::assertCudaSuccess(
                cuMemcpyHtoD(stack_ptr, stack_host.data(), real_size)
            );

            CAllocatorPool<T> tmp(size, type);
            tmp.allocated_memory     = reinterpret_cast<T*>(pool_ptr);
            tmp.free_stack = reinterpret_cast<uint32_t*>(stack_ptr);
            tmp.free_top   = size;
            tmp.nb_allocated_elements = 0;

            CURuntime::assertCudaSuccess(
                cuMemcpyHtoD(allocator_ptr, &tmp, sizeof(CAllocatorPool<T>))
            );

            return reinterpret_cast<CAllocatorPool<T>*>(allocator_ptr);
        };
};



enum HostStorageNodeOwner {
    Update,
};
    

template <typename T>
struct PinnedMemoryAllocator {
    std::unordered_set<T*> free_data = {};
    std::unordered_set<T*> used_data = {};
    T* allocate(const HostStorageNodeOwner& owner) {
        for(T* data : free_data){
            used_data.insert(data);
            free_data.erase(data);
            return data;
        }
        switch(owner){
            case Update:
                printf("ERROR: no more %s can be created for the update cache\n", typeid(T).name());
                break;
        }
        throw(EXIT_FAILURE);
    }
    void deallocate(T* data) {
        used_data.erase(data);
        free_data.insert(data);
    }
    void init(uint32_t node_count, uint32_t data_count) {
        for(uint32_t i = 0; i < node_count; i++){
            T* allocable = (T*)GpuVersion::allocHost<T>(data_count);
            free_data.insert(allocable);
        }
    }
    void destroy(){
        for(T* data : free_data){
            CURuntime::assertCudaSuccess(cuMemFreeHost(data));
        }
        for(T* data : used_data){
            CURuntime::assertCudaSuccess(cuMemFreeHost(data));
        }
    }
};


struct HostStorageNode {
	COctreeNode node = {};
	/// Points: packed in the box of the node (`CPackedPoint', `GpuVersion::aabbsMap[id]'), as the
	/// device evicts them and as the `.points' file holds them
	CPackedPoint* points = nullptr;
	/// Voxels: their cells are also the occupancy grid of the node (no separate indices)
	CVoxel* voxels = nullptr;

    /// The buffers are indexed like the node's elements (element i at `points[i]'), but only hold the
    /// window [`*_valid_from', `node.*_counter'): the elements before it are on disk only. A node
    /// enters host RAM with empty windows starting at its counts on disk (`attach': nothing is read),
    /// the device data is appended to them (`storeNodes'), and the whole window is written when the
    /// node leaves the host cache. The points are never read back: only the renderer streaming needs
    /// them, and it reads the disk part from the files. The voxels are read back (into
    /// [0, voxels_valid_from), then `voxels_valid_from' = 0) when the node is loaded to the device
    uint32_t points_valid_from = 0;
    uint32_t voxels_valid_from = 0;

    /// End of the part of the windows known to be complete (main thread only, see
    /// `GpuVersion::refreshHostNodesReadableCounts'): the renderer streaming may copy the elements
    /// from the counts on disk to these at any time. They are never written again: the device->host
    /// copies of `storeNodes' append after them, the voxels read back go before them
    uint32_t readable_points = 0;
    uint32_t readable_voxels = 0;

    static inline PinnedMemoryAllocator<CPackedPoint> points_allocator_update = {};
    static inline PinnedMemoryAllocator<CVoxel> voxels_allocator_update = {};

    HostStorageNodeOwner owner;

    static void init();
    static void destroy();
    void deallocate();
    HostStorageNode(const HostStorageNodeOwner& owner);
};