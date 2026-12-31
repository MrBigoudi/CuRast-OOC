#include "renderer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <numeric>
#include <thread>
#include <unordered_set>

#include "loader.h"
#include "outOfCore.h"

// See renderer.h and RenderInterface.h

namespace {

/// Upload descriptors per staging buffer, at most (the data follows them)
constexpr uint32_t MAX_UPLOADS_PER_SLOT = 512;
constexpr uint64_t UPLOAD_DESCRIPTORS_BYTES = uint64_t(MAX_UPLOADS_PER_SLOT) * sizeof(CRenderUpload);
/// Alignment of the elements of a node in a staging buffer (bytes)
constexpr uint64_t UPLOAD_ALIGNMENT = 16;
/// Entries drawn in the last frames get one when they are evicted (see the eviction pass)
constexpr uint32_t RECENT_FRAMES = 8;
/// A child drawn in the last frames keeps being drawn instead of its parent's voxels until the parent is
/// checked to cover it (see COVERAGE in RenderInterface.h): a few seconds, for the checks to get there
constexpr uint32_t LOD_HOLD_FRAMES = 600;
/// Rate of the uploads, measured over this period (seconds)
constexpr double UPLOAD_RATE_WINDOW_SECONDS = 1.0;

uint64_t alignUp(uint64_t value, uint64_t alignment){
    return (value + alignment - 1) / alignment * alignment;
}

/// A node streamed in an upload: elements [point_first, point_first + nb_points) of its stored points
/// (and likewise for its voxels); the ones from `*_ram_from' on are copied from its host RAM window,
/// the ones before are read from its files
struct UploadTask {
    CIdAABB id = CINVALID_ID;
    uint32_t point_first = 0;
    uint32_t nb_points = 0;
    uint32_t points_ram_from = UINT32_MAX;
    uint32_t voxel_first = 0;
    uint32_t nb_voxels = 0;
    uint32_t voxels_ram_from = UINT32_MAX;
    uint64_t points_offset = 0;    // bytes in the staging buffer
    uint64_t voxels_offset = 0;
    /// Host RAM node of the RAM part (holds a `streamPendingUpdateNodeCopies' ticket until copied)
    std::shared_ptr<const HostStorageNode> ram_node = nullptr;
};

enum class SlotState {
    Free,          // nothing in it
    Reading,       // the reader thread fills the pinned buffer
    Committing,    // copied to the device and appended to the render cache (in order on the streams)
};

struct UploadSlot {
    SlotState state = SlotState::Free;
    uint8_t* pinned = nullptr;
    CUdeviceptr device = 0;
    uint64_t used_bytes = 0;
    std::vector<UploadTask> tasks = {};
    std::atomic<bool> is_read{false};
    CUevent copied = nullptr;
    CUevent committed = nullptr;
};

/// Device state (render cache, see RenderInterface.h), mirrored on the host for its pointers / sizes
CUdeviceptr deviceRenderCache = 0;
CRenderCache renderCacheHost = {};
std::vector<CUdeviceptr> allocations = {};

/// Streaming
std::array<UploadSlot, OocSimLodSettings::RENDER_NB_UPLOAD_SLOTS> uploadSlots;
std::unordered_set<CIdAABB> nodesInFlight = {};
CUstream copyStream = nullptr;
std::atomic<uint32_t> nbReadersRunning{0};

/// Requests read back (pinned): their count, then the requests
uint32_t* pinnedNbRequests = nullptr;
CRenderRequest* pinnedRequests = nullptr;
CUevent requestsReadback = nullptr;
bool isRequestsReadbackInFlight = false;

/// Statistics read back (pinned)
CRenderStats* pinnedStats = nullptr;
CUevent statsReadback = nullptr;
bool isStatsReadbackInFlight = false;

/// Upload rate
std::chrono::steady_clock::time_point rateWindowStart = {};
uint64_t rateWindowBytes = 0;

/// Frozen level of detail (`CuRastSettings::freezeVisibleNodes'): the camera it was frozen with
bool hasFrozenCamera = false;
glm::mat4 frozenView = glm::mat4(1.0f);
glm::mat4 frozenProj = glm::mat4(1.0f);
glm::vec3 frozenCameraPos = glm::vec3(0.0f);

/// Camera of the last level of detail (`CLodSettings::view_changed')
glm::mat4 lastLodView = glm::mat4(0.0f);
glm::mat4 lastLodProj = glm::mat4(0.0f);

/// Settings of the frame (kernel parameters)
CRenderTarget renderingTarget = {};
CRenderingSettings renderingSettings = {};
CLodSettings lodSettings = {};

CUdeviceptr renderCacheMember(const void* member){
    return deviceRenderCache + (reinterpret_cast<uintptr_t>(member) - reinterpret_cast<uintptr_t>(&renderCacheHost));
}

template <typename T>
T* deviceAlloc(uint64_t count, int32_t fill_word = -1){
    CUdeviceptr ptr = 0;
    const uint64_t size = std::max<uint64_t>(count, 1) * sizeof(T);
    CURuntime::assertCudaSuccess(cuMemAlloc(&ptr, size));
    if(fill_word >= 0){
        CURuntime::assertCudaSuccess(cuMemsetD8(ptr, uint8_t(fill_word), size));
    }
    GpuVersion::totalAllocatedMemory += size;
    allocations.push_back(ptr);
    return reinterpret_cast<T*>(ptr);
}

/// A LIFO stack of the indices [0, count) (pools of the render cache)
uint32_t* deviceIndexStack(uint32_t count){
    uint32_t* stack = deviceAlloc<uint32_t>(count);
    std::vector<uint32_t> indices(count);
    std::iota(indices.begin(), indices.end(), 0u);
    CURuntime::assertCudaSuccess(cuMemcpyHtoD((CUdeviceptr)stack, indices.data(), uint64_t(count) * sizeof(uint32_t)));
    return stack;
}

uint32_t nbStreamIoThreads(){
    if(OocSimLodSettings::STREAM_IO_THREADS > 0){ return OocSimLodSettings::STREAM_IO_THREADS; }
    return std::clamp(std::thread::hardware_concurrency() / 4, 2u, 8u);
}

/// Run `func(k)' for every k in [0, n) on at most `nb_threads' threads (the calling thread takes part)
template<typename Func>
void parallelFor(uint32_t n, uint32_t nb_threads, Func&& func){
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

uint32_t renderPagesOf(uint64_t nb_bytes){
    return uint32_t((nb_bytes + RENDER_PAGE_BYTES - 1) / RENDER_PAGE_BYTES);
}

/// Reader thread of an upload slot: the RAM parts first (memory copies: the host cache can free the
/// nodes it dropped as soon as they are done), then the disk parts in parallel. The elements of a
/// node stay contiguous: a short read of its file drops what follows it
void readSlot(UploadSlot* slot){
    std::vector<UploadTask>& tasks = slot->tasks;

    // 1. RAM parts (never modified: the windows only grow after `readable_*', which they stop at)
    for(UploadTask& task : tasks){
        if(!task.ram_node){continue;}
        const HostStorageNode* node = task.ram_node.get();
        const uint32_t points_end = task.point_first + task.nb_points;
        if(task.points_ram_from < points_end){
            const uint32_t from = std::max(task.point_first, task.points_ram_from);
            std::memcpy(slot->pinned + task.points_offset + uint64_t(from - task.point_first) * sizeof(CPackedPoint),
                node->points + from, uint64_t(points_end - from) * sizeof(CPackedPoint));
        }
        const uint32_t voxels_end = task.voxel_first + task.nb_voxels;
        if(task.voxels_ram_from < voxels_end){
            const uint32_t from = std::max(task.voxel_first, task.voxels_ram_from);
            std::memcpy(slot->pinned + task.voxels_offset + uint64_t(from - task.voxel_first) * sizeof(CVoxel),
                node->voxels + from, uint64_t(voxels_end - from) * sizeof(CVoxel));
        }
        task.ram_node.reset();
        GpuVersion::streamPendingUpdateNodeCopies.fetch_sub(1);
    }

    // 2. Disk parts (the serialisation thread appends to the files under the same lock), and the
    //    descriptors with the counts really available
    CRenderUpload* descriptors = reinterpret_cast<CRenderUpload*>(slot->pinned);
    parallelFor(static_cast<uint32_t>(tasks.size()), nbStreamIoThreads(), [&](uint32_t k){
        UploadTask& task = tasks[k];
        const uint32_t disk_points = (task.points_ram_from > task.point_first)
            ? std::min(task.nb_points, task.points_ram_from - task.point_first) : 0u;
        const uint32_t disk_voxels = (task.voxels_ram_from > task.voxel_first)
            ? std::min(task.nb_voxels, task.voxels_ram_from - task.voxel_first) : 0u;
        if(disk_points > 0 || disk_voxels > 0){
            std::lock_guard<std::mutex> lock(GpuVersion::storedNodesMtx[task.id]);
            if(disk_points > 0){
                const uint32_t nb_read = ChunkSerializable::readRange(getChunkFilePath(task.id, false), task.point_first,
                    disk_points, reinterpret_cast<CPackedPoint*>(slot->pinned + task.points_offset));
                if(nb_read < disk_points){ task.nb_points = nb_read; }
            }
            if(disk_voxels > 0){
                const uint32_t nb_read = ChunkSerializable::readRange(getChunkFilePath(task.id, true), task.voxel_first,
                    disk_voxels, reinterpret_cast<CVoxel*>(slot->pinned + task.voxels_offset));
                if(nb_read < disk_voxels){ task.nb_voxels = nb_read; }
            }
        }

        CRenderUpload upload = {};
        upload.node = task.id;
        upload.point_first = task.point_first;
        upload.nb_points = task.nb_points;
        upload.voxel_first = task.voxel_first;
        upload.nb_voxels = task.nb_voxels;
        upload.points_offset = static_cast<uint32_t>(task.points_offset);
        upload.voxels_offset = static_cast<uint32_t>(task.voxels_offset);
        descriptors[k] = upload;
    });
}

/// Main thread: fill a free slot with the most important requests the host can serve (what the render
/// cache lacks of their stored part, as far as the host holds it: in RAM or on disk)
void buildUpload(UploadSlot& slot, const CRenderRequest* requests, uint32_t nb_requests, bool allow_prefetch){
    slot.tasks.clear();
    slot.used_bytes = UPLOAD_DESCRIPTORS_BYTES;
    if(nb_requests == 0){ return; }

    // Most important first (the device lists them in any order)
    std::vector<uint32_t> order(nb_requests);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b){
        if(requests[a].kind != requests[b].kind){ return requests[a].kind < requests[b].kind; }   // needed first
        return requests[a].priority > requests[b].priority;
    });

    // The host RAM windows are read up to their `readable_*' counts (complete, never written again)
    GpuVersion::refreshHostNodesReadableCounts();
    const uint64_t capacity = OocSimLodSettings::RENDER_UPLOAD_BYTES;
    const uint32_t max_points = OocSimLodSettings::MAX_POINTS_PER_LEAF;
    const uint32_t max_voxels = OocSimLodSettings::MAX_VOXELS_PER_NODE;

    std::lock_guard<std::mutex> lock(GpuVersion::storedNodesDiskMtx);
    for(const uint32_t index : order){
        const CRenderRequest& request = requests[index];
        if(request.kind == REQUEST_PREFETCH && !allow_prefetch){ continue; }
        if(request.node >= OocSimLodSettings::MAX_NB_NODES){ continue; }
        if(nodesInFlight.contains(request.node)){ continue; }

        // On disk: the counts published once the files were written
        uint32_t disk_points = 0;
        uint32_t disk_voxels = 0;
        auto disk_it = GpuVersion::storedNodesDiskCounters.find(request.node);
        if(disk_it != GpuVersion::storedNodesDiskCounters.end()){
            disk_points = std::min(disk_it->second.nb_points, max_points);
            disk_voxels = std::min(disk_it->second.nb_voxels, max_voxels);
        }

        // In host RAM: the window [valid_from, readable) continues the files (else it is not used)
        UploadTask task = {};
        task.id = request.node;
        uint32_t available_points = disk_points;
        uint32_t available_voxels = disk_voxels;
        std::shared_ptr<const HostStorageNode> ram_node = nullptr;
        auto ram_it = GpuVersion::updateNodes.find(request.node);
        if(ram_it != GpuVersion::updateNodes.end() && ram_it->second && ram_it->second->points && ram_it->second->voxels){
            const HostStorageNode& node = *ram_it->second;
            const uint32_t readable_points = std::min(node.readable_points, max_points);
            const uint32_t readable_voxels = std::min(node.readable_voxels, max_voxels);
            if(node.points_valid_from <= disk_points && readable_points > node.points_valid_from){
                task.points_ram_from = node.points_valid_from;
                available_points = std::max(available_points, readable_points);
                ram_node = ram_it->second;
            }
            if(node.voxels_valid_from <= disk_voxels && readable_voxels > node.voxels_valid_from){
                task.voxels_ram_from = node.voxels_valid_from;
                available_voxels = std::max(available_voxels, readable_voxels);
                ram_node = ram_it->second;
            }
        }

        // What the render cache lacks (never beyond what the device counts as stored)
        available_points = std::min(available_points, request.stored_points);
        available_voxels = std::min(available_voxels, request.stored_voxels);
        task.point_first = request.cached_points;
        task.nb_points = (available_points > task.point_first) ? available_points - task.point_first : 0u;
        task.voxel_first = request.cached_voxels;
        task.nb_voxels = (available_voxels > task.voxel_first) ? available_voxels - task.voxel_first : 0u;
        if(task.nb_points == 0 && task.nb_voxels == 0){ continue; }   // the host doesn't hold more yet

        const uint64_t points_bytes = alignUp(uint64_t(task.nb_points) * sizeof(CPackedPoint), UPLOAD_ALIGNMENT);
        const uint64_t voxels_bytes = alignUp(uint64_t(task.nb_voxels) * sizeof(CVoxel), UPLOAD_ALIGNMENT);
        if(slot.used_bytes + points_bytes + voxels_bytes > capacity){ break; }   // priority order: stop here
        task.points_offset = slot.used_bytes;
        task.voxels_offset = slot.used_bytes + points_bytes;
        slot.used_bytes += points_bytes + voxels_bytes;

        const bool uses_ram = (task.points_ram_from < task.point_first + task.nb_points)
            || (task.voxels_ram_from < task.voxel_first + task.nb_voxels);
        if(uses_ram && ram_node){
            task.ram_node = ram_node;
            GpuVersion::streamPendingUpdateNodeCopies.fetch_add(1);
        }
        nodesInFlight.insert(task.id);
        slot.tasks.push_back(std::move(task));
        if(slot.tasks.size() >= MAX_UPLOADS_PER_SLOT){ break; }
    }
}

OptionalLaunchSettings gridLaunchSettings(){
    const uint32_t block_size = 256;
    const uint32_t grid_size = std::max(1u,
        (OocSimLodSettings::DEVICE_ATTRIBUTE_NB_SM * OocSimLodSettings::DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM + block_size - 1) / block_size);
    return OptionalLaunchSettings{ .gridsize = grid_size, .blocksize = block_size };
}

} // namespace



void OctreeRenderer::init(){
    CudaModularProgram* prog = GpuVersion::prog;
    deviceRenderCache = prog->getGlobalsPointer("renderCache");
    if(deviceRenderCache == 0){
        throw std::runtime_error("renderCache symbol not found");
    }

    const uint32_t max_nb_nodes = GpuVersion::hostStaging.maxNbConcurrentNodes;
    const uint32_t leaf = std::max(1u, OocSimLodSettings::MAX_POINTS_PER_LEAF);
    const uint32_t node_voxels = std::max(leaf, OocSimLodSettings::MAX_VOXELS_PER_NODE);

    CRenderCache cache = {};
    // Pages
    cache.maxNbPages = static_cast<uint32_t>(std::clamp<uint64_t>(OocSimLodSettings::RENDER_CACHE_BYTES / RENDER_PAGE_BYTES,
        64, 0xFFFF'FFFEull));
    cache.pages = deviceAlloc<uint8_t>(uint64_t(cache.maxNbPages) * RENDER_PAGE_BYTES);
    cache.freePages = deviceIndexStack(cache.maxNbPages);
    cache.nbFreePages = cache.maxNbPages;
    // Entries: one holds at least a page
    cache.maxNbEntries = std::max(1u, std::min(cache.maxNbPages, max_nb_nodes));
    cache.pointPagesPerEntry = (leaf + RENDER_POINTS_PER_PAGE - 1) / RENDER_POINTS_PER_PAGE;
    cache.voxelPagesPerEntry = (node_voxels + RENDER_VOXELS_PER_PAGE - 1) / RENDER_VOXELS_PER_PAGE;
    cache.pagesPerEntry = cache.pointPagesPerEntry + cache.voxelPagesPerEntry;
    cache.maxPointsPerEntry = cache.pointPagesPerEntry * RENDER_POINTS_PER_PAGE;
    cache.maxVoxelsPerEntry = cache.voxelPagesPerEntry * RENDER_VOXELS_PER_PAGE;
    cache.entries = deviceAlloc<CRenderEntry>(cache.maxNbEntries, 0xFF);   // node = RENDER_INVALID: free
    cache.entryPages = deviceAlloc<uint32_t>(uint64_t(cache.maxNbEntries) * cache.pagesPerEntry);
    cache.freeEntries = deviceIndexStack(cache.maxNbEntries);
    cache.nbFreeEntries = cache.maxNbEntries;
    // Per node id
    cache.maxNbNodes = max_nb_nodes;
    cache.frame = 0;
    cache.entryOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0xFF);
    cache.residentSlotOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0xFF);
    cache.residentFrameOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0x00);
    cache.drawnFrameOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0x00);
    cache.recentFrames = RECENT_FRAMES;
    cache.lowWatermarkPages = 0;
    // Level of detail, draw list, requests
    cache.maxNbLodNodes = std::max(1u, std::min(OocSimLodSettings::LOD_MAX_NODES, max_nb_nodes));
    cache.lodNodes = deviceAlloc<CLodNode>(cache.maxNbLodNodes);
    cache.drawItems = deviceAlloc<CDrawItem>(cache.maxNbLodNodes);
    cache.maxNbRequests = std::max(1u, OocSimLodSettings::RENDER_MAX_REQUESTS);
    cache.requests = deviceAlloc<CRenderRequest>(cache.maxNbRequests);
    cache.thresholdBucket = 0;
    // Coverage of the nodes (nothing checked, version 0: never visited) and the pairs to check
    cache.coverageOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0x00);
    cache.coverageVersionOfNode = deviceAlloc<uint32_t>(max_nb_nodes, 0x00);
    cache.maxNbCoverageChecks = OocSimLodSettings::LOD_COVERAGE_CHECKS_PER_FRAME;
    cache.coverageChecks = deviceAlloc<CCoverageCheck>(cache.maxNbCoverageChecks);
    cache.coverageChecksLater = deviceAlloc<CCoverageCheck>(cache.maxNbCoverageChecks);
    cache.nbDeficientOctants = 0;

    renderCacheHost = cache;
    CURuntime::assertCudaSuccess(cuMemcpyHtoD(deviceRenderCache, &renderCacheHost, sizeof(CRenderCache)));

    // Streaming
    CURuntime::assertCudaSuccess(cuStreamCreate(&copyStream, CU_STREAM_NON_BLOCKING));
    for(UploadSlot& slot : uploadSlots){
        CURuntime::assertCudaSuccess(cuMemAllocHost((void**)&slot.pinned, OocSimLodSettings::RENDER_UPLOAD_BYTES));
        slot.device = (CUdeviceptr)deviceAlloc<uint8_t>(OocSimLodSettings::RENDER_UPLOAD_BYTES);
        CURuntime::assertCudaSuccess(cuEventCreate(&slot.copied, CU_EVENT_DISABLE_TIMING));
        CURuntime::assertCudaSuccess(cuEventCreate(&slot.committed, CU_EVENT_DISABLE_TIMING));
        slot.state = SlotState::Free;
    }
    CURuntime::assertCudaSuccess(cuMemAllocHost((void**)&pinnedNbRequests, sizeof(uint32_t)));
    CURuntime::assertCudaSuccess(cuMemAllocHost((void**)&pinnedRequests, uint64_t(cache.maxNbRequests) * sizeof(CRenderRequest)));
    CURuntime::assertCudaSuccess(cuEventCreate(&requestsReadback, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuMemAllocHost((void**)&pinnedStats, sizeof(CRenderStats)));
    CURuntime::assertCudaSuccess(cuEventCreate(&statsReadback, CU_EVENT_DISABLE_TIMING));
    rateWindowStart = std::chrono::steady_clock::now();

    println("Render cache: {} pages of {} KB ({:.1f} MB), {} entries, {} level of detail nodes, {} x {:.1f} MB upload buffers",
        cache.maxNbPages, RENDER_PAGE_BYTES / 1024, double(cache.maxNbPages) * RENDER_PAGE_BYTES / (1024.0 * 1024.0),
        cache.maxNbEntries, cache.maxNbLodNodes, uploadSlots.size(),
        double(OocSimLodSettings::RENDER_UPLOAD_BYTES) / (1024.0 * 1024.0));
}


void OctreeRenderer::waitForReaders(){
    while(nbReadersRunning.load() > 0){
        std::this_thread::yield();
    }
}


void OctreeRenderer::destroy(){
    waitForReaders();
    cudaDeviceSynchronize();
    for(UploadSlot& slot : uploadSlots){
        // Tickets of RAM parts never copied (not expected: the readers are done)
        for(UploadTask& task : slot.tasks){
            if(task.ram_node){ GpuVersion::streamPendingUpdateNodeCopies.fetch_sub(1); }
        }
        slot.tasks.clear();
        if(slot.pinned){ CURuntime::assertCudaSuccess(cuMemFreeHost(slot.pinned)); slot.pinned = nullptr; }
        if(slot.copied){ CURuntime::assertCudaSuccess(cuEventDestroy(slot.copied)); slot.copied = nullptr; }
        if(slot.committed){ CURuntime::assertCudaSuccess(cuEventDestroy(slot.committed)); slot.committed = nullptr; }
    }
    if(pinnedNbRequests){ CURuntime::assertCudaSuccess(cuMemFreeHost(pinnedNbRequests)); pinnedNbRequests = nullptr; }
    if(pinnedRequests){ CURuntime::assertCudaSuccess(cuMemFreeHost(pinnedRequests)); pinnedRequests = nullptr; }
    if(pinnedStats){ CURuntime::assertCudaSuccess(cuMemFreeHost(pinnedStats)); pinnedStats = nullptr; }
    if(requestsReadback){ CURuntime::assertCudaSuccess(cuEventDestroy(requestsReadback)); requestsReadback = nullptr; }
    if(statsReadback){ CURuntime::assertCudaSuccess(cuEventDestroy(statsReadback)); statsReadback = nullptr; }
    if(copyStream){ CURuntime::assertCudaSuccess(cuStreamDestroy(copyStream)); copyStream = nullptr; }
    for(CUdeviceptr ptr : allocations){
        CURuntime::assertCudaSuccess(cuMemFree(ptr));
    }
    allocations.clear();
    nodesInFlight.clear();
}



void OctreeRenderer::render(RenderTarget& target){
    // Drawing settings
    renderingSettings.draw_every_x_points = (CuRastSettings::debugLodToRender <= 0) ? 1 : uint32_t(CuRastSettings::debugLodToRender);
    renderingSettings.color_mode = static_cast<uint32_t>(std::clamp(CuRastSettings::colorMode, 0, int(ColorModeCount) - 1));
    renderingSettings.use_multiscale = CuRastSettings::useMultiScale;
    renderingSettings.voxel_splat_scale = OocSimLodSettings::VOXEL_SPLAT_SCALE;
    renderingSettings.voxel_splat_max_pixels = OocSimLodSettings::VOXEL_SPLAT_MAX_PIXELS;

    renderingTarget.view = target.view;
    renderingTarget.proj = target.proj;
    renderingTarget.camera_pos = target.cameraPos;
    renderingTarget.width = target.width;
    renderingTarget.height = target.height;
    uint64_t offset = 0; // in units of uint64_t elements (8 bytes each)
    for(uint32_t level = 0; level < CRenderingSettings::NB_PYRAMID_LEVELS; level++){
        renderingTarget.framebuffers[level] = target.framebuffer + offset;
        renderingTarget.colorbuffers[level] = target.colorbuffer + offset;
        const uint32_t w = target.width >> level;
        const uint32_t h = target.height >> level;
        offset += uint64_t(w) * h;
    }

    if(*(bool*)GpuVersion::isInitialised){
        launchLevelOfDetail();
        drawCut();
        updateStreaming();
    }
    drawNotInsertedPoints();
    updateStats();
}



void OctreeRenderer::launchLevelOfDetail(){
    CudaModularProgram* prog = GpuVersion::prog;

    // Camera of the level of detail: the current one, or the one it was frozen with
    if(CuRastSettings::freezeVisibleNodes){
        if(!hasFrozenCamera){
            frozenView = renderingTarget.view;
            frozenProj = renderingTarget.proj;
            frozenCameraPos = renderingTarget.camera_pos;
            hasFrozenCamera = true;
        }
    } else {
        hasFrozenCamera = false;
    }
    lodSettings.view = hasFrozenCamera ? frozenView : renderingTarget.view;
    lodSettings.proj = hasFrozenCamera ? frozenProj : renderingTarget.proj;
    lodSettings.camera_pos = hasFrozenCamera ? frozenCameraPos : renderingTarget.camera_pos;
    lodSettings.is_frozen = hasFrozenCamera ? 1u : 0u;
    // Camera moved (or resized) since the last frame: the forcing may revisit smaller scales
    lodSettings.view_changed = (lodSettings.view != lastLodView || lodSettings.proj != lastLodProj) ? 1u : 0u;
    lastLodView = lodSettings.view;
    lastLodProj = lodSettings.proj;

    // Target: voxels of at most `lodVoxelPixelSize' pixels, i.e. nodes of at most GRID x that on screen
    lodSettings.pixel_scale = std::fabs(lodSettings.proj[1][1]) * 0.5f * float(renderingTarget.height);
    lodSettings.min_threshold = float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION) * std::max(0.25f, CuRastSettings::lodVoxelPixelSize);
    lodSettings.max_threshold = float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION)
        * std::max(OocSimLodSettings::LOD_MAX_VOXEL_PIXEL_SIZE, std::max(0.25f, CuRastSettings::lodVoxelPixelSize));
    lodSettings.guard_scale = CuRastSettings::lodPrefetch ? OocSimLodSettings::LOD_GUARD_BAND : 1.0f;
    lodSettings.next_level_factor = CuRastSettings::lodPrefetch ? OocSimLodSettings::LOD_NEXT_LEVEL_FACTOR : 0.0f;
    // Coverage: below 4 pixels on screen, no miss of a node can show (each deficient octant has its own,
    // larger threshold: the size of its miss); a child drawn in the last LOD_HOLD_FRAMES frames is held
    // until its parent is checked
    lodSettings.force_threshold = 4.0f;
    lodSettings.hold_frames = LOD_HOLD_FRAMES;

    // Budget and reserve of the render cache (pages): the reserve holds at least one upload
    const uint32_t nb_pages = renderCacheHost.maxNbPages;
    const uint32_t upload_pages = renderPagesOf(OocSimLodSettings::RENDER_UPLOAD_BYTES) + 2u * MAX_UPLOADS_PER_SLOT;
    const uint32_t reserve_pages = std::min(nb_pages / 2u, std::max(
        uint32_t(double(nb_pages) * OocSimLodSettings::LOD_CACHE_RESERVE_FRACTION), upload_pages));
    const double budget_fraction = std::clamp(double(CuRastSettings::lodBudgetFraction), 0.05,
        std::max(0.05, 1.0 - double(reserve_pages) / double(std::max(nb_pages, 1u)) - 0.02));
    lodSettings.budget_pages = uint32_t(double(nb_pages) * budget_fraction);
    lodSettings.reserve_pages = reserve_pages;
    lodSettings.reserve_entries = std::min(renderCacheHost.maxNbEntries / 2u,
        GpuVersion::hostStaging.maxNbNodesExchanged + uint32_t(uploadSlots.size()) * MAX_UPLOADS_PER_SLOT);
    lodSettings.recent_frames = RECENT_FRAMES;

    const OptionalLaunchSettings grid_launch = gridLaunchSettings();
    const OptionalLaunchSettings single_launch = { .gridsize = 1, .blocksize = 1 };
    const OptionalLaunchSettings coop_launch = { .gridsize = 0, .blocksize = 256 };

    prog->launch("kernel_lod_begin_frame", {&lodSettings}, OptionalLaunchSettings{ .gridsize = 1, .blocksize = 256 });
    prog->launch("kernel_lod_resident_map", {}, grid_launch);
    prog->launchCooperative("kernel_lod_traverse", {&lodSettings}, coop_launch);
    prog->launch("kernel_lod_coverage_check", {}, OptionalLaunchSettings{
        .gridsize = std::max(1u, renderCacheHost.maxNbCoverageChecks), .blocksize = 512 });
    prog->launch("kernel_lod_select_threshold", {&lodSettings}, single_launch);
    prog->launchCooperative("kernel_lod_cut", {&lodSettings}, coop_launch);
    // Release the least recently used entries if the reserve is not free (before the uploads below)
    prog->launch("kernel_render_cache_maintenance_1_ages", {}, grid_launch);
    prog->launch("kernel_render_cache_maintenance_2_select", {&lodSettings}, single_launch);
    prog->launch("kernel_render_cache_maintenance_3_release", {}, grid_launch);
}



void OctreeRenderer::drawCut(){
    CudaModularProgram* prog = GpuVersion::prog;
    const OptionalLaunchSettings grid_launch = gridLaunchSettings();
    float target_voxel_pixels = std::max(0.25f, CuRastSettings::lodVoxelPixelSize);

    prog->launch("kernel_lod_draw", {&renderingTarget, &renderingSettings, &target_voxel_pixels}, grid_launch);

    if(CuRastSettings::showBoundingBoxes){
        uint32_t show_requests = CuRastSettings::showVisibleNodes ? 1u : 0u;
        prog->launch("kernel_lod_draw_bounding_boxes", {&renderingTarget, &renderingSettings, &target_voxel_pixels, &show_requests}, grid_launch);
    }
}



void OctreeRenderer::drawNotInsertedPoints(){
    CudaModularProgram* prog = GpuVersion::prog;
    const OptionalLaunchSettings grid_launch = gridLaunchSettings();

    // Batches sent to the device but not inserted yet (drawn until the update inserting them ends), and
    // the spilled points of an update in progress
    if(OocSimLodSettings::DRAW_PENDING_BATCHES){
        uint32_t pending_max_points = OocSimLodSettings::PENDING_BATCHES_MAX_POINTS;
        prog->launch("kernel_draw_pending_batches", {&renderingTarget, &renderingSettings, &pending_max_points}, grid_launch);
    }
    if(*(bool*)GpuVersion::isInitialised){
        prog->launch("kernel_draw_spilled_points", {&renderingTarget, &renderingSettings}, grid_launch);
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
            }, grid_launch);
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
            }, grid_launch);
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
            }, grid_launch);
        }
        LoaderGpuVersion::meshRecordDrawn();
    }
}



void OctreeRenderer::updateStreaming(){
    CudaModularProgram* prog = GpuVersion::prog;

    // 1. Uploads appended to the render cache: their nodes can be requested again
    for(UploadSlot& slot : uploadSlots){
        if(slot.state != SlotState::Committing){continue;}
        const CUresult res = cuEventQuery(slot.committed);
        if(res == CUDA_ERROR_NOT_READY){continue;}
        CURuntime::assertCudaSuccess(res);
        for(const UploadTask& task : slot.tasks){ nodesInFlight.erase(task.id); }
        slot.tasks.clear();
        slot.state = SlotState::Free;
    }

    // 2. Uploads read: copied on the copy stream, appended on the default stream after the copy (in
    //    order with the octree update and the drawing: the render cache is only modified there)
    for(UploadSlot& slot : uploadSlots){
        if(slot.state != SlotState::Reading || !slot.is_read.load()){continue;}
        uint32_t nb_uploads = static_cast<uint32_t>(slot.tasks.size());
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(slot.device, slot.pinned, slot.used_bytes, copyStream));
        CURuntime::assertCudaSuccess(cuEventRecord(slot.copied, copyStream));
        CURuntime::assertCudaSuccess(cuStreamWaitEvent(0, slot.copied, 0));
        CUdeviceptr staging = slot.device;
        prog->launch("kernel_render_cache_commit", {&staging, &nb_uploads},
            OptionalLaunchSettings{ .gridsize = std::max(1u, std::min(nb_uploads, 4096u)), .blocksize = 256 });
        CURuntime::assertCudaSuccess(cuEventRecord(slot.committed, 0));

        stats.nb_uploaded_nodes += nb_uploads;
        stats.nb_uploaded_bytes += slot.used_bytes - UPLOAD_DESCRIPTORS_BYTES;
        rateWindowBytes += slot.used_bytes - UPLOAD_DESCRIPTORS_BYTES;
        slot.state = SlotState::Committing;
    }

    // 3. New uploads from the latest requests, while a slot is free. The requests of this frame are read
    //    back (default stream: after the level of detail of this frame); a later frame uses them
    UploadSlot* free_slot = nullptr;
    for(UploadSlot& slot : uploadSlots){
        if(slot.state == SlotState::Free){ free_slot = &slot; break; }
    }
    if(free_slot && isRequestsReadbackInFlight){
        const CUresult res = cuEventQuery(requestsReadback);
        if(res != CUDA_ERROR_NOT_READY){
            CURuntime::assertCudaSuccess(res);
            isRequestsReadbackInFlight = false;

            // Prefetch only while the render cache has room for it (it would only evict what is
            // drawn soon after, and read it again)
            const uint64_t free_pages = (stats.device.nb_pages > stats.device.nb_used_pages)
                ? stats.device.nb_pages - stats.device.nb_used_pages : 0;
            const bool allow_prefetch = free_pages > uint64_t(lodSettings.reserve_pages)
                + renderPagesOf(OocSimLodSettings::RENDER_UPLOAD_BYTES) * uploadSlots.size();
            const uint32_t nb_requests = std::min(*pinnedNbRequests, renderCacheHost.maxNbRequests);
            buildUpload(*free_slot, pinnedRequests, nb_requests, allow_prefetch);
            if(!free_slot->tasks.empty()){
                free_slot->state = SlotState::Reading;
                free_slot->is_read = false;
                nbReadersRunning.fetch_add(1);
                std::thread reader([slot = free_slot](){
                    readSlot(slot);
                    slot->is_read = true;
                    nbReadersRunning.fetch_sub(1);
                });
                reader.detach();
                free_slot = nullptr;
            }
        }
    }
    if(free_slot && !isRequestsReadbackInFlight && !CuRastSettings::freezeVisibleNodes){
        CURuntime::assertCudaSuccess(cuMemcpyDtoHAsync(pinnedNbRequests, renderCacheMember(&renderCacheHost.nbRequests), sizeof(uint32_t), 0));
        CURuntime::assertCudaSuccess(cuMemcpyDtoHAsync(pinnedRequests, (CUdeviceptr)renderCacheHost.requests,
            uint64_t(renderCacheHost.maxNbRequests) * sizeof(CRenderRequest), 0));
        CURuntime::assertCudaSuccess(cuEventRecord(requestsReadback, 0));
        isRequestsReadbackInFlight = true;
    }

    stats.nb_uploads_in_flight = 0;
    for(const UploadSlot& slot : uploadSlots){
        if(slot.state != SlotState::Free){ stats.nb_uploads_in_flight++; }
    }
    stats.nb_nodes_in_flight = static_cast<uint32_t>(nodesInFlight.size());
}



void OctreeRenderer::updateStats(){
    if(!pinnedStats){return;}
    if(isStatsReadbackInFlight){
        const CUresult res = cuEventQuery(statsReadback);
        if(res == CUDA_ERROR_NOT_READY){return;}
        CURuntime::assertCudaSuccess(res);
        stats.device = *pinnedStats;
        isStatsReadbackInFlight = false;
    }
    if(*(bool*)GpuVersion::isInitialised){
        CURuntime::assertCudaSuccess(cuMemcpyDtoHAsync(pinnedStats, renderCacheMember(&renderCacheHost.stats), sizeof(CRenderStats), 0));
        CURuntime::assertCudaSuccess(cuEventRecord(statsReadback, 0));
        isStatsReadbackInFlight = true;
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - rateWindowStart).count();
    if(elapsed >= UPLOAD_RATE_WINDOW_SECONDS){
        stats.upload_bytes_per_second = double(rateWindowBytes) / elapsed;
        rateWindowBytes = 0;
        rateWindowStart = now;
    }
}
