#pragma once

#include "gpuVersion.h"
#include "laszip/laszip_api.h"
#include "overviewMesh.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <optional>
#include <thread>

/// The state of a batch
enum BatchState {
	Empty,
	ToLoad,
	Loading,
	Loaded,
	Sent,
	Inserted,
	ToRemove
};

/// A set of points read from a las / laz file
struct PointBatch {
	uint64_t first = 0;
	uint64_t count = 0;
	shared_ptr<string> file = nullptr;
	shared_ptr<vector<CPoint>> points = nullptr;
	shared_ptr<laszip_header> header = nullptr;
	BatchState state = BatchState::Empty;
	/// Drawn by the preview of the loaded batches (`LoaderGpuVersion::updatePreview'): never demoted,
	/// never held back, until it is sent. Written by the main thread under `loadedBatchesMtx'
	std::atomic<bool> is_previewed{false};
	/// Progressive preview (see `OocSimLodSettings::PREVIEW_PROGRESSIVE'): while the batch is decoded,
	/// an even subsample of the points decoded so far, replaced as the decoding goes on (a new
	/// version each time). Guarded by `LoaderGpuVersion::partialPreviewMtx'
	std::shared_ptr<std::vector<CPoint>> partial_points = nullptr;
	uint32_t partial_version = 0;
	/// Being decoded by a worker: its preview region is kept meanwhile
	std::atomic<bool> is_decoding{false};
	/// Overview batch (chunk points of the dropped files, inserted a second time by the regular
	/// batches): not counted by the loading progress (`LoaderGpuVersion::loadingProgress')
	bool is_overview = false;
	/// Regular batch: its global id for the overview surface (its insertion retires the triangles of
	/// the chunk points it holds, see `LoaderGpuVersion::initMesh'), `OVERVIEW_MESH_NO_BATCH' if none
	uint32_t mesh_batch_id = OVERVIEW_MESH_NO_BATCH;
};

/// Loading progress of the dropped files, for the overlay (see `LoaderGpuVersion::loadingProgress')
struct LoaderProgress {
    uint64_t nb_points_to_load = 0;     // points of every regular batch created (every dropped file)
    uint64_t nb_points_inserted = 0;    // points of the regular batches inserted in the octree
    uint64_t nb_points_skipped = 0;     // points of the batches skipped after failed loads
    double points_per_second = 0.0;     // insertion rate over the last seconds
    uint64_t remaining() const {
        const uint64_t done = nb_points_inserted + nb_points_skipped;
        return (done >= nb_points_to_load) ? 0 : nb_points_to_load - done;
    }
    float fraction() const {
        if(nb_points_to_load == 0){return 0.0f;}
        return float(double(nb_points_to_load - remaining()) / double(nb_points_to_load));
    }
};

// Helper types of `LoaderGpuVersion', at namespace scope: a static member of a nested type can't use
// its default member initializers inside the enclosing class

/// Approximate spatial extent of a batch: estimated from the chunk points it contains (overview
/// sample) before it is loaded, exact once loaded
struct LoaderBatchBounds {
    glm::vec3 mins = glm::vec3( INFINITY);
    glm::vec3 maxs = glm::vec3(-INFINITY);
    bool isValid() const { return mins.x <= maxs.x && mins.y <= maxs.y && mins.z <= maxs.z; }
    void extend(const glm::vec3& p){ mins = glm::min(mins, p); maxs = glm::max(maxs, p); }
};

/// A batch not loaded yet, with its estimated bounds
struct LoaderPendingBatch {
    std::shared_ptr<PointBatch> batch = nullptr;
    LoaderBatchBounds bounds = {};
    uint32_t nb_failures = 0;   // failed load attempts (open / seek / read errors)
};

/// Camera used to rank the batches (snapshot taken on the main thread every frame)
struct LoaderCameraState {
    glm::mat4 view_proj = glm::mat4(1.0f);
    glm::vec3 position = glm::vec3(0.0f);
    float width = 1.0f;
    float height = 1.0f;
};

/// Loading priority (smaller = loaded first): batches in view first, by decreasing screen-space size
/// at their nearest point (1 / distance^2, centre-weighted like the visibility update), then the
/// others by increasing distance to the camera, then the batches without bounds
struct LoaderLoadPriority {
    uint32_t tier = 2;      // 0: in view, 1: out of view, 2: unknown bounds
    float key = 0.0f;       // tier 0: -centre-weighted 1/distance^2 (-inf: camera inside), tier 1: distance
    bool operator<(const LoaderLoadPriority& rhs) const {
        return tier != rhs.tier ? tier < rhs.tier : key < rhs.key;
    }
};

/// Best batch a worker could pick right now (see `LoaderGpuVersion::getPendingSummary'): used to
/// cancel the loads in progress that became clearly worse, and to hold back the out-of-view batches
/// at send time while batches in view still wait
struct LoaderPendingSummary {
    bool has_any = false;                   // some pending batch can be picked
    LoaderLoadPriority best = {};           // its priority (camera of the scan)
};

/// Preview of the loaded batches not sent to the device yet (see `LoaderGpuVersion::updatePreview'):
/// one region of the device preview buffer per previewed batch
struct LoaderPreviewRegion {
    std::shared_ptr<PointBatch> batch = nullptr;   // previewed batch (nullptr: free region)
    uint32_t nb_points = 0;                        // points of the batch in the region (subsample)
    bool is_uploading = false;                     // copy to the device in flight (`upload_event')
    bool is_visible = false;                       // drawn (its copy is complete, it is still previewed)
    uint32_t drawn_points = 0;                     // points drawn (`nb_points' once its copy is complete)
    bool is_partial = false;                       // shows the progressive preview of a batch being decoded
    uint32_t partial_version = 0;                  // version of that progressive preview
    CUevent upload_event = nullptr;
};

/// A batch being decoded with a progressive preview (see `OocSimLodSettings::PREVIEW_PROGRESSIVE')
struct LoaderPartialPreview {
    std::shared_ptr<PointBatch> batch = nullptr;
    LoaderBatchBounds bounds = {};                 // estimated bounds (ranks it like the loaded batches)
};

/// Number of points to draw in each preview region (kernel parameter: same layout as
/// `CPreviewCounts' in render.cu)
constexpr uint32_t LOADER_PREVIEW_MAX_REGIONS = 32;
struct LoaderPreviewCounts {
    uint32_t counts[LOADER_PREVIEW_MAX_REGIONS] = {};
};

/// A preview upload done by the preview thread (see `LoaderGpuVersion::previewUploadRoutine')
struct LoaderPreviewUploadJob {
    uint32_t region = 0;
    uint32_t nb_points = 0;                                   // subsample size (<= points per region)
    std::shared_ptr<std::vector<CPoint>> points = nullptr;    // source, kept alive while it is read
    CUevent upload_event = nullptr;                           // event of the region
};

/// A drop being shown by the progressive overview (see `LoaderGpuVersion::initOverview')
struct LoaderOverviewDrop {
    uint32_t id = 0;
    uint64_t first = 0;               // index of its first point in the overview buffer
    uint32_t keep_stride = 1;         // one chunk point out of this many is drawn (the buffer is full)
    uint64_t nb_offered = 0;          // chunk points offered so far (for the stride)
    bool is_ended = false;            // every file was read, its overview batches exist
    std::string record_name = {};     // `filesRecord' entry of its overview batches ("" if none)
};

/// Range of global regular batch ids [next, end) of a file of a drop of the overview surface: `next'
/// is the first id not seen inserted yet (see `LoaderGpuVersion::updateMesh')
struct LoaderMeshBatchRange {
    uint32_t next = 0;
    uint32_t end = 0;
};

/// A file of a drop of the overview surface: its vertices (never moved until the buffers start again from
/// 0) and its triangles (moved when the surface is rebuilt with another method)
struct LoaderMeshFile {
    uint32_t vertex_base = 0;         // global index of its first vertex
    uint32_t nb_vertices = 0;
    uint32_t triangle_begin = 0;      // its triangles: [begin, begin + count) of the triangle buffer
    uint32_t nb_triangles = 0;
    uint32_t method = 0;              // `OverviewMeshMethod' of its triangles
    float edge_scale = 0.0f;          // `OverviewFileMesh::edge_scale' and `boundary' (for the seams)
    std::vector<uint32_t> seam_points = {};
    /// Colors of its chunk points (the vertex colors may be smoothed: see `LoaderMeshDrop::color_method')
    std::vector<uint32_t> colors = {};
};

/// `LoaderMeshDrop::seam_method' before its seams are made
constexpr uint32_t LOADER_MESH_NO_SEAMS = 0xFFFFFFFFu;

/// A rebuild of the overview surface (see `LoaderGpuVersion::meshStartRemesh'), defined in loader.cpp
struct LoaderMeshRemeshJob;

/// A drop drawn by the overview surface (see `LoaderGpuVersion::initMesh')
struct LoaderMeshDrop {
    uint32_t id = 0;
    bool is_ended = false;        // every file was read (its seams can be made)
    /// Some of its triangles are never replaced (overview only, or no batch id left): the drop is never
    /// retired (the surface buffers are then never started again from 0)
    bool is_permanent = false;
    /// Regular batches of its files with triangles: once all of them are inserted, the octree draws
    /// the whole drop and nothing of its surface is drawn anymore (the drop is retired)
    std::vector<LoaderMeshBatchRange> ranges = {};
    /// Its files drawn, in the order they were appended
    std::vector<LoaderMeshFile> files = {};
    /// Its seams: method (`LOADER_MESH_NO_SEAMS': not made yet) and triangles
    uint32_t seam_method = LOADER_MESH_NO_SEAMS;
    uint32_t seam_triangle_begin = 0;
    uint32_t nb_seam_triangles = 0;
    /// Smoothing of the colors of its vertices (`OverviewColorSmoothing'; done once it is ended, with its
    /// seams): none until then
    uint32_t color_method = 0;
};

/// Camera move asked by a drop (see `LoaderGpuVersion::requestFocus')
struct LoaderFocusRequest {
    uint32_t drop_id = 0;
    glm::vec3 mins = glm::vec3(0.0f);
    glm::vec3 maxs = glm::vec3(0.0f);
    /// Correction once the chunk points are read (bad header bounds): only applied if the camera is
    /// still where the first move of the same drop put it
    bool is_refinement = false;
};

/// Camera as the last automatic move left it (see `LoaderGpuVersion::applyFocusRequest')
struct LoaderAutoFocusState {
    bool is_valid = false;
    uint32_t drop_id = 0;
    double yaw = 0.0, pitch = 0.0, radius = 0.0;
    glm::dvec3 target = glm::dvec3(0.0);
};

/// One `sendToDevice' upload in flight on the loading stream (see `LoaderGpuVersion::fetchFromDevice')
struct LoaderSendRecord {
    CUevent event = nullptr;                                  // recorded after its copies
    std::vector<uint32_t> device_slots = {};                  // device batch slots it fills
    std::vector<std::shared_ptr<PointBatch>> batches = {};    // kept alive while they are copied
};


struct LoaderGpuVersion {
    using BatchBounds = LoaderBatchBounds;
    using PendingBatch = LoaderPendingBatch;
    using CameraState = LoaderCameraState;
    using LoadPriority = LoaderLoadPriority;
    using PendingSummary = LoaderPendingSummary;

    static inline std::deque<std::shared_ptr<PointBatch>> batchesQueue = {};
	static inline std::deque<std::mutex> batchesQueueMutexes = {};

    static inline std::mutex laszipReaderMtx;
    static inline std::unordered_map<std::string, std::mutex> perFileMutexes;
    static inline std::mutex perFileMutexesMtx;

    static inline std::vector<uint32_t> batchesOnGpu = {};
    /// Pinned copy of the device `batchesAddedMask', read back asynchronously (`fetchFromDevice')
    static inline void* batchesOnGpuStatus = nullptr;

    static inline CUstream stream;
    static inline CUevent eventLoadComplete;

    /// The device batch slots are handed back without blocking the main thread (`fetchFromDevice'):
    ///  - each `sendToDevice' upload records an event on the loading stream (`sendsInFlight')
    ///  - a slot only becomes `BatchHandled' in `kernel_reset_batches': right after it, the octree
    ///    update calls `onBatchesReset', which reads the mask back with an asynchronous copy on
    ///    `statusStream', waiting for that kernel and for the last upload only (not for the rendering
    ///    or the next update). Every slot occupied when it is queued is interpreted: its upload is
    ///    complete when the copy runs, so it can't show the `BatchHandled' of its previous batch
    ///  - the next `fetchFromDevice' (start of the next frame) frees the handled slots
    /// Main thread only
    static inline std::deque<LoaderSendRecord> sendsInFlight = {};
    static inline std::vector<CUevent> freeSendEvents = {};
    static inline CUstream statusStream = nullptr;
    static inline CUevent eventBatchesReset = nullptr;      // recorded on the default stream
    static inline CUevent eventStatusReadback = nullptr;    // recorded on `statusStream'
    static inline bool isStatusReadbackInFlight = false;
    static inline bool isStatusReadbackRequested = false;
    static inline std::chrono::steady_clock::time_point lastStatusReadback = {};
    static inline std::vector<uint8_t> statusReadbackEligible = {};
    /// Fallback: a readback every this many seconds while slots are occupied (the requests of
    /// `onBatchesReset' cover every `BatchHandled'; this only guards against a missed one)
    /// -> `OocSimLodSettings::STATUS_READBACK_FALLBACK_SECONDS'
    /// Called by the octree update right after `kernel_reset_batches' (main thread)
    static void onBatchesReset();
    static void queueStatusReadback();
    /// True if `batch' is part of an upload not complete yet (its device slot is not drawn yet)
    static bool isUploadInFlight(const PointBatch* batch);

    /// At most this many device slots hold out-of-view batches (they are only sent when nothing in
    /// view is left to load): an update started just before the camera moves then holds few batches
    /// the camera left, and the batches of the new view get the next update quickly. 0 = no limit
    /// -> `OocSimLodSettings::MAX_OUT_OF_VIEW_DEVICE_SLOTS'
    static inline std::vector<uint8_t> deviceSlotIsOutOfView = {};


    static inline std::vector<CUmemcpyAttributes> loadingAttributes = {
        CUmemcpyAttributes {
            .srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            .srcLocHint = {CU_MEM_LOCATION_TYPE_HOST},
            .dstLocHint = {CU_MEM_LOCATION_TYPE_DEVICE},
            .flags = CU_MEMCPY_FLAG_DEFAULT
        }
    };
    static inline std::vector<uint64_t> loadingAttributesIndices = {0};

    /// Every batch not loaded yet: ranked again with the current camera at each loading round
    /// (`loadPendingBatches'); a queue slot is only taken when a batch is picked for loading
    static inline std::vector<PendingBatch> pendingBatches = {};
    static inline std::mutex pendingBatchesMtx;
    /// Bounds of the batch in each slot of `batchesQueue' (guarded like the slot: written when the
    /// slot is taken, then when the batch is loaded, before it is published in `loadedBatches')
    static inline std::vector<BatchBounds> slotsBounds = {};
    /// The loader stays at most this many device updates ahead (loaded but not yet sent batches, plus
    /// one being loaded per worker): loading decisions are taken late, with the current camera
    /// (1: fewer stale batches to work through after a camera move)
    /// -> `OocSimLodSettings::LOAD_AHEAD_FACTOR'
    /// When the loader is that far ahead, a pending batch replaces the worst loaded (not yet sent) one
    /// if it is this many times better (screen-space size, or distance): the loaded batches of a
    /// region the camera left don't hold back the region it flies to
    /// -> `OocSimLodSettings::PREEMPTION_FACTOR'
    /// Centre bias of the loading priority, same formula as `VISIBILITY_CENTER_WEIGHT' in render.cu:
    /// score *= 1 - weight * (distance of the box's on-screen centre to the screen centre / half
    /// diagonal). 0 = no bias: boxes at the same distance score the same wherever they are on screen
    /// -> `OocSimLodSettings::LOAD_CENTER_WEIGHT'

    static inline std::mutex cameraStateMtx;
    static inline CameraState cameraState = {};
    static CameraState getCameraState();

    static LoadPriority loadPriority(const BatchBounds& bounds, const CameraState& camera);
    static bool isClearlyBetter(const LoadPriority& a, const LoadPriority& b);

    /// At most this many workers decode batches of the same file at once (each one has its own
    /// LASzip reader); 0 = no limit: the region in front of the camera, often one or two tiles, is
    /// loaded by every worker instead of one
    /// -> `OocSimLodSettings::MAX_READERS_PER_FILE'
    /// A load in progress re-ranks its batch with the current camera every this many points, and is
    /// cancelled when a pending batch is clearly better (`isClearlyBetter'); it goes
    /// back to the pending batches, nothing of it was published. Not after half of the batch
    /// -> `OocSimLodSettings::CANCEL_CHECK_INTERVAL'
    /// Age after which `getPendingSummary' scans the pending batches again
    /// -> `OocSimLodSettings::PENDING_SUMMARY_REFRESH_SECONDS'

    /// Index of the best pending batch a worker may pick (its file has fewer than
    /// `MAX_READERS_PER_FILE' readers), -1 if none. `pendingBatchesMtx' must be held
    static int64_t selectBestPending(const CameraState& camera, LoadPriority& best_priority);
    /// Best pending batch with the current camera, scanned at most every
    /// `PENDING_SUMMARY_REFRESH_SECONDS', and again after every pick (a pick invalidates it).
    /// `pendingBatchesMtx' must NOT be held
    static PendingSummary getPendingSummary();
    /// True if some batch in view (tier 0 with the current camera) is pending or being loaded: the
    /// out-of-view loaded batches are then not sent (see `sendToDevice')
    static bool hasInViewWork(const CameraState& camera);
    static inline std::mutex pendingSummaryMtx;
    static inline PendingSummary pendingSummary = {};
    static inline std::chrono::steady_clock::time_point pendingSummaryTime = {};
    /// False when a batch was picked since the last scan (the summary may name it: scanned again)
    static inline bool pendingSummaryIsValid = false;
    /// Load the highest priority pending batches (replaces `enqueueBatches' + `loadPointsInBatches'):
    /// in parallel, starts the persistent loading workers on the first call
    static void loadPendingBatches();
    /// Load the current best pending batch (one worker step); false if nothing was loaded
    static bool loadOneBatch();
    /// Number of loading workers decoding point cloud files at the same time: `MAX_LOADING_THREADS',
    /// or a quarter of the CPU cores when it is 0, at most the number of cores and
    /// `MAX_BATCHES_PER_LOAD'. The overview of dropped files is read with every core instead
    /// (see `createNewBatchesFromFiles')
    static uint32_t nbLoadingThreads();
    /// Stop and join the loading workers (also registered with `std::atexit' when they start, so
    /// that they never outlive the static data they use, whatever the way the program exits)
    static void stopLoading();
    /// A batch whose loading fails this many times is skipped (its points are never sent: after a
    /// LAZ decoding error, the points decoded just before it can't be trusted)
    /// -> `OocSimLodSettings::MAX_LOAD_ATTEMPTS'

    /// Persistent loading workers (parallel mode)
    static inline std::mutex loadingWorkersMtx;
    static inline std::vector<std::thread> loadingWorkers = {};
    static inline std::atomic<bool> stopLoadingWorkers{false};
    /// Calls of `loadingRoutine' in progress (`stopLoading' waits for them: main.cpp's loading
    /// thread is not joined when the program exits on an error)
    static inline std::atomic<uint32_t> nbLoadingRoutinesRunning{0};
    static inline uint32_t nbLoadingWorkers = 1;
    /// Batches being loaded, and number of workers reading each file (guarded by `pendingBatchesMtx')
    static inline std::atomic<uint32_t> nbLoadsInFlight{0};
    static inline std::unordered_map<std::string, uint32_t> filesBeingRead = {};
    /// Estimated bounds of the batches being loaded (guarded by `pendingBatchesMtx')
    static inline std::unordered_map<const PointBatch*, BatchBounds> loadsInFlightBounds = {};

    static inline std::mutex loadedBatchesMtx;
    static inline std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> loadedBatches;
    /// Overview batches (one point per LAZ chunk of every dropped file, see
    /// `createNewBatchesFromFiles'): already in memory, sent to the device before any other batch
    /// Guarded by `loadedBatchesMtx'
    static inline std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> loadedOverviewBatches;

    /// Stride of the overview sample when the chunk points of a file can't be used: uncompressed LAS
    /// files (any point can be read directly) or LAZ files with variable-size chunks
    /// (50000 is the LASzip default chunk size)
    /// -> `OocSimLodSettings::OVERVIEW_FALLBACK_STRIDE'

    struct FileInfo {
        std::shared_ptr<laszip_header> header = nullptr;
        uint32_t nb_batches = 0;
        std::atomic<uint32_t> nb_batches_loaded = 0;
        std::atomic<uint32_t> nb_batches_on_device = 0;
        std::atomic<uint32_t> nb_batches_inserted = 0;
    };

    static inline std::unordered_map<std::string, FileInfo> filesRecord = {};
    static inline std::mutex filesRecordMtx;

    static void createNewBatches(string file);
    /// Create the batches of several files dropped together (LidarScout-like first stage):
    ///  1. the first point of every LAZ chunk (stored uncompressed: one seek and one point read
    ///     each) of every file is read, and these points are mixed into "overview" batches sent
    ///     before anything else: the first octree update sees the whole data set (overview of the
    ///     entire cloud, tight octree root)
    ///  2. then the regular batches of every file are created as before (the overview points are
    ///     inserted a second time with them); never with overview only (`loadOverviewOnly')
    static void createNewBatchesFromFiles(std::vector<std::string> files);
    static bool run(CuRast* editor, CUcontext* context);

    static void init();
    static void destroy();
    static void fetchFromDevice();
    static bool sendToDevice();

    static void loadingRoutine();


    /// File Explorer window: the folder tree of the dropped files and their loading progress (shown when
    /// `CuRastSettings::showFileExplorer', toggled from the toolbar)
    static void filesRecordUi();
    /// Overview section of the toolbar: File Explorer toggle, camera on the overview, settings of the next
    /// drops (auto focus, fill order, loading during the overview, overview only) and the overview
    /// surface (drawn, method). Called inside the toolbar window
    static void overviewToolbarUi();

    /// Loading progress (points of the regular batches only: the overview points are inserted twice)
    /// Written by the threads creating batches, the loading workers and the main thread
    static inline std::atomic<uint64_t> nbPointsToLoad{0};
    static inline std::atomic<uint64_t> nbPointsInserted{0};
    static inline std::atomic<uint64_t> nbPointsSkipped{0};
    /// The counters above with the insertion rate: updated every `OocSimLodSettings::LOAD_RATE_WINDOW_SECONDS',
    /// from the points inserted during that period (main thread only: it keeps the last measure)
    static LoaderProgress loadingProgress();
    static glm::vec3 batchHeaderCenter(const laszip_header& h);

    static inline std::atomic<float> cameraPosX{0.0f};
    static inline std::atomic<float> cameraPosY{0.0f};
    static inline std::atomic<float> cameraPosZ{0.0f};
    static void updateCameraSnapshot();
    static vec3 getCameraSnapshot();

    /// Clear the unused batches
    static void clearUnusedBatches();

    /// Preview of the loaded batches not sent yet ("stage 1"): the batches in view waiting on the host
    /// for a free device slot are drawn from a small device buffer until they are sent (from then on,
    /// `kernel_draw_pending_batches' draws them from their device slot until they are inserted)
    /// The buffer has `PREVIEW_NB_REGIONS' regions of `PREVIEW_POINTS_PER_REGION' points: the best
    /// batches in view get one each, with an even subsample of their points. A batch is only uploaded
    /// when it enters the preview (no copy when nothing changes)
    /// What is drawn once is never lost: a batch keeps its region until it is sent (then its device
    /// slot, then the octree draw it), whatever the camera does; a previewed batch is neither demoted
    /// nor held back, so its region is always freed
    /// -> `OocSimLodSettings::PREVIEW_ENABLED'
    /// -> `OocSimLodSettings::PREVIEW_NB_REGIONS'
    /// -> `OocSimLodSettings::PREVIEW_POINTS_PER_REGION'
    static inline std::vector<LoaderPreviewRegion> previewRegions = {};
    static inline uint32_t previewPointsPerRegion = 0;            // as allocated
    static inline CPoint* previewDevicePoints = nullptr;           // nb regions x points per region
    static inline CPoint* previewPinnedPoints = nullptr;           // staging of the uploads (same layout)
    static inline CUstream previewStream;
    /// Recorded after the preview draw of every frame: a region is only overwritten once the draws
    /// launched before have read it
    static inline CUevent previewDrawnEvent;
    static void initPreview();
    static void destroyPreview();
    /// The preview uploads (subsample of the batch into the pinned staging, copy to the device) are
    /// done by a background thread: the main thread only assigns the regions (`updatePreview')
    /// A region is drawn once `previewRegionSubmitted' is set (the copy and its event are recorded)
    /// and its event is complete
    static inline std::thread previewThread;
    static inline std::mutex previewJobsMtx;
    static inline std::condition_variable previewJobsCv;
    static inline std::deque<LoaderPreviewUploadJob> previewJobs = {};
    static inline bool stopPreviewThread = false;
    static inline std::unique_ptr<std::atomic<bool>[]> previewRegionSubmitted = nullptr;
    static inline CUcontext previewContext = nullptr;
    static void previewUploadRoutine();

    /// Progressive preview: a batch in view is drawn while it is decoded, from its first
    /// `PREVIEW_PROGRESSIVE_FIRST_POINTS' points on, then every `PREVIEW_PROGRESSIVE_INTERVAL' points
    /// (its region is refreshed with an even subsample of the points decoded so far), then with
    /// the whole batch once it is loaded. A batch whose preview is drawn is not cancelled while
    /// it is in view (what is drawn is not lost); out of view it can be, and its region is released
    /// -> `OocSimLodSettings::PREVIEW_PROGRESSIVE'
    /// -> `OocSimLodSettings::PREVIEW_PROGRESSIVE_FIRST_POINTS'
    /// -> `OocSimLodSettings::PREVIEW_PROGRESSIVE_INTERVAL'
    /// Batches being decoded with a progressive preview (registered by their worker)
    static inline std::mutex partialPreviewMtx;
    static inline std::vector<LoaderPartialPreview> partialPreviews = {};

    /// Before decoding a batch, ask the OS to read its part of the file ahead (`posix_fadvise'
    /// `WILLNEED'): large asynchronous reads instead of the small synchronous ones of LASzip
    /// -> `OocSimLodSettings::READ_AHEAD'
    /// Main thread, every frame before `sendToDevice' (a sent batch stays previewed until
    /// `fetchFromDevice' sees its upload complete: its device slot is drawn from then on)
    static void updatePreview();
    /// Points to draw per region; returns false if nothing is visible (main thread)
    static bool previewDrawCounts(LoaderPreviewCounts& counts);
    /// After the preview draw (main thread)
    static void previewRecordDrawn();

    /// Progressive overview ("stage 0", see `OocSimLodSettings::OVERVIEW_BUFFER_MAX_POINTS'): the
    /// chunk points of a drop are drawn as soon as they are read, from an append-only buffer, instead
    /// of once every file of the drop is read. The octree is not involved meanwhile: the overview
    /// batches are still created once every file is read (shuffled over the whole drop, the root comes
    /// from the headers anyway), then sent and inserted as before
    ///  - the readers append their points (per file, and every `LOADER_OVERVIEW_PUBLISH_INTERVAL'
    ///    points inside a large file) to the pinned buffer (`overviewAppend')
    ///  - every frame, the main thread uploads what was appended since (`updateOverview') and draws
    ///    every point uploaded so far
    ///  - a drop stays drawn until the octree draws it: every overview batch of the drop inserted
    ///    (until then both draw the same points, which does no harm). Then the drop is retired; once
    ///    every drop is retired, the buffer starts again from 0
    static inline CPoint* overviewPinnedPoints = nullptr;
    static inline CPoint* overviewDevicePoints = nullptr;
    static inline uint64_t overviewCapacity = 0;
    /// Guards the cursor and the drops (the readers append, the main thread retires)
    static inline std::mutex overviewMtx;
    static inline uint64_t overviewWritten = 0;                   // cursor (pinned buffer)
    static inline std::deque<LoaderOverviewDrop> overviewDrops = {};
    static inline uint32_t overviewNextDropId = 1;
    /// Main thread only
    static inline uint64_t overviewUploaded = 0;                  // [0, this) is on the device
    static inline uint64_t overviewUploadEnd = 0;                 // end of the upload in flight
    static inline bool isOverviewUploadInFlight = false;
    static inline uint64_t overviewDrawBegin = 0;                 // drawn: [begin, overviewUploaded)
    static inline CUstream overviewStream = nullptr;
    static inline CUevent overviewUploadEvent = nullptr;
    /// Recorded after every overview draw: an upload only overwrites device points (after a reset
    /// to 0) once the draws launched before have read them
    static inline CUevent overviewDrawnEvent = nullptr;
    static void initOverview();
    static void destroyOverview();
    /// A drop starts (its headers are read): `estimated_points' chunk points expected
    static uint32_t overviewBeginDrop(uint64_t estimated_points);
    /// Any thread: chunk points read for the drop (the buffer keeps what fits)
    static void overviewAppend(uint32_t drop_id, const CPoint* points, uint64_t nb_points);
    /// Every file of the drop was read; its overview batches are in `filesRecord[record_name]'
    static void overviewEndDrop(uint32_t drop_id, const std::string& record_name);
    /// Main thread, every frame: upload, retire, reset
    static void updateOverview();
    /// Points to draw (main thread): false if none
    static bool overviewDrawRange(uint64_t& first, uint32_t& nb_points);
    /// After the overview draw (main thread)
    static void overviewRecordDrawn();

    /// Overview surface (LidarScout-like, without its network; see `OocSimLodSettings::OVERVIEW_MESH_*'):
    /// the chunk points of every file are triangulated as soon as they are read
    /// (`overviewMeshTriangulateFile', on the thread that read them), and the boundaries of the files
    /// of a drop are joined once every file is read (`overviewMeshTriangulateSeams', in a rebuild job:
    /// see `meshStartRemesh'). The triangles are drawn (`kernel_draw_overview_mesh') until the regular
    /// batches of their region are inserted:
    ///  - every regular batch gets a global id (`PointBatch::mesh_batch_id', reserved per file by
    ///    `meshReserveBatchIds'); chunk point k of a file is point k x stride of the file, so it lies
    ///    in the batch of points [b x MAX_POINTS_PER_BATCHES, (b + 1) x MAX_POINTS_PER_BATCHES) with
    ///    b = k x stride / MAX_POINTS_PER_BATCHES: every vertex knows the batch that replaces it
    ///  - `fetchFromDevice' sets the bit of every inserted batch (`meshMarkInserted'), uploaded with
    ///    the triangles; a triangle is no longer drawn once the batches of its three vertices are
    ///    inserted: the surface disappears batch by batch, without cracks (a triangle between an
    ///    inserted and a pending batch stays until both are in, behind the real points: depth bias)
    ///  - append-only buffers like the progressive overview (pinned staging written by the readers,
    ///    uploaded by the main thread every frame); once every drop is retired (all its batches
    ///    inserted), they start again from 0
    ///  - the vertices are appended whatever the method (none too): switching the method in the toolbar
    ///    rebuilds the triangles of every drawn drop in the background (`meshStartRemesh'), from the
    ///    vertices in the pinned staging, into the same buffers (no allocation)
    static inline COverviewMeshVertex* meshPinnedVertices = nullptr;
    static inline COverviewMeshVertex* meshDeviceVertices = nullptr;
    static inline COverviewMeshTriangle* meshPinnedTriangles = nullptr;
    static inline COverviewMeshTriangle* meshDeviceTriangles = nullptr;
    static inline uint64_t meshVertexCapacity = 0;
    static inline uint64_t meshTriangleCapacity = 0;
    /// Inserted regular batches: one bit per global batch id (`OocSimLodSettings::OVERVIEW_MESH_MAX_BATCH_IDS',
    /// a multiple of 32). Host copy (main thread), pinned staging of the uploads, device copy
    static inline uint32_t meshBatchIdCapacity = 0;
    static inline std::vector<uint32_t> meshInsertedBits = {};
    static inline uint32_t* meshPinnedBits = nullptr;
    static inline uint32_t* meshDeviceBits = nullptr;
    static inline uint32_t meshBitsDirtyBegin = 0;                // words changed since the last upload:
    static inline uint32_t meshBitsDirtyEnd = 0;                  // [begin, end)
    /// Next global batch id (any thread)
    static inline std::atomic<uint64_t> meshNextBatchId{0};
    /// Guards the cursors and the drops (the readers append, the main thread retires and resets)
    static inline std::mutex meshMtx;
    static inline uint64_t meshVerticesWritten = 0;               // cursors (pinned staging)
    static inline uint64_t meshTrianglesWritten = 0;
    static inline std::deque<LoaderMeshDrop> meshDrops = {};
    static inline uint32_t meshNextDropId = 1;
    /// Main thread only
    static inline uint64_t meshVerticesUploaded = 0;              // [0, this) is on the device
    static inline uint64_t meshTrianglesUploaded = 0;
    static inline uint64_t meshVerticesUploadEnd = 0;             // end of the upload in flight
    static inline uint64_t meshTrianglesUploadEnd = 0;
    static inline bool isMeshUploadInFlight = false;
    static inline CUstream meshStream = nullptr;
    static inline CUevent meshUploadEvent = nullptr;
    /// Recorded after every surface draw: an upload only overwrites device data (after a reset to 0)
    /// once the draws launched before have read it
    static inline CUevent meshDrawnEvent = nullptr;
    /// Draw the surface (toolbar checkbox; initial value `OocSimLodSettings::OVERVIEW_MESH_DRAW')
    static inline bool drawOverviewMesh = true;
    /// Triangulation method (`OocSimLodSettings::OVERVIEW_MESH_*', toolbar combo; read per file and by the
    /// rebuild jobs): the methods share the buffers, switching allocates nothing and rebuilds the drawn
    /// drops. Initial value `OocSimLodSettings::OVERVIEW_MESH_METHOD' (none: no buffers, the combo is
    /// disabled)
    static inline std::atomic<uint32_t> overviewMeshMethod{OocSimLodSettings::OVERVIEW_MESH_DELAUNAY_XY};
    /// Smoothing of the vertex colors of the ended drops (`OocSimLodSettings::OVERVIEW_MESH_COLOR_*',
    /// toolbar combo; read by the rebuild jobs): switching it rebuilds the colors of the drawn drops
    static inline std::atomic<uint32_t> overviewMeshColorSmoothing{OocSimLodSettings::OVERVIEW_MESH_COLOR_NONE};
    /// Main thread: the rebuild in progress (null: none). It works on copies of the vertices; the
    /// buffers are not started again from 0 while it exists
    static inline std::shared_ptr<LoaderMeshRemeshJob> meshRemeshJob = nullptr;
    static void initMesh();
    static void destroyMesh();
    /// Any thread: `nb_batches' consecutive global batch ids for the regular batches of a file (the
    /// first one), or `OVERVIEW_MESH_NO_BATCH' (no surface, or no id left: its triangles stay)
    static uint32_t meshReserveBatchIds(uint64_t nb_batches);
    /// A drop starts: its id (0 if there is no surface)
    static uint32_t meshBeginDrop();
    /// Any thread: append the chunk points of a file (`samples', every `stride'-th point of the file,
    /// whose regular batches start at global id `batch_id_base', `nb_file_batches' of them) and their
    /// triangulation with `method' (`mesh': indices into `samples'; none: no triangle). False if it
    /// was not appended (no surface, buffers full: all or nothing)
    static bool meshAppendFile(uint32_t drop_id, const std::vector<CPoint>& samples, uint64_t stride,
        uint32_t batch_id_base, uint64_t nb_file_batches, uint32_t method, OverviewFileMesh&& mesh);
    /// Every file of the drop was read: its seams can be made (by the next rebuild job) and the drop can
    /// be retired
    static void meshEndDrop(uint32_t drop_id);
    /// Main thread: the regular batch of global id `batch_id' is inserted (`fetchFromDevice')
    static void meshMarkInserted(uint32_t batch_id);
    /// Main thread, every frame (after `fetchFromDevice'): rebuilt triangles, retire, reset, rebuild
    /// jobs, upload
    static void updateMesh();
    /// Main thread, under `meshMtx': start a rebuild job if some drawn file or ended drop has no
    /// triangles of the current method yet (method switched, files appended during a switch, seams of a
    /// drop just ended), or an ended drop has no colors of the current smoothing (or its triangles change
    /// under a laplacian). The job (a detached thread) triangulates copies of their vertices (files in
    /// parallel), then the seams of their drops, then smooths the colors of their drops
    static void meshStartRemesh();
    /// Main thread, under `meshMtx', no upload in flight: the triangles of a finished job replace the
    /// ones of its files and seams (the triangle buffer is rebuilt and uploaded again, from 0), and its
    /// colors the colors of the vertices of its drops (the vertices are uploaded again)
    static void meshApplyRemesh(LoaderMeshRemeshJob& job);
    /// Main thread: triangles to draw (0: nothing to draw)
    static uint32_t meshDrawCount();
    /// After the surface draw (main thread)
    static void meshRecordDrawn();

    /// Camera: a drop asks to frame its files (`requestFocus', any thread), the main thread does it at
    /// the start of the next frame (`applyFocusRequest', in `run') if `autoFocusOnDrop' is set
    /// Initial values from `OocSimLodSettings::AUTO_FOCUS_ON_DROP' / `OVERVIEW_FILL_ORDER', changed
    /// in the toolbar (Overview section)
    static inline bool autoFocusOnDrop = true;                    // main thread only
    static inline std::atomic<uint32_t> overviewFillOrder{OocSimLodSettings::OVERVIEW_FILL_SHUFFLED};
    static inline std::mutex focusRequestMtx;
    static inline std::optional<LoaderFocusRequest> focusRequest = std::nullopt;   // the latest one
    /// Camera as the last automatic move left it (main thread): a refinement is only applied if the
    /// camera has not moved since
    static inline LoaderAutoFocusState lastAutoFocus = {};
    static void requestFocus(const LoaderFocusRequest& request);
    static void applyFocusRequest();

    /// Regular batches created during the overview (see `OocSimLodSettings::LOAD_BATCHES_DURING_OVERVIEW'):
    /// each file gets its batches as soon as its chunk points are read (their bounds come from them),
    /// and the loading workers pick them as usual (camera priority). Initial value from the settings,
    /// changed in the toolbar (Overview section); read once per drop
    static inline std::atomic<bool> loadBatchesDuringOverview{true};
    /// Overview only (see `OocSimLodSettings::LOAD_OVERVIEW_ONLY'): the regular batches of a drop are
    /// never created, only its overview batches reach the octree. Initial value from the settings,
    /// changed in the toolbar (Overview section); read once per drop (when it starts)
    static inline std::atomic<bool> loadOverviewOnly{false};
    /// Drops whose overview is being read with their batches created meanwhile: while there is one, at
    /// most `nbLoadsDuringOverview()' batches are loaded at once (`loadOneBatch')
    static inline std::atomic<uint32_t> nbOverviewsLoadingBatches{0};
    static uint32_t nbLoadsDuringOverview();
    /// Drops whose overview batches were created (their first batches set the root of the octree)
    static inline std::atomic<uint32_t> nbOverviewsCreated{0};
};