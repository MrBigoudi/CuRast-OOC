#pragma once

#include <cstdint>

/// A structure containing all the settings for the OOC-SimLod
/// To avoid recompile time, change the values in the `SETTINGS_TOML_FILE' rather than here
struct OocSimLodSettings {
    /////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// FIXED /////////////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// The settings toml file from which to read the configuration
    /// Default to `settings.toml'
    static const char* SETTINGS_TOML_FILE;
    /// The temporary files directory to store nodes in disk
    /// Default to `build/tmp'
    static const char* TEMPORARY_NODE_STORAGE_DIRECTORY;

    /// The number of points in a chunk
    /// This setting is set as a constant to be used in static arrays
    static constexpr uint32_t NB_POINTS_PER_CHUNK = 1024;
    /// The number of voxels in a chunk: a voxel (`CVoxel', 8 bytes) is half a point (`CPoint', 16
    /// bytes), so a voxel chunk holds twice as many elements in the same memory. Both kinds of chunks
    /// come from the same pool (`CChunk'), so the memory is shared between points and voxels as needed
    static constexpr uint32_t NB_VOXELS_PER_CHUNK = 2 * NB_POINTS_PER_CHUNK;
    /// The occupancy grid size per dimension
    /// This setting is set as a constant to be used in static arrays
    /// At most 256: a voxel stores its cell coordinates on 8 bits per axis (`CVoxel')
    static constexpr uint32_t GRID_SIZE_PER_DIMENSION = 128;
    /// The occupancy grid complete size
    static constexpr uint32_t GRID_SIZE = GRID_SIZE_PER_DIMENSION 
        * GRID_SIZE_PER_DIMENSION 
        * GRID_SIZE_PER_DIMENSION
    ;



    /////////////////////////////////////////////////////////////////////////
    /////////////////////////// DEVICE PROPERTIES ///////////////////////////
    /////////////////////////////////////////////////////////////////////////
    
    /// The number of multiprocessors
    static inline uint32_t DEVICE_ATTRIBUTE_NB_SM;
    /// The maximum number of threads per sm
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_THREADS_PER_SM;
    /// The maximum number of threads per block
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK;
    /// The maximum number of blocks per sm
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_SM;
    /// The maximum block size
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X;
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y;
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z;
    /// The maximum grid size
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_GRID_DIM_X;
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y;
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z;
    static inline uint32_t DEVICE_ATTRIBUTE_MAX_GRID_SIZE_FOR_MAX_BLOCK_SIZE;
    /// The maximum available vram
    static inline double DEVICE_TOTAL_MEMORY;
    static inline double DEVICE_AVAILABLE_MEMORY;

    /// The host physical memory, and the part of it available at startup (Linux: `MemAvailable')
    static inline double HOST_TOTAL_MEMORY;
    static inline double HOST_AVAILABLE_MEMORY;



    /////////////////////////////////////////////////////////////////////////
    ///////////////////////////// MISCELLANEOUS /////////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// Measure the timings
    static inline bool MEASURE_TIMINGS;
    /// Tells if need to find automatic properties
    static inline bool DERIVE_AUTOMATIC_PROPERTIES;
    /// Tells if the point cloud filling network can be used
    static inline bool IS_USING_NN;



    /////////////////////////////////////////////////////////////////////////
    ////////////////////////////// BATCH SIZES //////////////////////////////
    /////////////////////////////////////////////////////////////////////////
    
    /// The size of the batches list
    /// The size is not constant to handle big sequential versions
    static inline uint32_t BATCHES_LIST_SIZE;
    /// The maximum number of points per batches
    static inline uint32_t MAX_POINTS_PER_BATCHES;

    /// The minimum number of batches that can be loaded from disk at once
    static inline uint32_t MIN_BATCHES_PER_LOAD;
    /// The maximum number of batches that can be loaded from disk at once
    static inline uint32_t MAX_BATCHES_PER_LOAD;
    /// The maximum number of threads decoding point cloud files at the same time
    /// 0 = automatic (a quarter of the CPU cores)
    static inline uint32_t MAX_LOADING_THREADS;

    /// The minimum number of batches that can be loaded to the GPU at once
    /// A batch is loaded as a collection of points on the GPU only for the brute-force comparison
    static inline uint32_t MIN_BATCHES_PER_GPU_LOAD;
    /// The maximum number of batches that can be loaded to the GPU at once
    static inline uint32_t MAX_BATCHES_PER_GPU_LOAD;

    /// The minimum number of batches that should be added at the same time in the octree
	static inline uint32_t MIN_BATCHES_PER_OCTREE_UPDATE;
    /// The maximum number of batches that should be added at the same time in the octree
    static inline uint32_t MAX_BATCHES_PER_OCTREE_UPDATE;

    /// The number of attempts after which the minimum variables are ignored
    static inline uint32_t MAX_ATTEMPTS_BEFORE_IGNORING_MIN_VARIABLES;



    /////////////////////////////////////////////////////////////////////////
    /////////////////////////// OCTREE PROPERTIES ///////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// The maximum number of points in a leaf node
    static inline uint32_t MAX_POINTS_PER_LEAF;
    /// The maximum number of voxels a node keeps (stored on the host, exchanged, cached for the rendering).
    /// An inner node samples its whole subtree on a 128^3 grid: over vegetation or walls it needs many more
    /// cells than a leaf has points. The voxels beyond are lost (`CFlagHasIncompleteVoxels'): the node then
    /// misses whole regions of its subtree, which show as holes wherever it is drawn instead of its children
    static inline uint32_t MAX_VOXELS_PER_NODE;

    /// The size of the LRU updates cache
    static inline uint32_t LRU_UPDATES_CACHE_SIZE;
    /// The size of the LRU cpu cache
    static inline uint32_t LRU_CPU_CACHE_SIZE;

    /// The maximum number of chunks allowed in memory
    static inline uint32_t NB_ALLOCABLE_CHUNKS;
    /// The maximum number of occupancy maps allowed in memory (one 16 KB top table per inner node, see
    /// `COccupancyMap')
    static inline uint32_t NB_ALLOCABLE_GRIDS;
    /// The occupancy bricks (64 bytes, 8^3 cells each) shared by all the maps
    static inline uint32_t NB_ALLOCABLE_OCCUPANCY_BRICKS;
    /// The maximum number of nodes allowed in memory
    static inline uint32_t NB_ALLOCABLE_NODES;

    /// Threads reading / writing the node files of the octree update; 0 = automatic
    static inline uint32_t DISK_IO_THREADS;



    /////////////////////////////////////////////////////////////////////////
    ////////////////////////////// GPU VERSION //////////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// The initial maximum number of nodes allowed to be created during runtime
    static inline uint32_t MAX_NB_NODES; 
    /// The maximum number of nodes that can be exchanged at once between the host and the device
    static inline uint32_t MAX_NB_NODES_TO_EXCHANGE;
    /// The maximum number of spilling points
    static inline uint32_t MAX_NB_SPILLING_POINTS;
    /// The maximum number of backlog voxels
    static inline uint32_t MAX_NB_BACKLOG_VOXELS;
    /// The maximum number of voxels chunk that can be exchanged at once (NB_VOXELS_PER_CHUNK voxels each)
    static inline uint32_t MAX_NB_VOXELS_CHUNKS_TO_EXCHANGE;
    /// The maximum number of Count/Split operations per update
    static inline uint32_t MAX_NB_COUNT_SPLIT_ITERATION;



    /////////////////////////////////////////////////////////////////////////
    //////////////////////////// AUTOMATIC SIZING ///////////////////////////
    /////////////////////////////////////////////////////////////////////////
    // Inputs of `init_default' (only used when `DERIVE_AUTOMATIC_PROPERTIES' is set); see the
    // comments of `init_default' for the meaning and the justification of each of them

    /// Device memory left to everything `init_default' can't account for: allocations made after it
    /// (kernels compiled later, local memory of the kernels, CUB temporary storage, framebuffers
    /// resized with the window, ...): RESERVE_MB + RESERVE_FRACTION x total device memory
    static inline double DEVICE_MEMORY_RESERVE_MB;
    static inline double DEVICE_MEMORY_RESERVE_FRACTION;
    /// Extra reserve when the point cloud filling network is used (`IS_USING_NN')
    static inline double NN_MEMORY_RESERVE_MB;
    /// Largest share of the usable device memory given to each family of buffers (rendering: the render
    /// cache, see RENDER_CACHE_BYTES)
    static inline double RENDERING_MEMORY_FRACTION;
    static inline double NODE_IDS_MEMORY_FRACTION;
    static inline double UPDATE_MEMORY_FRACTION;
    static inline double EXCHANGE_MEMORY_FRACTION;
    /// Size of the spilling / backlog buffers, per point of an octree update
    static inline double SPILLING_POINTS_PER_UPDATE_POINT;
    static inline double BACKLOG_VOXELS_PER_UPDATE_POINT;
    /// Composition of the pools, per resident node: average fill of a node's chunk list (relative to
    /// MAX_POINTS_PER_LEAF), occupancy grids per resident node, node slots per resident node
    static inline double CHUNKS_FILL_RATIO;
    static inline double GRIDS_PER_RESIDENT_NODE;
    /// Occupancy bricks per resident node (a surface crossing an inner node takes ~300-500 bricks)
    static inline double OCCUPANCY_BRICKS_PER_RESIDENT_NODE;
    /// Share of the resident nodes counted as inner nodes (holding voxels, half the chunks of a leaf)
    static inline double INNER_NODES_FRACTION;
    static inline double NODES_PER_RESIDENT_NODE;
    /// Nodes an update brings in (loaded or created), per MAX_POINTS_PER_LEAF points of the update
    static inline double TRANSIENT_NODES_PER_UPDATE_LEAF;
    /// Smallest updates cache accepted before the update size is reduced
    static inline uint32_t MIN_LRU_UPDATES_CACHE_SIZE;
    /// Share of the host physical memory given to the pinned host cache (`LRU_CPU_CACHE_SIZE')
    static inline double HOST_CACHE_MEMORY_FRACTION;
    /// Testing: > 0 sizes the buffers as on a card with this much memory (GB); 0 = the real card
    static inline double SIMULATED_DEVICE_MEMORY_GB;



    /////////////////////////////////////////////////////////////////////////
    //////////////////////////////// RENDERING //////////////////////////////
    /////////////////////////////////////////////////////////////////////////
    // See RenderInterface.h: level of detail on the device, render cache of the stored nodes, streamed
    // from host RAM / disk. A node is always drawn whole

    /// Device memory of the render cache (pages of the stored points / voxels of the nodes drawn), in
    /// bytes (MB in the toml file). With DERIVE_AUTOMATIC_PROPERTIES, at most RENDERING_MEMORY_FRACTION
    /// of the usable device memory
    static inline uint64_t RENDER_CACHE_BYTES;
    /// Staging buffer of an upload of the streaming (pinned host memory + as much device memory), in
    /// bytes (MB in the toml file); RENDER_NB_UPLOAD_SLOTS of them, so that reading, transferring and
    /// committing overlap
    static inline uint64_t RENDER_UPLOAD_BYTES;
    static constexpr uint32_t RENDER_NB_UPLOAD_SLOTS = 2;
    /// Nodes requested by the level of detail per frame, at most (the most important are streamed first)
    static inline uint32_t RENDER_MAX_REQUESTS;
    /// Nodes visited by the level of detail per frame, at most (the parents of the nodes beyond are not
    /// refined: coarser, never a hole)
    static inline uint32_t LOD_MAX_NODES;
    /// Share of the render cache the nodes drawn may take (the rest: the reserve, the prefetched nodes
    /// and the nodes drawn recently). Beyond it the level of detail gets coarser, uniformly on screen
    static inline double LOD_CACHE_BUDGET_FRACTION;
    /// Share of the render cache kept free for the uploads and the eviction pass
    static inline double LOD_CACHE_RESERVE_FRACTION;
    /// Prefetch band around the view: the view frustum widened by this factor (1 = no prefetch outside the view)
    static inline float LOD_GUARD_BAND;
    /// Prefetch of the next level of detail: the children of a drawn node whose voxels are larger than this
    /// fraction of the target (0 = no prefetch of the next level)
    static inline float LOD_NEXT_LEVEL_FACTOR;
    /// Largest voxel (pixels) the render cache budget may lead to: the level of detail gets coarser to fit
    /// the budget down to that, never further (beyond, the budget is exceeded)
    static inline float LOD_MAX_VOXEL_PIXEL_SIZE;
    /// Node / child pairs whose coverage is checked per frame, at most (does the node's content cover the
    /// child's? where it doesn't, the child keeps being drawn instead of the node's voxels)
    static inline uint32_t LOD_COVERAGE_CHECKS_PER_FRAME;
    /// Threads reading the node files for the renderer; 0 = automatic
    static inline uint32_t STREAM_IO_THREADS;
    /// Voxels are drawn as camera-facing squares of VOXEL_SPLAT_SCALE cells, at most VOXEL_SPLAT_MAX_PIXELS
    /// pixels wide. With the target level of detail they are about a pixel: they are only larger while a
    /// finer level of detail is loading (never a hole)
    static inline float VOXEL_SPLAT_SCALE;
    static inline uint32_t VOXEL_SPLAT_MAX_PIXELS;
    /// Draw the batches already on the device but not inserted in the octree yet
    static inline bool DRAW_PENDING_BATCHES;
    /// At most about this many pending points drawn per frame (strided); 0 = all of them
    static inline uint32_t PENDING_BATCHES_MAX_POINTS;



    /////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// LOADER ////////////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// Fallback period of the device slots status readback
    static inline double STATUS_READBACK_FALLBACK_SECONDS;
    /// At most this many device slots hold out-of-view batches; 0 = no limit
    static inline uint32_t MAX_OUT_OF_VIEW_DEVICE_SLOTS;
    /// The loader stays at most this many device updates ahead
    static inline uint32_t LOAD_AHEAD_FACTOR;
    /// A pending batch replaces a loaded (not yet sent) one if it is this many times better
    static inline float PREEMPTION_FACTOR;
    /// Centre bias of the loading priority (0 = none)
    static inline float LOAD_CENTER_WEIGHT;
    /// At most this many workers decode the same file at once; 0 = no limit
    static inline uint32_t MAX_READERS_PER_FILE;
    /// A load in progress is re-ranked (and possibly cancelled) every this many points
    static inline uint32_t CANCEL_CHECK_INTERVAL;
    /// Age after which the summary of the pending batches is computed again
    static inline double PENDING_SUMMARY_REFRESH_SECONDS;
    /// A batch whose loading fails this many times is skipped
    static inline uint32_t MAX_LOAD_ATTEMPTS;
    /// Stride of the overview sample when the LAZ chunk points can't be used
    static inline uint32_t OVERVIEW_FALLBACK_STRIDE;
    /// Progressive overview: the chunk points are drawn as soon as they are read, from a buffer of at
    /// most this many points (16 bytes each, device and pinned host memory); 0 = disabled (the
    /// overview is drawn once every file was read, as before)
    static inline uint32_t OVERVIEW_BUFFER_MAX_POINTS;
    /// Overview surface (see `LoaderGpuVersion::initMesh'): the chunk points of every file triangulated
    /// as soon as they are read, drawn until the regular batches of their region are inserted
    /// Method (toml: "none", "delaunay_xy" or "immesh"; also in the toolbar, per drop, unless "none":
    /// then nothing is allocated). Same values as `OverviewMeshMethod' (overviewMesh.h)
    static constexpr uint32_t OVERVIEW_MESH_NONE = 0;           // no surface, nothing allocated
    static constexpr uint32_t OVERVIEW_MESH_DELAUNAY_XY = 1;    // LidarScout: 2D Delaunay in the XY plane (2.5D)
    static constexpr uint32_t OVERVIEW_MESH_IMMESH = 2;         // ImMesh: voxel-wise local plane Delaunay (3D)
    static constexpr uint32_t OVERVIEW_MESH_BALL_PIVOTING = 3;  // ball pivoting (3D)
    static constexpr uint32_t OVERVIEW_MESH_AUTO_SPLATS = 4;    // auto splats: an opaque ellipse per chunk point
    static inline uint32_t OVERVIEW_MESH_METHOD;
    /// At most this many vertices (20 bytes each, device and pinned host memory) and
    /// OVERVIEW_MESH_TRIANGLES_PER_VERTEX x as many triangles (12 bytes each); 0 = disabled
    static inline uint32_t OVERVIEW_MESH_MAX_VERTICES;
    /// Triangles allocated per vertex: a Delaunay triangulation has at most 2 per point, plus the seams
    static constexpr double OVERVIEW_MESH_TRIANGLES_PER_VERTEX = 2.5;
    /// A triangle with an edge longer than this many times the 95th percentile of the edge lengths of its
    /// file is dropped (only the slivers along the outline: see overviewMesh.h); 0 = no limit
    static inline float OVERVIEW_MESH_MAX_EDGE_FACTOR;
    /// Delaunay XY: a chunk point further than this many times the median edge length from the median
    /// height of its neighbours is not triangulated (noise returns). ImMesh: a point further than this
    /// many scales from the PCA plane of a voxel is not triangulated by that voxel. 0 = kept
    static inline float OVERVIEW_MESH_OUTLIER_FACTOR;
    /// ImMesh: voxel side in scales (median distance to the 6th nearest point), nearest neighbours of
    /// every point of a voxel, largest angle of a triangle in the projection plane (degrees), filling of
    /// the gaps with Delaunay XY triangles (see overviewMesh.h)
    static inline float OVERVIEW_MESH_IMMESH_VOXEL_FACTOR;
    static inline uint32_t OVERVIEW_MESH_IMMESH_MAX_NEIGHBOURS;
    static inline float OVERVIEW_MESH_IMMESH_MAX_ANGLE;
    static inline bool OVERVIEW_MESH_IMMESH_FILL_GAPS;
    /// Ball pivoting: radius of the first ball in scales, number of passes (the ball doubles each time)
    static inline float OVERVIEW_MESH_BALL_RADIUS_FACTOR;
    static inline uint32_t OVERVIEW_MESH_BALL_PASSES;
    /// Auto splats: nearest points of a splat, radius factor, largest ratio major / minor radius
    static inline uint32_t OVERVIEW_MESH_SPLAT_NEIGHBOURS;
    static inline float OVERVIEW_MESH_SPLAT_RADIUS_FACTOR;
    static inline float OVERVIEW_MESH_SPLAT_MAX_ANISOTROPY;
    /// Smoothing of the vertex colors of a drop once all its files are read (also in the toolbar; same
    /// values as `OverviewColorSmoothing'), iterations of the laplacians, nearest points of the Gaussian
    static constexpr uint32_t OVERVIEW_MESH_COLOR_NONE = 0;
    static constexpr uint32_t OVERVIEW_MESH_COLOR_LAPLACIAN = 1;
    static constexpr uint32_t OVERVIEW_MESH_COLOR_WEIGHTED_LAPLACIAN = 2;
    static constexpr uint32_t OVERVIEW_MESH_COLOR_GAUSSIAN_KNN = 3;
    static inline uint32_t OVERVIEW_MESH_COLOR_SMOOTHING;
    static inline uint32_t OVERVIEW_MESH_COLOR_ITERATIONS;
    static inline uint32_t OVERVIEW_MESH_COLOR_NEIGHBOURS;
    /// Depth of the surface scaled by 1 + this: the real points on or slightly behind it win
    static inline float OVERVIEW_MESH_DEPTH_BIAS;
    /// Regular batches that can retire triangles (one bit each, device and host): the batches created
    /// after that many keep their triangles until every drop is retired
    static inline uint32_t OVERVIEW_MESH_MAX_BATCH_IDS;
    /// Draw the surface at startup (also in the toolbar, Overview section)
    static inline bool OVERVIEW_MESH_DRAW;
    /// Order in which the files of a drop are read for the overview (toml: "as_dropped", "shuffled"
    /// or "center_first"; also in the toolbar, Overview section)
    static constexpr uint32_t OVERVIEW_FILL_AS_DROPPED = 0;    // folder order (sorted paths)
    static constexpr uint32_t OVERVIEW_FILL_SHUFFLED = 1;      // random: the whole area fills evenly
    static constexpr uint32_t OVERVIEW_FILL_CENTER_FIRST = 2;  // from the centre of the drop outwards
    static inline uint32_t OVERVIEW_FILL_ORDER;
    /// Move the camera onto the dropped files (header bounds) as soon as they are dropped (initial value
    /// of the toolbar checkbox)
    static inline bool AUTO_FOCUS_ON_DROP;
    /// Create the regular batches of a file as soon as its chunk points are read, so that the loading
    /// workers start on the files already read while the overview reads the others (initial value of
    /// the toolbar checkbox). Off: the regular batches are created once every file is read
    static inline bool LOAD_BATCHES_DURING_OVERVIEW;
    /// Only the overview of the dropped files goes into the octree: their overview batches are created,
    /// sent and inserted as usual, their regular batches are never created (nothing else of them is
    /// loaded); LOAD_BATCHES_DURING_OVERVIEW has no effect then (initial value of the toolbar
    /// checkbox; read once per drop, the drops made before keep loading)
    static inline bool LOAD_OVERVIEW_ONLY;
    /// While such an overview is read, at most this many batches are loaded at once (the overview keeps
    /// the other cores and most of the disk); 0 = automatic (half of the loading threads, at least 1)
    static inline uint32_t LOADING_THREADS_DURING_OVERVIEW;
    /// Loading rate of the overlay: refreshed every LOAD_RATE_WINDOW_SECONDS, from the points inserted
    /// during the last LOAD_RATE_WINDOW_SECONDS
    static inline double LOAD_RATE_WINDOW_SECONDS;
    /// Preview of the loaded batches not sent yet: regions (at most 32) of points each
    static inline bool PREVIEW_ENABLED;
    static inline uint32_t PREVIEW_NB_REGIONS;
    static inline uint32_t PREVIEW_POINTS_PER_REGION;
    /// Progressive preview of the batches being decoded: first refresh after this many points, then
    /// every PREVIEW_PROGRESSIVE_INTERVAL points
    static inline bool PREVIEW_PROGRESSIVE;
    static inline uint32_t PREVIEW_PROGRESSIVE_FIRST_POINTS;
    static inline uint32_t PREVIEW_PROGRESSIVE_INTERVAL;
    /// Ask the OS to read a batch's part of its file ahead before decoding it
    static inline bool READ_AHEAD;




    /////////////////////////////////////////////////////////////////////////
    ///////////////////////// UI INITIAL PARAMETERS /////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// Display the bounding boxes 
    static inline bool SHOW_BOUNDING_BOXES_AT_STARTUP;
    /// Send points from batches to the GPU as well and display the complete point cloud
	static inline bool BRUTE_FORCE_RENDERING_AT_STARTUP;
    /// Dataset creation: draw one point out of this many (-1 / 0 / 1: all of them)
	static inline int32_t DEBUG_LOD_TO_RENDER_AT_STARTUP;
    /// Target level of detail: the voxels drawn are at most this many pixels wide (the nodes are refined
    /// beyond, as long as the render cache budget allows it)
	static inline float LOD_VOXEL_PIXEL_SIZE_AT_STARTUP;
    /// Use a debug color for the voxels; the color will correspond to the level of the node
	static inline bool USE_VOXELS_DEBUG_COLOR_AT_STARTUP;
    /// Activate the automatic free of unused GPU memory
    static inline bool USE_AUTO_FREE_OLD_OCTREE_ON_GPU_AT_STARTUP;
    /// With the bounding boxes, also draw the boxes of the nodes requested by the level of detail
	static inline bool DISPLAY_VISIBLE_NODES_AABB_AT_STARTUP;
    


    /////////////////////////////////////////////////////////////////////////
    /////////////////////////////// FUNCTIONS ///////////////////////////////
    /////////////////////////////////////////////////////////////////////////

    /// Display the settings
    static void display();
    
    /// Constructor from the toml `SETTINGS_TOML_FILE' file
    static void init_device_properties();
    /// Measure the device / host memory (also called again once the kernels are loaded)
    static void init_memory_properties();
    static void init_miscellaneous();
    static void init_ui_params();
    static void init_batch_sizes();
    static void init_octree_properties();
    static void init_gpu_version_buffers();
    static void init_automatic_sizing();
    static void init_rendering();
    static void init_loader();
    /// Derive the buffer sizes from the available memory (see the comments in settings.cpp)
    /// Can be called several times: it always starts from the values of the toml file
    static void init_default();

    static void init();
};