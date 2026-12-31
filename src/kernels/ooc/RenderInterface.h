#pragma once

#include "./GpuVersionInterface.h"

/// =====================================================================================================
/// Renderer of the out-of-core octree: level of detail + render cache
/// =====================================================================================================
///
/// Content of a node: its STORED part (points and voxels evicted to the host, append-only: on disk
/// and / or in a host RAM window; `relationshipMap[id].points_stored' / `voxels_stored' elements) and,
/// while it is resident in the device octree (updates cache), its DEVICE part (the chunks: points and
/// voxels added since it was loaded, not evicted yet)
///
/// Render cache (device): a pool of fixed-size pages holding the stored part of the nodes the renderer
/// needs, one entry per cached node (its pages, and how many of its stored points / voxels it holds:
/// always a prefix, since the stored part is append-only). An entry is COMPLETE when it holds the
/// whole stored part. It is filled from two places:
///  - the eviction pass (`kernel_prepare_store_part_1_filling_buffers'): the data a node sends to the
///    host is also appended to its entry, on the device (no PCIe, no disk). A node that was drawn when
///    it was evicted stays complete: the eviction never makes a drawn node disappear
///  - the streaming of the host (renderer.cpp): the nodes requested by the level of detail are read
///    from host RAM / disk, uploaded into staging buffers, and appended by `kernel_render_cache_commit'
/// Its memory is bounded (`RENDER_CACHE_MB'): the entries not drawn for the longest time are released
/// when pages run low (`kernel_render_cache_maintenance_*')
///
/// Level of detail (every frame, on the device, see render.cu): a node is always drawn with its whole
/// content (never a sample of it)
///  - a node is refined (its children drawn instead of its voxels; its own points are still drawn: they
///    are not in its children) if its voxels would be larger than the target on screen. Otherwise it is
///    drawn whole: points and voxels
///  - only complete nodes are drawn. The octant of a refined node whose child (in view) is not complete
///    yet keeps the voxels of the node lying in it (a voxel's cell tells its octant): its region is
///    drawn coarser until the child arrives, never a hole. So nothing that was drawn ever disappears
///    (a parent stays complete while it is drawn), and every child shows as soon as it is complete.
///    The missing nodes are requested from the host
///  - a node only replaces a child by its own voxels where they are known to cover what the child draws
///    (COVERAGE, `kernel_lod_coverage_check'): the voxels of an inner node may lack parts of its subtree
///    (whole occupancy bricks, capped or dropped voxels: `CFlagHasIncompleteVoxels', or any other loss).
///    Once a node and a child are both complete (and the child's own checks are done: bottom-up), the
///    GPU checks the child's content against the node's voxels in that octant (blocks of 2^3 cells of
///    the node). What the node misses is tested against its ancestors in turn: each one missing it too
///    is deficient towards it. A deficient octant is FORCED wherever the node is drawn large enough on
///    screen for the miss to show: the child is drawn instead of the node's voxels there (requested if
///    missing). Until a pair is checked, a child drawn in the last frames is HELD the same way. So
///    zooming out never turns a region drawn by a child into a hole of its parent. The checks are redone
///    when the content of the node or the child changes (`coverageVersionOfNode')
///  - the target (voxels of at most `LOD_VOXEL_PIXEL_SIZE' pixels: the voxels look like points) is
///    relaxed uniformly in screen space when the nodes it needs don't fit in the render cache budget:
///    whole nodes, as fine as the memory allows, finest close to the camera
/// =====================================================================================================

/// A page: 2048 packed points or 3072 voxels
constexpr uint32_t RENDER_PAGE_BYTES = 24u * 1024u;
constexpr uint32_t RENDER_POINTS_PER_PAGE = RENDER_PAGE_BYTES / uint32_t(sizeof(CPackedPoint));
constexpr uint32_t RENDER_VOXELS_PER_PAGE = RENDER_PAGE_BYTES / uint32_t(sizeof(CVoxel));
static_assert(RENDER_POINTS_PER_PAGE * sizeof(CPackedPoint) == RENDER_PAGE_BYTES, "a page holds whole points");
static_assert(RENDER_VOXELS_PER_PAGE * sizeof(CVoxel) == RENDER_PAGE_BYTES, "a page holds whole voxels");

constexpr uint32_t RENDER_INVALID = 0xFFFFFFFFu;

/// Pages of a node holding these many points and voxels
inline __host__ __device__ uint32_t renderPagesFor(uint32_t nb_points, uint32_t nb_voxels){
	return (nb_points + RENDER_POINTS_PER_PAGE - 1u) / RENDER_POINTS_PER_PAGE
		+ (nb_voxels + RENDER_VOXELS_PER_PAGE - 1u) / RENDER_VOXELS_PER_PAGE;
}

/// A cached node: a prefix of its stored points and voxels, in pages (`CRenderCache::entryPages')
struct CRenderEntry {
	CIdAABB node = RENDER_INVALID;      // RENDER_INVALID: free
	uint32_t nb_points = 0;             // first stored points held
	uint32_t nb_voxels = 0;             // first stored voxels held
	uint16_t nb_point_pages = 0;        // pages allocated (may be more than needed after a failed append)
	uint16_t nb_voxel_pages = 0;
	uint32_t last_used = 0;             // last frame it was drawn (or filled)
};
static_assert(sizeof(CRenderEntry) == 20, "CRenderEntry is meant to be 20 bytes");

/// A node visited by the level of detail (`CRenderCache::lodNodes'): the nodes are listed level by level,
/// a level after the one of its parents
constexpr uint32_t LOD_IN_VIEW            = 1u << 0;   // intersects the view frustum
constexpr uint32_t LOD_COMPLETE           = 1u << 1;   // its whole content can be drawn now
constexpr uint32_t LOD_HAS_CHILDREN       = 1u << 2;
constexpr uint32_t LOD_REACHED            = 1u << 4;   // drawn this frame
constexpr uint32_t LOD_REFINED            = 1u << 5;   // drawn, its children drawn instead of its voxels
constexpr uint32_t LOD_RESIDENT           = 1u << 6;   // in the device octree (it has a device part)
constexpr uint32_t LOD_INCOMPLETE_VOXELS  = 1u << 7;   // `CFlagHasIncompleteVoxels'
/// Bits 8-15: octants whose child is in view but not complete (or could not be listed): a refined node
/// draws its voxels lying in them
constexpr uint32_t LOD_MISSING_SHIFT      = 8u;
constexpr uint32_t LOD_MISSING_MASK       = 0xFFu << LOD_MISSING_SHIFT;
/// Bits 16-23: FORCED octants: the node's voxels don't cover its child there (see COVERAGE above): the
/// child is drawn whenever the node is, instead of the node's voxels in that octant
constexpr uint32_t LOD_FORCED_SHIFT       = 16u;
constexpr uint32_t LOD_FORCED_MASK        = 0xFFu << LOD_FORCED_SHIFT;
/// Bits 24-26: octant of the node in its parent
constexpr uint32_t LOD_OCTANT_SHIFT       = 24u;
constexpr uint32_t LOD_OCTANT_MASK        = 0x7u << LOD_OCTANT_SHIFT;
struct CLodNode {
	CIdAABB id = RENDER_INVALID;
	uint32_t parent = RENDER_INVALID;   // position of its parent in the list (RENDER_INVALID: the root)
	float key = -1.0f;                  // refinement key: size on screen (pixels), -1 for a leaf
	float parent_key = 0.0f;            // drawn for every threshold below it: smallest key of its ancestors
	                                    // that have to be refined to reach it (+inf for the root; a forced
	                                    // octant doesn't need its parent refined)
	uint32_t flags = 0;                 // LOD_*
	uint32_t pages = 0;                 // pages of its whole content (stored + device parts)
	uint32_t entry = RENDER_INVALID;    // its render cache entry
	uint32_t resident = RENDER_INVALID; // its slot in `packedNodes'
};
static_assert(sizeof(CLodNode) == 32, "CLodNode is meant to be 32 bytes");

/// A node to draw this frame: all its points, and its voxels lying in `voxel_octants' (bit i: octant i)
constexpr uint32_t DRAW_ALL_OCTANTS = 0xFFu;   // drawn whole (not refined)
struct CDrawItem {
	CIdAABB node = RENDER_INVALID;
	uint32_t entry = RENDER_INVALID;    // stored part (render cache), RENDER_INVALID if nothing stored
	uint32_t resident = RENDER_INVALID; // device part (`packedNodes' slot), RENDER_INVALID if not resident
	uint32_t voxel_octants = DRAW_ALL_OCTANTS;   // 0: refined, every child in view drawn instead
	float voxel_pixels = 0.0f;          // size of a voxel cell on screen, at the closest point of the node
	uint32_t is_refined = 0;            // its children replace its voxels (else: forced octants only)
};

/// Coverage of a node (`CRenderCache::coverageOfNode', per node id): bits 0-7 octants checked, bits 8-15
/// octants found deficient (its voxels miss some of what the child draws), bits 16-31 the size class of
/// each deficient octant (2 bits each): the miss shows (> ~1.5 pixels) once the node is larger on screen
/// than COVERAGE_CLASS_KEY[class] pixels (0: a large miss, 3: a small one)
constexpr uint32_t COVERAGE_CHECKED_MASK = 0xFFu;
constexpr uint32_t COVERAGE_DEFICIENT_SHIFT = 8u;
constexpr uint32_t COVERAGE_CLASS_SHIFT = 16u;
inline __host__ __device__ float coverageClassKey(uint32_t size_class){
	return 4.0f * float(1u << (2u * (size_class & 3u)));   // 4, 16, 64, 256 pixels
}
/// A pair to check this frame: a node and one of its children, both complete (positions in `lodNodes')
struct CCoverageCheck {
	uint32_t parent = RENDER_INVALID;
	uint32_t child = RENDER_INVALID;
};
static_assert(sizeof(CDrawItem) == 24, "CDrawItem is meant to be 24 bytes");

/// A node the level of detail needs (or will likely need soon) and the render cache doesn't hold
/// entirely. Read back by the host (renderer.cpp), which streams the missing elements
constexpr uint32_t REQUEST_NEEDED   = 0u;   // a drawn node waits for it to be refined
constexpr uint32_t REQUEST_PREFETCH = 1u;   // next level of detail, or just outside the view
struct CRenderRequest {
	CIdAABB node = RENDER_INVALID;
	float priority = 0.0f;              // larger first (size on screen of the node waiting for it)
	uint32_t kind = REQUEST_NEEDED;
	uint32_t cached_points = 0;         // what the render cache holds
	uint32_t cached_voxels = 0;
	uint32_t stored_points = 0;         // what the host holds (or is receiving)
	uint32_t stored_voxels = 0;
};
static_assert(sizeof(CRenderRequest) == 28, "CRenderRequest is meant to be 28 bytes");

/// Elements of a node uploaded by the host (staging buffer: the descriptors first, then the data)
struct CRenderUpload {
	CIdAABB node = RENDER_INVALID;
	uint32_t point_first = 0;           // index of the first uploaded point in the stored points
	uint32_t nb_points = 0;
	uint32_t voxel_first = 0;
	uint32_t nb_voxels = 0;
	uint32_t points_offset = 0;         // byte offset of the points in the staging buffer
	uint32_t voxels_offset = 0;         // byte offset of the voxels in the staging buffer
	uint32_t padding = 0;
};
static_assert(sizeof(CRenderUpload) == 32, "CRenderUpload is meant to be 32 bytes");

/// Level of detail settings, set by the host every frame (kernel parameter)
struct CLodSettings {
	glm::mat4 view;                     // camera of the level of detail (frozen camera when frozen)
	glm::mat4 proj;
	glm::vec3 camera_pos;
	float pixel_scale = 1.0f;           // pixels per world unit at a distance of 1: |proj[1][1]| x height / 2
	float min_threshold = 128.0f;       // target: largest key of a node drawn whole (GRID x voxel pixels)
	float guard_scale = 1.0f;           // prefetch frustum: the view frustum widened by this factor (>= 1)
	float next_level_factor = 0.0f;     // prefetch the children of the drawn nodes whose key > this x threshold (0: no)
	float force_threshold = 4.0f;       // smallest key of a node that holds / forces / checks its children
	                                    // (smaller: no miss of it can show)
	uint32_t budget_pages = 0;          // pages the nodes drawn may take (stored + device parts)
	uint32_t reserve_pages = 0;         // free pages kept for the uploads and the eviction pass
	uint32_t reserve_entries = 0;       // free entries kept likewise
	uint32_t recent_frames = 8;         // a node drawn in the last frames gets an entry when it is evicted
	uint32_t is_frozen = 0;             // the cut is kept: nothing is requested
	uint32_t hold_frames = 300;         // a child drawn in the last frames is held until its pair is checked
	float max_threshold = 512.0f;       // the budget never relaxes the threshold above it (voxels of at most
	                                    // LOD_MAX_VOXEL_PIXEL_SIZE pixels): beyond, the budget is exceeded
	uint32_t view_changed = 0;          // the camera (view or projection) changed since the last frame
};

/// Read back by the host every frame (overlay, stats)
struct CRenderStats {
	uint64_t nb_drawn_points = 0;
	uint64_t nb_drawn_voxels = 0;
	uint32_t frame = 0;
	uint32_t nb_lod_nodes = 0;          // nodes visited by the level of detail
	uint32_t nb_lod_levels = 0;
	uint32_t nb_lod_overflow = 0;       // nodes not visited (list full): their parents were not refined
	uint32_t nb_drawn_nodes = 0;
	uint32_t nb_drawn_full_nodes = 0;   // drawn with their voxels
	uint32_t nb_drawn_coarse_nodes = 0; // drawn with voxels larger than the target (a finer level is loading),
	                                    // whole or in the octants of their missing children
	uint32_t nb_drawn_incomplete = 0;   // drawn without their whole content (only the root, before its data arrives)
	uint32_t nb_requests = 0;
	uint32_t nb_requests_dropped = 0;   // request list full
	uint32_t cut_pages = 0;             // pages of the nodes drawn (budget)
	uint32_t budget_pages = 0;
	float threshold = 0.0f;             // key threshold used (pixels)
	float min_threshold = 0.0f;         // target threshold
	uint32_t nb_used_pages = 0;
	uint32_t nb_pages = 0;
	uint32_t nb_used_entries = 0;
	uint32_t nb_entries = 0;
	uint32_t nb_released_entries = 0;   // entries released by the maintenance this frame
	uint32_t append_reserve_pages = 0;  // pages the device parts of the drawn nodes will need when evicted
	uint32_t nb_coverage_checks = 0;    // node / child pairs checked this frame
	uint32_t nb_coverage_deficient = 0; // ... found deficient this frame
	uint32_t nb_deficient_octants = 0;  // octants known deficient (all nodes, since the start)
	uint32_t nb_drawn_forced = 0;       // nodes drawn instead of their parent's voxels because these don't
	                                    // cover them (or not checked yet: held)
	uint32_t forced_pages = 0;          // pages of these nodes
	float force_scale = 1.0f;           // forcing restricted to misses this many times larger (budget)
	uint32_t nb_dropped_voxels = 0;     // voxels lost so far: beyond MAX_VOXELS_PER_NODE in a node...
	uint32_t nb_dropped_cells = 0;      // ... or voxel samples without an occupancy brick (per node and point)
	uint32_t bricks_used = 0;           // occupancy brick pool: in use, its peak, its capacity
	uint32_t bricks_peak = 0;
	uint32_t bricks_total = 0;
	uint32_t updates_cache_kept = 0;    // nodes the updates cache keeps (lowered while bricks run low)
};

constexpr uint32_t LOD_MAX_LEVELS = 64;
/// Cost of the cut as a function of the threshold, on a log scale: bucket b is the threshold
/// min_threshold x 2^(b / LOD_BUCKETS_PER_OCTAVE)
constexpr uint32_t LOD_HISTOGRAM_BUCKETS = 256;
constexpr uint32_t LOD_BUCKETS_PER_OCTAVE = 8;
/// Age of an unused entry (frames since it was last used): exact up to 31, then one bucket per octave
constexpr uint32_t RENDER_AGE_BUCKETS = 64;

/// The render cache and the level of detail state (device global `renderCache', defined in init.cu)
struct CRenderCache {
	// ---- Pages (pool, LIFO stack of free page indices): popped by the eviction pass and the commits,
	//      pushed by the maintenance only (never both in the same kernel)
	uint32_t maxNbPages = 0;
	uint32_t nbFreePages = 0;
	uint8_t* pages = nullptr;               // maxNbPages x RENDER_PAGE_BYTES
	uint32_t* freePages = nullptr;

	// ---- Entries (pool, same rules as the pages)
	uint32_t maxNbEntries = 0;
	uint32_t nbFreeEntries = 0;
	uint32_t pointPagesPerEntry = 0;        // ceil(MAX_POINTS_PER_LEAF / RENDER_POINTS_PER_PAGE)
	uint32_t voxelPagesPerEntry = 0;        // ceil(MAX_VOXELS_PER_NODE / RENDER_VOXELS_PER_PAGE)
	uint32_t pagesPerEntry = 0;             // both
	uint32_t maxPointsPerEntry = 0;
	uint32_t maxVoxelsPerEntry = 0;
	uint32_t paddingEntries = 0;
	CRenderEntry* entries = nullptr;
	uint32_t* entryPages = nullptr;         // maxNbEntries x pagesPerEntry: point pages, then voxel pages
	uint32_t* freeEntries = nullptr;

	// ---- Per node id (maxNbNodes)
	uint32_t maxNbNodes = 0;
	uint32_t frame = 0;                     // incremented every frame (`kernel_lod_begin_frame')
	uint32_t* entryOfNode = nullptr;        // RENDER_INVALID: not cached
	uint32_t* residentSlotOfNode = nullptr; // valid if `residentFrameOfNode' is the current frame
	uint32_t* residentFrameOfNode = nullptr;
	uint32_t* drawnFrameOfNode = nullptr;   // last frame the node was drawn

	// ---- Settings of the eviction pass (written by the host)
	uint32_t recentFrames = 8;
	uint32_t lowWatermarkPages = 0;         // an entry not drawn recently only grows above it

	// ---- Level of detail: the visited nodes, level by level
	uint32_t maxNbLodNodes = 0;
	uint32_t nbLodNodes = 0;
	uint32_t nbLodLevels = 0;
	uint32_t lodOverflow = 0;
	CLodNode* lodNodes = nullptr;
	uint32_t lodLevelBegin[LOD_MAX_LEVELS + 2] = {};

	// ---- Threshold: cost (pages) of the cut per threshold bucket, as differences (two's complement)
	unsigned long long costDiff[LOD_HISTOGRAM_BUCKETS] = {};
	float threshold = 0.0f;
	uint32_t thresholdBucket = 0;
	uint32_t cutPages = 0;
	uint32_t appendReservePages = 0;

	// ---- Draw list
	uint32_t nbDrawItems = 0;
	uint32_t paddingDraw = 0;
	CDrawItem* drawItems = nullptr;         // maxNbLodNodes

	// ---- Requests
	uint32_t maxNbRequests = 0;
	uint32_t nbRequests = 0;                // may exceed the capacity: min() when reading
	CRenderRequest* requests = nullptr;

	// ---- Coverage (see COVERAGE above): per node id, and the pairs to check this frame
	uint32_t* coverageOfNode = nullptr;        // COVERAGE_* bits
	uint32_t* coverageVersionOfNode = nullptr; // content version the checks hold for (0: never visited)
	uint32_t maxNbCoverageChecks = 0;          // per frame, and capacity of each list
	uint32_t nbCoverageChecks = 0;             // urgent pairs (the node is likely drawn whole: a held child
	                                           // waits for it); may exceed the capacity: min() when reading
	CCoverageCheck* coverageChecks = nullptr;
	uint32_t nbCoverageChecksLater = 0;        // the other pairs (the node is refined)
	uint32_t nbDeficientOctants = 0;           // since the start
	CCoverageCheck* coverageChecksLater = nullptr;
	// Forcing within the budget: the forced nodes may take ~30% of it. Above, only the larger misses are
	// forced (`forceScale' grows), below it comes back (to 1), but never to a scale found over the budget
	// (`forceScaleFloor', forgotten slowly while the camera moves): with a static camera the forced set
	// settles instead of oscillating. The voxels lost by the octree (overlay)
	uint32_t forcedPages = 0;                  // this frame
	float forceScale = 1.0f;
	float forceScaleFloor = 0.0f;              // largest scale found over the budget (0: none)
	uint32_t paddingForce = 0;
	uint32_t nbDroppedVoxels = 0;              // since the start (eviction pass, `MAX_VOXELS_PER_NODE')
	uint32_t bricksPeak = 0;                   // occupancy bricks in use, at most so far

	// ---- Maintenance: pages / entries of the unused entries per age bucket
	uint32_t ageHistPages[RENDER_AGE_BUCKETS] = {};
	uint32_t ageHistEntries[RENDER_AGE_BUCKETS] = {};
	uint32_t releaseFromBucket = RENDER_AGE_BUCKETS;

	CRenderStats stats = {};
};

// Shared by the host (g++ / MSVC) and the device (NVRTC): same layout on both sides (kernel parameters,
// raw copies of the device global)
static_assert(sizeof(CLodSettings) == 192, "CLodSettings must have the same layout on the host and the device");
static_assert(sizeof(CRenderStats) == 144, "CRenderStats must have the same layout on the host and the device");
static_assert(sizeof(CRenderCache) == 3248, "CRenderCache must have the same layout on the host and the device");
#ifndef __CUDACC_RTC__
static_assert(offsetof(CRenderCache, stats) == 3104, "CRenderCache must have the same layout on the host and the device");
#endif
