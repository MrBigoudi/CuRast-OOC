#include "utils.cuh"
#include "overviewMeshRaster.cuh"

// =====================================================================================================
// Renderer of the out-of-core octree (see RenderInterface.h for the principles)
//
// Every frame, on the default stream, after the octree update kernels of the frame (renderer.cpp):
//   1. kernel_lod_begin_frame              new frame, counters reset
//   2. kernel_lod_resident_map             node id -> resident node (device part)
//   3. kernel_lod_traverse      (coop.)    nodes visited level by level from the root: visibility,
//                                          completeness, refinement key, cost of the cut per threshold
//   3b. kernel_lod_coverage_check          a few node / child pairs, bottom-up: do the node's voxels
//                                          cover what the child draws? (deficient octants force the
//                                          child from the next frame; until then a recently drawn
//                                          child is held)
//   4. kernel_lod_select_threshold         threshold: the target, relaxed if the cut exceeds the budget
//   5. kernel_lod_cut           (coop.)    cut: drawn nodes (whole), refined nodes (octants of their
//                                          missing children drawn with their voxels), requests
//   6. kernel_render_cache_maintenance_*   least recently drawn entries released to keep a reserve
//   7. kernel_lod_draw                     the drawn nodes: stored part (render cache) + device part
//   8. kernel_render_cache_commit          (when the host has uploads ready) appended to the entries
//   + the points on the device not in the octree yet: pending batches, spilled points, loader
//     preview, progressive overview and overview surface
// =====================================================================================================



// =====================================================================================================
// Projection helpers
// =====================================================================================================

__device__ __forceinline__
float maxSide(const CAABB& aabb){
    const vec3 size = aabb.getSize();
    return fmaxf(size.x, fmaxf(size.y, size.z));
}

/// Side of a voxel cell of the node with this bounding box
__device__ __forceinline__
float voxelCellSize(const CAABB& node_aabb){
    return maxSide(node_aabb) / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION);
}

/// Euclidean distance from `p' to the box (0 inside)
__device__ __forceinline__
float distanceToAABB(const vec3& p, const CAABB& aabb){
    const float dx = fmaxf(fmaxf(aabb.mins.x - p.x, p.x - aabb.maxs.x), 0.0f);
    const float dy = fmaxf(fmaxf(aabb.mins.y - p.y, p.y - aabb.maxs.y), 0.0f);
    const float dz = fmaxf(fmaxf(aabb.mins.z - p.z, p.z - aabb.maxs.z), 0.0f);
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

/// Size on screen (pixels) of the node, at its closest point to the camera: a conservative bound of the
/// size of anything inside it, +inf if the camera is inside. Strictly decreasing from a node to its
/// children (half the side, at least the same distance): the keys are monotone along the hierarchy
__device__ __forceinline__
float nodeScreenSize(const CLodSettings& settings, const CAABB& aabb){
    const float distance = distanceToAABB(settings.camera_pos, aabb);
    if(!(distance > 0.0f)){ return INFINITY; }
    const float size = maxSide(aabb) * settings.pixel_scale / distance;
    return isfinite(size) ? size : INFINITY;
}

struct CPlane {
    vec3 normal = {0.0f, 0.0f, 0.0f};
    float constant = 0.0f;

    __device__ CPlane(){}
    __device__ CPlane(float x, float y, float z, float w){
        const float normal_length = length(vec3{x, y, z});
        normal = vec3{x, y, z} / normal_length;
        constant = w / normal_length;
    }
};

/// Frustum of a view-projection matrix (glm, column-major: m[c][r]), near plane z >= 0 (Vulkan)
struct CFrustum {
    CPlane planes[6];

    __device__ CFrustum(const mat4& view_proj){
        const mat4& m = view_proj;
        planes[0] = CPlane(m[0][3] - m[0][0], m[1][3] - m[1][0], m[2][3] - m[2][0], m[3][3] - m[3][0]);
        planes[1] = CPlane(m[0][3] + m[0][0], m[1][3] + m[1][0], m[2][3] + m[2][0], m[3][3] + m[3][0]);
        planes[2] = CPlane(m[0][3] + m[0][1], m[1][3] + m[1][1], m[2][3] + m[2][1], m[3][3] + m[3][1]);
        planes[3] = CPlane(m[0][3] - m[0][1], m[1][3] - m[1][1], m[2][3] - m[2][1], m[3][3] - m[3][1]);
        planes[4] = CPlane(m[0][3] - m[0][2], m[1][3] - m[1][2], m[2][3] - m[2][2], m[3][3] - m[3][2]);
        planes[5] = CPlane(m[0][2], m[1][2], m[2][2], m[3][2]);
    }

    /// Conservative: a box is kept unless it is entirely behind a plane (a box containing the camera is
    /// always kept). A box containing another one is kept whenever the other one is
    __device__ bool doesIntersect(const CAABB& aabb, const vec3& camera_pos) const {
        if(camera_pos.x >= aabb.mins.x && camera_pos.x <= aabb.maxs.x &&
            camera_pos.y >= aabb.mins.y && camera_pos.y <= aabb.maxs.y &&
            camera_pos.z >= aabb.mins.z && camera_pos.z <= aabb.maxs.z){
            return true;
        }
        for(uint32_t i = 0; i < 6; i++){
            const vec3 corner = {
                planes[i].normal.x > 0.0f ? aabb.maxs.x : aabb.mins.x,
                planes[i].normal.y > 0.0f ? aabb.maxs.y : aabb.mins.y,
                planes[i].normal.z > 0.0f ? aabb.maxs.z : aabb.mins.z
            };
            if(dot(planes[i].normal, corner) + planes[i].constant < 0.0f){return false;}
        }
        return true;
    }
};

/// The view frustum widened by `scale' (prefetch band around the view)
__device__ __forceinline__
CFrustum guardFrustum(const CLodSettings& settings){
    mat4 proj = settings.proj;
    const float scale = fmaxf(settings.guard_scale, 1.0f);
    proj[0][0] /= scale;
    proj[1][1] /= scale;
    return CFrustum(proj * settings.view);
}



// =====================================================================================================
// Color modes (`CColorMode'): the colors, the debug colors, one color per node, one per level, one per
// dropped file for the overview points
// =====================================================================================================

/// Opaque color from 8-bit channels, in the layout of the point colors (red in the low byte)
__device__ __forceinline__
uint32_t packColorRGB(uint32_t r, uint32_t g, uint32_t b){
    return 0xFF000000u | ((b & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (r & 0xFFu);
}

/// Debug colors (`ColorModeVoxelDebug'): one per source of the drawn elements
__device__ constexpr uint32_t DEBUG_COLOR_CACHED_POINTS   = 0xFFFF8000u;   // blue: stored points (render cache)
__device__ constexpr uint32_t DEBUG_COLOR_RESIDENT_POINTS = 0xFF00C000u;   // green: device points (octree)
__device__ constexpr uint32_t DEBUG_COLOR_COARSE_VOXELS   = 0xFF0000FFu;   // red: voxels larger than the target (finer level loading)
                                                                           // (voxels at the target size: cyan to yellow with the level)
__device__ constexpr uint32_t DEBUG_COLOR_PENDING         = 0xFFFF00FFu;   // magenta: batches not inserted yet
__device__ constexpr uint32_t DEBUG_COLOR_SPILLED         = 0xFF808000u;   // teal: spilled points not inserted yet
__device__ constexpr uint32_t DEBUG_COLOR_PREVIEW         = 0xFF0080FFu;   // orange: loader preview / overview
__device__ constexpr uint32_t DEBUG_COLOR_OVERVIEW_MESH   = 0xFF8080FFu;   // salmon: overview surface

/// Points that belong to no node of the octree yet (overview, loaded / pending batches) in the per node
/// and per level modes
__device__ constexpr uint32_t COLOR_MODE_NO_NODE_COLOR = 0xFF808080u;   // grey

/// Level of a node from its box: every node is an exact subdivision of the root (side = root side /
/// 2^level). `COctreeNode::level' is not used: the nodes keep it when the root grows (bottom-up)
__device__ __forceinline__
uint32_t nodeLevelFromBox(CIdAABB node_id){
    const COctreeNode* root = globalVariables.mainOctree;
    if(!root || node_id == CINVALID_ID || root->aabb_index == CINVALID_ID){return 0;}
    const float root_side = maxSide(globalVariables.relationshipMap[root->aabb_index].aabb);
    const float side = maxSide(globalVariables.relationshipMap[node_id].aabb);
    if(!(side > 0.0f) || !(root_side >= side)){return 0;}
    return uint32_t(floorf(log2f(root_side / side) + 0.5f));
}

/// One color per level, cycling through 12 distinct hues (neighbouring levels never look alike)
__constant__ uint8_t LEVEL_PALETTE[12][3] = {
    {230,  25,  75}, { 60, 180,  75}, {  0, 130, 200}, {255, 225,  25},
    {240,  50, 230}, { 70, 240, 240}, {245, 130,  48}, {145,  30, 180},
    {210, 245,  60}, {250, 190, 212}, {  0, 128, 128}, {170, 110,  40}
};

__device__ __forceinline__
uint32_t levelColor(uint32_t level){
    const uint8_t* c = LEVEL_PALETTE[level % 12u];
    return packColorRGB(c[0], c[1], c[2]);
}

/// One color per node: a hash of its id gives the hue; saturated, bright colors only
__device__ __forceinline__
uint32_t nodeIdColor(CIdAABB node_id){
    uint32_t h = node_id;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    const float hue = float(h & 0xFFFFu) / 65536.0f * 6.0f;            // [0, 6)
    const float saturation = 0.65f + 0.35f * float((h >> 16) & 0xFFu) / 255.0f;
    const float value = 0.75f + 0.25f * float((h >> 24) & 0xFFu) / 255.0f;
    const int sector = min(int(hue), 5);
    const float f = hue - float(sector);
    const float p = value * (1.0f - saturation);
    const float q = value * (1.0f - saturation * f);
    const float t = value * (1.0f - saturation * (1.0f - f));
    float r = value, g = t, b = p;
    switch(sector){
        case 0: r = value; g = t;     b = p;     break;
        case 1: r = q;     g = value; b = p;     break;
        case 2: r = p;     g = value; b = t;     break;
        case 3: r = p;     g = q;     b = value; break;
        case 4: r = t;     g = p;     b = value; break;
        default: r = value; g = p;    b = q;     break;
    }
    return packColorRGB(uint32_t(r * 255.0f + 0.5f), uint32_t(g * 255.0f + 0.5f), uint32_t(b * 255.0f + 0.5f));
}

/// Color of a node in the per node / per level modes (any other mode: 0, unused);
/// `CINVALID_ID': not in the octree (grey)
__device__ __forceinline__
uint32_t nodeModeColor(const CRenderingSettings& settings, CIdAABB node_id){
    if(settings.color_mode != ColorModeNode && settings.color_mode != ColorModeLevel){return 0;}
    if(node_id == CINVALID_ID){return COLOR_MODE_NO_NODE_COLOR;}
    return (settings.color_mode == ColorModeNode) ? nodeIdColor(node_id) : levelColor(nodeLevelFromBox(node_id));
}

/// Node color of a point not inserted yet (pending batches, preview, overview): the color of the
/// deepest resident node containing it, found by descending the octree from the root; grey outside
/// of the root (or without octree). Only in the per node / per level modes (any other mode: 0)
__device__ __forceinline__
uint32_t pointNodeModeColor(const CRenderingSettings& settings, const vec3& position){
    if(settings.color_mode != ColorModeNode && settings.color_mode != ColorModeLevel){return 0;}
    const COctreeNode* node = globalVariables.mainOctree;
    if(!node){return COLOR_MODE_NO_NODE_COLOR;}
    const CAABB& root = globalVariables.relationshipMap[node->aabb_index].aabb;
    if(!root.contains(position)){return COLOR_MODE_NO_NODE_COLOR;}
    for(uint32_t depth = 0; depth < 256; depth++){
        const uint32_t index = globalVariables.relationshipMap[node->aabb_index].aabb.getNextChildIndex(position);
        const COctreeNode* child = node->children[index];
        if(!child){break;}
        node = child;
    }
    return nodeModeColor(settings, node->aabb_index);
}

/// Per-file overview mode: color of the overview (chunk) points of a file, from their tag (1-255, see
/// `COLOR_OVERVIEW_TAG_SHIFT'), hashed like the node ids (tags of neighbouring files look different)
/// Its alpha byte is 0 and the other elements are drawn with 0xFF in this mode: at equal depth the
/// smaller fragment wins (`drawPoint'), so an overview point always shows over the copy of itself the
/// regular batch of its file inserts at the very same position
__device__ __forceinline__
uint32_t overviewFileColor(uint32_t tag){
    return nodeIdColor(tag) & COLOR_RGB_MASK;
}

/// Color drawn for an element: its own color, its debug color, the color of its node (`node_color',
/// from `nodeModeColor') or the color of its file if it is an overview point
/// `original' is the element's color as stored, with its overview tag (dropped in every mode but the
/// per-file overview mode)
__device__ __forceinline__
uint32_t modeColor(const CRenderingSettings& settings, uint32_t original, uint32_t debug_color, uint32_t node_color){
    switch(settings.color_mode){
        case ColorModeVoxelDebug: return debug_color;
        case ColorModeNode:
        case ColorModeLevel: return node_color;
        case ColorModeOverviewFile: {
            const uint32_t tag = original >> COLOR_OVERVIEW_TAG_SHIFT;
            return (tag != 0) ? overviewFileColor(tag) : ((original & COLOR_RGB_MASK) | 0xFF000000u);
        }
        default: return original & COLOR_RGB_MASK;
    }
}



// =====================================================================================================
// Drawing primitives: 64-bit depth | color fragments, the smaller wins (atomicMin), in every level of
// the pyramid when `use_multiscale' (read by the hole-filling network)
// =====================================================================================================

__device__ __forceinline__
void writeFragment(uint64_t* colorbuffer, uint64_t* framebuffer, int pixel_id, uint64_t fragment, uint64_t lod_fragment){
    if(fragment < colorbuffer[pixel_id]){
        atomicMin(&colorbuffer[pixel_id], fragment);
        atomicMin(&framebuffer[pixel_id], lod_fragment);
    }
}

__device__
void drawPoint(
	const CRenderTarget& target,
    const CRenderingSettings& settings,
	vec3 position,
    uint32_t color,
    uint8_t lod = 0
){
	const vec4 projected = target.proj * target.view * vec4(position, 1.0f);
    const float depth = projected.w;
    if(!(depth > 0.0f)) return;

    const uint64_t fragment = (uint64_t(__float_as_uint(depth)) << 32) | color;
    const uint64_t lod_fragment = lod;

    // Project at the finest resolution, then scale down per level
    const float ndc_x = projected.x / depth;
    const float ndc_y = projected.y / depth;

    const uint32_t nb_levels = settings.use_multiscale ? CRenderingSettings::NB_PYRAMID_LEVELS : 1;
    #pragma unroll
    for(uint32_t level = 0; level < nb_levels; level++){
        const uint32_t w = target.width >> level;
        const uint32_t h = target.height >> level;
        const int px = int((ndc_x * 0.5f + 0.5f) * float(w));
        const int py = int((ndc_y * 0.5f + 0.5f) * float(h));
        if(px < 0 || px >= int(w)) continue;
        if(py < 0 || py >= int(h)) continue;
        writeFragment(target.colorbuffers[level], target.framebuffers[level], px + py * int(w), fragment, lod_fragment);
    }
}

/// A voxel drawn as a camera-facing square (constant depth: a square parallel to the image plane has
/// the same view depth everywhere) of side `cell_size * voxel_splat_scale', so that it covers its cell
/// on screen whatever the distance, at most `voxel_splat_max_pixels' pixels wide. A square smaller than
/// a pixel covers the pixel of its centre (as `drawPoint'). With the target level of detail the cells
/// are about a pixel: the squares only show while a finer level of detail is loading
__device__
void drawSplat(
	const CRenderTarget& target,
    const CRenderingSettings& settings,
	vec3 position,
    uint32_t color,
    float cell_size,
    uint8_t lod = 0
){
    const float side = cell_size * settings.voxel_splat_scale;
    if(!(side > 0.0f)){
        drawPoint(target, settings, position, color, lod);
        return;
    }

	const vec4 projected = target.proj * target.view * vec4(position, 1.0f);
    const float depth = projected.w;
    if(!(depth > 0.0f)) return;

    const uint64_t fragment = (uint64_t(__float_as_uint(depth)) << 32) | color;
    const uint64_t lod_fragment = lod;

    const float ndc_x = projected.x / depth;
    const float ndc_y = projected.y / depth;
    // Half extents of the square in NDC: an offset `d' in view space along x (y) moves the projection
    // by proj[0][0] * d / depth (proj[1][1] * d / depth)
    const float half_ndc_x = 0.5f * side * fabsf(target.proj[0][0]) / depth;
    const float half_ndc_y = 0.5f * side * fabsf(target.proj[1][1]) / depth;
    if(!isfinite(ndc_x) || !isfinite(ndc_y) || !isfinite(half_ndc_x) || !isfinite(half_ndc_y)) return;

    const float max_half_pixels = 0.5f * float(max(settings.voxel_splat_max_pixels, 1u));

    const uint32_t nb_levels = settings.use_multiscale ? CRenderingSettings::NB_PYRAMID_LEVELS : 1;
    for(uint32_t level = 0; level < nb_levels; level++){
        const int w = int(target.width >> level);
        const int h = int(target.height >> level);

        // Centre and half sides in pixels (the side limit shrinks with the level like the voxel)
        const float cx = (ndc_x * 0.5f + 0.5f) * float(w);
        const float cy = (ndc_y * 0.5f + 0.5f) * float(h);
        const float hx = fminf(half_ndc_x * 0.5f * float(w), max_half_pixels / float(1u << level));
        const float hy = fminf(half_ndc_y * 0.5f * float(h), max_half_pixels / float(1u << level));
        if(cx + hx < 0.0f || cy + hy < 0.0f || cx - hx >= float(w) || cy - hy >= float(h)) continue;

        // Pixels whose centre lies in the square [c - h, c + h) (half-open: two adjacent squares never
        // share a pixel column / row); at least the pixel of the centre
        int x0 = int(ceilf(cx - hx - 0.5f));
        int x1 = int(ceilf(cx + hx - 0.5f)) - 1;
        int y0 = int(ceilf(cy - hy - 0.5f));
        int y1 = int(ceilf(cy + hy - 0.5f)) - 1;
        if(x1 < x0){ x0 = x1 = int(floorf(cx)); }
        if(y1 < y0){ y0 = y1 = int(floorf(cy)); }
        x0 = max(x0, 0); y0 = max(y0, 0);
        x1 = min(x1, w - 1); y1 = min(y1, h - 1);

        for(int py = y0; py <= y1; py++){
            for(int px = x0; px <= x1; px++){
                writeFragment(target.colorbuffers[level], target.framebuffers[level], px + py * w, fragment, lod_fragment);
            }
        }
    }
}

/// A line drawn by the threads of a block (debug bounding boxes): samples spread along it, about one
/// per pixel of the finest level, at most 4096
__device__
void drawLineBlock(const CRenderTarget& target, const CRenderingSettings& settings, vec3 start, vec3 end, uint32_t color){
    auto block = cg::this_thread_block();
    const mat4 view_proj = target.proj * target.view;
    const vec4 a = view_proj * vec4(start, 1.0f);
    const vec4 b = view_proj * vec4(end, 1.0f);
    uint32_t nb_samples = 1024;
    if(a.w > 0.0f && b.w > 0.0f){
        const float dx = (a.x / a.w - b.x / b.w) * 0.5f * float(target.width);
        const float dy = (a.y / a.w - b.y / b.w) * 0.5f * float(target.height);
        const float length_pixels = sqrtf(dx * dx + dy * dy);
        nb_samples = isfinite(length_pixels) ? uint32_t(fminf(fmaxf(length_pixels, 2.0f), 4096.0f)) : 1024u;
    }
    CRenderingSettings line_settings = settings;
    line_settings.use_multiscale = false;
    for(uint32_t i = block.thread_rank(); i <= nb_samples; i += block.num_threads()){
        const float w = float(i) / float(nb_samples);
        drawPoint(target, line_settings, (1.0f - w) * start + w * end, color);
    }
}

__device__
void drawBoundingBoxBlock(const CRenderTarget& target, const CRenderingSettings& settings, const CAABB& aabb, uint32_t color){
    const vec3 lo = aabb.mins;
    const vec3 hi = aabb.maxs;
    // Bottom
    drawLineBlock(target, settings, {lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, color);
    drawLineBlock(target, settings, {lo.x, hi.y, lo.z}, {hi.x, hi.y, lo.z}, color);
    drawLineBlock(target, settings, {lo.x, lo.y, lo.z}, {lo.x, hi.y, lo.z}, color);
    drawLineBlock(target, settings, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, color);
    // Bottom to top
    drawLineBlock(target, settings, {lo.x, lo.y, lo.z}, {lo.x, lo.y, hi.z}, color);
    drawLineBlock(target, settings, {lo.x, hi.y, lo.z}, {lo.x, hi.y, hi.z}, color);
    drawLineBlock(target, settings, {hi.x, lo.y, lo.z}, {hi.x, lo.y, hi.z}, color);
    drawLineBlock(target, settings, {hi.x, hi.y, lo.z}, {hi.x, hi.y, hi.z}, color);
    // Top
    drawLineBlock(target, settings, {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, color);
    drawLineBlock(target, settings, {lo.x, hi.y, hi.z}, {hi.x, hi.y, hi.z}, color);
    drawLineBlock(target, settings, {lo.x, lo.y, hi.z}, {lo.x, hi.y, hi.z}, color);
    drawLineBlock(target, settings, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, color);
}



// =====================================================================================================
// Level of detail
// =====================================================================================================

/// Smallest threshold bucket b whose threshold (min_threshold x 2^(b / LOD_BUCKETS_PER_OCTAVE)) is at
/// least `key': for every bucket below it, the threshold is smaller than the key (the node is refined).
/// 0 if the key is not above the target, LOD_HISTOGRAM_BUCKETS for an infinite key
__device__ __forceinline__
uint32_t lodUpBucket(float key, float min_threshold){
    if(!(key > min_threshold)){ return 0u; }
    if(isinf(key)){ return LOD_HISTOGRAM_BUCKETS; }
    const float bucket = ceilf(log2f(key / min_threshold) * float(LOD_BUCKETS_PER_OCTAVE));
    if(!(bucket < float(LOD_HISTOGRAM_BUCKETS))){ return LOD_HISTOGRAM_BUCKETS; }
    return max(1u, uint32_t(bucket));
}

__device__ __forceinline__
float lodBucketThreshold(uint32_t bucket, float min_threshold){
    return min_threshold * exp2f(float(bucket) / float(LOD_BUCKETS_PER_OCTAVE));
}

/// Device part of a resident node: its points and voxels not evicted yet
__device__ __forceinline__
void residentCounts(uint32_t slot, uint32_t& nb_points, uint32_t& nb_voxels){
    nb_points = 0;
    nb_voxels = 0;
    if(slot == RENDER_INVALID){ return; }
    const COctreeNode* node = globalVariables.packedNodes[slot];
    if(!node){ return; }
    nb_points = (node->points_counter > node->points_last_stored) ? node->points_counter - node->points_last_stored : 0u;
    nb_voxels = node->voxels_counter;
}

/// Run on 256 threads (one block)
extern "C" __global__
void kernel_lod_begin_frame(CLodSettings settings){
    const uint32_t thread_id = threadIdx.x;
    const uint32_t nb_threads = blockDim.x;

    for(uint32_t b = thread_id; b < LOD_HISTOGRAM_BUCKETS; b += nb_threads){
        renderCache.costDiff[b] = 0ull;
    }
    for(uint32_t b = thread_id; b < RENDER_AGE_BUCKETS; b += nb_threads){
        renderCache.ageHistPages[b] = 0u;
        renderCache.ageHistEntries[b] = 0u;
    }
    if(thread_id == 0){
        renderCache.frame++;
        renderCache.nbLodNodes = 0;
        renderCache.nbLodLevels = 0;
        renderCache.lodOverflow = 0;
        renderCache.nbDrawItems = 0;
        renderCache.nbRequests = 0;
        renderCache.nbCoverageChecks = 0;
        renderCache.nbCoverageChecksLater = 0;
        renderCache.forcedPages = 0;
        renderCache.appendReservePages = 0;
        renderCache.releaseFromBucket = RENDER_AGE_BUCKETS;
        renderCache.recentFrames = settings.recent_frames;
        renderCache.lowWatermarkPages = settings.reserve_pages / 2u;

        CRenderStats stats = {};
        stats.frame = renderCache.frame;
        stats.nb_pages = renderCache.maxNbPages;
        stats.nb_entries = renderCache.maxNbEntries;
        stats.budget_pages = settings.budget_pages;
        stats.min_threshold = settings.min_threshold;
        stats.nb_deficient_octants = renderCache.nbDeficientOctants;
        stats.force_scale = renderCache.forceScale;
        stats.nb_dropped_voxels = renderCache.nbDroppedVoxels;
        stats.nb_dropped_cells = globalVariables.nbOccupancyCellsDropped;
        const CAllocatorPool<COccupancyBrick>* bricks = globalAllocator.bricksAllocator;
        stats.bricks_used = bricks->nb_allocated_elements;
        stats.bricks_total = bricks->CAPACITY;
        renderCache.bricksPeak = max(renderCache.bricksPeak, stats.bricks_used);
        stats.bricks_peak = renderCache.bricksPeak;
        stats.updates_cache_kept = globalVariables.updatesCacheKept;
        renderCache.stats = stats;
    }
}

/// Run on "NB SMs" blocks of size 256
/// Node id -> its slot in `packedNodes' (stamped with the frame: no clearing)
extern "C" __global__
void kernel_lod_resident_map(){
    auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();
    const uint32_t frame = renderCache.frame;

    for(uint32_t slot = thread_id; slot < globalVariables.curNbNodes; slot += nb_threads){
        const COctreeNode* node = globalVariables.packedNodes[slot];
        if(!node){ continue; }
        const CIdAABB id = node->aabb_index;
        if(id >= renderCache.maxNbNodes){ continue; }
        renderCache.residentSlotOfNode[id] = slot;
        renderCache.residentFrameOfNode[id] = frame;
    }
}

/// Version of the content of a node (its coverage checks hold while it doesn't change); never 0
__device__ __forceinline__
uint32_t lodContentVersion(uint32_t stored_points, uint32_t stored_voxels, uint32_t device_points, uint32_t device_voxels){
    const uint32_t version = (stored_points + device_points) * 0x9E3779B1u
        + (stored_voxels + device_voxels) * 0x85EBCA77u + 0x27D4EB2Fu;
    return (version == 0u) ? 1u : version;
}

/// One node of the traversal (`kernel_lod_traverse'): its state, its share of the cost histogram, its
/// children listed for the next level
__device__
void lodVisit(uint32_t position, const CLodSettings& settings, const CFrustum& view, const CFrustum& guard){
    CLodNode node = renderCache.lodNodes[position];
    const CIdAABB id = node.id;
    const CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[id];
    const CAABB aabb = relationship.aabb;
    const uint32_t frame = renderCache.frame;

    // Its octant in its parent (set by the parent when it listed it) is kept
    uint32_t flags = node.flags & LOD_OCTANT_MASK;
    const bool is_in_view = view.doesIntersect(aabb, settings.camera_pos);
    if(is_in_view){ flags |= LOD_IN_VIEW; }

    bool has_children = false;
    for(uint32_t i = 0; i < 8; i++){
        if(relationship.children[i] != CINVALID_ID){ has_children = true; }
    }
    if(has_children){ flags |= LOD_HAS_CHILDREN; }

    // Device part
    node.resident = (renderCache.residentFrameOfNode[id] == frame) ? renderCache.residentSlotOfNode[id] : RENDER_INVALID;
    uint32_t device_points = 0;
    uint32_t device_voxels = 0;
    residentCounts(node.resident, device_points, device_voxels);
    if(node.resident != RENDER_INVALID){ flags |= LOD_RESIDENT; }

    // Stored part: complete if the render cache holds all of it
    const uint32_t stored_points = relationship.points_stored;
    const uint32_t stored_voxels = relationship.voxels_stored;
    node.entry = renderCache.entryOfNode[id];
    if(renderEntryIsComplete(node.entry, stored_points, stored_voxels)){ flags |= LOD_COMPLETE; }

    const bool has_incomplete_voxels = globalVariables.getFlag(id, CFlagHasIncompleteVoxels);
    if(has_incomplete_voxels){ flags |= LOD_INCOMPLETE_VOXELS; }

    // Refinement key: its size on screen (its voxels are key / GRID pixels)
    node.key = has_children ? nodeScreenSize(settings, aabb) : -1.0f;
    node.pages = renderPagesFor(
        min(stored_points + device_points, renderCache.maxPointsPerEntry),
        min(stored_voxels + device_voxels, renderCache.maxVoxelsPerEntry)
    );

    // Coverage (see `kernel_lod_coverage_check'). The checks of a node hold for the content it had then:
    // when its content changes, its own checks and its parent's check of it are redone (the deficient
    // octants are kept meanwhile: forcing a child that is covered only costs drawing it)
    const uint32_t octant = (flags & LOD_OCTANT_MASK) >> LOD_OCTANT_SHIFT;
    const uint32_t version = lodContentVersion(stored_points, stored_voxels, device_points, device_voxels);
    uint32_t coverage = renderCache.coverageOfNode[id];
    if(renderCache.coverageVersionOfNode[id] != version){
        renderCache.coverageVersionOfNode[id] = version;
        coverage &= ~COVERAGE_CHECKED_MASK;
        atomicAnd(&renderCache.coverageOfNode[id], ~COVERAGE_CHECKED_MASK);
        if(node.parent != RENDER_INVALID){
            atomicAnd(&renderCache.coverageOfNode[renderCache.lodNodes[node.parent].id], ~(1u << octant));
        }
    }
    // Forced octants: found deficient, with a miss large enough to show at this size on screen, or not
    // checked yet in a node whose voxels are known incomplete. (Held children are added below)
    // (all the thresholds of the forcing are scaled by `forceScale': the forced nodes stay within the budget)
    const uint32_t checked = coverage & COVERAGE_CHECKED_MASK;
    const uint32_t deficient = (coverage >> COVERAGE_DEFICIENT_SHIFT) & 0xFFu;
    const float force_scale = fmaxf(renderCache.forceScale, 1.0f);
    const float force_threshold = settings.force_threshold * force_scale;
    uint32_t forced = 0;
    if(has_children && node.key > force_threshold){
        for(uint32_t i = 0; i < 8; i++){
            const uint32_t bit = 1u << i;
            if(deficient & bit){
                const uint32_t size_class = (coverage >> (COVERAGE_CLASS_SHIFT + 2u * i)) & 3u;
                if(node.key > coverageClassKey(size_class) * force_scale){ forced |= bit; }
            } else if(has_incomplete_voxels && !(checked & bit) && node.key > coverageClassKey(1u) * force_scale){
                forced |= bit;
            }
        }
    }

    if(is_in_view){
        // Cost: the node is drawn (whole) for every threshold below the keys of all its ancestors
        const uint32_t up = lodUpBucket(node.parent_key, settings.min_threshold);
        if(up > 0){
            atomicAdd(&renderCache.costDiff[0], (unsigned long long)node.pages);
            if(up < LOD_HISTOGRAM_BUCKETS){
                atomicAdd(&renderCache.costDiff[up], 0ull - (unsigned long long)node.pages);
            }
        }
        // Not complete: if its parent is refined (or forces it), the parent draws its own voxels in this
        // octant instead
        if(node.parent != RENDER_INVALID && !(flags & LOD_COMPLETE)){
            atomicOr(&renderCache.lodNodes[node.parent].flags, 1u << (LOD_MISSING_SHIFT + octant));
        }
    }

    // Children: only if the node may be drawn for some threshold (the target or coarser), and
    //  - it may be refined, or its children may be prefetched (next level of detail),
    //  - or the child is forced (drawn whenever the node is: its parent key skips the node's key),
    //  - or the pair is not checked yet (coverage; such a child is neither drawn nor requested)
    // Only the children in the prefetch band (or in view: the frustum tests are conservative, a box may
    // pass one and not the other)
    const float effective_key = fminf(node.key, node.parent_key);
    const float expand_threshold = settings.min_threshold * ((settings.next_level_factor > 0.0f) ? fminf(settings.next_level_factor, 1.0f) : 1.0f);
    const bool is_expanded = node.key > expand_threshold;
    const bool may_check = (flags & LOD_COMPLETE) && node.key > settings.force_threshold;
    const bool may_hold = node.key > force_threshold;
    uint32_t pending = 0;   // children whose pair with this node is checked first (bottom-up)
    if(has_children && node.parent_key > settings.min_threshold){
        for(uint32_t i = 0; i < 8; i++){
            const CIdAABB child_id = relationship.children[i];
            if(child_id == CINVALID_ID){ continue; }
            const uint32_t bit = 1u << i;
            const bool is_unchecked = may_check && !(checked & bit);
            if(!is_expanded && !(forced & bit) && !is_unchecked){ continue; }
            const CGlobalVariables::Relationship& child_relationship = globalVariables.relationshipMap[child_id];
            const CAABB child_aabb = child_relationship.aabb;
            const bool is_child_in_view = view.doesIntersect(child_aabb, settings.camera_pos);
            if(!is_child_in_view && !guard.doesIntersect(child_aabb, settings.camera_pos)){ continue; }

            // Not checked yet and drawn in the last frames: held (drawn instead of this node's voxels)
            // until the check says this node covers it
            if(is_unchecked && renderEntryIsComplete(renderCache.entryOfNode[child_id],
                child_relationship.points_stored, child_relationship.voxels_stored)
            ){
                pending |= bit;
                if(may_hold && renderCache.drawnFrameOfNode[child_id] + settings.hold_frames >= frame
                    && renderCache.drawnFrameOfNode[child_id] != 0u
                ){
                    forced |= bit;
                }
            }
            const bool is_forced = forced & bit;

            const uint32_t child_position = atomicAdd(&renderCache.nbLodNodes, 1u);
            if(child_position >= renderCache.maxNbLodNodes){
                // List full: the child can't be checked, its octant keeps the voxels of the node
                atomicAdd(&renderCache.lodOverflow, 1u);
                if(is_child_in_view){ flags |= 1u << (LOD_MISSING_SHIFT + i); }
                continue;
            }
            CLodNode child = {};
            child.id = child_id;
            child.parent = position;
            child.key = -1.0f;
            child.parent_key = is_forced ? node.parent_key : effective_key;
            child.flags = i << LOD_OCTANT_SHIFT;
            child.pages = 0;
            child.entry = RENDER_INVALID;
            child.resident = RENDER_INVALID;
            renderCache.lodNodes[child_position] = child;
        }
    }
    flags |= forced << LOD_FORCED_SHIFT;

    // A pair to check: its parent and this node, both complete, not checked yet, once this node's own
    // pairs are checked (what it misses itself is known: bottom-up). Urgent if the parent is likely drawn
    // whole (its key below the last threshold): a held child waits for it
    if(node.parent != RENDER_INVALID && (flags & LOD_COMPLETE) && pending == 0){
        const CLodNode& parent = renderCache.lodNodes[node.parent];
        if((parent.flags & LOD_COMPLETE) && parent.key > settings.force_threshold
            && !(renderCache.coverageOfNode[parent.id] & (1u << octant))
        ){
            const bool is_urgent = parent.key <= renderCache.threshold;
            uint32_t* counter = is_urgent ? &renderCache.nbCoverageChecks : &renderCache.nbCoverageChecksLater;
            CCoverageCheck* list = is_urgent ? renderCache.coverageChecks : renderCache.coverageChecksLater;
            const uint32_t k = atomicAdd(counter, 1u);
            if(k < renderCache.maxNbCoverageChecks){
                list[k] = CCoverageCheck{node.parent, position};
            }
        }
    }

    node.flags = flags;
    renderCache.lodNodes[position] = node;
}

/// Run cooperatively (whole grid resident), blocks of 256
/// Breadth-first traversal from the root, one level per step: only the nodes that may be drawn or
/// prefetched are visited (proportional to the cut, not to the octree)
extern "C" __global__
void kernel_lod_traverse(CLodSettings settings){
    auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();

    const CFrustum view(settings.proj * settings.view);
    const CFrustum guard = guardFrustum(settings);

    if(thread_id == 0){
        const COctreeNode* root = globalVariables.mainOctree;
        const bool has_root = globalVariables.isInitialised && root && root->aabb_index < renderCache.maxNbNodes
            && renderCache.maxNbLodNodes > 0;
        renderCache.lodLevelBegin[0] = 0;
        if(has_root){
            CLodNode node = {};
            node.id = root->aabb_index;
            node.parent = RENDER_INVALID;
            node.key = -1.0f;
            node.parent_key = INFINITY;
            renderCache.lodNodes[0] = node;
            renderCache.nbLodNodes = 1;
            renderCache.lodLevelBegin[1] = 1;
        } else {
            renderCache.nbLodNodes = 0;
            renderCache.lodLevelBegin[1] = 0;
        }
    }
    grid.sync();

    uint32_t level = 0;
    for(; level < LOD_MAX_LEVELS; level++){
        // Uniform over the grid (written before the last sync)
        const uint32_t begin = renderCache.lodLevelBegin[level];
        const uint32_t end = renderCache.lodLevelBegin[level + 1];
        if(begin >= end){ break; }

        for(uint32_t position = begin + thread_id; position < end; position += nb_threads){
            lodVisit(position, settings, view, guard);
        }
        grid.sync();
        if(thread_id == 0){
            renderCache.lodLevelBegin[level + 2] = min(renderCache.nbLodNodes, renderCache.maxNbLodNodes);
        }
        grid.sync();
    }

    if(thread_id == 0){
        renderCache.nbLodLevels = level;
        renderCache.nbLodNodes = min(renderCache.nbLodNodes, renderCache.maxNbLodNodes);
        renderCache.stats.nb_lod_nodes = renderCache.nbLodNodes;
        renderCache.stats.nb_lod_levels = level;
        renderCache.stats.nb_lod_overflow = renderCache.lodOverflow;
    }
}

// =====================================================================================================
// Coverage: does a node's content (its voxels and points) cover what one of its children holds? The
// voxels of an inner node are meant to sample its whole subtree, but they may lack parts of it (occupancy
// bricks or voxels dropped or capped, see `CFlagHasIncompleteVoxels', or any loss on the way). Where they
// don't cover the child, drawing the node instead of the child would open a hole where the child was
// drawn: that octant is FORCED (see RenderInterface.h)
// =====================================================================================================

/// Coverage mask over one octant of a node: 32^3 blocks of 2^3 cells of the node's grid (the child's
/// grid has cells twice as small: blocks of 4^3 of its cells)
constexpr uint32_t COVERAGE_MASK_DIM = OocSimLodSettings::GRID_SIZE_PER_DIMENSION / 4u;
constexpr uint32_t COVERAGE_MASK_WORDS = COVERAGE_MASK_DIM * COVERAGE_MASK_DIM * COVERAGE_MASK_DIM / 32u;
/// Blocks of the child's content outside the node's content for the octant to be deficient (a hole
/// worth drawing the child for; a few blocks may differ by rounding of the packed positions)
constexpr uint32_t COVERAGE_MIN_MISSED_BLOCKS = 8u;
static_assert(OocSimLodSettings::GRID_SIZE_PER_DIMENSION == 128u, "coverage blocks assume a 128^3 grid");

__device__ __forceinline__
uint32_t coverageBlockIndex(uint32_t x, uint32_t y, uint32_t z){
    return x + COVERAGE_MASK_DIM * (y + COVERAGE_MASK_DIM * z);
}

/// Cell of the node's grid (0-127 per axis) holding a packed point (exact: from its 21-bit cell)
__device__ __forceinline__
glm::uvec3 packedPointGridCell(const CPackedPoint& point){
    constexpr uint32_t SHIFT = CPackedPoint::BITS_PER_AXIS - 7u;   // 2^7 = GRID_SIZE_PER_DIMENSION
    const glm::uvec3 cell = point.getCell();
    return glm::uvec3(cell.x >> SHIFT, cell.y >> SHIFT, cell.z >> SHIFT);
}

/// Every element of a node's content (its voxels, and its points if `with_points'), as cells of its grid:
/// `f(cell)'. The threads of the block share the work
template<typename F>
__device__ __forceinline__
void forEachContentCell(uint32_t entry, uint32_t resident, CIdAABB id, const CAABB& aabb, bool with_points,
    uint32_t thread_id, uint32_t nb_threads, F&& f
){
    if(entry != RENDER_INVALID){
        const CRenderEntry e = renderCache.entries[entry];
        for(uint32_t i = thread_id; with_points && i < e.nb_points; i += nb_threads){
            f(packedPointGridCell(*renderEntryPoint(entry, i)));
        }
        for(uint32_t i = thread_id; i < e.nb_voxels; i += nb_threads){
            f(renderEntryVoxel(entry, i)->getCell());
        }
    }
    if(resident != RENDER_INVALID){
        const COctreeNode* node = globalVariables.packedNodes[resident];
        if(node && node->aabb_index == id){
            for(const CPointChunk* chunk = with_points ? node->points : nullptr; chunk; chunk = chunk->next){
                for(uint32_t i = thread_id; i < chunk->size; i += nb_threads){
                    f(COccupancyGrid::getCellIndices(aabb, chunk->points[i]).grid);
                }
            }
            for(const CVoxelChunk* chunk = node->voxels; chunk; chunk = chunk->next){
                for(uint32_t i = thread_id; i < chunk->size; i += nb_threads){
                    f(chunk->voxels[i].getCell());
                }
            }
        }
    }
}

/// Size class of a miss of `nb_missed' blocks of the child (each 1/32 of the child's side) seen from a
/// node `levels_up' levels above the child's parent (0: the parent): the smallest key of that node at which
/// the miss shows (~1.5 pixels, the miss taken as a square: a surface)
__device__ __forceinline__
uint32_t coverageSizeClass(uint32_t nb_missed, uint32_t levels_up){
    const float side_blocks = sqrtf(float(max(nb_missed, 1u)));
    // block of the child = node size / (64 x 2^levels_up): visible if side_blocks x key / (64 x 2^up) >= 1.5
    const float min_key = 96.0f * float(1u << min(levels_up, 20u)) / side_blocks;
    // The largest class whose key is not above it: forced from that size on (a little early, never late)
    uint32_t size_class = 0;
    while(size_class < 3u && coverageClassKey(size_class + 1u) <= min_key){ size_class++; }
    return size_class;
}

/// Mark `node_id' deficient towards its octant `octant', with the size class of the miss (the larger miss
/// wins). Thread 0 only
__device__ __forceinline__
void coverageMarkDeficient(CIdAABB node_id, uint32_t octant, uint32_t size_class, bool also_checked){
    uint32_t* coverage = &renderCache.coverageOfNode[node_id];
    const uint32_t deficient_bit = 1u << (COVERAGE_DEFICIENT_SHIFT + octant);
    const uint32_t class_shift = COVERAGE_CLASS_SHIFT + 2u * octant;
    uint32_t old = *coverage;
    while(true){
        const uint32_t old_class = (old & deficient_bit) ? ((old >> class_shift) & 3u) : 3u;
        const uint32_t new_class = min(old_class, size_class);
        const uint32_t updated = (old & ~(3u << class_shift)) | (new_class << class_shift) | deficient_bit
            | (also_checked ? (1u << octant) : 0u);
        const uint32_t seen = atomicCAS(coverage, old, updated);
        if(seen == old){ break; }
        old = seen;
    }
    if(!(old & deficient_bit)){ atomicAdd(&renderCache.nbDeficientOctants, 1u); }
}

/// Run on blocks of 512 (one pair per block, grid-stride), after `kernel_lod_traverse': the urgent pairs
/// first, then the others, `maxNbCoverageChecks' in all
/// For each pair (node, child), both complete: the blocks of the octant holding some of the node's
/// voxels, then the blocks holding some of the child's content (points and voxels) that are not among
/// them. The node's points don't count: drawn as single pixels they don't fill a region the way its
/// voxels (and the child's denser points) do. With consistent data there are none: every element of
/// the child went through the node and set a voxel of it. If there are enough, the node is deficient
/// towards the child, and the blocks it misses are tested against its ancestors in turn (each one
/// missing them too is deficient towards the node below it). The result is kept per node id
/// (`coverageOfNode') for the next frames
extern "C" __global__
void kernel_lod_coverage_check(){
    __shared__ uint32_t shCovered[COVERAGE_MASK_WORDS];
    __shared__ uint32_t shMissed[COVERAGE_MASK_WORDS];
    __shared__ uint32_t shNbMissed;

    const uint32_t thread_id = threadIdx.x;
    const uint32_t nb_threads = blockDim.x;
    const uint32_t capacity = renderCache.maxNbCoverageChecks;
    const uint32_t nb_urgent = min(renderCache.nbCoverageChecks, capacity);
    const uint32_t nb_checks = min(nb_urgent + min(renderCache.nbCoverageChecksLater, capacity), capacity);

    for(uint32_t k = blockIdx.x; k < nb_checks; k += gridDim.x){
        const CCoverageCheck check = (k < nb_urgent) ? renderCache.coverageChecks[k] : renderCache.coverageChecksLater[k - nb_urgent];
        const CLodNode parent = renderCache.lodNodes[check.parent];
        const CLodNode child = renderCache.lodNodes[check.child];
        const uint32_t octant = (child.flags & LOD_OCTANT_MASK) >> LOD_OCTANT_SHIFT;
        const CAABB parent_aabb = globalVariables.relationshipMap[parent.id].aabb;
        const CAABB child_aabb = globalVariables.relationshipMap[child.id].aabb;

        for(uint32_t w = thread_id; w < COVERAGE_MASK_WORDS; w += nb_threads){
            shCovered[w] = 0u;
            shMissed[w] = 0u;
        }
        if(thread_id == 0){ shNbMissed = 0u; }
        __syncthreads();

        // 1. The node's voxels in the octant: their cells (0-127) in the octant, by blocks of 2^3
        forEachContentCell(parent.entry, parent.resident, parent.id, parent_aabb, false, thread_id, nb_threads,
            [&](const glm::uvec3& cell){
                constexpr uint32_t HALF = OocSimLodSettings::GRID_SIZE_PER_DIMENSION / 2u;
                if(uint32_t(CAABB::getChildIndex(cell.x >= HALF, cell.y >= HALF, cell.z >= HALF)) != octant){ return; }
                const uint32_t block = coverageBlockIndex((cell.x & (HALF - 1u)) >> 1, (cell.y & (HALF - 1u)) >> 1, (cell.z & (HALF - 1u)) >> 1);
                const uint32_t mask = 1u << (block & 31u);
                if(!(shCovered[block >> 5] & mask)){ atomicOr(&shCovered[block >> 5], mask); }
            }
        );
        __syncthreads();

        // 2. The child's content: its cells (0-127 in its own box, the octant), by blocks of 4^3
        forEachContentCell(child.entry, child.resident, child.id, child_aabb, true, thread_id, nb_threads,
            [&](const glm::uvec3& cell){
                const uint32_t block = coverageBlockIndex(cell.x >> 2, cell.y >> 2, cell.z >> 2);
                const uint32_t mask = 1u << (block & 31u);
                if(!(shCovered[block >> 5] & mask) && !(shMissed[block >> 5] & mask)){
                    atomicOr(&shMissed[block >> 5], mask);
                }
            }
        );
        __syncthreads();

        // 3. Count, keep the result
        uint32_t nb_missed = 0;
        for(uint32_t w = thread_id; w < COVERAGE_MASK_WORDS; w += nb_threads){
            nb_missed += __popc(shMissed[w]);
        }
        if(nb_missed > 0){ atomicAdd(&shNbMissed, nb_missed); }
        __syncthreads();
        const uint32_t nb_missed_total = shNbMissed;
        const bool is_deficient = nb_missed_total >= COVERAGE_MIN_MISSED_BLOCKS;

        if(thread_id == 0){
            atomicAdd(&renderCache.stats.nb_coverage_checks, 1u);
            if(is_deficient){
                coverageMarkDeficient(parent.id, octant, coverageSizeClass(nb_missed_total, 0u), true);
                atomicAdd(&renderCache.stats.nb_coverage_deficient, 1u);
            } else {
                // Covered. The deficiency is only cleared if the child misses nothing of its own children
                // either (else it may come from below: kept, conservative)
                const uint32_t child_coverage = renderCache.coverageOfNode[child.id];
                uint32_t child_octants = 0;   // its existing children
                for(uint32_t i = 0; i < 8; i++){
                    if(globalVariables.relationshipMap[child.id].children[i] != CINVALID_ID){ child_octants |= 1u << i; }
                }
                // (a child flagged incomplete is only known clean once all its children are checked)
                const bool is_child_clean = ((child_coverage >> COVERAGE_DEFICIENT_SHIFT) & 0xFFu) == 0u
                    && !((child.flags & LOD_INCOMPLETE_VOXELS) && (child_coverage & child_octants) != child_octants);
                uint32_t* coverage = &renderCache.coverageOfNode[parent.id];
                const uint32_t deficient_bit = 1u << (COVERAGE_DEFICIENT_SHIFT + octant);
                if(is_child_clean){
                    const uint32_t old = atomicAnd(coverage, ~deficient_bit);
                    if(old & deficient_bit){ atomicSub(&renderCache.nbDeficientOctants, 1u); }
                }
                atomicOr(coverage, 1u << octant);
            }
        }

        // 4. What the node misses, against its ancestors in turn: for an ancestor `levels' above the node,
        //    a voxel cell is 2^(levels - 1) blocks of the child wide (blocks: 1/32 of the child)
        uint32_t below = check.parent;
        uint32_t ancestor = parent.parent;
        uint32_t levels = 1;
        bool is_missing = is_deficient;
        while(is_missing && ancestor != RENDER_INVALID && levels <= 20u){
            const CLodNode up = renderCache.lodNodes[ancestor];
            const uint32_t below_octant = (renderCache.lodNodes[below].flags & LOD_OCTANT_MASK) >> LOD_OCTANT_SHIFT;
            if(!(up.flags & LOD_COMPLETE)){
                // Can't tell: deficient (conservative), and so on above it
                if(thread_id == 0){ coverageMarkDeficient(up.id, below_octant, coverageSizeClass(nb_missed_total, levels), false); }
            } else {
                const CAABB up_aabb = globalVariables.relationshipMap[up.id].aabb;
                const vec3 up_cell = (up_aabb.maxs - up_aabb.mins) / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION);
                const int32_t ratio = int32_t(1u << (levels - 1u));   // blocks per cell of the ancestor
                const int32_t offset_x = int32_t(rintf((child_aabb.mins.x - up_aabb.mins.x) / up_cell.x));
                const int32_t offset_y = int32_t(rintf((child_aabb.mins.y - up_aabb.mins.y) / up_cell.y));
                const int32_t offset_z = int32_t(rintf((child_aabb.mins.z - up_aabb.mins.z) / up_cell.z));
                for(uint32_t w = thread_id; w < COVERAGE_MASK_WORDS; w += nb_threads){ shCovered[w] = 0u; }
                if(thread_id == 0){ shNbMissed = 0u; }
                __syncthreads();
                forEachContentCell(up.entry, up.resident, up.id, up_aabb, false, thread_id, nb_threads,
                    [&](const glm::uvec3& cell){
                        const int32_t x0 = (int32_t(cell.x) - offset_x) * ratio;
                        const int32_t y0 = (int32_t(cell.y) - offset_y) * ratio;
                        const int32_t z0 = (int32_t(cell.z) - offset_z) * ratio;
                        constexpr int32_t DIM = int32_t(COVERAGE_MASK_DIM);
                        if(x0 + ratio <= 0 || y0 + ratio <= 0 || z0 + ratio <= 0 || x0 >= DIM || y0 >= DIM || z0 >= DIM){ return; }
                        for(int32_t z = max(z0, 0); z < min(z0 + ratio, DIM); z++){
                            for(int32_t y = max(y0, 0); y < min(y0 + ratio, DIM); y++){
                                for(int32_t x = max(x0, 0); x < min(x0 + ratio, DIM); x++){
                                    const uint32_t block = coverageBlockIndex(uint32_t(x), uint32_t(y), uint32_t(z));
                                    const uint32_t mask = 1u << (block & 31u);
                                    if((shMissed[block >> 5] & mask) && !(shCovered[block >> 5] & mask)){
                                        atomicOr(&shCovered[block >> 5], mask);
                                    }
                                }
                            }
                        }
                    }
                );
                __syncthreads();
                uint32_t nb_still = 0;
                for(uint32_t w = thread_id; w < COVERAGE_MASK_WORDS; w += nb_threads){
                    shMissed[w] &= ~shCovered[w];
                    nb_still += __popc(shMissed[w]);
                }
                if(nb_still > 0){ atomicAdd(&shNbMissed, nb_still); }
                __syncthreads();
                is_missing = shNbMissed >= COVERAGE_MIN_MISSED_BLOCKS;
                if(is_missing && thread_id == 0){
                    coverageMarkDeficient(up.id, below_octant, coverageSizeClass(shNbMissed, levels), false);
                }
            }
            below = ancestor;
            ancestor = up.parent;
            levels++;
            __syncthreads();
        }
        __syncthreads();
    }
}

/// Run on a single thread
/// Threshold of the frame: the target (min_threshold) if the cut fits the budget, else the finest
/// threshold whose cut fits. Hysteresis: the threshold gets finer only once the finer cut fits in 90%
/// of the budget (no oscillation between two levels of detail when the cost is close to the budget)
extern "C" __global__
void kernel_lod_select_threshold(CLodSettings settings){
    const int64_t budget = int64_t(settings.budget_pages);
    const int64_t budget_finer = (budget * 9) / 10;
    // The budget relaxes the threshold up to `max_threshold' at most (voxels never larger than that on
    // screen): if even that doesn't fit, the budget is exceeded (the render cache has some room beyond it)
    const uint32_t last_bucket = min(lodUpBucket(fmaxf(settings.max_threshold, settings.min_threshold), settings.min_threshold),
        LOD_HISTOGRAM_BUCKETS - 1u);
    const uint32_t previous = min(renderCache.thresholdBucket, last_bucket);

    int64_t cost = 0;
    uint32_t bucket_fit = last_bucket;
    uint32_t bucket_finer = last_bucket;
    bool has_fit = false;
    bool has_finer = false;
    for(uint32_t b = 0; b <= last_bucket; b++){
        cost += (int64_t)renderCache.costDiff[b];
        if(!has_fit && cost <= budget){ has_fit = true; bucket_fit = b; }
        if(!has_finer && cost <= budget_finer){ has_finer = true; bucket_finer = b; }
        if(has_fit && has_finer){ break; }
    }

    uint32_t bucket = bucket_fit;
    if(bucket_fit < previous){
        // Finer than the last frame: only down to where it fits with the margin
        bucket = max(bucket_fit, min(previous, bucket_finer));
    }
    if(settings.is_frozen){ bucket = previous; }

    // Cost at the chosen bucket
    cost = 0;
    for(uint32_t b = 0; b <= bucket && b < LOD_HISTOGRAM_BUCKETS; b++){
        cost += (int64_t)renderCache.costDiff[b];
    }

    renderCache.thresholdBucket = bucket;
    renderCache.threshold = lodBucketThreshold(bucket, settings.min_threshold);
    renderCache.cutPages = uint32_t(max(cost, int64_t(0)));
    renderCache.stats.threshold = renderCache.threshold;
    renderCache.stats.cut_pages = renderCache.cutPages;
}

__device__ __forceinline__
void lodRequest(CIdAABB id, float priority, uint32_t kind, uint32_t entry,
    uint32_t stored_points, uint32_t stored_voxels
){
    const uint32_t position = atomicAdd(&renderCache.nbRequests, 1u);
    if(position >= renderCache.maxNbRequests){
        atomicAdd(&renderCache.stats.nb_requests_dropped, 1u);
        return;
    }
    CRenderRequest request = {};
    request.node = id;
    request.priority = priority;
    request.kind = kind;
    if(entry != RENDER_INVALID){
        CRenderEntry& cached = renderCache.entries[entry];
        request.cached_points = cached.nb_points;
        request.cached_voxels = cached.nb_voxels;
        // A needed node being uploaded keeps what it already has (not released by the maintenance)
        if(kind == REQUEST_NEEDED){ cached.last_used = renderCache.frame; }
    }
    request.stored_points = stored_points;
    request.stored_voxels = stored_voxels;
    renderCache.requests[position] = request;
}

/// One node of the cut (`kernel_lod_cut'): drawn or not, refined or not, requested or not
__device__
void lodCutVisit(uint32_t position, const CLodSettings& settings, float threshold, uint32_t frame){
    CLodNode node = renderCache.lodNodes[position];
    const bool has_parent = node.parent != RENDER_INVALID;
    CLodNode parent = {};
    if(has_parent){ parent = renderCache.lodNodes[node.parent]; }

    const bool is_in_view = node.flags & LOD_IN_VIEW;
    const bool is_complete = node.flags & LOD_COMPLETE;
    const bool has_children = node.flags & LOD_HAS_CHILDREN;

    // Drawn: in view, complete, and the root or a child of a drawn node that is refined (its key is above
    // the threshold) or forces it (its voxels don't cover this child). The root is drawn whatever it
    // holds: nothing else could draw its region
    const uint32_t octant = (node.flags & LOD_OCTANT_MASK) >> LOD_OCTANT_SHIFT;
    const bool is_forced_by_parent = has_parent && (parent.flags & (1u << (LOD_FORCED_SHIFT + octant)));
    const bool is_reached = is_in_view && (!has_parent
        || ((parent.flags & LOD_REACHED) && ((parent.flags & LOD_REFINED) || is_forced_by_parent) && is_complete));
    if(is_reached){
        // Refined: its voxels would be too large. Its children in view that are complete are drawn
        // instead of its voxels, its voxels stay in the octants of the others (`LOD_MISSING_*').
        // Not refined: drawn whole, but in its forced octants (its voxels don't cover the child) the
        // child is drawn instead, unless it is missing
        const bool is_refined = has_children && node.key > threshold && is_complete;
        node.flags |= LOD_REACHED | (is_refined ? LOD_REFINED : 0u);
        renderCache.lodNodes[position].flags = node.flags;   // read by its children at the next level
        const uint32_t missing = (node.flags & LOD_MISSING_MASK) >> LOD_MISSING_SHIFT;
        const uint32_t forced = (node.flags & LOD_FORCED_MASK) >> LOD_FORCED_SHIFT;
        const uint32_t voxel_octants = is_refined ? missing : ((~forced | missing) & DRAW_ALL_OCTANTS);
        if(has_parent && !(parent.flags & LOD_REFINED)){
            atomicAdd(&renderCache.stats.nb_drawn_forced, 1u);   // drawn because its parent's voxels don't cover it
            atomicAdd(&renderCache.forcedPages, node.pages);
        }

        const CAABB aabb = globalVariables.relationshipMap[node.id].aabb;
        CDrawItem item = {};
        item.node = node.id;
        item.entry = node.entry;
        item.resident = node.resident;
        item.voxel_octants = voxel_octants;
        item.voxel_pixels = nodeScreenSize(settings, aabb) / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION);
        item.is_refined = is_refined ? 1u : 0u;
        const uint32_t item_position = atomicAdd(&renderCache.nbDrawItems, 1u);
        if(item_position < renderCache.maxNbLodNodes){
            renderCache.drawItems[item_position] = item;
        }

        // Used: kept by the maintenance; a resident node drawn now gets an entry when it is evicted
        uint32_t cached_points = 0;
        uint32_t cached_voxels = 0;
        if(node.entry != RENDER_INVALID){
            CRenderEntry& entry = renderCache.entries[node.entry];
            entry.last_used = frame;
            cached_points = entry.nb_points;
            cached_voxels = entry.nb_voxels;
        }
        renderCache.drawnFrameOfNode[node.id] = frame;

        // Pages its device part will take in the render cache when it is evicted (kept free)
        uint32_t device_points = 0;
        uint32_t device_voxels = 0;
        if(node.resident != RENDER_INVALID){
            residentCounts(node.resident, device_points, device_voxels);
            const uint32_t entry_pages = renderEntryNbPages(node.entry);
            if(node.pages > entry_pages){
                atomicAdd(&renderCache.appendReservePages, node.pages - entry_pages);
            }
        }

        // Stats (the voxels of the missing octants are counted as a share of the voxels of the node)
        atomicAdd(&renderCache.stats.nb_drawn_nodes, 1u);
        atomicAdd((unsigned long long*)&renderCache.stats.nb_drawn_points, (unsigned long long)(cached_points + device_points));
        if(voxel_octants != 0){
            const uint32_t nb_octants = __popc(voxel_octants);
            atomicAdd((unsigned long long*)&renderCache.stats.nb_drawn_voxels,
                (unsigned long long)((uint64_t(cached_voxels + device_voxels) * nb_octants) / 8u));
            if(!is_refined){
                atomicAdd(&renderCache.stats.nb_drawn_full_nodes, 1u);
            }
            // Voxels drawn where a finer node is missing
            if((is_refined && missing != 0) || (!is_refined && (forced & missing) != 0)){
                atomicAdd(&renderCache.stats.nb_drawn_coarse_nodes, 1u);
            }
        }
        if(!is_complete){
            atomicAdd(&renderCache.stats.nb_drawn_incomplete, 1u);
        }
    }

    // Requests: the missing nodes at the frontier of what is available (their parent is complete), that
    // would be drawn at this threshold (their parent refined, or forcing them)
    if(settings.is_frozen || is_complete){ return; }
    const CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[node.id];
    if(!has_parent){
        lodRequest(node.id, INFINITY, REQUEST_NEEDED, node.entry, relationship.points_stored, relationship.voxels_stored);
        return;
    }
    const bool is_parent_reached = parent.flags & LOD_REACHED;
    if(node.parent_key > threshold && (parent.flags & LOD_COMPLETE)){
        if(is_parent_reached && is_in_view){
            // A drawn node waits for it to be refined
            lodRequest(node.id, parent.key, REQUEST_NEEDED, node.entry, relationship.points_stored, relationship.voxels_stored);
        } else {
            // Wanted, but an ancestor is missing too (requested first), or just outside the view
            lodRequest(node.id, parent.key * (is_in_view ? 0.5f : 0.25f), REQUEST_PREFETCH,
                node.entry, relationship.points_stored, relationship.voxels_stored);
        }
    } else if(settings.next_level_factor > 0.0f && is_parent_reached && is_in_view
        && parent.key > threshold * settings.next_level_factor
    ){
        // Next level of detail of a drawn node (needed as soon as the camera gets a little closer)
        lodRequest(node.id, parent.key * 0.1f, REQUEST_PREFETCH, node.entry, relationship.points_stored, relationship.voxels_stored);
    }
}

/// Run cooperatively (whole grid resident), blocks of 256
/// The cut, level by level (a node needs the state of its parent)
extern "C" __global__
void kernel_lod_cut(CLodSettings settings){
    auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();
    const uint32_t nb_levels = renderCache.nbLodLevels;
    const float threshold = renderCache.threshold;
    const uint32_t frame = renderCache.frame;

    for(uint32_t level = 0; level < nb_levels; level++){
        const uint32_t begin = renderCache.lodLevelBegin[level];
        const uint32_t end = min(renderCache.lodLevelBegin[level + 1], renderCache.nbLodNodes);
        for(uint32_t position = begin + thread_id; position < end; position += nb_threads){
            lodCutVisit(position, settings, threshold, frame);
        }
        grid.sync();
    }

    if(thread_id == 0){
        renderCache.nbDrawItems = min(renderCache.nbDrawItems, renderCache.maxNbLodNodes);
        renderCache.stats.nb_requests = min(renderCache.nbRequests, renderCache.maxNbRequests);
        renderCache.stats.append_reserve_pages = renderCache.appendReservePages;

        // Forcing within the budget (next frames): above ~30% of it, only the larger misses are forced
        const float forced = float(renderCache.forcedPages);
        const float budget = float(max(settings.budget_pages, 1u));
        // The scales found over the budget are not revisited (a clump of misses of one size can cross
        // both bounds in one step: the scale, and the forced nodes with it, would alternate every frame).
        // A moving camera changes the sizes on screen: that memory fades (x1.25 in ~11 frames)
        if(!settings.is_frozen){
            if(settings.view_changed){
                renderCache.forceScaleFloor /= 1.02f;
                if(renderCache.forceScaleFloor < 1.0f){ renderCache.forceScaleFloor = 0.0f; }
            }
            if(forced > 0.30f * budget){
                renderCache.forceScaleFloor = fmaxf(renderCache.forceScaleFloor, renderCache.forceScale);
                renderCache.forceScale = fminf(renderCache.forceScale * 1.25f, 1.0e6f);
            } else if(forced < 0.15f * budget){
                const float lower = fmaxf(renderCache.forceScale / 1.25f, 1.0f);
                if(lower > renderCache.forceScaleFloor){ renderCache.forceScale = lower; }
            }
        }
        renderCache.stats.forced_pages = renderCache.forcedPages;
    }
}



// =====================================================================================================
// Render cache maintenance: the entries not used for the longest time are released when the free pages
// (or entries) fall below the reserve: what the uploads and the eviction pass of the next frames need,
// plus the device parts of the drawn resident nodes. The entries used this frame are never released
// =====================================================================================================

__device__ __forceinline__
uint32_t renderAgeBucket(uint32_t age){
    if(age < 32u){ return age; }
    const uint32_t octave = 31u - __clz(age);   // >= 5
    return min(32u + (octave - 5u), RENDER_AGE_BUCKETS - 1u);
}

/// Run on "NB SMs" blocks of size 256
extern "C" __global__
void kernel_render_cache_maintenance_1_ages(){
    auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();
    const uint32_t frame = renderCache.frame;

    for(uint32_t i = thread_id; i < renderCache.maxNbEntries; i += nb_threads){
        const CRenderEntry entry = renderCache.entries[i];
        if(entry.node == RENDER_INVALID || entry.last_used >= frame){ continue; }
        const uint32_t bucket = renderAgeBucket(frame - entry.last_used);
        atomicAdd(&renderCache.ageHistPages[bucket], uint32_t(entry.nb_point_pages) + uint32_t(entry.nb_voxel_pages));
        atomicAdd(&renderCache.ageHistEntries[bucket], 1u);
    }
}

/// Run on a single thread
extern "C" __global__
void kernel_render_cache_maintenance_2_select(CLodSettings settings){
    const uint32_t free_pages = renderCache.nbFreePages;
    const uint32_t free_entries = renderCache.nbFreeEntries;
    const uint64_t target_pages = uint64_t(settings.reserve_pages) + renderCache.appendReservePages;
    const uint64_t needed_pages = (target_pages > free_pages) ? target_pages - free_pages : 0;
    const uint64_t needed_entries = (settings.reserve_entries > free_entries) ? settings.reserve_entries - free_entries : 0;

    uint32_t release_from = RENDER_AGE_BUCKETS;
    if(needed_pages > 0 || needed_entries > 0){
        uint64_t pages = 0;
        uint64_t entries = 0;
        for(int32_t b = int32_t(RENDER_AGE_BUCKETS) - 1; b >= 1; b--){
            pages += renderCache.ageHistPages[b];
            entries += renderCache.ageHistEntries[b];
            release_from = uint32_t(b);
            if(pages >= needed_pages && entries >= needed_entries){ break; }
        }
    }
    renderCache.releaseFromBucket = release_from;

    renderCache.stats.nb_used_pages = renderCache.maxNbPages - min(free_pages, renderCache.maxNbPages);
    renderCache.stats.nb_used_entries = renderCache.maxNbEntries - min(free_entries, renderCache.maxNbEntries);
}

/// Run on "NB SMs" blocks of size 256
extern "C" __global__
void kernel_render_cache_maintenance_3_release(){
    auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();
    const uint32_t frame = renderCache.frame;
    const uint32_t release_from = renderCache.releaseFromBucket;
    if(release_from >= RENDER_AGE_BUCKETS){ return; }

    for(uint32_t i = thread_id; i < renderCache.maxNbEntries; i += nb_threads){
        CRenderEntry entry = renderCache.entries[i];
        if(entry.node == RENDER_INVALID || entry.last_used >= frame){ continue; }
        if(renderAgeBucket(frame - entry.last_used) < release_from){ continue; }

        for(uint32_t k = 0; k < entry.nb_point_pages; k++){ renderPushPage(renderEntryPointPage(i, k)); }
        for(uint32_t k = 0; k < entry.nb_voxel_pages; k++){ renderPushPage(renderEntryVoxelPage(i, k)); }
        if(entry.node < renderCache.maxNbNodes && renderCache.entryOfNode[entry.node] == i){
            renderCache.entryOfNode[entry.node] = RENDER_INVALID;
        }
        entry = CRenderEntry{};
        renderCache.entries[i] = entry;
        renderPushIndex(renderCache.freeEntries, &renderCache.nbFreeEntries, i);
        atomicAdd(&renderCache.stats.nb_released_entries, 1u);
    }
}



// =====================================================================================================
// Uploads of the host (renderer.cpp): the staging buffer holds `nb_uploads' descriptors (`CRenderUpload')
// followed by their elements. One block per upload: the elements that continue its entry are appended
// (an entry released or grown since the request only keeps what continues it: the stored parts are
// append-only, any copy of an element is the same)
// =====================================================================================================

/// Run on blocks of 256 (one per upload, grid-stride)
extern "C" __global__
void kernel_render_cache_commit(const uint8_t* staging, uint32_t nb_uploads){
    auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    const uint32_t nb_blocks = grid.num_blocks();
    const uint32_t block_id = grid.block_rank();
    const uint32_t thread_id = block.thread_rank();
    const uint32_t nb_threads_per_block = block.num_threads();
    const CRenderUpload* uploads = reinterpret_cast<const CRenderUpload*>(staging);

    __shared__ uint32_t shEntry;
    __shared__ uint32_t shFirstPoint, shNbPoints, shSkipPoints;
    __shared__ uint32_t shFirstVoxel, shNbVoxels, shSkipVoxels;

    for(uint32_t u = block_id; u < nb_uploads; u += nb_blocks){
        const CRenderUpload upload = uploads[u];
        if(thread_id == 0){
            shEntry = RENDER_INVALID;
            shNbPoints = 0;
            shNbVoxels = 0;
            if(upload.node < renderCache.maxNbNodes){
                const CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[upload.node];
                uint32_t entry = renderCache.entryOfNode[upload.node];
                if(entry == RENDER_INVALID && upload.point_first == 0 && upload.voxel_first == 0
                    && (upload.nb_points > 0 || upload.nb_voxels > 0)
                ){
                    entry = renderAllocEntry(upload.node, renderCache.frame);
                }
                if(entry != RENDER_INVALID){
                    CRenderEntry& e = renderCache.entries[entry];
                    e.last_used = max(e.last_used, renderCache.frame);

                    // Points continuing the entry (never beyond what the device counts as stored)
                    uint32_t first_point = e.nb_points;
                    uint32_t nb_points = 0;
                    const uint32_t points_end = min(upload.point_first + upload.nb_points, relationship.points_stored);
                    if(upload.point_first <= first_point && points_end > first_point){
                        nb_points = points_end - first_point;
                    }
                    uint32_t first_voxel = e.nb_voxels;
                    uint32_t nb_voxels = 0;
                    const uint32_t voxels_end = min(upload.voxel_first + upload.nb_voxels, relationship.voxels_stored);
                    if(upload.voxel_first <= first_voxel && voxels_end > first_voxel){
                        nb_voxels = voxels_end - first_voxel;
                    }

                    if(renderReserveAppend(entry, first_point, nb_points, first_voxel, nb_voxels)){
                        shEntry = entry;
                        shFirstPoint = first_point;
                        shNbPoints = nb_points;
                        shSkipPoints = first_point - upload.point_first;
                        shFirstVoxel = first_voxel;
                        shNbVoxels = nb_voxels;
                        shSkipVoxels = first_voxel - upload.voxel_first;
                    }
                }
            }
        }
        __syncthreads();

        if(shEntry != RENDER_INVALID){
            const CPackedPoint* points = reinterpret_cast<const CPackedPoint*>(staging + upload.points_offset) + shSkipPoints;
            for(uint32_t i = thread_id; i < shNbPoints; i += nb_threads_per_block){
                *renderEntryPoint(shEntry, shFirstPoint + i) = points[i];
            }
            const CVoxel* voxels = reinterpret_cast<const CVoxel*>(staging + upload.voxels_offset) + shSkipVoxels;
            for(uint32_t i = thread_id; i < shNbVoxels; i += nb_threads_per_block){
                *renderEntryVoxel(shEntry, shFirstVoxel + i) = voxels[i];
            }
        }
        __syncthreads();

        if(thread_id == 0 && shEntry != RENDER_INVALID){
            renderPublishAppend(shEntry, shFirstPoint + shNbPoints, shFirstVoxel + shNbVoxels);
        }
        __syncthreads();
    }
}



// =====================================================================================================
// Drawing the cut
// =====================================================================================================

/// Debug color of the voxels by level (cyan for the root, to yellow for the deepest levels)
__device__ __forceinline__
uint32_t voxelLevelDebugColor(CIdAABB node_id, bool is_coarse){
    if(is_coarse){ return DEBUG_COLOR_COARSE_VOXELS; }
    const uint32_t depth = max(globalVariables.octreeDepth, 1u);
    const float factor = fminf(float(nodeLevelFromBox(node_id)) / float(depth), 1.0f);
    const uint32_t r = uint32_t(255.0f * factor);
    return packColorRGB(r, 220u, uint32_t(255.0f * (1.0f - factor)));
}

/// Run on "NB SMs" blocks of size 256: one drawn node per block (grid-stride)
/// A node is drawn whole: its stored part from its render cache entry (pages), its device part from
/// its chunks (resident nodes). Refined nodes: all their points, and their voxels only in the octants of
/// their missing children (their other children cover the rest)
extern "C" __global__
void kernel_lod_draw(
	CRenderTarget target,
    CRenderingSettings settings,
    float target_voxel_pixels
){
	auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    const uint32_t nb_blocks = grid.num_blocks();
    const uint32_t block_id = grid.block_rank();
    const uint32_t thread_id = block.thread_rank();
    const uint32_t nb_threads_per_block = block.num_threads();
    const uint32_t every = max(settings.draw_every_x_points, 1u);

    const uint32_t nb_items = min(renderCache.nbDrawItems, renderCache.maxNbLodNodes);
    for(uint32_t k = block_id; k < nb_items; k += nb_blocks){
        const CDrawItem item = renderCache.drawItems[k];
        const CAABB aabb = globalVariables.relationshipMap[item.node].aabb;
        const uint32_t node_color = nodeModeColor(settings, item.node);
        const uint32_t octants = item.voxel_octants & DRAW_ALL_OCTANTS;
        const bool is_full = octants != 0;
        const bool is_every_octant = octants == DRAW_ALL_OCTANTS;
        const bool is_coarse = item.voxel_pixels > 1.5f * target_voxel_pixels;
        const bool voxels_as_points = item.voxel_pixels <= 1.0f;
        const float cell_size = voxelCellSize(aabb);
        const uint32_t voxel_debug = is_full ? voxelLevelDebugColor(item.node, is_coarse) : 0u;
        const uint8_t voxel_lod = uint8_t(min(nodeLevelFromBox(item.node) + 1u, 255u));

        // Stored part (render cache), page by page
        if(item.entry != RENDER_INVALID){
            const CRenderEntry entry = renderCache.entries[item.entry];
            for(uint32_t page = 0; page * RENDER_POINTS_PER_PAGE < entry.nb_points; page++){
                const CPackedPoint* points = renderPagePoints(renderEntryPointPage(item.entry, page));
                const uint32_t count = min(entry.nb_points - page * RENDER_POINTS_PER_PAGE, RENDER_POINTS_PER_PAGE);
                for(uint32_t i = thread_id; i < count; i += nb_threads_per_block){
                    if(every > 1 && ((page * RENDER_POINTS_PER_PAGE + i) % every) != 0){continue;}
                    const CPackedPoint point = points[i];
                    drawPoint(target, settings, point.getPosition(aabb),
                        modeColor(settings, point.color, DEBUG_COLOR_CACHED_POINTS, node_color));
                }
            }
            if(is_full){
                for(uint32_t page = 0; page * RENDER_VOXELS_PER_PAGE < entry.nb_voxels; page++){
                    const CVoxel* voxels = renderPageVoxels(renderEntryVoxelPage(item.entry, page));
                    const uint32_t count = min(entry.nb_voxels - page * RENDER_VOXELS_PER_PAGE, RENDER_VOXELS_PER_PAGE);
                    for(uint32_t i = thread_id; i < count; i += nb_threads_per_block){
                        if(every > 1 && ((page * RENDER_VOXELS_PER_PAGE + i) % every) != 0){continue;}
                        const CVoxel voxel = voxels[i];
                        if(!is_every_octant && !(octants & (1u << uint32_t(voxel.getOctant())))){continue;}
                        const uint32_t color = modeColor(settings, voxel.color & COLOR_RGB_MASK, voxel_debug, node_color);
                        if(voxels_as_points){
                            drawPoint(target, settings, voxel.getPosition(aabb), color, voxel_lod);
                        } else {
                            drawSplat(target, settings, voxel.getPosition(aabb), color, cell_size, voxel_lod);
                        }
                    }
                }
            }
        }

        // Device part (resident octree node): its chunks
        if(item.resident != RENDER_INVALID){
            const COctreeNode* node = globalVariables.packedNodes[item.resident];
            if(node && node->aabb_index == item.node){
                uint32_t base = 0;
                for(const CPointChunk* chunk = node->points; chunk; base += chunk->size, chunk = chunk->next){
                    for(uint32_t i = thread_id; i < chunk->size; i += nb_threads_per_block){
                        if(every > 1 && ((base + i) % every) != 0){continue;}
                        const CPoint& point = chunk->points[i];
                        drawPoint(target, settings, point.position,
                            modeColor(settings, point.color, DEBUG_COLOR_RESIDENT_POINTS, node_color));
                    }
                }
                if(is_full){
                    base = 0;
                    for(const CVoxelChunk* chunk = node->voxels; chunk; base += chunk->size, chunk = chunk->next){
                        for(uint32_t i = thread_id; i < chunk->size; i += nb_threads_per_block){
                            if(every > 1 && ((base + i) % every) != 0){continue;}
                            const CVoxel voxel = chunk->voxels[i];
                            if(!is_every_octant && !(octants & (1u << uint32_t(voxel.getOctant())))){continue;}
                            const uint32_t color = modeColor(settings, voxel.color & COLOR_RGB_MASK, voxel_debug, node_color);
                            if(voxels_as_points){
                                drawPoint(target, settings, voxel.getPosition(aabb), color, voxel_lod);
                            } else {
                                drawSplat(target, settings, voxel.getPosition(aabb), color, cell_size, voxel_lod);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Run on "NB SMs" blocks of size 256: one box per block
/// Debug: the boxes of the drawn nodes (green: refined, yellow: drawn whole, red: drawn whole with
/// voxels larger than the target, orange: refined with some children missing: their octants drawn with
/// its voxels, magenta: drawn whole but some children drawn instead of its voxels: forced octants, its
/// voxels don't cover them), and of the requested nodes (blue) if `show_requests'
extern "C" __global__
void kernel_lod_draw_bounding_boxes(
	CRenderTarget target,
    CRenderingSettings settings,
    float target_voxel_pixels,
    uint32_t show_requests
){
	auto grid = cg::this_grid();
    const uint32_t nb_blocks = grid.num_blocks();
    const uint32_t block_id = grid.block_rank();

    const uint32_t nb_items = min(renderCache.nbDrawItems, renderCache.maxNbLodNodes);
    for(uint32_t k = block_id; k < nb_items; k += nb_blocks){
        const CDrawItem item = renderCache.drawItems[k];
        const CAABB aabb = globalVariables.relationshipMap[item.node].aabb;
        uint32_t color = packColorRGB(0, 200, 0);
        if(item.voxel_octants == DRAW_ALL_OCTANTS){
            color = (item.voxel_pixels > 1.5f * target_voxel_pixels) ? packColorRGB(255, 0, 0) : packColorRGB(255, 220, 0);
        } else if(!item.is_refined){
            color = packColorRGB(255, 0, 255);
        } else if(item.voxel_octants != 0){
            color = packColorRGB(255, 140, 0);
        }
        drawBoundingBoxBlock(target, settings, aabb, color);
    }

    if(show_requests){
        const uint32_t nb_requests = min(renderCache.nbRequests, renderCache.maxNbRequests);
        for(uint32_t k = block_id; k < nb_requests; k += nb_blocks){
            const CRenderRequest request = renderCache.requests[k];
            const CAABB aabb = globalVariables.relationshipMap[request.node].aabb;
            const uint32_t color = (request.kind == REQUEST_NEEDED) ? packColorRGB(0, 120, 255) : packColorRGB(120, 120, 255);
            drawBoundingBoxBlock(target, settings, aabb, color);
        }
    }
}



// =====================================================================================================
// Points on the device that are not in the octree (yet): drawn as soon as they are on the device
// =====================================================================================================

/// Draw the batches already on the device but not inserted in the octree yet ("pending" batches):
/// the slots of `batchesToAddPoints' whose state is `BatchToHandle' (sent, waiting for the next
/// update) or `BatchInUse' (the update in progress inserts them). A batch is drawn from the moment
/// its points are on the device: the loader writes its points, then its state (same stream), so a
/// slot reads `BatchToHandle' only once its points are complete. It stops being drawn when the
/// update that inserted it ends (`kernel_reset_batches' sets `BatchHandled'): from then on the
/// octree draws the same points. While the update runs, some points are drawn twice, at the same
/// place with the same color. A slot is only written again once the host has seen it handled
/// (`fetchFromDevice'), after this kernel's previous launches
/// At most about `max_points' points are drawn (evenly strided over every pending batch); 0: all
/// Run on "NB SMs" blocks of size 256
extern "C" __global__
void kernel_draw_pending_batches(
	CRenderTarget target,
    CRenderingSettings settings,
    uint32_t max_points
){
	auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();

    const uint32_t nb_batches = globalVariables.maxNbBatches;
    const uint32_t max_batch_size = globalVariables.maxBatchSize;

    // Points pending, for the stride (one thread per block counts, the others wait)
    __shared__ uint64_t shNbPendingPoints;
    if(block.thread_rank() == 0){
        uint64_t nb_pending_points = 0;
        for(uint32_t batch = 0; batch < nb_batches; batch++){
            const uint32_t state = globalVariables.batchesAddedMask[batch];
            if(state != BatchToHandle && state != BatchInUse){continue;}
            nb_pending_points += min(globalVariables.batchesToAddCounts[batch], max_batch_size);
        }
        shNbPendingPoints = nb_pending_points;
    }
    __syncthreads();
    const uint64_t nb_pending_points = shNbPendingPoints;
    if(nb_pending_points == 0){return;}

    const uint64_t stride = (max_points == 0 || nb_pending_points <= max_points)
        ? 1ull
        : (nb_pending_points + max_points - 1) / max_points;
    const uint64_t step = uint64_t(nb_threads) * stride;
    const uint32_t every = max(settings.draw_every_x_points, 1u);

    for(uint32_t batch = 0; batch < nb_batches; batch++){
        const uint32_t state = globalVariables.batchesAddedMask[batch];
        if(state != BatchToHandle && state != BatchInUse){continue;}
        const CPoint* points = globalVariables.batchesToAddPoints[batch];
        const uint32_t nb_points = min(globalVariables.batchesToAddCounts[batch], max_batch_size);
        if(!points){continue;}

        for(uint64_t i = uint64_t(thread_id) * stride; i < nb_points; i += step){
            if(every > 1 && (i % every) != 0){continue;}
            const CPoint point = points[i];
            // Points outside of the octree root are moved to the origin by the update: not data
            if(point.position == vec3(0.0f, 0.0f, 0.0f)){continue;}
            drawPoint(target, settings, point.position,
                modeColor(settings, point.color, DEBUG_COLOR_PENDING, pointNodeModeColor(settings, point.position))
            );
        }
    }
}

/// Draw the spilled points of the update in progress while they are out of their former node and not
/// inserted in their new leaves yet (`areSpilledPointsPending': an update may be split over frames)
/// Run on "NB SMs" blocks of size 256
extern "C" __global__
void kernel_draw_spilled_points(
	CRenderTarget target,
    CRenderingSettings settings
){
    if(!globalVariables.areSpilledPointsPending){return;}
	auto grid = cg::this_grid();
    const uint32_t thread_id = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();
    const uint32_t every = max(settings.draw_every_x_points, 1u);

    const uint32_t nb_points = min(globalVariables.nbSpilledPoints, globalVariables.maxNbSpilledPoints);
    for(uint32_t i = thread_id; i < nb_points; i += nb_threads){
        if(every > 1 && (i % every) != 0){continue;}
        const CPoint point = globalVariables.spilledPoints[i];
        if(point.position == vec3(0.0f, 0.0f, 0.0f)){continue;}
        drawPoint(target, settings, point.position,
            modeColor(settings, point.color, DEBUG_COLOR_SPILLED, pointNodeModeColor(settings, point.position))
        );
    }
}



/// Draw the preview of the loaded batches waiting on the host ("stage 1", see
/// `LoaderGpuVersion::updatePreview'): region r of `points' holds `counts.counts[r]' points of one
/// batch (0: not drawn). Same layout as `LoaderPreviewCounts' on the host
/// Run on "NB SMs" blocks of size 256
__device__ constexpr uint32_t PREVIEW_MAX_REGIONS = 32;
struct CPreviewCounts {
    uint32_t counts[PREVIEW_MAX_REGIONS];
};

extern "C" __global__
void kernel_draw_preview_batches(
	CRenderTarget target,
    CRenderingSettings settings,
    const CPoint* points,
    uint32_t points_per_region,
    uint32_t nb_regions,
    CPreviewCounts counts
){
	auto grid = cg::this_grid();
    const uint64_t thread_id = grid.thread_rank();
    const uint64_t nb_threads = grid.num_threads();
    const uint32_t every = max(settings.draw_every_x_points, 1u);

    nb_regions = min(nb_regions, PREVIEW_MAX_REGIONS);
    const uint64_t nb_slots = uint64_t(nb_regions) * points_per_region;
    for(uint64_t i = thread_id; i < nb_slots; i += nb_threads){
        const uint32_t region = uint32_t(i / points_per_region);
        const uint32_t j = uint32_t(i - uint64_t(region) * points_per_region);
        if(j >= counts.counts[region]){continue;}
        if(every > 1 && (j % every) != 0){continue;}

        const CPoint point = points[i];
        drawPoint(target, settings, point.position,
            modeColor(settings, point.color, DEBUG_COLOR_PREVIEW, pointNodeModeColor(settings, point.position))
        );
    }
}



/// Overview surface (see `LoaderGpuVersion::initMesh'): the triangles of the chunk points, drawn until
/// the regular batches of their three vertices are inserted (`inserted_bits': bit i set once the
/// regular batch of global id i is inserted; then the octree draws its points)
/// Same buffer as the points: depth | color, the smaller fragment wins. The depth of the surface is
/// scaled by 1 + `depth_bias': a point lying on the surface, or slightly behind it, wins over it (the
/// surface only interpolates the chunk points, the real surface is around it)
/// Finest level only, and not drawn with the pyramid (`use_multiscale': the network expects points),
/// or for dataset creation
/// One thread per triangle (clipping and setup); a triangle covering more than
/// OVERVIEW_MESH_LOCAL_MAX_PIXELS pixel candidates is rasterized by the whole warp instead (close to
/// the camera a triangle covers up to the whole screen: a single thread would hold the warp back)
/// Needs whole warps: run on blocks of a multiple of 32 threads ("NB SMs" blocks of size 256)
__device__ constexpr uint32_t OVERVIEW_MESH_LOCAL_MAX_PIXELS = 64;

__device__ __forceinline__
bool overviewMeshIsBatchInserted(const uint32_t* inserted_bits, uint32_t nb_batch_ids, uint32_t batch_id){
    // `OVERVIEW_MESH_NO_BATCH' is never below `nb_batch_ids': never inserted
    return batch_id < nb_batch_ids && ((inserted_bits[batch_id >> 5] >> (batch_id & 31u)) & 1u) != 0;
}

extern "C" __global__
void kernel_draw_overview_mesh(
	CRenderTarget target,
    CRenderingSettings settings,
    const COverviewMeshVertex* vertices,
    const COverviewMeshTriangle* triangles,
    uint32_t nb_triangles,
    const uint32_t* inserted_bits,
    uint32_t nb_batch_ids,
    float depth_bias
){
    // Uniform for the whole grid: every warp below stays complete (the warp primitives need all lanes)
    if(settings.use_multiscale || settings.draw_every_x_points != 1){return;}

    constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t nb_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;

    const mat4 view_proj = target.proj * target.view;
    const float depth_scale = 1.0f + fmaxf(depth_bias, 0.0f);
    uint64_t* colorbuffer = target.colorbuffers[0];
    uint64_t* framebuffer = target.framebuffers[0];
    auto write = [&](uint32_t pixel, uint64_t fragment){
        writeFragment(colorbuffer, framebuffer, int(pixel), fragment, 0ull);
    };
    // Not in the octree: grey in the per node / per level modes (as the other points not inserted yet)
    const uint32_t no_node_color = nodeModeColor(settings, CINVALID_ID);

    // 32 consecutive records per warp and per iteration (the loop bounds are uniform in the warp)
    for(uint64_t base = warp_id * 32; base < nb_triangles; base += nb_warps * 32){
        const uint64_t record_index = base + lane;

        // 1. The lane's record, if still drawn: a triangle (one primitive: its 3 corners in `clip'), or a
        //    splat (auto splats: an octagon, a fan of 6 primitives; `clip': its centre, then its two
        //    semi-axes with w = 0), with the colors of its corners
        int nb_primitives = 0;
        bool is_splat = false;
        vec4 clip[3];
        vec3 rgb[3];
        uint32_t alpha = 0;
        if(record_index < nb_triangles){
            const COverviewMeshTriangle record = triangles[record_index];
            if(record.vertices[0] & OVERVIEW_MESH_SPLAT_FLAG){
                const COverviewMeshVertex v = vertices[record.vertices[0] & ~OVERVIEW_MESH_SPLAT_FLAG];
                vec3 major, minor;
                if(!overviewMeshIsBatchInserted(inserted_bits, nb_batch_ids, v.batch_id)
                    && overviewMeshDecodeSplat(record.vertices[1], record.vertices[2], major, minor)
                ){
                    const uint32_t color = modeColor(settings, v.color, DEBUG_COLOR_OVERVIEW_MESH, no_node_color);
                    alpha = color & 0xFF000000u;
                    clip[0] = view_proj * vec4(v.position, 1.0f);
                    clip[1] = view_proj * vec4(major, 0.0f);
                    clip[2] = view_proj * vec4(minor, 0.0f);
                    rgb[0] = vec3(float(color & 0xFFu), float((color >> 8) & 0xFFu), float((color >> 16) & 0xFFu));
                    is_splat = true;
                    nb_primitives = OVERVIEW_MESH_SPLAT_CORNERS - 2;
                }
            } else {
                const COverviewMeshVertex v0 = vertices[record.vertices[0]];
                const COverviewMeshVertex v1 = vertices[record.vertices[1]];
                const COverviewMeshVertex v2 = vertices[record.vertices[2]];
                const bool is_replaced = overviewMeshIsBatchInserted(inserted_bits, nb_batch_ids, v0.batch_id)
                    && overviewMeshIsBatchInserted(inserted_bits, nb_batch_ids, v1.batch_id)
                    && overviewMeshIsBatchInserted(inserted_bits, nb_batch_ids, v2.batch_id);
                if(!is_replaced){
                    const COverviewMeshVertex* corners[3] = {&v0, &v1, &v2};
                    for(int i = 0; i < 3; i++){
                        // Color of the vertex in the current mode (per-file overview mode: its file's color)
                        const uint32_t color = modeColor(settings, corners[i]->color, DEBUG_COLOR_OVERVIEW_MESH, no_node_color);
                        if(i == 0){ alpha = color & 0xFF000000u; }
                        clip[i] = view_proj * vec4(corners[i]->position, 1.0f);
                        rgb[i] = vec3(float(color & 0xFFu), float((color >> 8) & 0xFFu), float((color >> 16) & 0xFFu));
                    }
                    nb_primitives = 1;
                }
            }
        }

        // Every primitive of the lane's record, clipped (one primitive per lane and per step)
        for(int primitive = 0; __any_sync(FULL_MASK, primitive < nb_primitives); primitive++){
            COverviewMeshClipVertex polygon[OVERVIEW_MESH_MAX_POLYGON];
            int nb_polygon_vertices = 0;
            if(primitive < nb_primitives){
                for(int i = 0; i < 3; i++){
                    // Splat: triangle (0, primitive + 1, primitive + 2) of the fan of its octagon
                    polygon[i].clip = is_splat ? overviewMeshSplatCorner(clip[0], clip[1], clip[2], (i == 0) ? 0 : primitive + i) : clip[i];
                    polygon[i].rgb = is_splat ? rgb[0] : rgb[i];
                }
                nb_polygon_vertices = overviewMeshClipTriangle(polygon);
            }

            // 2. The fan of the clipped polygon, one sub-triangle per lane and per step: drawn by its lane
            //    if small, by the whole warp if large (one large triangle after the other)
            const int nb_sub_triangles = (nb_polygon_vertices >= 3) ? nb_polygon_vertices - 2 : 0;
            for(int k = 0; __any_sync(FULL_MASK, k < nb_sub_triangles); k++){
                COverviewMeshScreenTriangle screen = {};   // shuffled below even by the lanes without one
                int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
                bool has_pixels = false;
                if(k < nb_sub_triangles){
                    has_pixels = overviewMeshSetupScreenTriangle(polygon[0], polygon[k + 1], polygon[k + 2],
                        alpha, target.width, target.height, screen, x0, y0, x1, y1);
                }
                const uint32_t nb_pixels = has_pixels ? uint32_t(x1 - x0 + 1) * uint32_t(y1 - y0 + 1) : 0u;
                const bool is_large = nb_pixels > OVERVIEW_MESH_LOCAL_MAX_PIXELS;
                if(has_pixels && !is_large){
                    overviewMeshRasterize(screen, x0, y0, x1, y1, 0u, 1u, target.width, depth_scale, write);
                }

                uint32_t large_lanes = __ballot_sync(FULL_MASK, is_large);
                while(large_lanes != 0){
                    const int source = __ffs(large_lanes) - 1;
                    large_lanes &= large_lanes - 1;
                    COverviewMeshScreenTriangle shared;
                    for(int i = 0; i < 3; i++){
                        shared.x[i] = __shfl_sync(FULL_MASK, screen.x[i], source);
                        shared.y[i] = __shfl_sync(FULL_MASK, screen.y[i], source);
                        shared.inv_w[i] = __shfl_sync(FULL_MASK, screen.inv_w[i], source);
                        shared.r[i] = __shfl_sync(FULL_MASK, screen.r[i], source);
                        shared.g[i] = __shfl_sync(FULL_MASK, screen.g[i], source);
                        shared.b[i] = __shfl_sync(FULL_MASK, screen.b[i], source);
                    }
                    shared.alpha = __shfl_sync(FULL_MASK, screen.alpha, source);
                    const int sx0 = __shfl_sync(FULL_MASK, x0, source);
                    const int sy0 = __shfl_sync(FULL_MASK, y0, source);
                    const int sx1 = __shfl_sync(FULL_MASK, x1, source);
                    const int sy1 = __shfl_sync(FULL_MASK, y1, source);
                    overviewMeshRasterize(shared, sx0, sy0, sx1, sy1, lane, 32u, target.width, depth_scale, write);
                }
            }
        }
    }
}
