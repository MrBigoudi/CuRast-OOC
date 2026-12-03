#include "utils.cuh"
#include "overviewMeshRaster.cuh"


__device__
vec3 worldToNDC(vec3 v, mat4 worldView, float f, float aspect){
	vec4 viewSpace = worldView * vec4(v.x, v.y, v.z, 1.0f);
	float depth = -viewSpace.z;
	float x_ndc = (f / aspect) * viewSpace.x / depth;
	float y_ndc = f * viewSpace.y / depth;

	return vec3{x_ndc, y_ndc, depth};
}


__device__
vec2 ndcToScreen(vec3 ndc, float width, float height){
	return vec2{
		(ndc.x * 0.5f + 0.5f) * width,
		(ndc.y * 0.5f + 0.5f) * height,
	};
}

__device__
void drawLine(const CRenderTarget& target, vec3 start, vec3 end, uint32_t color = 0xff0000ff){

	auto grid = cg::this_grid();
	auto block = cg::this_thread_block();

	int i = block.thread_rank();
	int iterations = 50;
	int max_samples = iterations * block.size();
	for(int j = 0; j < iterations; j++)
	{
		float w = float(i + j * block.size()) / float(max_samples);

		vec3 worldPos = (1.0f - w) * start + w * end;
		
		float f = target.proj[1][1];
		float aspect = float(target.width) / float(target.height);

		vec3 pos_ndc = worldToNDC(worldPos, target.view, f, aspect);
		vec2 pos_screen = ndcToScreen(pos_ndc, target.width, target.height);

		if(pos_ndc.x < -1.0f) continue;
		if(pos_ndc.x >  1.0f) continue;
		if(pos_ndc.y < -1.0f) continue;
		if(pos_ndc.y >  1.0f) continue;
		if(pos_ndc.z <  0.0f) continue;

		int2 pixelCoords = make_int2(pos_screen.x, pos_screen.y);
		int pixelID = pixelCoords.x + pixelCoords.y * target.width;
		pixelID = clamp(pixelID, 0, int(target.width * target.height) - 1);

		float depth = pos_ndc.z;

		if(depth > 0.0f){
			uint64_t udepth = __float_as_uint(depth);
			uint64_t pixel = (udepth << 32) | color;
			atomicMin(&target.colorbuffers[0][pixelID], pixel);
		}

	}
}

__device__
void drawBoundingBox(const CRenderTarget& target, const CAABB& aabb, uint32_t color = 0xff0000ff){
    vec3 worldMin = {INFINITY, INFINITY, INFINITY};
    vec3 worldMax = {-INFINITY, -INFINITY, -INFINITY};

    auto sample = [&](vec3 pos){
        worldMin.x = min(worldMin.x, pos.x);
        worldMin.y = min(worldMin.y, pos.y);
        worldMin.z = min(worldMin.z, pos.z);
        worldMax.x = max(worldMax.x, pos.x);
        worldMax.y = max(worldMax.y, pos.y);
        worldMax.z = max(worldMax.z, pos.z);
    };

    sample({aabb.mins.x, aabb.mins.y, aabb.mins.z});
    sample({aabb.mins.x, aabb.mins.y, aabb.maxs.z});
    sample({aabb.mins.x, aabb.maxs.y, aabb.mins.z});
    sample({aabb.mins.x, aabb.maxs.y, aabb.maxs.z});
    sample({aabb.maxs.x, aabb.mins.y, aabb.mins.z});
    sample({aabb.maxs.x, aabb.mins.y, aabb.maxs.z});
    sample({aabb.maxs.x, aabb.maxs.y, aabb.mins.z});
    sample({aabb.maxs.x, aabb.maxs.y, aabb.maxs.z});

    // BOTTOM
    drawLine(target, {worldMin.x, worldMin.y, worldMin.z}, {worldMax.x, worldMin.y, worldMin.z}, color);
    drawLine(target, {worldMin.x, worldMax.y, worldMin.z}, {worldMax.x, worldMax.y, worldMin.z}, color);
    drawLine(target, {worldMin.x, worldMin.y, worldMin.z}, {worldMin.x, worldMax.y, worldMin.z}, color);
    drawLine(target, {worldMax.x, worldMin.y, worldMin.z}, {worldMax.x, worldMax.y, worldMin.z}, color);
    // BOTTOM to TOP
    drawLine(target, {worldMin.x, worldMin.y, worldMin.z}, {worldMin.x, worldMin.y, worldMax.z}, color);
    drawLine(target, {worldMin.x, worldMax.y, worldMin.z}, {worldMin.x, worldMax.y, worldMax.z}, color);
    drawLine(target, {worldMax.x, worldMin.y, worldMin.z}, {worldMax.x, worldMin.y, worldMax.z}, color);
    drawLine(target, {worldMax.x, worldMax.y, worldMin.z}, {worldMax.x, worldMax.y, worldMax.z}, color);
    // TOP
    drawLine(target, {worldMin.x, worldMin.y, worldMax.z}, {worldMax.x, worldMin.y, worldMax.z}, color);
    drawLine(target, {worldMin.x, worldMax.y, worldMax.z}, {worldMax.x, worldMax.y, worldMax.z}, color);
    drawLine(target, {worldMin.x, worldMin.y, worldMax.z}, {worldMin.x, worldMax.y, worldMax.z}, color);
    drawLine(target, {worldMax.x, worldMin.y, worldMax.z}, {worldMax.x, worldMax.y, worldMax.z}, color);
}

__device__
uint32_t linearGradient(float factor, uint32_t left_color, uint32_t right_color){
    // Extract channels
    uint8_t r1 = (left_color >> 24) & 0xFF;
    uint8_t g1 = (left_color >> 16) & 0xFF;
    uint8_t b1 = (left_color >> 8)  & 0xFF;
    uint8_t a1 = left_color  & 0xFF;

    uint8_t r2 = (right_color >> 24) & 0xFF;
    uint8_t g2 = (right_color >> 16) & 0xFF;
    uint8_t b2 = (right_color >> 8)  & 0xFF;
    uint8_t a2 = right_color  & 0xFF;

    // Linear interpolation
    uint8_t r = uint8_t(factor * r2 + (1.f - factor) * r1);
    uint8_t g = uint8_t(factor * g2 + (1.f - factor) * g1);
    uint8_t b = uint8_t(factor * b2 + (1.f - factor) * b1);
    uint8_t a = uint8_t(factor * a2 + (1.f - factor) * a1);

    // Repack
    uint32_t color =
        (uint32_t(r) << 24) |
        (uint32_t(g) << 16) |
        (uint32_t(b) << 8)  |
        uint32_t(a);
    
    return color;
}

__device__
void drawPoint(
	const CRenderTarget& target,
    const CRenderingSettings settings,
	vec3 position,
    uint32_t color,
    uint8_t lod = 0
){
	vec4 projected = target.proj * target.view * vec4(position, 1.0f);
    float depth = projected.w;
    if(depth <= 0.0f) return;

    uint64_t udepth   = __float_as_uint(depth);
    uint64_t fragment  = (udepth << 32) | color;
    uint64_t lod_frag  = lod;

    // Project at finest resolution, then scale down per level
    float ndc_x = projected.x / depth;  // [-1, 1]
    float ndc_y = projected.y / depth;

    uint32_t loop_end = settings.use_multiscale ? CRenderingSettings::NB_PYRAMID_LEVELS : 1;
    #pragma unroll
    for(uint32_t level = 0; level < loop_end; level++){
        uint64_t* colorbuffer  = target.colorbuffers[level];
        uint64_t* framebuffer  = target.framebuffers[level];

        uint32_t w = target.width >> level;
        uint32_t h = target.height >> level;

        int px = int((ndc_x * 0.5f + 0.5f) * float(w));
        int py = int((ndc_y * 0.5f + 0.5f) * float(h));

        if(px < 0 || px >= int(w)) continue;
        if(py < 0 || py >= int(h)) continue;

        int pixelID = px + py * w;

        if(fragment < colorbuffer[pixelID]){
            atomicMin(&colorbuffer[pixelID], fragment);
            atomicMin(&framebuffer[pixelID], lod_frag);
        }
    }
}

/// Voxel splats: a voxel is drawn as a camera-facing square (constant depth: a square parallel to the
/// image plane has the same view depth everywhere) instead of a single point, so that it covers its
/// voxel cell on screen whatever the distance
/// Its side is the cell of the voxel grid of its node, `scale' times: root bounding box size /
/// (GRID_SIZE_PER_DIMENSION * 2^level of the node)
struct CVoxelSplatSettings {
    /// Side of the square, in voxel cells (1: exactly the cell); <= 0: one point per voxel (as before)
    float scale = 1.0f;
    /// Longest side of a square, in pixels of the finest level (bounds the cost of a voxel right in
    /// front of the camera)
    uint32_t max_pixels = 32;
};

/// Largest side of a box
__device__ __forceinline__
float maxSide(const CAABB& aabb){
    const vec3 size = aabb.getSize();
    return fmaxf(size.x, fmaxf(size.y, size.z));
}

/// Side of a voxel cell of the node with this bounding box (the nodes are exact subdivisions of the
/// root: root size / (GRID_SIZE_PER_DIMENSION * 2^level))
__device__ __forceinline__
float voxelCellSize(const CAABB& node_aabb){
    return maxSide(node_aabb) / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION);
}

/// Node of the rendered voxel `voxel_id' (see `CGlobalVariables::renderedVoxelSegments'): the last
/// segment starting at or before it. `tiles[t]' is the segment holding voxel t * RENDERED_VOXELS_TILE_SIZE,
/// so it is searched between the segments of its tile and of the next one (usually a few)
__device__ __forceinline__
CIdAABB findRenderedVoxelNode(
    uint32_t voxel_id,
    const CVoxelSegment* segments, uint32_t nb_segments,
    const uint32_t* tiles, uint32_t nb_tiles
){
    const uint32_t tile = voxel_id / RENDERED_VOXELS_TILE_SIZE;
    uint32_t lo = min(tiles[tile], nb_segments - 1);
    uint32_t hi = (tile + 1 < nb_tiles) ? min(tiles[tile + 1], nb_segments - 1) : nb_segments - 1;
    while(lo < hi){
        const uint32_t mid = (lo + hi + 1) / 2;
        if(segments[mid].first <= voxel_id){ lo = mid; } else { hi = mid - 1; }
    }
    return segments[lo].id;
}



// ======================================================================================================
// Color modes (`CColorMode'): the colors, the voxel debug colors, one color per node, one per level,
// one per dropped file for the overview points
// ======================================================================================================

/// Opaque color from 8-bit channels, in the layout of the point colors (red in the low byte)
__device__ __forceinline__
uint32_t packColorRGB(uint32_t r, uint32_t g, uint32_t b){
    return 0xFF000000u | ((b & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (r & 0xFFu);
}

/// Points that belong to no node of the octree yet (overview, loaded / pending batches) in the per node
/// and per level modes
__device__ constexpr uint32_t COLOR_MODE_NO_NODE_COLOR = 0xFF808080u;   // grey

/// Level of a node from its box: every node is an exact subdivision of the root (side = root side /
/// 2^level). `COctreeNode::level' is not used: the nodes keep it when the root grows (bottom-up),
/// and the nodes drawn from the host buffers only have their id
__device__ __forceinline__
uint32_t nodeLevelFromBox(CIdAABB node_id){
    const COctreeNode* root = globalVariables.mainOctree;
    if(!root || node_id == CINVALID_ID || root->aabb_index == CINVALID_ID){return 0;}
    const float root_side = maxSide(globalVariables.relationshipMap[root->aabb_index].aabb);
    const float side = maxSide(globalVariables.relationshipMap[node_id].aabb);
    if(!(side > 0.0f) || !(root_side >= side)){return 0;}
    return uint32_t(floorf(log2f(root_side / side) + 0.5f));
}

/// One color per level, cycling through 12 distinct hues (neighbouring levels never look alike):
/// red, green, blue, yellow, magenta, cyan, orange, purple, lime, pink, teal, brown (R, G, B)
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
    if(position.x < root.mins.x || position.y < root.mins.y || position.z < root.mins.z
        || position.x > root.maxs.x || position.y > root.maxs.y || position.z > root.maxs.z
    ){return COLOR_MODE_NO_NODE_COLOR;}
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

/// Color drawn for an element: its own color, its voxel debug color, the color of its node
/// (`node_color', from `nodeModeColor') or the color of its file if it is an overview point
/// `original' is the element's color as stored, with its overview tag (dropped here: every mode but
/// the per-file overview mode draws exactly the colors drawn before the tag existed)
__device__ __forceinline__
uint32_t modeColor(const CRenderingSettings& settings, uint32_t original, uint32_t voxel_debug, uint32_t node_color){
    switch(settings.color_mode){
        case ColorModeVoxelDebug: return voxel_debug;
        case ColorModeNode:
        case ColorModeLevel: return node_color;
        case ColorModeOverviewFile: {
            const uint32_t tag = original >> COLOR_OVERVIEW_TAG_SHIFT;
            return (tag != 0) ? overviewFileColor(tag) : ((original & COLOR_RGB_MASK) | 0xFF000000u);
        }
        default: return original & COLOR_RGB_MASK;
    }
}


/// Draw a voxel as a camera-facing square of side `cell_size * splat.scale' (world units), in every
/// pyramid level like `drawPoint'. A square smaller than a pixel covers the pixel of its centre (same
/// as `drawPoint'); `cell_size <= 0' or `splat.scale <= 0' falls back to `drawPoint'
__device__
void drawSplat(
	const CRenderTarget& target,
    const CRenderingSettings settings,
    const CVoxelSplatSettings& splat,
	vec3 position,
    uint32_t color,
    float cell_size,
    uint8_t lod = 0
){
    const float side = cell_size * splat.scale;
    if(!(side > 0.0f)){
        drawPoint(target, settings, position, color, lod);
        return;
    }

	vec4 projected = target.proj * target.view * vec4(position, 1.0f);
    float depth = projected.w;
    if(depth <= 0.0f) return;

    uint64_t udepth   = __float_as_uint(depth);
    uint64_t fragment = (udepth << 32) | color;
    uint64_t lod_frag = lod;

    float ndc_x = projected.x / depth;
    float ndc_y = projected.y / depth;
    // Half extents of the square in NDC: an offset `d' in view space along x (y) moves the projection
    // by proj[0][0] * d / depth (proj[1][1] * d / depth)
    float half_ndc_x = 0.5f * side * fabsf(target.proj[0][0]) / depth;
    float half_ndc_y = 0.5f * side * fabsf(target.proj[1][1]) / depth;
    if(!isfinite(ndc_x) || !isfinite(ndc_y) || !isfinite(half_ndc_x) || !isfinite(half_ndc_y)) return;

    const float max_half_pixels = 0.5f * float(max(splat.max_pixels, 1u));

    uint32_t loop_end = settings.use_multiscale ? CRenderingSettings::NB_PYRAMID_LEVELS : 1;
    for(uint32_t level = 0; level < loop_end; level++){
        uint64_t* colorbuffer  = target.colorbuffers[level];
        uint64_t* framebuffer  = target.framebuffers[level];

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
                const int pixelID = px + py * w;
                if(fragment < colorbuffer[pixelID]){
                    atomicMin(&colorbuffer[pixelID], fragment);
                    atomicMin(&framebuffer[pixelID], lod_frag);
                }
            }
        }
    }
}

__device__
void drawVoxel(
    const CRenderTarget& target,
    const CRenderingSettings settings,
	vec3 voxel_position,
    uint32_t voxel_color,
    vec3 voxel_size,
    uint32_t nb_points_per_axis,
    uint8_t node_level = 0
){
    // Draw the middle point
    // Usually 1 point is enough to represent a voxel from far away
    if(nb_points_per_axis % 2 == 1){
        drawPoint(target, settings, voxel_position, voxel_color);
    }
    if(nb_points_per_axis <= 1){
        return;
    }

    float step = 1. / float(nb_points_per_axis);

    // Left-Right
    for(float cy = -0.5; cy <= 0.5; cy+=step)
    for(float cz = -0.5; cz <= 0.5; cz+=step){
        vec3 position = voxel_position + vec3(-0.5, cy, cz)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
        position = voxel_position + vec3(0.5, cy, cz)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
    }
    // Top-Down
    for(float cx = -0.5+step; cx <= 0.5-step; cx+=step)
    for(float cz = -0.5; cz <= 0.5; cz+=step){
        vec3 position = voxel_position + vec3(cx, -0.5, cz)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
        position = voxel_position + vec3(cx, 0.5, cz)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
    }
    // Front-Back
    for(float cx = -0.5+step; cx <= 0.5-step; cx+=step)
    for(float cy = -0.5+step; cy <= 0.5-step; cy+=step){
        vec3 position = voxel_position + vec3(cx, cy, -0.5)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
        position = voxel_position + vec3(cx, cy, 0.5)*voxel_size;
        drawPoint(target, settings, position, voxel_color, node_level);
    }
}


__device__
void drawAllPoints(
	const CRenderTarget& target,
    const CRenderingSettings settings,
	COctreeNode* node
){
    auto block = cg::this_thread_block();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    CPointChunk* cur_points = node->points;
    const uint32_t node_color = nodeModeColor(settings, node->aabb_index);

    while(cur_points){
        for(uint32_t i = thread_id; i < cur_points->size; i += nb_threads_per_block){
            // For dataset creation
            if(i % settings.draw_every_x_points != 0){continue;}

            const CPoint& point = cur_points->points[i];
            drawPoint(target, settings, point.position,
                modeColor(settings, point.color, point.color & COLOR_RGB_MASK, node_color)
            );
        }
        cur_points = cur_points->next;
    }
}






__device__
struct CScreenRect {
    float x0, y0, x1, y1;   // unclipped screen-space bounds (pixels)
    bool crosses_near;      // at least one corner is behind / on the near plane
};

__device__ constexpr float VISIBILITY_NEAR_EPS      = 1e-4f;

__device__
CScreenRect projectAABB(const CRenderTarget& target, const CAABB& aabb){
    const mat4 transform = target.proj * target.view;
    const float W = float(target.width);
    const float H = float(target.height);

    CScreenRect r = {INFINITY, INFINITY, -INFINITY, -INFINITY, false};

    #pragma unroll
    for(uint32_t c = 0; c < 8; c++){
        vec4 p = {
            (c & 1) ? aabb.maxs.x : aabb.mins.x,
            (c & 2) ? aabb.maxs.y : aabb.mins.y,
            (c & 4) ? aabb.maxs.z : aabb.mins.z,
            1.0f
        };
        vec4 q = transform * p;
        if(q.w <= VISIBILITY_NEAR_EPS){
            r.crosses_near = true;
            continue;
        }
        float sx = (q.x / q.w * 0.5f + 0.5f) * W;
        float sy = (q.y / q.w * 0.5f + 0.5f) * H;
        r.x0 = min(r.x0, sx);  r.x1 = max(r.x1, sx);
        r.y0 = min(r.y0, sy);  r.y1 = max(r.y1, sy);
    }
    return r;
}

__device__ __forceinline__
bool isCameraInside(const CRenderTarget& target, const CAABB& aabb){
    const vec3 cam = target.camera_pos;
    return cam.x > aabb.mins.x && cam.x < aabb.maxs.x
        && cam.y > aabb.mins.y && cam.y < aabb.maxs.y
        && cam.z > aabb.mins.z && cam.z < aabb.maxs.z;
}

/// Euclidean distance from `p' to the box (0 inside)
__device__ __forceinline__
float distanceToAABB(const vec3& p, const CAABB& aabb){
    const float dx = fmaxf(fmaxf(aabb.mins.x - p.x, p.x - aabb.maxs.x), 0.0f);
    const float dy = fmaxf(fmaxf(aabb.mins.y - p.y, p.y - aabb.maxs.y), 0.0f);
    const float dz = fmaxf(fmaxf(aabb.mins.z - p.z, p.z - aabb.maxs.z), 0.0f);
    return sqrtf(dx * dx + dy * dy + dz * dz);
}






__device__
bool isLargerThanMinSpanning(
    const CRenderTarget& target,
	CRenderingSettings settings,
    const CAABB& aabb
){

    if(isCameraInside(target, aabb)){return true;}

    CScreenRect r = projectAABB(target, aabb);
    if(r.crosses_near){return true;}   // right in front of the camera: always large

    float dx = r.x1 - r.x0;
    float dy = r.y1 - r.y0;
    float threshold = 2. * settings.min_pixel_span;
    return dx > threshold || dy > threshold;
}




















/// Longest chain of refined ancestors `isLargeForRendering' walks (far deeper than any octree here;
/// only guards against a corrupted hierarchy, in which case the node is not refined)
__device__ constexpr uint32_t MAX_REFINEMENT_CHAIN = 64;

/// True if the voxels of the node are an incomplete representation (some were dropped when it was
/// stored, see `CFlagHasIncompleteVoxels') and it has children to draw instead
/// A voxel is only created where the node has a child, and its point continues into that child: the
/// children always hold all the data behind the voxels of their parent
__device__ __forceinline__
bool hasIncompleteVoxels(CIdAABB node_id){
    if(!globalVariables.getFlag(node_id, CFlagHasIncompleteVoxels)){return false;}
    const CIdAABB* children = globalVariables.relationshipMap[node_id].children;
    for(uint32_t i = 0; i < 8; i++){
        if(children[i] != CINVALID_ID){return true;}
    }
    return false;
}

/// "Large" for every cut (host lists, device resident nodes, evicted nodes): large on screen, or
/// refined because its voxels are incomplete (its children are drawn instead of its voxels)
/// To keep the cut consistent, a refined node only counts if its parent counts as large too:
/// being large on screen is monotone (a node large on screen has all its ancestors large on
/// screen), so walking up through refined ancestors until one is large on screen (or the root) is
/// enough. Otherwise the node is below the cut and must not make its children drawn on top of the
/// voxels of an ancestor.
__device__
bool isLargeForRendering(
    const CRenderTarget& target,
    CRenderingSettings settings,
    CIdAABB node_id
){
    const CGlobalVariables::Relationship& relationship = globalVariables.relationshipMap[node_id];
    if(isLargerThanMinSpanning(target, settings, relationship.aabb)){return true;}
    if(!hasIncompleteVoxels(node_id)){return false;}

    CIdAABB ancestor = relationship.parent;
    for(uint32_t i = 0; i < MAX_REFINEMENT_CHAIN && ancestor != CINVALID_ID; i++){
        const CGlobalVariables::Relationship& ancestor_relationship = globalVariables.relationshipMap[ancestor];
        if(isLargerThanMinSpanning(target, settings, ancestor_relationship.aabb)){return true;}
        if(!hasIncompleteVoxels(ancestor)){return false;}
        ancestor = ancestor_relationship.parent;
    }
    // Refined all the way up to the root (the root is drawn by none, its children are)
    return ancestor == CINVALID_ID;
}


/// The device renderers (resident nodes, last evicted batch) draw with the cut of the published host
/// rendering buffers, not with the live camera: both renderers always agree on the level drawn in
/// every region, and the cut changes for everybody at once, when new host buffers are published
/// (`kernel_publish_host_cut'). A node evicted from the device is then drawn at the same level before
/// and after it reaches the host buffers.
/// The nodes created since the last publication are not in that cut: they keep the live cut
__device__ __forceinline__
bool isInPublishedCut(CIdAABB node_id){
    return node_id < globalVariables.publishedNbNodes;
}

/// Large for the device renderers (its points are drawn, its children decide for their region)
__device__
bool isLargeForDeviceRendering(
    const CRenderTarget& target,
    CRenderingSettings settings,
    CIdAABB node_id
){
    if(isInPublishedCut(node_id)){
        return globalVariables.getFlag(node_id, CFlagIsLargePublished);
    }
    return isLargeForRendering(target, settings, node_id);
}

/// Cut for the device renderers (its voxels and points are drawn)
/// In the published cut, the children of a large node that were outside the view are neither large
/// nor cut: their region is drawn by the out-of-view fallback of their parent (its voxels)
__device__
bool isCutForDeviceRendering(
    const CRenderTarget& target,
    CRenderingSettings settings,
    CIdAABB node_id
){
    if(isInPublishedCut(node_id)){
        return globalVariables.getFlag(node_id, CFlagIsCutPublished);
    }
    if(isLargeForDeviceRendering(target, settings, node_id)){return false;}
    const CIdAABB parent = globalVariables.relationshipMap[node_id].parent;
    return parent == CINVALID_ID || isLargeForDeviceRendering(target, settings, parent);
}



/// Publish the cut of the host rendering buffers the device is about to draw (run by the host when
/// it switches to them, see `updateVisCache'): `CFlagIs*Host' still hold the cut of their visibility
/// update (the next update only starts once these buffers are published)
/// Same cut as the host lists: large = `CFlagIsLargeHost'; cut = visible, not large, and cut by a large
/// parent or the root ("minimal draw" of part 4)
extern "C" __global__
void kernel_publish_host_cut(){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    const uint32_t nb_nodes = globalVariables.totalNbNodesForVisibility;

    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        const bool is_visible = globalVariables.getFlag(node_index, CFlagIsVisibleHost);
        const bool is_large = globalVariables.getFlag(node_index, CFlagIsLargeHost);
        const bool is_root = globalVariables.relationshipMap[node_index].parent == CINVALID_ID;
        const bool is_cut = is_visible && !is_large
            && (globalVariables.getFlag(node_index, CFlagIsCutHost) || is_root);

        // Atomics: the update kernels may modify other flags of the same node meanwhile
        if(is_large){ globalVariables.setFlagSync(node_index, CFlagIsLargePublished); }
        else        { globalVariables.unsetFlagSync(node_index, CFlagIsLargePublished); }
        if(is_cut)  { globalVariables.setFlagSync(node_index, CFlagIsCutPublished); }
        else        { globalVariables.unsetFlagSync(node_index, CFlagIsCutPublished); }
        if(is_visible){ globalVariables.setFlagSync(node_index, CFlagIsVisiblePublished); }
        else          { globalVariables.unsetFlagSync(node_index, CFlagIsVisiblePublished); }
    }

    // Read by the next kernels only (kernel boundaries order the flag writes above before them)
    if(thread_id == 0){
        globalVariables.publishedNbNodes = nb_nodes;
    }
}



/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_render_bounding_boxes(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    uint32_t nb_nodes = globalVariables.curNbNodes;
    uint32_t depth = globalVariables.octreeDepth;

    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        COctreeNode* node = globalVariables.packedNodes[node_index];

        const CAABB& aabb = globalVariables.relationshipMap[node->aabb_index].aabb;
        if(settings.debug_lod_to_render != -1){
            if(settings.debug_lod_to_render != node->level
                || !globalVariables.isInUpdatesCache(node->aabb_index)
            ){return;}
        }

        float factor = float(node->level) / float(max(depth, 1));
        factor = clamp(factor, 0.0f, 1.0f);
        uint32_t min_level_color = 0xff00ff00; // green
        uint32_t max_level_color = 0xff0000ff; // red

        uint32_t color = linearGradient(factor, min_level_color, max_level_color);
        
        drawBoundingBox(target, aabb, color);
    }

    // TODO: to remove
    // Render visible nodes bounding volumes
    for(uint32_t node_index = thread_id; node_index < globalVariables.totalNbNodes; node_index += nb_threads){
        if(globalVariables.getFlag(node_index, CFlagWasVisibleHost)
            || globalVariables.getFlag(node_index, CFlagIsVisibleHost)
        ){
            const CAABB& aabb = globalVariables.relationshipMap[node_index].aabb;
            uint32_t color = globalVariables.getFlag(node_index, CFlagWasVisibleHost)
                ? 0xffff0000 // blue
                : 0xffffffff // white
            ;
            drawBoundingBox(target, aabb, color);
        }
    }
}





/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_visibility_pass(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    for(uint32_t node_index = thread_id; node_index < globalVariables.curNbNodes; node_index += nb_threads){
        COctreeNode* node = globalVariables.packedNodes[node_index];

        if(settings.debug_lod_to_render != -1){
            continue;
        }

        if(isLargeForDeviceRendering(target, settings, node->aabb_index)){
            node->flags |= (0x01 << CFlagIsLarge);
            // // TODO: to remove
            // __nv_atomic_add(&globalVariables.curNbVisNode, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }
}



/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_replace_unloaded_nodes(
	CRenderTarget target,
    CRenderingSettings settings
){
    if(settings.debug_lod_to_render != -1){return;}
	auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    // // TODO: to remove
    // if(block_id == 0 && thread_id == 0){
    //     printf("nb large nodes = %d\n", globalVariables.curNbVisNode);
    //     globalVariables.curNbVisNode = 0;
    // }

    uint32_t nb_nodes = globalVariables.curNbNodes;
    uint32_t depth = globalVariables.octreeDepth;

    // Assign each node to one thread block
    for(uint32_t node_index = block_id; node_index < nb_nodes; node_index += nb_blocks){
        COctreeNode* node = globalVariables.packedNodes[node_index];

        CVoxelChunk* cur_voxels = node->voxels;
        const CAABB& aabb = globalVariables.relationshipMap[node->aabb_index].aabb;
        vec3 voxel_size = (aabb.maxs - aabb.mins) / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION);

        uint32_t depth = globalVariables.octreeDepth;
        float color_factor = float(node->level) / float(max(depth, 1));
        color_factor = clamp(color_factor, 0.0f, 1.0f);
        uint32_t min_level_color = 0xffffff00; // cyan
        uint32_t max_level_color = 0xff00ffff; // yellow
        uint32_t color = linearGradient(color_factor, min_level_color, max_level_color);   

        while(cur_voxels){
            for(uint32_t i = thread_id; i < cur_voxels->size; i += nb_threads_per_block){
                const CVoxel& voxel = cur_voxels->voxels[i];
                const vec3 voxel_position = voxel.getPosition(aabb);

                // Check if a subchild containing the voxel is already drawn
                CNodePosition index = voxel.getOctant();
                CIdAABB child_id = globalVariables.relationshipMap[node->aabb_index].children[index];
                COctreeNode* child = node->children[index];
                bool can_render = true;

                while(child_id != CINVALID_ID){
                    // if(globalVariables.isInVisibilityCache(child_id)){
                    //     can_render = false;
                    //     break;
                    // }


                    index = globalVariables.relationshipMap[child_id].aabb.getNextChildIndex(voxel_position);
                    child_id = globalVariables.relationshipMap[child_id].children[index];

                    if(child){
                        bool child_has_enough_points = child->flags & (0x01 << CFlagHasEnoughPoints);
                        bool child_has_enough_voxels = child->flags & (0x01 << CFlagHasEnoughVoxels);
                        if(child_has_enough_points && child_has_enough_voxels){
                            can_render = false;
                            break;
                        }
                        child = child->children[index];
                    }

                }
                if(!can_render){continue;}

                uint32_t voxel_color = modeColor(settings, voxel.color, color, nodeModeColor(settings, node->aabb_index));
                uint32_t nb_points_per_axis = min(8, depth + 1 - node->level);

                drawPoint(target, settings, voxel_position, voxel_color, node->level);
            }
            
            cur_voxels = cur_voxels->next;
        }
    }
}







/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_draw_visibility_cache(
	CRenderTarget target,
    CRenderingSettings settings,
    float voxel_splat_scale,
    uint32_t voxel_splat_max_pixels
){
    const CVoxelSplatSettings splat = {voxel_splat_scale, voxel_splat_max_pixels};
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    if(settings.debug_lod_to_render != -1){return;}

    // Select active buffer
    CPoint* rendered_points = globalVariables.isUsingSecondRenderingBuffer
        ? globalVariables.renderedPoints2 : globalVariables.renderedPoints;
    uint32_t nb_points = globalVariables.isUsingSecondRenderingBuffer
        ? globalVariables.nbRenderedPoints2 : globalVariables.nbRenderedPoints;
    const bool is_second = globalVariables.isUsingSecondRenderingBuffer;
    const CVoxel* rendered_voxels = is_second ? globalVariables.renderedVoxels2 : globalVariables.renderedVoxels;
    uint32_t nb_voxels = is_second ? globalVariables.nbRenderedVoxels2 : globalVariables.nbRenderedVoxels;
    const CVoxelSegment* segments = is_second ? globalVariables.renderedVoxelSegments2 : globalVariables.renderedVoxelSegments;
    const uint32_t nb_segments = min(
        is_second ? globalVariables.nbRenderedVoxelSegments2 : globalVariables.nbRenderedVoxelSegments,
        globalVariables.maxNbRenderedVoxelSegments
    );
    const uint32_t* tiles = is_second ? globalVariables.renderedVoxelTiles2 : globalVariables.renderedVoxelTiles;
    if(nb_segments == 0){ nb_voxels = 0; }
    const uint32_t nb_tiles = (nb_voxels + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE;

    // Node of the points: only for the per node / per level colors (same layout as the voxels)
    const bool needs_point_nodes = settings.color_mode == ColorModeNode || settings.color_mode == ColorModeLevel;
    const CVoxelSegment* point_segments = is_second ? globalVariables.renderedPointSegments2 : globalVariables.renderedPointSegments;
    const uint32_t nb_point_segments = min(
        is_second ? globalVariables.nbRenderedPointSegments2 : globalVariables.nbRenderedPointSegments,
        globalVariables.maxNbRenderedPointSegments
    );
    const uint32_t* point_tiles = is_second ? globalVariables.renderedPointTiles2 : globalVariables.renderedPointTiles;
    const uint32_t nb_point_tiles = (nb_points + RENDERED_VOXELS_TILE_SIZE - 1) / RENDERED_VOXELS_TILE_SIZE;

    // Render points
    for(uint32_t point_id = thread_id; point_id < nb_points; point_id += nb_threads){
        // For dataset creation
        if(point_id % settings.draw_every_x_points != 0){continue;}

        const CPoint& point = rendered_points[point_id];
        uint32_t node_color = 0;
        if(needs_point_nodes){
            const CIdAABB node_id = (nb_point_segments == 0) ? CINVALID_ID
                : findRenderedVoxelNode(point_id, point_segments, nb_point_segments, point_tiles, nb_point_tiles);
            node_color = nodeModeColor(settings, node_id);
        }
        drawPoint(target, settings, point.position, modeColor(settings, point.color, 0xff00ffff, node_color));
    }

    // Render voxels: their node (segments) gives their position and their size
    for(uint32_t voxel_id = thread_id; voxel_id < nb_voxels; voxel_id += nb_threads){
        // For dataset creation
        if(voxel_id % settings.draw_every_x_points != 0){continue;}

        const CVoxel voxel = rendered_voxels[voxel_id];
        const CIdAABB node_id = findRenderedVoxelNode(voxel_id, segments, nb_segments, tiles, nb_tiles);
        const CAABB& node_aabb = globalVariables.relationshipMap[node_id].aabb;

        const float cell_size = voxelCellSize(node_aabb);
        drawSplat(target, settings, splat, voxel.getPosition(node_aabb),
            modeColor(settings, voxel.color & COLOR_RGB_MASK, 0xffff00ff, nodeModeColor(settings, node_id)), cell_size
        );
    }
}






/// Draw the batches already on the device but not inserted in the octree yet ("pending" batches):
/// the slots of `batchesToAddPoints' whose state is `BatchToHandle' (sent, waiting for the next
/// update) or `BatchInUse' (the update in progress inserts them). A batch is drawn from the moment
/// its points are on the device: the loader writes its points, then its state (same stream), so a
/// slot reads `BatchToHandle' only once its points are complete. It stops being drawn when the
/// update that inserted it ends (`kernel_reset_batches' sets `BatchHandled'): from then on the
/// octree draws the same points (and the eviction hand-over for the nodes evicted by that update).
/// While the update runs, some points are drawn twice, at the same place with the same color.
/// A slot is only written again once the host has seen it handled (`fetchFromDevice'), after this
/// kernel's previous launches
/// At most about `max_points' points are drawn (evenly strided over every pending batch); 0: all
/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_draw_pending_batches(
	CRenderTarget target,
    CRenderingSettings settings,
    uint32_t max_points
){
    if(settings.debug_lod_to_render != -1){return;}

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

    for(uint32_t batch = 0; batch < nb_batches; batch++){
        const uint32_t state = globalVariables.batchesAddedMask[batch];
        if(state != BatchToHandle && state != BatchInUse){continue;}
        const CPoint* points = globalVariables.batchesToAddPoints[batch];
        const uint32_t nb_points = min(globalVariables.batchesToAddCounts[batch], max_batch_size);
        if(!points){continue;}

        for(uint64_t i = uint64_t(thread_id) * stride; i < nb_points; i += step){
            // For dataset creation
            if(i % settings.draw_every_x_points != 0){continue;}

            const CPoint point = points[i];
            // Points outside of the octree root are moved to the origin by the update: not data
            if(point.position == vec3(0.0f, 0.0f, 0.0f)){continue;}
            drawPoint(target, settings, point.position,
                modeColor(settings, point.color, 0xff00ff00u, pointNodeModeColor(settings, point.position))
            );
        }
    }
}



/// Draw the preview of the loaded batches waiting on the host ("stage 1", see
/// `LoaderGpuVersion::updatePreview'): region r of `points' holds `counts.counts[r]' points of one
/// batch (0: not drawn). Same layout as `LoaderPreviewCounts' on the host
/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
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
    if(settings.debug_lod_to_render != -1){return;}

	auto grid = cg::this_grid();
    const uint64_t thread_id = grid.thread_rank();
    const uint64_t nb_threads = grid.num_threads();

    nb_regions = min(nb_regions, PREVIEW_MAX_REGIONS);
    const uint64_t nb_slots = uint64_t(nb_regions) * points_per_region;
    for(uint64_t i = thread_id; i < nb_slots; i += nb_threads){
        const uint32_t region = uint32_t(i / points_per_region);
        const uint32_t j = uint32_t(i - uint64_t(region) * points_per_region);
        if(j >= counts.counts[region]){continue;}
        // For dataset creation
        if(j % settings.draw_every_x_points != 0){continue;}

        const CPoint point = points[i];
        drawPoint(target, settings, point.position,
            modeColor(settings, point.color, 0xff0080ffu, pointNodeModeColor(settings, point.position))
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
/// with a debug LOD or for dataset creation
/// One thread per triangle (clipping and setup); a triangle covering more than
/// OVERVIEW_MESH_LOCAL_MAX_PIXELS pixel candidates is rasterized by the whole warp instead (close to
/// the camera a triangle covers up to the whole screen: a single thread would hold the warp back)
/// Needs whole warps: run on blocks of a multiple of 32 threads ("NB SMs" blocks of size 256)
__device__ constexpr uint32_t OVERVIEW_MESH_LOCAL_MAX_PIXELS = 64;
__device__ constexpr uint32_t OVERVIEW_MESH_DEBUG_COLOR = 0xff8080ffu;   // voxel debug mode: salmon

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
    if(settings.debug_lod_to_render != -1 || settings.use_multiscale || settings.draw_every_x_points != 1){return;}

    constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t nb_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;

    const mat4 view_proj = target.proj * target.view;
    const float depth_scale = 1.0f + fmaxf(depth_bias, 0.0f);
    uint64_t* colorbuffer = target.colorbuffers[0];
    uint64_t* framebuffer = target.framebuffers[0];
    auto write = [&](uint32_t pixel, uint64_t fragment){
        // As `drawPoint' (LOD 0)
        if(fragment < colorbuffer[pixel]){
            const uint64_t lod_frag = 0;
            atomicMin(&colorbuffer[pixel], fragment);
            atomicMin(&framebuffer[pixel], lod_frag);
        }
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
                    const uint32_t color = modeColor(settings, v.color, OVERVIEW_MESH_DEBUG_COLOR, no_node_color);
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
                        const uint32_t color = modeColor(settings, corners[i]->color, OVERVIEW_MESH_DEBUG_COLOR, no_node_color);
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



/// Draw the evicted nodes the published host rendering buffers don't show yet (closes the gap between
/// the deletion of an evicted node on the device and its arrival in the host rendering buffers):
///  - the last eviction pass straight from the exchange buffers (overwritten by the next pass),
///  - the older passes from their retained copies (`retainedEvictedNodes', written by
///    `kernel_prepare_store_part_1_filling_buffers'), until their generation is covered.
/// Same cut as the resident nodes (see `isLargeForDeviceRendering'): large node -> its points;
/// cut node -> its voxels and points
__device__
void drawEvictedNode(
	const CRenderTarget& target,
    CRenderingSettings settings,
    const CVoxelSplatSettings& splat,
    CIdAABB node_id,
    const CPackedPoint* points, uint32_t nb_points,
    const CVoxel* voxels, uint32_t nb_voxels
){
    auto block = cg::this_thread_block();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    const bool is_large = isLargeForDeviceRendering(target, settings, node_id);
    const bool is_cut = !is_large && isCutForDeviceRendering(target, settings, node_id);
    if(!is_large && !is_cut){return;}

    // The points and the voxels are both relative to the box of the node
    const CAABB& aabb = globalVariables.relationshipMap[node_id].aabb;
    const uint32_t node_color = nodeModeColor(settings, node_id);
    for(uint32_t i = thread_id; i < nb_points; i += nb_threads_per_block){
        // For dataset creation
        if(i % settings.draw_every_x_points != 0){continue;}
        const CPackedPoint point = points[i];
        drawPoint(target, settings, point.getPosition(aabb),
            modeColor(settings, point.color, point.color & COLOR_RGB_MASK, node_color)
        );
    }

    if(is_cut){
        const float cell_size = voxelCellSize(aabb);
        for(uint32_t i = thread_id; i < nb_voxels; i += nb_threads_per_block){
            // For dataset creation
            if(i % settings.draw_every_x_points != 0){continue;}
            const CVoxel voxel = voxels[i];
            drawSplat(target, settings, splat, voxel.getPosition(aabb),
                modeColor(settings, voxel.color & COLOR_RGB_MASK, 0xffff00ff, node_color), cell_size
            );
        }
    }
}

/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_draw_evicted_nodes(
	CRenderTarget target,
    CRenderingSettings settings,
    float voxel_splat_scale,
    uint32_t voxel_splat_max_pixels
){
    const CVoxelSplatSettings splat = {voxel_splat_scale, voxel_splat_max_pixels};
    if(settings.debug_lod_to_render != -1){return;}

    const uint32_t covered = globalVariables.coveredEvictionGeneration;
    const uint32_t last_generation = globalVariables.evictionGeneration;
    if(!(last_generation > covered)){return;}

	auto grid = cg::this_grid();
    uint32_t nb_blocks = grid.num_blocks();
    uint32_t block_id = grid.block_rank();

    // Last pass: from the exchange buffers. One slot per thread block (uniform conditions in a block)
    const uint32_t nb_slots = min(globalVariables.nbEvictedNodes, globalVariables.maxNbNodesExchanged);
    for(uint32_t slot = block_id; slot < nb_slots; slot += nb_blocks){
        const CIdAABB node_id = globalVariables.evictedNodesIds[slot];
        if(node_id == CINVALID_ID){continue;}
        drawEvictedNode(target, settings, splat, node_id,
            globalVariables.exchangedPoints[slot], globalVariables.evictedNodesNbPoints[slot],
            globalVariables.exchangedVoxels[slot], globalVariables.evictedNodesNbVoxels[slot]
        );
    }

    // Older passes not covered yet: from their retained copies (the last pass is drawn above)
    const uint32_t nb_entries = min(globalVariables.nbRetainedEvictedNodes, globalVariables.maxNbRetainedEvictedNodes);
    for(uint32_t entry_index = block_id; entry_index < nb_entries; entry_index += nb_blocks){
        const CEvictedRetainEntry entry = globalVariables.retainedEvictedNodes[entry_index];
        if(entry.id == CINVALID_ID){continue;}
        if(entry.generation <= covered || entry.generation >= last_generation){continue;}
        drawEvictedNode(target, settings, splat, entry.id,
            globalVariables.retainedEvictedPoints + entry.points_offset, entry.nb_points,
            globalVariables.retainedEvictedVoxels + entry.voxels_offset, entry.nb_voxels
        );
    }
}



/// Out-of-view fallback ("Vox") for a resident node: draws its resident voxels lying in the octants
/// of `child_mask' (bit i: octant of `children[i]'). Same colors / LOD as `drawAllVoxels'
__device__
void drawVoxelsInOctants(
	const CRenderTarget& target,
	CRenderingSettings settings,
    const CVoxelSplatSettings& splat,
    COctreeNode* node,
    uint32_t child_mask
){
    auto block = cg::this_thread_block();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    const CAABB& aabb = globalVariables.relationshipMap[node->aabb_index].aabb;
    const float cell_size = voxelCellSize(aabb);
    CVoxelChunk* cur_voxels = node->voxels;

    uint32_t depth = globalVariables.octreeDepth;
    float color_factor = float(node->level) / float(max(depth, 1));
    color_factor = clamp(color_factor, 0.0f, 1.0f);
    uint32_t min_level_color = 0xffffff00; // cyan
    uint32_t max_level_color = 0xff00ffff; // yellow
    uint32_t color = linearGradient(color_factor, min_level_color, max_level_color);
    const uint32_t node_color = nodeModeColor(settings, node->aabb_index);

    while(cur_voxels){
        for(uint32_t i = thread_id; i < cur_voxels->size; i += nb_threads_per_block){
            // For dataset creation
            if(i % settings.draw_every_x_points != 0){continue;}

            const CVoxel voxel = cur_voxels->voxels[i];
            const uint32_t octant = uint32_t(voxel.getOctant());
            if(!(child_mask & (1u << octant))){continue;}

            uint32_t voxel_color = modeColor(settings, voxel.color & COLOR_RGB_MASK, color, node_color);
            drawSplat(target, settings, splat, voxel.getPosition(aabb), voxel_color, cell_size, node->level + 1);
        }
        cur_voxels = cur_voxels->next;
    }
}

/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_draw_octree_large(
	CRenderTarget target,
    CRenderingSettings settings,
    float voxel_splat_scale,
    uint32_t voxel_splat_max_pixels
){
    const CVoxelSplatSettings splat = {voxel_splat_scale, voxel_splat_max_pixels};
    if(settings.debug_lod_to_render != -1){return;}
	auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    uint32_t nb_nodes = globalVariables.curNbNodes;
    uint32_t depth = globalVariables.octreeDepth;

    // Assign each node to one thread block
    for(uint32_t node_index = block_id; node_index < nb_nodes; node_index += nb_blocks){
        COctreeNode* node = globalVariables.packedNodes[node_index];

        if(!(node->flags & (0x01 << CFlagIsLarge))){continue;}

        drawAllPoints(target, settings, node);

        // Out-of-view fallback ("Vox"), device side: the resident voxels of a large node of the
        // published cut in the octants of its children that were outside the view (they are neither
        // large nor cut in the published cut, resident or not: nothing else draws their region).
        // The host buffers draw the on-disk voxels of these octants (see part 3).
        // Children created since the publication are not decided by it (live cut): not replaced.
        // Uniform in the block (one node per block)
        const CIdAABB node_id = node->aabb_index;
        if(isInPublishedCut(node_id) && globalVariables.getFlag(node_id, CFlagIsVisiblePublished)){
            const CIdAABB* rel_children = globalVariables.relationshipMap[node_id].children;
            uint32_t vox_mask = 0;
            for(uint32_t i = 0; i < 8; i++){
                const CIdAABB child_id = rel_children[i];
                if(child_id == CINVALID_ID || !isInPublishedCut(child_id)){continue;}
                if(globalVariables.getFlag(child_id, CFlagIsVisiblePublished)){continue;}
                vox_mask |= (1u << i);
            }
            if(vox_mask != 0){
                drawVoxelsInOctants(target, settings, splat, node, vox_mask);
            }
        }

        // Update flags
        if(thread_id == 0){
            for(uint32_t i=0; i<8; i++){
                COctreeNode* child = node->children[i];
                if(!child){continue;}
                if(child->flags & (0x01 << CFlagIsLarge)){continue;}
                // Published cut: a child outside the view is not cut (drawn by the out-of-view fallback above)
                if(isInPublishedCut(child->aabb_index)
                    && !globalVariables.getFlag(child->aabb_index, CFlagIsCutPublished)
                ){continue;}
                child->flags |= (0x01 << CFlagIsCut);
                // // TODO: to remove
                // if(child->voxels_counter > 0){
                //     __nv_atomic_add(&globalVariables.curNbVisNode, child->voxels_counter, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                // }
            }
        }
    }
}




__device__
void drawAllVoxels(
	const CRenderTarget& target,
	CRenderingSettings settings,
    const CVoxelSplatSettings& splat,
    COctreeNode* node
){
    auto block = cg::this_thread_block();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    CVoxelChunk* cur_voxels = node->voxels;
    const CAABB& aabb = globalVariables.relationshipMap[node->aabb_index].aabb;
    const float cell_size = voxelCellSize(aabb);

    uint32_t depth = globalVariables.octreeDepth;
    float color_factor = float(node->level) / float(max(depth, 1));
    color_factor = clamp(color_factor, 0.0f, 1.0f);
    uint32_t min_level_color = 0xffffff00; // cyan
    uint32_t max_level_color = 0xff00ffff; // yellow
    uint32_t color = linearGradient(color_factor, min_level_color, max_level_color);   
    const uint32_t node_color = nodeModeColor(settings, node->aabb_index);

    while(cur_voxels){
        for(uint32_t i = thread_id; i < cur_voxels->size; i += nb_threads_per_block){
            // For dataset creation
            if(i % settings.draw_every_x_points != 0){continue;}

            const CVoxel voxel = cur_voxels->voxels[i];
            uint32_t voxel_color = modeColor(settings, voxel.color & COLOR_RGB_MASK, color, node_color);
            drawSplat(target, settings, splat, voxel.getPosition(aabb), voxel_color, cell_size,
                node->level + 1
            );
        }
        
        cur_voxels = cur_voxels->next;
    }
}






/// Run on "NB SMs" blocks of size min("Max threads per SM", "Max block dim")
extern "C" __global__
void kernel_draw_octree_small(
	CRenderTarget target,
    CRenderingSettings settings,
    float voxel_splat_scale,
    uint32_t voxel_splat_max_pixels
){
    const CVoxelSplatSettings splat = {voxel_splat_scale, voxel_splat_max_pixels};
	auto grid = cg::this_grid();
    auto block = cg::this_thread_block();
    uint32_t nb_blocks = grid.num_blocks();

    uint32_t block_id = grid.block_rank();
    uint32_t thread_id = block.thread_rank();
    uint32_t nb_threads_per_block = block.num_threads();

    // // TODO: to remove
    // if(block_id == 0 && thread_id == 0){
    //     printf("nb rendered voxels = %d\n", globalVariables.curNbVisNode);
    //     globalVariables.curNbVisNode = 0;
    // }

    uint32_t nb_nodes = globalVariables.curNbNodes;

    // Assign each node to one thread block
    for(uint32_t node_index = block_id; node_index < nb_nodes; node_index += nb_blocks){
        COctreeNode* node = globalVariables.packedNodes[node_index];

        if(settings.debug_lod_to_render != -1){
            if(node->level <= settings.debug_lod_to_render){
                drawAllVoxels(target, settings, splat, node);
                drawAllPoints(target, settings, node);
            }
        } else {
            bool is_minimal_draw = (node->level == 0) && !(node->flags & (0x01 << CFlagIsLarge));
            if((node->flags & (0x01 << CFlagIsCut)) || is_minimal_draw){
                drawAllVoxels(target, settings, splat, node);
                drawAllPoints(target, settings, node);
            }
        }

        __syncthreads();
        if(thread_id == 0){
            __nv_atomic_and(&node->flags, ~(1u << CFlagIsLarge), __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            __nv_atomic_and(&node->flags, ~(1u << CFlagIsCut), __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }
}




















__device__
float getEdlShadingFactor(uint64_t* colorbuffer, int width, int height, float depth, int x, int y, int distance){
	auto getNeighborDepth = [&](int x, int y) -> float{

		if(x < 0 || x >= width) return INFINITY;
		if(y < 0 || y >= height) return INFINITY;

		int pixelID = x + width * y;
		uint64_t pixel = colorbuffer[pixelID];

		float d = __uint_as_float(pixel >> 32);

		return d;
	};

	float sum = 0.0f;
	int numSamples = 8;
	for(int i = 0; i < numSamples; i++){
		float u = 2.0f * 3.1415f * float(i) / float(numSamples);
		float dx = float(distance) * cos(u);
		float dy = float(distance) * sin(u);
		
		sum += max(log2f(depth) - log2f(getNeighborDepth(x + dx, y + dy)), 0.0f);
	}

	// float response = sum / 4.0f;
	float response = sum / float(numSamples);
	float edlStrength = 0.9f;
	float shade = exp(-response * 300.0f * edlStrength);
	shade = clamp(shade, 0.3f, 1.0f);

	shade = shade * 0.8f + 0.2f;

	return shade;
}



extern "C" __global__
void kernel_resolve_colorbuffer_to_screenshot(
	CRenderTarget source,
	uint32_t* screenshot,
	bool enableEDL,
	int windowWidth,
	int windowHeight,
	uint32_t backgroundColor
) {
	auto grid = cg::this_grid();
	auto block = cg::this_thread_block();

	int x = grid.thread_index().x;
	int y = grid.thread_index().y;
	int pixelID = x + source.width * y;

	if(x >= source.width) return;
	if(y >= source.height) return;

	uint64_t pixel = source.colorbuffers[0][pixelID];
	float depth = __uint_as_float(pixel >> 32);
	uint32_t color = pixel & 0xffffffff;

	float edl = 1.0f;
	float ssao = 1.0f;

	if(enableEDL){
		int supersamplingFactor = source.width / windowWidth;
		edl = getEdlShadingFactor(source.colorbuffers[0], source.width, source.height, depth, x, y, supersamplingFactor);
	}

	if(isinf(depth)) color = backgroundColor;

	float shade = edl * ssao;
	uint8_t* rgba = (uint8_t*)&color;
	rgba[0] = shade * float(rgba[0]);
	rgba[1] = shade * float(rgba[1]);
	rgba[2] = shade * float(rgba[2]);
	rgba[3] = 255;

	// surf2Dwrite(color, gl_desktop, x * 4, y);
	screenshot[pixelID] = color;	
}


/// WARN: Should match resolve.cu
#define DEPTH_ENC_NEAR 0.1f
#define DEPTH_ENC_FAR  1000.0f
__device__ __forceinline__
uint8_t encodeDepthLog8(float depth){
    // Holes: +inf (cleared), and defensively NaN / non-positive
    if(!(depth > 0.0f) || isinf(depth)) return 0;

    const float log_near = logf(DEPTH_ENC_NEAR);
    const float log_far  = logf(DEPTH_ENC_FAR);

    float t = (logf(depth) - log_near) / (log_far - log_near);
    t = fminf(fmaxf(t, 0.0f), 1.0f);

    return uint8_t(1.0f + rintf(t * 254.0f));   // never 0 for a valid pixel
}



extern "C" __global__
void kernel_unpack_resolved_pyramid_to_tensor(
    uint32_t* resolved_level0,
    uint32_t* resolved_level1,
    uint32_t* resolved_level2,
    uint32_t* resolved_level3,
    uint64_t* colorbuffer,           // depth in the high 32 bits
    float*    out_tensor,
    uint32_t  base_width,
    uint32_t  base_height,
    uint32_t  nb_levels,
    uint32_t  nb_channels,           // == NeuralNet::config.level_channels()
    uint32_t  flip_y,                // 1 = match stbi_flip_vertically_on_write(1)
    uint64_t* level_cb_offsets,
    uint64_t* level_tensor_offsets
){
    uint64_t thread_id     = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_threads = uint64_t(blockDim.x) * gridDim.x;

    uint32_t* resolved[4] = { resolved_level0, resolved_level1, resolved_level2, resolved_level3 };

    for(uint32_t level = 0; level < nb_levels; level++){
        uint32_t w = base_width  >> level;
        uint32_t h = base_height >> level;
        uint64_t pixels     = uint64_t(w) * h;
        uint64_t tensor_off = level_tensor_offsets[level];
        uint64_t cb_off     = level_cb_offsets[level];

        for(uint64_t i = thread_id; i < pixels; i += total_threads){
            uint32_t x = uint32_t(i % w);
            uint32_t y = uint32_t(i / w);
            uint64_t src = uint64_t(flip_y ? (h - 1 - y) : y) * w + x;

            uint32_t rgba = resolved[level][src];
            out_tensor[tensor_off + 0 * pixels + i] = float( rgba        & 0xff) / 255.0f;
            out_tensor[tensor_off + 1 * pixels + i] = float((rgba >>  8) & 0xff) / 255.0f;
            out_tensor[tensor_off + 2 * pixels + i] = float((rgba >> 16) & 0xff) / 255.0f;

            if(nb_channels > 3){
                uint64_t px  = colorbuffer[cb_off + src];
                float depth  = __uint_as_float(uint32_t(px >> 32));
                out_tensor[tensor_off + 3 * pixels + i] = float(encodeDepthLog8(depth)) / 255.0f;
            }
        }
    }
}

extern "C" __global__
void kernel_pack_tensor_to_colorbuffer(
    float*    tensor,
    uint64_t* colorbuffer,
    uint32_t  width,
    uint32_t  height,
    uint32_t  flip_y
){
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t numPixels = uint64_t(width) * height;
    if(i >= numPixels) return;

    uint8_t r = uint8_t(__saturatef(tensor[0 * numPixels + i]) * 255.0f);
    uint8_t g = uint8_t(__saturatef(tensor[1 * numPixels + i]) * 255.0f);
    uint8_t b = uint8_t(__saturatef(tensor[2 * numPixels + i]) * 255.0f);
    uint32_t color = uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (0xffu << 24);

    uint32_t x = uint32_t(i % width);
    uint32_t y = uint32_t(i / width);
    uint64_t dst = uint64_t(flip_y ? (height - 1 - y) : y) * width + x;

    colorbuffer[dst] = (uint64_t(__float_as_uint(1.0f)) << 32) | uint64_t(color);
}



















__device__
struct CPlane {
    vec3 normal;
    float constant;

    CPlane(){}
    CPlane(float x, float y, float z, float w){
        float normal_length = length(vec3{x, y, z});
        normal = vec3{x, y, z} / normal_length;
        constant = w / normal_length;
    }
};

__device__
struct CFrustum {
    CPlane planes[6] = {};

    CFrustum(const mat4& view_proj){
        const mat4& transpose = view_proj;
        float m_00 = transpose[0][0];
        float m_01 = transpose[0][1];
        float m_02 = transpose[0][2];
        float m_03 = transpose[0][3];
        float m_10 = transpose[1][0];
        float m_11 = transpose[1][1];
        float m_12 = transpose[1][2];
        float m_13 = transpose[1][3];
        float m_20 = transpose[2][0];
        float m_21 = transpose[2][1];
        float m_22 = transpose[2][2];
        float m_23 = transpose[2][3];
        float m_30 = transpose[3][0];
        float m_31 = transpose[3][1];
        float m_32 = transpose[3][2];
        float m_33 = transpose[3][3];

        planes[0] = CPlane(m_03 - m_00, m_13 - m_10, m_23 - m_20, m_33 - m_30);
        planes[1] = CPlane(m_03 + m_00, m_13 + m_10, m_23 + m_20, m_33 + m_30);
        planes[2] = CPlane(m_03 + m_01, m_13 + m_11, m_23 + m_21, m_33 + m_31);
        planes[3] = CPlane(m_03 - m_01, m_13 - m_11, m_23 - m_21, m_33 - m_31);
        planes[4] = CPlane(m_03 - m_02, m_13 - m_12, m_23 - m_22, m_33 - m_32);
        // planes[5] = CPlane(m_03 + m_02, m_13 + m_12, m_23 + m_22, m_33 + m_32);
        planes[5] = CPlane(m_02, m_12, m_22, m_32); // Near (z >= 0, Vulkan)
    }

    /// Checks if a node intersects a frustum
    bool doesIntersect(const CAABB& aabb, const vec3& camera_pos) const {
        if(camera_pos.x >= aabb.mins.x && camera_pos.x <= aabb.maxs.x &&
            camera_pos.y >= aabb.mins.y && camera_pos.y <= aabb.maxs.y &&
            camera_pos.z >= aabb.mins.z && camera_pos.z <= aabb.maxs.z){
            return true;
        }

        for(uint32_t i = 0; i < 6; i++){
            vec3 vector = {
                planes[i].normal.x > 0.0 ? aabb.maxs.x : aabb.mins.x,
                planes[i].normal.y > 0.0 ? aabb.maxs.y : aabb.mins.y,
                planes[i].normal.z > 0.0 ? aabb.maxs.z : aabb.mins.z
            };

            float d = dot(planes[i].normal, vector) + planes[i].constant;
            if(d < 0){return false;}
        }

        return true;
    }
};



// __device__ constexpr float VISIBILITY_HYSTERESIS_BONUS = 1.15f;  // 1 = no bias
__device__ constexpr float VISIBILITY_HYSTERESIS_BONUS = 1.0f;   // 1 = no bias
// __device__ constexpr float VISIBILITY_CENTER_WEIGHT = 0.5f;   // 0 = no centre bias, 1 = corners score 0
// __device__ constexpr float VISIBILITY_CENTER_WEIGHT = 1.0f;   // 0 = no centre bias, 1 = corners score 0
__device__ constexpr float VISIBILITY_CENTER_WEIGHT = 0.0f;   // 0 = no centre bias, 1 = corners score 0

__device__
float getVisibilityPriority(const CRenderTarget& target, const CAABB& aabb){
    const float W = float(target.width);
    const float H = float(target.height);
    const float full_screen = W * H;

    if(isCameraInside(target, aabb)){ return full_screen; }

    CScreenRect r = projectAABB(target, aabb);
    if(r.crosses_near){ return full_screen; }

    // Clip to the viewport
    float x0 = clamp(r.x0, 0.0f, W), x1 = clamp(r.x1, 0.0f, W);
    float y0 = clamp(r.y0, 0.0f, H), y1 = clamp(r.y1, 0.0f, H);
    float area = max(x1 - x0, 0.0f) * max(y1 - y0, 0.0f);
    if(area <= 0.0f){ return 0.0f; }

    // Centre weighting on the clipped rectangle's centre
    vec2 c = {0.5f * (x0 + x1) - 0.5f * W, 0.5f * (y0 + y1) - 0.5f * H};
    float r_norm = clamp(length(c) / (0.5f * length(vec2{W, H})), 0.0f, 1.0f);
    float score = area * (1.0f - VISIBILITY_CENTER_WEIGHT * r_norm);

    return isfinite(score) ? score : 0.0f;
}



extern "C" __global__
void kernel_get_renderable_nodes_part_1_visibility(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    uint32_t nb_nodes = globalVariables.totalNbNodes;

    globalVariables.totalNbNodesForVisibility = nb_nodes;
    globalVariables.nbNodesExchangedVisPoints = 0;
    globalVariables.nbNodesExchangedVisVoxels = 0;
    globalVariables.curNbVisNode = 0;

    CFrustum frustum = CFrustum(target.proj * target.view);

    // Get all visible nodes
    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        // Unset old flags
        globalVariables.unsetFlag(node_index, CFlagIsVisibleHost);
        globalVariables.unsetFlag(node_index, CFlagIsLargeHost);
        globalVariables.unsetFlag(node_index, CFlagIsCutHost);
        globalVariables.exchangedAABBIndicesVisPointsScreenSpaceSize[node_index] = 0.;
        globalVariables.exchangedAABBIndicesVisVoxelsScreenSpaceSize[node_index] = 0.;
        globalVariables.visVoxChildMask[node_index] = 0;

        // The visibility / large / cut flags are evaluated on the WHOLE hierarchy, stored or not:
        // a node that only lives on the device (never evicted, e.g. the top of the octree, always in
        // the updates cache) must still be able to be large and flag its stored children as cut,
        // otherwise their on-disk data is drawn by nobody (the device only has their new data, and no
        // pointer to the evicted ones). Whether a node has host data is decided in parts 3/4 with
        // `points_stored' / `voxels_stored' (only increased at eviction), then on the host.
        // (this also removes the dependency on `CFlagHasBeenStored', only promoted at the NEXT cache
        // update, i.e. never for the nodes evicted by the last one)

        CAABB aabb = globalVariables.relationshipMap[node_index].aabb;
        if(frustum.doesIntersect(aabb, target.camera_pos)){
            globalVariables.setFlag(node_index, CFlagIsVisibleHost);
            // TODO: to remove
            // __nv_atomic_add(&globalVariables.curNbVisNode, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }
}

extern "C" __global__
void kernel_get_renderable_nodes_part_2_flagging_large(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    uint32_t nb_nodes = globalVariables.totalNbNodesForVisibility;

    // Flag all large nodes
    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        if(!globalVariables.getFlag(node_index, CFlagIsVisibleHost)){continue;}
        // To avoid random holes in the cloud due to incomplete nodes
        if(isLargeForRendering(target, settings, node_index)){
            globalVariables.setFlag(node_index, CFlagIsLargeHost);
            // TODO: to remove
            // __nv_atomic_add(&globalVariables.curNbVisNode, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }
    }
}


extern "C" __global__
void kernel_get_renderable_nodes_part_3_large_nodes(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    uint32_t nb_nodes = globalVariables.totalNbNodesForVisibility;

    // Flag nodes just above cut as points loadable
    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        if(!globalVariables.getFlag(node_index, CFlagIsVisibleHost)){continue;}
        if(!globalVariables.getFlag(node_index, CFlagIsLargeHost)){continue;}

        uint32_t nb_points = globalVariables.relationshipMap[node_index].points_stored;
        CIdAABB* children = globalVariables.relationshipMap[node_index].children;

        if(nb_points > 0){
            uint32_t buffer_id = __nv_atomic_fetch_add(&globalVariables.nbNodesExchangedVisPoints, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            globalVariables.exchangedAABBIndicesVisPointsTmp[buffer_id] = node_index;

            const CAABB& aabb = globalVariables.relationshipMap[node_index].aabb;
            float priority = getVisibilityPriority(target, aabb);
            if(globalVariables.getFlag(node_index, CFlagWasVisibleHost)){
                priority *= VISIBILITY_HYSTERESIS_BONUS;
            }
            // Negative (<= -1): the points of a large node have their own budget on the host
            // (`MAX_NB_RENDERED_LARGE_POINTS'), the points of the cut nodes keep a priority >= 0.
            // (sorted after every cut node)
            globalVariables.exchangedAABBIndicesVisPointsScreenSpaceSize[buffer_id] = -(1.0f + priority);
            __nv_atomic_add(&globalVariables.curNbVisNode, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        }

        CIdAABB children_tmp[8] = {
            children[0], children[1], children[2], children[3],
            children[4], children[5], children[6], children[7]
        };
        for(uint32_t i=0; i<8; i++){
            if(children_tmp[i] == CINVALID_ID){continue;}
            if(globalVariables.getFlag(children_tmp[i], CFlagIsLargeHost)){continue;}
            globalVariables.setFlag(children_tmp[i], CFlagIsCutHost);
        }

        // Out-of-view fallback ("Vox"): the children outside the view are never visited by the cut
        // (only visible nodes are large or cut), so their region is drawn by nobody. This node draws
        // instead its own voxels lying in their octants (a voxel is only created where a child exists,
        // and its octant is a function of its position, see `CAABB::getNextChildIndex').
        // With it, the cut covers the whole domain: when the camera turns back, the region is drawn
        // right away (coarsely) until the next visibility update refines it.
        // Every node is visited by one thread only: no atomics on the mask
        uint8_t vox_mask = 0;
        for(uint32_t i = 0; i < 8; i++){
            if(children_tmp[i] == CINVALID_ID){continue;}
            if(globalVariables.getFlag(children_tmp[i], CFlagIsVisibleHost)){continue;}
            vox_mask |= uint8_t(1u << i);
        }
        globalVariables.visVoxChildMask[node_index] = vox_mask;

        // On-disk voxels, streamed by the host (the resident ones are drawn by `kernel_draw_octree_large')
        // A large node is never a cut node, so it is at most once in the voxels list
        if(vox_mask != 0 && globalVariables.relationshipMap[node_index].voxels_stored > 0){
            uint32_t buffer_id = __nv_atomic_fetch_add(&globalVariables.nbNodesExchangedVisVoxels, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            globalVariables.exchangedAABBIndicesVisVoxelsTmp[buffer_id] = node_index;
            // Negative priority: after every in-view entry in the sort (dropped first when the lists
            // are truncated, served last by the host budget), the closer the higher
            const CAABB& aabb = globalVariables.relationshipMap[node_index].aabb;
            globalVariables.exchangedAABBIndicesVisVoxelsScreenSpaceSize[buffer_id] =
                -(1.0f + distanceToAABB(target.camera_pos, aabb));
        }
    }
}

extern "C" __global__
void kernel_get_renderable_nodes_part_4_small_nodes(
	CRenderTarget target,
    CRenderingSettings settings
){
	auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    uint32_t nb_nodes = globalVariables.totalNbNodesForVisibility;

    // Flag nodes just below cut as voxels and points loadable
    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        // The root has no parent to flag it as cut: draw it when it is not large
        // (same as the "minimal draw" of `kernel_draw_octree_small')
        const bool is_root_minimal_draw = (globalVariables.relationshipMap[node_index].parent == CINVALID_ID)
            && !globalVariables.getFlag(node_index, CFlagIsLargeHost);

        if(globalVariables.getFlag(node_index, CFlagIsVisibleHost)
            && (globalVariables.getFlag(node_index, CFlagIsCutHost) || is_root_minimal_draw)
        ){
            // Compute and store screen-space size
            const CAABB& aabb = globalVariables.relationshipMap[node_index].aabb;
            uint32_t nb_voxels = globalVariables.relationshipMap[node_index].voxels_stored; 
            uint32_t nb_points = globalVariables.relationshipMap[node_index].points_stored; 
            float screen_space_size = getVisibilityPriority(target, aabb);
            if(globalVariables.getFlag(node_index, CFlagWasVisibleHost)){
                screen_space_size *= VISIBILITY_HYSTERESIS_BONUS;
            }

            if(nb_points > 0){
                uint32_t points_buffer_id = __nv_atomic_fetch_add(&globalVariables.nbNodesExchangedVisPoints, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                globalVariables.exchangedAABBIndicesVisPointsTmp[points_buffer_id] = node_index;
                globalVariables.exchangedAABBIndicesVisPointsScreenSpaceSize[points_buffer_id] = screen_space_size;
            }

            if(nb_voxels > 0){
                uint32_t voxels_buffer_id = __nv_atomic_fetch_add(&globalVariables.nbNodesExchangedVisVoxels, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
                globalVariables.exchangedAABBIndicesVisVoxelsTmp[voxels_buffer_id] = node_index;
                globalVariables.exchangedAABBIndicesVisVoxelsScreenSpaceSize[voxels_buffer_id] = screen_space_size;
            }

            if(nb_points > 0 || nb_voxels > 0){
                __nv_atomic_add(&globalVariables.curNbVisNode, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
            }
        }
        
    }
}


__device__ __forceinline__
uint32_t nextPow2(uint32_t n){
    return n <= 1 ? n : (1u << (32 - __clz(n - 1)));
}

__device__
void bitonicSortDescending(
    cg::grid_group& grid,
    float* keys, CIdAABB* ids,
    uint32_t n, uint32_t capacity
){
    const uint32_t thread_id  = grid.thread_rank();
    const uint32_t nb_threads = grid.num_threads();

    uint32_t n2 = nextPow2(n);

#ifdef ASSERT_ENABLED
    if(n2 > capacity){
        if(thread_id == 0){
            printf("ERROR: bitonic sort needs %u slots, buffers only have %u\n", n2, capacity);
        }
        customAssert();
    }
#endif
    n2 = min(n2, capacity);   // uniform across threads, so grid.sync() counts stay equal

    // Pad with -inf (sorted to the end in descending order)
    for(uint32_t i = n + thread_id; i < n2; i += nb_threads){
        keys[i] = -INFINITY;
        ids[i]  = CINVALID_ID;
    }
    grid.sync();

    for(uint32_t k = 2; k <= n2; k <<= 1){
        for(uint32_t j = k >> 1; j > 0; j >>= 1){
            for(uint32_t i = thread_id; i < n2; i += nb_threads){
                uint32_t l = i ^ j;
                if(l <= i){continue;}

                float a = keys[i];
                float b = keys[l];
                // (i & k) == 0 -> descending block, else ascending block;
                // the final pass (k == n2) is fully descending
                bool swap = ((i & k) == 0) ? (a < b) : (a > b);
                if(swap){
                    keys[i] = b;
                    keys[l] = a;
                    CIdAABB tmp = ids[i];
                    ids[i] = ids[l];
                    ids[l] = tmp;
                }
            }
            grid.sync();
        }
    }
}

extern "C" __global__
void kernel_get_renderable_nodes_part_5_reorder(
	CRenderTarget target,
    CRenderingSettings settings
){
    auto grid = cg::this_grid();
    uint32_t thread_id = grid.thread_rank();
    uint32_t nb_threads = grid.num_threads();

    // The complete lists are output now: the host streams every visible node, the budget being
    // enforced on the number of points / voxels instead of the number of nodes
    uint32_t nb_points = globalVariables.nbNodesExchangedVisPoints;
    uint32_t nb_voxels = globalVariables.nbNodesExchangedVisVoxels;
    uint32_t nb_nodes = globalVariables.totalNbNodesForVisibility;

    uint32_t sort_capacity = globalVariables.maxNbConcurrentNodes;

    // Clear previous "was visible" flags
    // (the previous lists are not truncated anymore, so their length is unknown here: scan every node)
    for(uint32_t node_index = thread_id; node_index < nb_nodes; node_index += nb_threads){
        if(globalVariables.getFlag(node_index, CFlagWasVisibleHost)){
            globalVariables.unsetFlagSync(node_index, CFlagWasVisibleHost);
        }
    }
    // Make sure every unset lands before any set below (the sorts may do zero syncs)
    grid.sync();

    bitonicSortDescending(grid,
        globalVariables.exchangedAABBIndicesVisPointsScreenSpaceSize,
        globalVariables.exchangedAABBIndicesVisPointsTmp,
        nb_points, sort_capacity
    );
    bitonicSortDescending(grid,
        globalVariables.exchangedAABBIndicesVisVoxelsScreenSpaceSize,
        globalVariables.exchangedAABBIndicesVisVoxelsTmp,
        nb_voxels, sort_capacity
    );

    // Copy every sorted entry into the output buffers
    uint32_t nb_outputs = min(max(nb_points, nb_voxels), sort_capacity);
    for(uint32_t i = thread_id; i < nb_outputs; i += nb_threads){
        if(i < nb_points){
            CIdAABB new_points_id = globalVariables.exchangedAABBIndicesVisPointsTmp[i];
            globalVariables.exchangedAABBIndicesVisPoints[i] = new_points_id;
            if(new_points_id != CINVALID_ID){
                globalVariables.setFlagSync(new_points_id, CFlagWasVisibleHost);
            }
        }
        if(i < nb_voxels){
            CIdAABB new_voxels_id = globalVariables.exchangedAABBIndicesVisVoxelsTmp[i];
            globalVariables.exchangedAABBIndicesVisVoxels[i] = new_voxels_id;
            // Child mask of the entry, gathered by id after the sort (the sort only moves ids / keys):
            // 0 for a cut node (all its voxels), the octants to draw for a Vox node
            globalVariables.exchangedVisVoxelsChildMasks[i] = (new_voxels_id != CINVALID_ID)
                ? globalVariables.visVoxChildMask[new_voxels_id]
                : uint8_t(0);
            if(new_voxels_id != CINVALID_ID){
                globalVariables.setFlagSync(new_voxels_id, CFlagWasVisibleHost);
            }
        }
    }
}