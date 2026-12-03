#pragma once

/// Rasterization of the overview surface (see `kernel_draw_overview_mesh' in render.cu): clipping of a
/// triangle in clip space, setup of its screen-space triangles, and their rasterization into the
/// 64-bit depth | color buffer of the points (`drawPoint')
/// Plain functions on glm types only (glm is included before this file): compiled by NVRTC as device
/// code, and as host code by a unit test

#if defined(__CUDACC__)
#define OVERVIEW_MESH_FN __device__ __forceinline__
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define OVERVIEW_MESH_FN inline
#endif

/// A clipped polygon has at most 3 + one vertex per clipping plane (5 planes)
constexpr int OVERVIEW_MESH_MAX_POLYGON = 8;
/// Near clipping: view depth (`w', the depth `drawPoint' uses) of at least this much
constexpr float OVERVIEW_MESH_NEAR_W = 1e-3f;
/// Guard band: the polygon is also clipped to |x|, |y| <= GUARD x w (twice the screen in NDC), so that
/// the screen coordinates stay within a few screens (a vertex just in front of the camera would
/// otherwise project millions of pixels away: no float precision left for the edge functions)
constexpr float OVERVIEW_MESH_GUARD_BAND = 2.0f;
/// Tolerance on the barycentric coordinates of a pixel centre: no pinholes along the edges shared by two
/// triangles (a pixel on the edge may be drawn by both: same surface, the smaller fragment wins)
constexpr float OVERVIEW_MESH_EDGE_EPSILON = 1e-5f;

/// A vertex in clip space with its color (channels 0-255, linear in clip space)
struct COverviewMeshClipVertex {
    glm::vec4 clip;
    glm::vec3 rgb;
};

/// A triangle in screen space (pixels of the finest level, same mapping as `drawPoint'), with 1/w and
/// the color divided by w (perspective-correct interpolation)
struct COverviewMeshScreenTriangle {
    float x[3];
    float y[3];
    float inv_w[3];
    float r[3];
    float g[3];
    float b[3];
    uint32_t alpha;   // alpha byte of the drawn color (bits 24-31)
};

OVERVIEW_MESH_FN uint32_t overviewMeshFloatBits(float value){
#if defined(__CUDACC__)
    return __float_as_uint(value);
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}

OVERVIEW_MESH_FN bool overviewMeshIsFinite(float value){
    return value == value && fabsf(value) < 1e30f;
}

/// Signed distance-like value of a clip-space position to clipping plane `plane' (>= 0: inside)
OVERVIEW_MESH_FN float overviewMeshPlaneDistance(int plane, const glm::vec4& c){
    switch(plane){
        case 0:  return c.w - OVERVIEW_MESH_NEAR_W;               // near
        case 1:  return c.x + OVERVIEW_MESH_GUARD_BAND * c.w;     // left
        case 2:  return OVERVIEW_MESH_GUARD_BAND * c.w - c.x;     // right
        case 3:  return c.y + OVERVIEW_MESH_GUARD_BAND * c.w;     // bottom
        default: return OVERVIEW_MESH_GUARD_BAND * c.w - c.y;     // top
    }
}

/// One Sutherland-Hodgman step: the part of polygon `in' (n vertices) on the inner side of `plane',
/// into `out'; returns its number of vertices (at most n + 1)
OVERVIEW_MESH_FN int overviewMeshClipToPlane(const COverviewMeshClipVertex* in, int n, COverviewMeshClipVertex* out, int plane){
    int m = 0;
    for(int i = 0; i < n; i++){
        const COverviewMeshClipVertex& a = in[i];
        const COverviewMeshClipVertex& b = in[(i + 1 == n) ? 0 : i + 1];
        const float da = overviewMeshPlaneDistance(plane, a.clip);
        const float db = overviewMeshPlaneDistance(plane, b.clip);
        if(da >= 0.0f){ out[m++] = a; }
        if((da >= 0.0f) != (db >= 0.0f)){
            const float t = da / (da - db);   // da and db have opposite signs: no division by 0
            COverviewMeshClipVertex v;
            v.clip = a.clip + (b.clip - a.clip) * t;
            v.rgb = a.rgb + (b.rgb - a.rgb) * t;
            out[m++] = v;
        }
    }
    return m;
}

/// Clip the triangle in `polygon[0..2]' to the near plane and the guard band, in place; returns the
/// number of vertices of the clipped polygon (0: nothing left, else 3 to OVERVIEW_MESH_MAX_POLYGON,
/// a convex polygon to draw as a fan)
OVERVIEW_MESH_FN int overviewMeshClipTriangle(COverviewMeshClipVertex* polygon){
    // Nearly every triangle is entirely inside: no copy
    bool is_inside = true;
    for(int plane = 0; plane < 5 && is_inside; plane++){
        for(int i = 0; i < 3; i++){
            if(!(overviewMeshPlaneDistance(plane, polygon[i].clip) >= 0.0f)){ is_inside = false; break; }
        }
    }
    if(is_inside){ return 3; }

    COverviewMeshClipVertex scratch[OVERVIEW_MESH_MAX_POLYGON];
    COverviewMeshClipVertex* in = polygon;
    COverviewMeshClipVertex* out = scratch;
    int n = 3;
    for(int plane = 0; plane < 5; plane++){
        n = overviewMeshClipToPlane(in, n, out, plane);
        if(n < 3){ return 0; }
        COverviewMeshClipVertex* swap = in;
        in = out;
        out = swap;
    }
    // After 5 steps the result is in `scratch' (odd number of swaps)
    for(int i = 0; i < n; i++){ polygon[i] = in[i]; }
    return n;
}

/// Screen-space triangle (a, b, c) and its pixel bounds clamped to the screen (pixels whose centre may
/// be covered); false if it covers no pixel centre, has no area or is not finite
OVERVIEW_MESH_FN bool overviewMeshSetupScreenTriangle(
    const COverviewMeshClipVertex& a, const COverviewMeshClipVertex& b, const COverviewMeshClipVertex& c,
    uint32_t alpha, uint32_t width, uint32_t height,
    COverviewMeshScreenTriangle& out, int& x0, int& y0, int& x1, int& y1
){
    const COverviewMeshClipVertex* vertices[3] = {&a, &b, &c};
    float min_x = 1e30f, min_y = 1e30f, max_x = -1e30f, max_y = -1e30f;
    for(int i = 0; i < 3; i++){
        const COverviewMeshClipVertex& v = *vertices[i];
        if(!(v.clip.w > 0.0f)){ return false; }   // clipped to the near plane: never
        const float inv_w = 1.0f / v.clip.w;
        out.x[i] = (v.clip.x * inv_w * 0.5f + 0.5f) * float(width);
        out.y[i] = (v.clip.y * inv_w * 0.5f + 0.5f) * float(height);
        out.inv_w[i] = inv_w;
        out.r[i] = v.rgb.x * inv_w;
        out.g[i] = v.rgb.y * inv_w;
        out.b[i] = v.rgb.z * inv_w;
        if(!overviewMeshIsFinite(out.x[i]) || !overviewMeshIsFinite(out.y[i]) || !overviewMeshIsFinite(inv_w)){ return false; }
        min_x = fminf(min_x, out.x[i]); max_x = fmaxf(max_x, out.x[i]);
        min_y = fminf(min_y, out.y[i]); max_y = fmaxf(max_y, out.y[i]);
    }
    out.alpha = alpha;

    const float area = (out.x[1] - out.x[0]) * (out.y[2] - out.y[0]) - (out.y[1] - out.y[0]) * (out.x[2] - out.x[0]);
    if(!(fabsf(area) > 1e-12f)){ return false; }

    // Pixel p covers [p, p + 1) (`drawPoint' truncates): its centre is p + 0.5
    x0 = int(ceilf(min_x - 0.5f));
    y0 = int(ceilf(min_y - 0.5f));
    x1 = int(floorf(max_x - 0.5f));
    y1 = int(floorf(max_y - 0.5f));
    x0 = x0 < 0 ? 0 : x0;
    y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > int(width) - 1 ? int(width) - 1 : x1;
    y1 = y1 > int(height) - 1 ? int(height) - 1 : y1;
    return x0 <= x1 && y0 <= y1;
}

/// Rasterize the pixels of bounds [x0, x1] x [y0, y1] numbered first, first + step, ... (row-major in
/// the bounds): step 1 for a single thread, the warp size for a warp sharing a large triangle
/// Every covered pixel gets `write(pixel_index, fragment)' with fragment = depth bits << 32 | color,
/// the depth (view depth w, perspective-correct) scaled by `depth_scale'
template<typename Write>
OVERVIEW_MESH_FN void overviewMeshRasterize(
    const COverviewMeshScreenTriangle& tri, int x0, int y0, int x1, int y1,
    uint32_t first, uint32_t step, uint32_t width, float depth_scale, Write& write
){
    const float area = (tri.x[1] - tri.x[0]) * (tri.y[2] - tri.y[0]) - (tri.y[1] - tri.y[0]) * (tri.x[2] - tri.x[0]);
    if(!(fabsf(area) > 1e-12f)){ return; }
    const float inv_area = 1.0f / area;
    const uint32_t bounds_width = uint32_t(x1 - x0 + 1);
    const uint32_t nb_pixels = bounds_width * uint32_t(y1 - y0 + 1);

    for(uint32_t i = first; i < nb_pixels; i += step){
        const int px = x0 + int(i % bounds_width);
        const int py = y0 + int(i / bounds_width);
        const float sx = float(px) + 0.5f;
        const float sy = float(py) + 0.5f;

        // Barycentric coordinates: edge functions of the opposite edges over the signed area (any
        // winding order)
        const float l0 = ((tri.x[2] - tri.x[1]) * (sy - tri.y[1]) - (tri.y[2] - tri.y[1]) * (sx - tri.x[1])) * inv_area;
        const float l1 = ((tri.x[0] - tri.x[2]) * (sy - tri.y[2]) - (tri.y[0] - tri.y[2]) * (sx - tri.x[2])) * inv_area;
        const float l2 = ((tri.x[1] - tri.x[0]) * (sy - tri.y[0]) - (tri.y[1] - tri.y[0]) * (sx - tri.x[0])) * inv_area;
        if(l0 < -OVERVIEW_MESH_EDGE_EPSILON || l1 < -OVERVIEW_MESH_EDGE_EPSILON || l2 < -OVERVIEW_MESH_EDGE_EPSILON){ continue; }

        const float inv_w = l0 * tri.inv_w[0] + l1 * tri.inv_w[1] + l2 * tri.inv_w[2];
        if(!(inv_w > 0.0f)){ continue; }
        const float w = 1.0f / inv_w;
        const float r = fminf(fmaxf((l0 * tri.r[0] + l1 * tri.r[1] + l2 * tri.r[2]) * w, 0.0f), 255.0f);
        const float g = fminf(fmaxf((l0 * tri.g[0] + l1 * tri.g[1] + l2 * tri.g[2]) * w, 0.0f), 255.0f);
        const float b = fminf(fmaxf((l0 * tri.b[0] + l1 * tri.b[1] + l2 * tri.b[2]) * w, 0.0f), 255.0f);
        const uint32_t color = uint32_t(r + 0.5f) | (uint32_t(g + 0.5f) << 8) | (uint32_t(b + 0.5f) << 16) | tri.alpha;

        const uint64_t fragment = (uint64_t(overviewMeshFloatBits(w * depth_scale)) << 32) | uint64_t(color);
        write(uint32_t(px) + uint32_t(py) * width, fragment);
    }
}


/// Splats (auto splats method): a record of the triangle buffer with OVERVIEW_SPLAT_FLAG (see
/// GpuVersionInterface.h) is an opaque ellipse, drawn as an octagon (a fan of 6 triangles through the
/// clipping and rasterization above: perspective-correct depth, near-plane clipping) with the area of
/// the ellipse: its corners at this many radii
constexpr int OVERVIEW_MESH_SPLAT_CORNERS = 8;
constexpr float OVERVIEW_MESH_SPLAT_CORNER_SCALE = 1.0539f;   // sqrt(pi / (2 sqrt(2))): octagon area = ellipse area

/// Axes of a splat from words 1 and 2 of its record (packed by `overviewSplatEncode', overviewMesh.cpp):
/// `major' and `minor' are the semi-axes (direction x radius) in the plane of the splat. False if the
/// splat has no size
OVERVIEW_MESH_FN bool overviewMeshDecodeSplat(uint32_t word_normal, uint32_t word_shape, glm::vec3& major, glm::vec3& minor){
    // Octahedral normal
    float dx = float(int16_t(word_normal & 0xFFFFu)) / 32767.0f;
    float dy = float(int16_t(word_normal >> 16)) / 32767.0f;
    const float dz = 1.0f - fabsf(dx) - fabsf(dy);
    if(dz < 0.0f){
        const float sx = (dx >= 0.0f) ? 1.0f : -1.0f;
        const float sy = (dy >= 0.0f) ? 1.0f : -1.0f;
        const float fx = (1.0f - fabsf(dy)) * sx;
        const float fy = (1.0f - fabsf(dx)) * sy;
        dx = fx;
        dy = fy;
    }
    const glm::vec3 normal = glm::normalize(glm::vec3(dx, dy, dz));
    // Tangent frame of the normal (Duff et al., JCGT 2017)
    const float sign = (normal.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + normal.z);
    const float b = normal.x * normal.y * a;
    const glm::vec3 b1(1.0f + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
    const glm::vec3 b2(b, sign + normal.y * normal.y * a, -normal.y);
    // Radii and angle of the major axis in that frame
    const uint32_t q_radius = word_shape & 0xFFFFu;
    if(q_radius == 0u){ return false; }
    const float minor_radius = exp2f(float(q_radius) / 1024.0f - 32.0f);
    const float ratio = 1.0f + float((word_shape >> 16) & 0xFFu) * (3.0f / 255.0f);
    const float angle = float(word_shape >> 24) * (3.14159265358979323846f / 256.0f);
    const float c = cosf(angle);
    const float s = sinf(angle);
    const glm::vec3 major_axis = b1 * c + b2 * s;
    const glm::vec3 minor_axis = b2 * c - b1 * s;
    major = major_axis * (minor_radius * ratio);
    minor = minor_axis * minor_radius;
    return overviewMeshIsFinite(minor_radius) && minor_radius > 0.0f;
}

/// Clip-space position of corner `corner' of the octagon of a splat (`centre': clip position of its
/// centre, `major' and `minor': clip-space images of its semi-axes, w = 0: the transform is linear)
OVERVIEW_MESH_FN glm::vec4 overviewMeshSplatCorner(const glm::vec4& centre, const glm::vec4& major, const glm::vec4& minor, int corner){
    const float angle = float(corner) * (2.0f * 3.14159265358979323846f / float(OVERVIEW_MESH_SPLAT_CORNERS));
    return centre + (major * cosf(angle) + minor * sinf(angle)) * OVERVIEW_MESH_SPLAT_CORNER_SCALE;
}
