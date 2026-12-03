#include "overviewMesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "delaunator/delaunator-header-only.hpp"


namespace {

/////////////////////////////////////////////////////////////////
//////////////////////////// COMMON /////////////////////////////
/////////////////////////////////////////////////////////////////

/// Triangles: 3 point indices per triangle
using OverviewTriangles = std::vector<uint32_t>;

/// Delaunay triangulation of 2D points (`coords': x, y per point, double precision) whose indices are
/// `ids' (the triangles hold `ids[k]'); false if there is none (fewer than 3 points, all duplicates or
/// collinear, a failure of the triangulator)
bool overviewDelaunay2D(const std::vector<double>& coords, const std::vector<uint32_t>& ids, OverviewTriangles& out){
    out.clear();
    if(ids.size() < 3 || coords.size() != 2 * ids.size()){ return false; }
    try {
        const delaunator::Delaunator delaunay(coords);
        if(delaunay.triangles.empty()){ return false; }
        out.resize(delaunay.triangles.size());
        for(size_t e = 0; e < delaunay.triangles.size(); e++){ out[e] = ids[delaunay.triangles[e]]; }
    } catch(...){
        out.clear();
        return false;
    }
    return true;
}

/// Delaunay triangulation in the XY plane of `positions[ids[k]]'. The points are moved to their centre
/// first: the triangulator works in double precision, but large world coordinates (UTM: 10^5 to 10^6)
/// would still cost it most of its precision
bool overviewDelaunayXY(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids, OverviewTriangles& out){
    out.clear();
    if(ids.size() < 3){ return false; }
    double centre_x = 0.0, centre_y = 0.0;
    for(const uint32_t id : ids){
        centre_x += positions[id].x;
        centre_y += positions[id].y;
    }
    centre_x /= double(ids.size());
    centre_y /= double(ids.size());
    std::vector<double> coords(2 * ids.size());
    for(size_t k = 0; k < ids.size(); k++){
        coords[2 * k] = double(positions[ids[k]].x) - centre_x;
        coords[2 * k + 1] = double(positions[ids[k]].y) - centre_y;
    }
    return overviewDelaunay2D(coords, ids, out);
}

/// Edge key: the two point indices, smaller first
uint64_t overviewEdgeKey(uint32_t a, uint32_t b){
    return (a < b) ? (uint64_t(a) | (uint64_t(b) << 32)) : (uint64_t(b) | (uint64_t(a) << 32));
}

/// Every edge of the triangles once
std::vector<std::pair<uint32_t, uint32_t>> overviewUniqueEdges(const OverviewTriangles& triangles){
    std::vector<uint64_t> keys = {};
    keys.reserve(triangles.size());
    for(size_t t = 0; t + 2 < triangles.size(); t += 3){
        for(uint32_t k = 0; k < 3; k++){ keys.push_back(overviewEdgeKey(triangles[t + k], triangles[t + (k + 1) % 3])); }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<std::pair<uint32_t, uint32_t>> edges(keys.size());
    for(size_t k = 0; k < keys.size(); k++){ edges[k] = {uint32_t(keys[k]), uint32_t(keys[k] >> 32)}; }
    return edges;
}

/// Points of the boundary of a triangle set: the end points of the edges used by a single triangle
/// (sorted, each once)
std::vector<uint32_t> overviewBoundary(const OverviewTriangles& triangles){
    std::vector<uint64_t> keys = {};
    keys.reserve(triangles.size());
    for(size_t t = 0; t + 2 < triangles.size(); t += 3){
        for(uint32_t k = 0; k < 3; k++){ keys.push_back(overviewEdgeKey(triangles[t + k], triangles[t + (k + 1) % 3])); }
    }
    std::sort(keys.begin(), keys.end());
    std::vector<uint32_t> boundary = {};
    for(size_t k = 0; k < keys.size();){
        size_t end = k + 1;
        while(end < keys.size() && keys[end] == keys[k]){ end++; }
        if(end - k == 1){
            boundary.push_back(uint32_t(keys[k]));
            boundary.push_back(uint32_t(keys[k] >> 32));
        }
        k = end;
    }
    std::sort(boundary.begin(), boundary.end());
    boundary.erase(std::unique(boundary.begin(), boundary.end()), boundary.end());
    return boundary;
}

/// Value at `fraction' (0: smallest, 1: largest) of the values; 0 if there is none
float overviewQuantile(std::vector<float>& values, double fraction){
    if(values.empty()){ return 0.0f; }
    const size_t index = std::min(values.size() - 1, size_t(std::clamp(fraction, 0.0, 1.0) * double(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

/// Quantile of the 3D lengths of the edges of the triangles (every edge once)
float overviewEdgeQuantile(const std::vector<glm::vec3>& positions, const OverviewTriangles& triangles, double fraction){
    std::vector<float> lengths = {};
    for(const auto& [a, b] : overviewUniqueEdges(triangles)){ lengths.push_back(glm::length(positions[a] - positions[b])); }
    return overviewQuantile(lengths, fraction);
}

/// Edge filter (3D edges at most `max_edge', 0: no limit), and no degenerate triangle: in the XY plane
/// for XY triangles, in 3D otherwise (`scale': the size of the triangles, for the area threshold)
bool overviewIsTriangleKept(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, float max_edge, float scale, bool is_3d){
    if(max_edge > 0.0f){
        if(glm::length(b - a) > max_edge || glm::length(c - b) > max_edge || glm::length(a - c) > max_edge){ return false; }
    }
    const double min_area2 = 1e-6 * double(scale) * double(scale);
    if(is_3d){
        const glm::dvec3 cross = glm::cross(glm::dvec3(b) - glm::dvec3(a), glm::dvec3(c) - glm::dvec3(a));
        return glm::length(cross) > min_area2;
    }
    const double area2 = std::abs(double(b.x - a.x) * double(c.y - a.y) - double(b.y - a.y) * double(c.x - a.x));
    return area2 > min_area2;
}

/// The triangles passing `overviewIsTriangleKept' with the limit `max_edge_factor' x the 95th percentile
/// of their edge lengths (0: no limit); appended to `out'. Returns that 95th percentile
float overviewFilterTriangles(const std::vector<glm::vec3>& positions, const OverviewTriangles& triangles,
    float max_edge_factor, bool is_3d, OverviewTriangles& out
){
    const float edge_p95 = overviewEdgeQuantile(positions, triangles, 0.95);
    const float max_edge = (max_edge_factor > 0.0f) ? max_edge_factor * edge_p95 : 0.0f;
    for(size_t t = 0; t + 2 < triangles.size(); t += 3){
        const uint32_t a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
        if(!overviewIsTriangleKept(positions[a], positions[b], positions[c], max_edge, edge_p95, is_3d)){ continue; }
        out.insert(out.end(), {a, b, c});
    }
    return edge_p95;
}

/// Indices of the finite points
std::vector<uint32_t> overviewFiniteIds(const std::vector<glm::vec3>& positions){
    std::vector<uint32_t> ids = {};
    ids.reserve(positions.size());
    for(uint32_t i = 0; i < positions.size(); i++){
        const glm::vec3& p = positions[i];
        if(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)){ ids.push_back(i); }
    }
    return ids;
}

/// Kept triangles: the edge scale (95th percentile of their edge lengths) and the seam points of the file
/// (the boundary of the triangles and the points sharing a triangle with it)
void overviewFinishFileMesh(const std::vector<glm::vec3>& positions, OverviewFileMesh& mesh){
    if(mesh.triangles.empty()){ mesh = {}; return; }
    mesh.edge_scale = overviewEdgeQuantile(positions, mesh.triangles, 0.95);
    if(!(mesh.edge_scale > 0.0f)){ mesh = {}; return; }
    const std::vector<uint32_t> boundary = overviewBoundary(mesh.triangles);
    std::vector<uint8_t> is_boundary(positions.size(), 0);
    for(const uint32_t id : boundary){ is_boundary[id] = 1; }
    mesh.boundary = boundary;
    for(size_t t = 0; t + 2 < mesh.triangles.size(); t += 3){
        const uint32_t a = mesh.triangles[t], b = mesh.triangles[t + 1], c = mesh.triangles[t + 2];
        if(is_boundary[a] || is_boundary[b] || is_boundary[c]){ mesh.boundary.insert(mesh.boundary.end(), {a, b, c}); }
    }
    std::sort(mesh.boundary.begin(), mesh.boundary.end());
    mesh.boundary.erase(std::unique(mesh.boundary.begin(), mesh.boundary.end()), mesh.boundary.end());
}



/////////////////////////////////////////////////////////////////
////////////////////////// DELAUNAY XY //////////////////////////
/////////////////////////////////////////////////////////////////

OverviewFileMesh overviewTriangulateDelaunayXY(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params){
    OverviewFileMesh mesh = {};

    // 1. Every finite point
    std::vector<uint32_t> ids = overviewFiniteIds(positions);
    OverviewTriangles triangles = {};
    if(!overviewDelaunayXY(positions, ids, triangles)){ return mesh; }

    // 2. Outliers: far from the median height of their Delaunay neighbours (compressed lists of the
    //    neighbours of every point, from the edges of the triangulation)
    if(params.outlier_factor > 0.0f){
        const std::vector<std::pair<uint32_t, uint32_t>> edges = overviewUniqueEdges(triangles);
        std::vector<float> lengths = {};
        lengths.reserve(edges.size());
        for(const auto& [a, b] : edges){ lengths.push_back(std::hypot(positions[a].x - positions[b].x, positions[a].y - positions[b].y)); }
        const float median_edge = overviewQuantile(lengths, 0.5);
        std::vector<uint32_t> offsets(positions.size() + 1, 0);
        for(const auto& [a, b] : edges){ offsets[a + 1]++; offsets[b + 1]++; }
        for(size_t i = 0; i < positions.size(); i++){ offsets[i + 1] += offsets[i]; }
        std::vector<uint32_t> neighbours(offsets.back());
        std::vector<uint32_t> fill(offsets.begin(), offsets.end() - 1);
        for(const auto& [a, b] : edges){
            neighbours[fill[a]++] = b;
            neighbours[fill[b]++] = a;
        }

        const float max_residual = params.outlier_factor * median_edge;
        std::vector<uint32_t> inliers = {};
        inliers.reserve(ids.size());
        std::vector<float> heights = {};
        for(const uint32_t id : ids){
            bool is_outlier = false;
            if(median_edge > 0.0f && offsets[id + 1] - offsets[id] >= 3){
                heights.clear();
                for(uint32_t k = offsets[id]; k < offsets[id + 1]; k++){ heights.push_back(positions[neighbours[k]].z); }
                is_outlier = std::abs(positions[id].z - overviewQuantile(heights, 0.5)) > max_residual;
            }
            if(!is_outlier){ inliers.push_back(id); }
        }
        if(inliers.size() != ids.size()){
            ids = std::move(inliers);
            if(!overviewDelaunayXY(positions, ids, triangles)){ return mesh; }
        }
    }

    // 3. Edge filter (and flat triangles)
    overviewFilterTriangles(positions, triangles, params.max_edge_factor, false, mesh.triangles);
    overviewFinishFileMesh(positions, mesh);
    return mesh;
}



/////////////////////////////////////////////////////////////////
//////////////////////////// IMMESH /////////////////////////////
/////////////////////////////////////////////////////////////////

/// Static kd-tree over a subset of points (implicit: the node of range [lo, hi) is its middle element,
/// split along the largest extent of the range)
struct OverviewKdTree {
    const std::vector<glm::vec3>& points;
    std::vector<uint32_t> ids = {};     // the points, in tree order
    std::vector<uint8_t> axes = {};     // split axis of the node at each position

    OverviewKdTree(const std::vector<glm::vec3>& in_points, const std::vector<uint32_t>& in_ids)
        : points(in_points), ids(in_ids), axes(in_ids.size(), 0)
    {
        build(0, ids.size());
    }

    void build(size_t lo, size_t hi){
        if(hi - lo <= 1){ return; }
        glm::vec3 mins = points[ids[lo]];
        glm::vec3 maxs = mins;
        for(size_t k = lo + 1; k < hi; k++){
            mins = glm::min(mins, points[ids[k]]);
            maxs = glm::max(maxs, points[ids[k]]);
        }
        const glm::vec3 extent = maxs - mins;
        const uint8_t axis = (extent.x >= extent.y && extent.x >= extent.z) ? 0 : (extent.y >= extent.z ? 1 : 2);
        const size_t mid = (lo + hi) / 2;
        std::nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi, [&](uint32_t a, uint32_t b){
            return points[a][axis] < points[b][axis];
        });
        axes[mid] = axis;
        build(lo, mid);
        build(mid + 1, hi);
    }

    /// The `k' nearest points of `query' (squared distance, id; the query point itself included if it is
    /// in the tree), in no particular order
    void nearest(const glm::vec3& query, size_t k, std::vector<std::pair<float, uint32_t>>& heap) const {
        heap.clear();
        if(k > 0){ nearestRange(0, ids.size(), query, k, heap); }
    }

    /// The points within `radius' of `query' (squared distance, id), in no particular order
    void within(const glm::vec3& query, float radius, std::vector<std::pair<float, uint32_t>>& out) const {
        out.clear();
        withinRange(0, ids.size(), query, radius * radius, out);
    }

    void withinRange(size_t lo, size_t hi, const glm::vec3& query, float radius2, std::vector<std::pair<float, uint32_t>>& out) const {
        if(lo >= hi){ return; }
        const size_t mid = (lo + hi) / 2;
        const glm::vec3 d = query - points[ids[mid]];
        const float distance2 = glm::dot(d, d);
        if(distance2 <= radius2){ out.push_back({distance2, ids[mid]}); }
        const float diff = d[axes[mid]];
        const bool is_left = diff < 0.0f;
        withinRange(is_left ? lo : mid + 1, is_left ? mid : hi, query, radius2, out);
        if(diff * diff <= radius2){ withinRange(is_left ? mid + 1 : lo, is_left ? hi : mid, query, radius2, out); }
    }

    void nearestRange(size_t lo, size_t hi, const glm::vec3& query, size_t k, std::vector<std::pair<float, uint32_t>>& heap) const {
        if(lo >= hi){ return; }
        const size_t mid = (lo + hi) / 2;
        const glm::vec3 d = query - points[ids[mid]];
        const float distance2 = glm::dot(d, d);
        // Max-heap on the distance: its front is the farthest of the k kept so far
        if(heap.size() < k){
            heap.push_back({distance2, ids[mid]});
            std::push_heap(heap.begin(), heap.end());
        } else if(distance2 < heap.front().first){
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {distance2, ids[mid]};
            std::push_heap(heap.begin(), heap.end());
        }
        const float diff = d[axes[mid]];
        const bool is_left = diff < 0.0f;
        nearestRange(is_left ? lo : mid + 1, is_left ? mid : hi, query, k, heap);
        if(heap.size() < k || diff * diff < heap.front().first){
            nearestRange(is_left ? mid + 1 : lo, is_left ? hi : mid, query, k, heap);
        }
    }
};

/// Eigen decomposition of a symmetric 3x3 matrix (cyclic Jacobi): `values[k]' and the column vectors
/// `vectors[.][k]', in increasing order of the values
void overviewEigenSymmetric3(const double matrix[3][3], double values[3], double vectors[3][3]){
    double a[3][3];
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for(int i = 0; i < 3; i++){ for(int j = 0; j < 3; j++){ a[i][j] = matrix[i][j]; } }
    const double scale = std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2])
        + std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
    for(int sweep = 0; sweep < 50; sweep++){
        const double off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
        if(!(off > 1e-15 * scale)){ break; }
        for(int p = 0; p < 2; p++){
            for(int q = p + 1; q < 3; q++){
                if(!(std::abs(a[p][q]) > 0.0)){ continue; }
                // Rotation zeroing a[p][q] (Numerical Recipes, 11.1)
                const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for(int k = 0; k < 3; k++){
                    if(k == p || k == q){ continue; }
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = a[p][k] = c * akp - s * akq;
                    a[k][q] = a[q][k] = s * akp + c * akq;
                }
                const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
                a[p][p] = c * c * app - 2.0 * c * s * apq + s * s * aqq;
                a[q][q] = s * s * app + 2.0 * c * s * apq + c * c * aqq;
                a[p][q] = a[q][p] = 0.0;
                for(int k = 0; k < 3; k++){
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int i, int j){ return a[i][i] < a[j][j]; });
    for(int k = 0; k < 3; k++){
        values[k] = a[order[k]][order[k]];
        for(int i = 0; i < 3; i++){ vectors[i][k] = v[i][order[k]]; }
    }
}

/// Points of a triangle key: 21 bits per index, smallest first
constexpr uint32_t OVERVIEW_IMMESH_INDEX_BITS = 21;
constexpr uint32_t OVERVIEW_IMMESH_MAX_POINTS = 1u << OVERVIEW_IMMESH_INDEX_BITS;
constexpr uint64_t OVERVIEW_IMMESH_INDEX_MASK = OVERVIEW_IMMESH_MAX_POINTS - 1;
/// Scale of the points: median distance to their k-th nearest point
constexpr size_t OVERVIEW_IMMESH_SCALE_NEIGHBOUR = 6;
/// A neighbourhood is nearly collinear (its PCA plane can't be trusted) while its second variance is
/// below this fraction of the first one: it is then gathered again with twice as many neighbours, at
/// most OVERVIEW_IMMESH_MAX_GROWTH times as many
constexpr double OVERVIEW_IMMESH_MIN_PLANARITY = 0.05;
constexpr size_t OVERVIEW_IMMESH_MAX_GROWTH = 4;
/// A point whose 6th nearest point is further than this many scales is isolated (a spike): dropped
constexpr float OVERVIEW_IMMESH_ISOLATED_FACTOR = 4.0f;
/// Gap filling: a Delaunay XY triangle steeper than this (|normal.z| below: 60 degrees) is not used (it
/// would join the top and the bottom of a facade, or the ground and a point up a wall: curtains, tents)
constexpr float OVERVIEW_IMMESH_FILL_MIN_NORMAL_Z = 0.5f;

uint64_t overviewTriangleKey(uint32_t a, uint32_t b, uint32_t c){
    if(a > b){ std::swap(a, b); }
    if(b > c){ std::swap(b, c); }
    if(a > b){ std::swap(a, b); }
    return uint64_t(a) | (uint64_t(b) << OVERVIEW_IMMESH_INDEX_BITS) | (uint64_t(c) << (2 * OVERVIEW_IMMESH_INDEX_BITS));
}

void overviewTriangleFromKey(uint64_t key, uint32_t out[3]){
    out[0] = uint32_t(key & OVERVIEW_IMMESH_INDEX_MASK);
    out[1] = uint32_t((key >> OVERVIEW_IMMESH_INDEX_BITS) & OVERVIEW_IMMESH_INDEX_MASK);
    out[2] = uint32_t((key >> (2 * OVERVIEW_IMMESH_INDEX_BITS)) & OVERVIEW_IMMESH_INDEX_MASK);
}

/// Largest angle of a 2D triangle, in degrees
double overviewMaxAngle2D(double ax, double ay, double bx, double by, double cx, double cy){
    auto angle = [](double px, double py, double qx, double qy, double rx, double ry){
        // Angle at p between pq and pr
        const double ux = qx - px, uy = qy - py, vx = rx - px, vy = ry - py;
        const double norms = std::sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy));
        if(!(norms > 0.0)){ return 180.0; }
        return std::acos(std::clamp((ux * vx + uy * vy) / norms, -1.0, 1.0)) * (180.0 / 3.14159265358979323846);
    };
    return std::max({angle(ax, ay, bx, by, cx, cy), angle(bx, by, cx, cy, ax, ay), angle(cx, cy, ax, ay, bx, by)});
}

/// Distance from every point of the tree (in the order of `ids') to its k-th nearest other point (the
/// farthest one if there are fewer)
std::vector<float> overviewKthNeighbourDistances(const OverviewKdTree& tree, const std::vector<uint32_t>& ids, size_t k){
    std::vector<float> distances(ids.size(), 0.0f);
    std::vector<std::pair<float, uint32_t>> heap = {};
    for(size_t i = 0; i < ids.size(); i++){
        tree.nearest(tree.points[ids[i]], k + 1, heap);   // + the point itself
        distances[i] = std::sqrt(heap.front().first);     // front of the max-heap: the farthest
    }
    return distances;
}

/// ImMesh-based voxel-wise meshing (see `OverviewMeshMethod') of `positions[ids[k]]', at the scale of the
/// points (`scale'); returns the triangles (indices into `positions'), before the edge filter and the
/// gap filling. In voxel order (sorted keys): the same input always gives the same triangles
OverviewTriangles overviewImMesh(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids,
    float scale, const OverviewMeshParams& params
){
    OverviewTriangles result = {};
    if(ids.size() < 3 || positions.size() >= OVERVIEW_IMMESH_MAX_POINTS || !(scale > 0.0f)){ return result; }
    const double voxel = double(std::max(params.immesh_voxel_factor, 0.1f)) * double(scale);
    const size_t nb_neighbours = std::max<size_t>(3, params.immesh_max_neighbours);
    const double max_off_plane = (params.outlier_factor > 0.0f) ? double(params.outlier_factor) * scale : 0.0;

    const OverviewKdTree tree(positions, ids);

    // Voxels: integer cells relative to the minimum corner, 21 bits per axis (clamped)
    glm::dvec3 mins(std::numeric_limits<double>::infinity());
    for(const uint32_t id : ids){ mins = glm::min(mins, glm::dvec3(positions[id])); }
    auto cell = [&](double value, double minimum) -> uint64_t {
        const double c = std::floor((value - minimum) / voxel);
        return uint64_t(std::clamp(c, 0.0, double(OVERVIEW_IMMESH_INDEX_MASK)));
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> voxels = {};
    std::vector<uint64_t> voxel_of(positions.size(), 0);
    for(const uint32_t id : ids){
        const glm::dvec3 p(positions[id]);
        const uint64_t key = cell(p.x, mins.x) | (cell(p.y, mins.y) << OVERVIEW_IMMESH_INDEX_BITS)
            | (cell(p.z, mins.z) << (2 * OVERVIEW_IMMESH_INDEX_BITS));
        voxels[key].push_back(id);
        voxel_of[id] = key;
    }
    std::vector<uint64_t> voxel_keys = {};
    voxel_keys.reserve(voxels.size());
    for(const auto& [key, points] : voxels){ voxel_keys.push_back(key); }
    std::sort(voxel_keys.begin(), voxel_keys.end());

    std::unordered_set<uint64_t> store = {};
    std::vector<uint32_t> stamps(positions.size(), 0);
    uint32_t stamp = 0;
    std::vector<std::pair<float, uint32_t>> neighbours = {};
    std::vector<uint32_t> gathered = {};
    std::vector<uint32_t> local = {};
    std::vector<double> coords = {};
    std::unordered_map<uint32_t, uint32_t> slot = {};
    OverviewTriangles local_triangles = {};

    for(const uint64_t voxel_key : voxel_keys){
        // 1. The points of the voxel and their nearest neighbours, gathered again with more neighbours
        //    while the neighbourhood is nearly collinear; then its PCA plane (normal: least variance)
        double values[3] = {0.0, 0.0, 0.0};
        double vectors[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        glm::dvec3 centre(0.0);
        bool is_planar = false;
        for(size_t growth = 1; growth <= OVERVIEW_IMMESH_MAX_GROWTH && !is_planar; growth *= 2){
            stamp++;
            gathered.clear();
            for(const uint32_t id : voxels[voxel_key]){
                tree.nearest(positions[id], nb_neighbours * growth, neighbours);
                for(const auto& [distance2, other] : neighbours){
                    if(stamps[other] == stamp){ continue; }
                    stamps[other] = stamp;
                    gathered.push_back(other);
                }
            }
            if(gathered.size() < 3){ break; }
            centre = glm::dvec3(0.0);
            for(const uint32_t id : gathered){ centre += glm::dvec3(positions[id]); }
            centre /= double(gathered.size());
            double covariance[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for(const uint32_t id : gathered){
                const glm::dvec3 d = glm::dvec3(positions[id]) - centre;
                for(int i = 0; i < 3; i++){ for(int j = 0; j < 3; j++){ covariance[i][j] += d[i] * d[j]; } }
            }
            overviewEigenSymmetric3(covariance, values, vectors);
            is_planar = values[1] >= OVERVIEW_IMMESH_MIN_PLANARITY * values[2] && values[2] > 0.0;
        }
        if(!is_planar){ continue; }
        const glm::dvec3 normal(vectors[0][0], vectors[1][0], vectors[2][0]);
        const glm::dvec3 axis_v(vectors[0][1], vectors[1][1], vectors[2][1]);
        const glm::dvec3 axis_u(vectors[0][2], vectors[1][2], vectors[2][2]);

        // 2. Projection onto the plane, without the off-plane points (ImMesh's commented out "remove off
        //    plane points")
        local.clear();
        coords.clear();
        for(const uint32_t id : gathered){
            const glm::dvec3 d = glm::dvec3(positions[id]) - centre;
            if(max_off_plane > 0.0 && std::abs(glm::dot(d, normal)) > max_off_plane){ continue; }
            local.push_back(id);
            coords.push_back(glm::dot(d, axis_u));
            coords.push_back(glm::dot(d, axis_v));
        }
        if(local.size() < 3){ continue; }

        // 3. 2D Delaunay in the plane, without the triangles with an angle above `immesh_max_angle'. A
        //    triangle is taken from the voxel of its first point (smallest index) only: the neighbourhoods
        //    overlap, and taking every triangle of every voxel doubles the triangles (overlapping where
        //    the local triangulations differ: ~4.5 per point instead of ~2, beyond the budget of the
        //    buffers); ImMesh's own commit (a voxel replaces the earlier triangles among its points)
        //    punches holes on points this sparse
        if(!overviewDelaunay2D(coords, local, local_triangles)){ continue; }
        slot.clear();
        for(uint32_t k = 0; k < local.size(); k++){ slot[local[k]] = k; }
        for(size_t t = 0; t + 2 < local_triangles.size(); t += 3){
            const uint32_t a = slot[local_triangles[t]];
            const uint32_t b = slot[local_triangles[t + 1]];
            const uint32_t c = slot[local_triangles[t + 2]];
            const double max_angle = overviewMaxAngle2D(coords[2 * a], coords[2 * a + 1],
                coords[2 * b], coords[2 * b + 1], coords[2 * c], coords[2 * c + 1]);
            if(max_angle > double(params.immesh_max_angle)){ continue; }
            const uint32_t first = std::min({local_triangles[t], local_triangles[t + 1], local_triangles[t + 2]});
            if(voxel_of[first] != voxel_key){ continue; }
            store.insert(overviewTriangleKey(local_triangles[t], local_triangles[t + 1], local_triangles[t + 2]));
        }
    }

    // At most 2 triangles per edge, the best shaped (smallest largest angle, in 3D) first: the local
    // triangulations of neighbouring voxels disagree, and their overlapping triangles (different colors
    // at nearly the same depth) look speckled. Sorted keys first: the same input gives the same result
    std::vector<uint64_t> sorted_keys(store.begin(), store.end());
    std::sort(sorted_keys.begin(), sorted_keys.end());
    std::vector<std::pair<double, uint64_t>> order = {};
    order.reserve(sorted_keys.size());
    for(const uint64_t key : sorted_keys){
        uint32_t corners[3];
        overviewTriangleFromKey(key, corners);
        const glm::dvec3 a(positions[corners[0]]), b(positions[corners[1]]), c(positions[corners[2]]);
        const auto angle = [](const glm::dvec3& p, const glm::dvec3& q, const glm::dvec3& r){
            const glm::dvec3 u = q - p, v = r - p;
            const double norms = std::sqrt(glm::dot(u, u) * glm::dot(v, v));
            return norms > 0.0 ? std::acos(std::clamp(glm::dot(u, v) / norms, -1.0, 1.0)) : 3.14159265358979323846;
        };
        order.push_back({std::max({angle(a, b, c), angle(b, c, a), angle(c, a, b)}), key});
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& y){ return x.first < y.first; });
    std::unordered_map<uint64_t, uint8_t> edge_uses = {};
    std::vector<uint64_t> keys = {};
    keys.reserve(order.size());
    for(const auto& [max_angle, key] : order){
        uint32_t corners[3];
        overviewTriangleFromKey(key, corners);
        bool is_free = true;
        for(uint32_t e = 0; e < 3 && is_free; e++){
            const auto it = edge_uses.find(overviewEdgeKey(corners[e], corners[(e + 1) % 3]));
            is_free = it == edge_uses.end() || it->second < 2;
        }
        if(!is_free){ continue; }
        for(uint32_t e = 0; e < 3; e++){ edge_uses[overviewEdgeKey(corners[e], corners[(e + 1) % 3])]++; }
        keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());
    result.reserve(3 * keys.size());
    for(const uint64_t key : keys){
        uint32_t corners[3];
        overviewTriangleFromKey(key, corners);
        result.insert(result.end(), {corners[0], corners[1], corners[2]});
    }
    return result;
}

/// Gap filling of the ImMesh method: the Delaunay XY triangles of `positions[ids[k]]' that the triangles
/// of `covering' don't cover (in the XY plane: centroid and middles of the edges) and that are not
/// steep, filtered like Delaunay XY (`max_edge_factor'), appended to `out'
void overviewFillGapsXY(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids,
    const OverviewTriangles& covering, float max_edge_factor, OverviewTriangles& out
){
    OverviewTriangles xy = {};
    if(!overviewDelaunayXY(positions, ids, xy)){ return; }
    OverviewTriangles candidates = {};
    overviewFilterTriangles(positions, xy, max_edge_factor, false, candidates);
    if(candidates.empty()){ return; }

    // The covering triangles in a 64 x 64 grid over the XY bounds of the points (by bounding box)
    constexpr int GRID = 64;
    glm::dvec2 lo(std::numeric_limits<double>::infinity());
    glm::dvec2 hi(-std::numeric_limits<double>::infinity());
    for(const uint32_t id : ids){
        lo = glm::min(lo, glm::dvec2(positions[id].x, positions[id].y));
        hi = glm::max(hi, glm::dvec2(positions[id].x, positions[id].y));
    }
    const glm::dvec2 cell = glm::max((hi - lo) / double(GRID), glm::dvec2(1e-9));
    auto cell_of = [&](double x, double y){
        return glm::ivec2(std::clamp(int((x - lo.x) / cell.x), 0, GRID - 1), std::clamp(int((y - lo.y) / cell.y), 0, GRID - 1));
    };
    std::vector<std::vector<uint32_t>> grid(GRID * GRID);
    for(uint32_t t = 0; t + 2 < covering.size(); t += 3){
        const glm::vec3& a = positions[covering[t]];
        const glm::vec3& b = positions[covering[t + 1]];
        const glm::vec3& c = positions[covering[t + 2]];
        const glm::ivec2 c0 = cell_of(std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}));
        const glm::ivec2 c1 = cell_of(std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}));
        for(int y = c0.y; y <= c1.y; y++){ for(int x = c0.x; x <= c1.x; x++){ grid[y * GRID + x].push_back(t); } }
    }
    auto is_covered = [&](double qx, double qy){
        const glm::ivec2 c = cell_of(qx, qy);
        for(const uint32_t t : grid[c.y * GRID + c.x]){
            const glm::vec3& a = positions[covering[t]];
            const glm::vec3& b = positions[covering[t + 1]];
            const glm::vec3& v = positions[covering[t + 2]];
            auto edge = [&](const glm::vec3& p, const glm::vec3& q){ return double(q.x - p.x) * (qy - p.y) - double(q.y - p.y) * (qx - p.x); };
            const double d0 = edge(a, b), d1 = edge(b, v), d2 = edge(v, a);
            if(!((d0 < 0.0 || d1 < 0.0 || d2 < 0.0) && (d0 > 0.0 || d1 > 0.0 || d2 > 0.0))){ return true; }
        }
        return false;
    };

    for(size_t t = 0; t + 2 < candidates.size(); t += 3){
        const glm::vec3& a = positions[candidates[t]];
        const glm::vec3& b = positions[candidates[t + 1]];
        const glm::vec3& c = positions[candidates[t + 2]];
        // Skipped only if its centroid and the middles of its edges are covered: a triangle that a local
        // one covers in part is still needed for the rest of it
        if(is_covered((double(a.x) + b.x + c.x) / 3.0, (double(a.y) + b.y + c.y) / 3.0)
            && is_covered(0.5 * (double(a.x) + b.x), 0.5 * (double(a.y) + b.y))
            && is_covered(0.5 * (double(b.x) + c.x), 0.5 * (double(b.y) + c.y))
            && is_covered(0.5 * (double(c.x) + a.x), 0.5 * (double(c.y) + a.y))){ continue; }
        const glm::vec3 normal = glm::cross(b - a, c - a);
        const float length = glm::length(normal);
        if(!(length > 0.0f) || std::abs(normal.z) / length < OVERVIEW_IMMESH_FILL_MIN_NORMAL_Z){ continue; }
        out.insert(out.end(), {candidates[t], candidates[t + 1], candidates[t + 2]});
    }
}

/// Scale of the ImMesh method: median distance from the points to their 6th nearest point (positive
/// distances: duplicates are ignored); 0 if there is none. `distances': the distance of every point
float overviewImMeshScale(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids, std::vector<float>& distances){
    distances = overviewKthNeighbourDistances(OverviewKdTree(positions, ids), ids, OVERVIEW_IMMESH_SCALE_NEIGHBOUR);
    std::vector<float> positive = {};
    for(const float distance : distances){ if(distance > 0.0f){ positive.push_back(distance); } }
    return overviewQuantile(positive, 0.5);
}

OverviewFileMesh overviewTriangulateImMesh(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params){
    OverviewFileMesh mesh = {};
    const std::vector<uint32_t> ids = overviewFiniteIds(positions);
    if(ids.size() < 3 || positions.size() >= OVERVIEW_IMMESH_MAX_POINTS){ return mesh; }
    std::vector<float> distances = {};
    const float scale = overviewImMeshScale(positions, ids, distances);
    if(!(scale > 0.0f)){ return mesh; }

    // Isolated points (spikes: noise returns, birds) are dropped: a point a few hundred metres above the
    // ground has the ground as its only neighbours, which drags the PCA plane of its voxel upright
    std::vector<uint32_t> inliers = {};
    if(params.outlier_factor > 0.0f){
        for(size_t i = 0; i < ids.size(); i++){
            if(distances[i] <= OVERVIEW_IMMESH_ISOLATED_FACTOR * scale){ inliers.push_back(ids[i]); }
        }
    } else {
        inliers = ids;
    }

    // Local triangles (edge filter), then the gaps between them
    overviewFilterTriangles(positions, overviewImMesh(positions, inliers, scale, params), params.max_edge_factor, true, mesh.triangles);
    if(params.immesh_fill_gaps){
        const OverviewTriangles covering = mesh.triangles;
        overviewFillGapsXY(positions, inliers, covering, params.max_edge_factor, mesh.triangles);
    }
    overviewFinishFileMesh(positions, mesh);
    return mesh;
}

/////////////////////////////////////////////////////////////////
///////////////////////// BALL PIVOTING /////////////////////////
/////////////////////////////////////////////////////////////////

/// Nearest points of the PCA of a normal (ball pivoting)
constexpr size_t OVERVIEW_BALL_NORMAL_NEIGHBOURS = 10;
/// Seeds: pairs among this many nearest points of a free point
constexpr size_t OVERVIEW_BALL_SEED_NEIGHBOURS = 16;
/// A triangle is within this cosine of the normals of its points (60 degrees)
constexpr float OVERVIEW_BALL_MIN_COS = 0.5f;

/// Unit normals of `positions[ids[k]]' (in `normals', by position index): smallest eigenvector of the
/// covariance of their `k' nearest points, oriented consistently by propagation along the graph of the
/// nearest points, the most parallel normals first (Hoppe et al. 1992), from the highest point of every
/// connected part (oriented up)
void overviewOrientedNormals(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids,
    const OverviewKdTree& tree, size_t k, std::vector<glm::vec3>& normals
){
    normals.assign(positions.size(), glm::vec3(0.0f, 0.0f, 1.0f));
    std::vector<uint32_t> neighbours(positions.size() * k, 0);
    std::vector<uint8_t> nb_neighbours(positions.size(), 0);
    std::vector<std::pair<float, uint32_t>> heap = {};
    for(const uint32_t id : ids){
        tree.nearest(positions[id], k + 1, heap);
        glm::dvec3 centre(0.0);
        for(const auto& [distance2, other] : heap){ centre += glm::dvec3(positions[other]); }
        centre /= double(heap.size());
        double covariance[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for(const auto& [distance2, other] : heap){
            const glm::dvec3 d = glm::dvec3(positions[other]) - centre;
            for(int i = 0; i < 3; i++){ for(int j = 0; j < 3; j++){ covariance[i][j] += d[i] * d[j]; } }
            if(other != id && nb_neighbours[id] < k){ neighbours[id * k + nb_neighbours[id]++] = other; }
        }
        double values[3], vectors[3][3];
        overviewEigenSymmetric3(covariance, values, vectors);
        const glm::vec3 normal{float(vectors[0][0]), float(vectors[1][0]), float(vectors[2][0])};
        const float length = glm::length(normal);
        if(length > 0.0f){ normals[id] = normal / length; }
    }

    // Propagation: highest points first as the starts of the connected parts
    std::vector<uint32_t> starts = ids;
    std::sort(starts.begin(), starts.end(), [&](uint32_t a, uint32_t b){
        return positions[a].z > positions[b].z || (positions[a].z == positions[b].z && a < b);
    });
    std::vector<uint8_t> is_visited(positions.size(), 0);
    using Candidate = std::tuple<float, uint32_t, uint32_t>;   // |cos| between the normals, from, to
    std::priority_queue<Candidate> queue = {};
    for(const uint32_t start : starts){
        if(is_visited[start]){ continue; }
        if(normals[start].z < 0.0f){ normals[start] = -normals[start]; }
        is_visited[start] = 1;
        for(uint32_t n = 0; n < nb_neighbours[start]; n++){
            const uint32_t other = neighbours[start * k + n];
            queue.push({std::abs(glm::dot(normals[start], normals[other])), start, other});
        }
        while(!queue.empty()){
            const auto [weight, from, to] = queue.top();
            queue.pop();
            if(is_visited[to]){ continue; }
            if(glm::dot(normals[from], normals[to]) < 0.0f){ normals[to] = -normals[to]; }
            is_visited[to] = 1;
            for(uint32_t n = 0; n < nb_neighbours[to]; n++){
                const uint32_t other = neighbours[to * k + n];
                if(!is_visited[other]){ queue.push({std::abs(glm::dot(normals[to], normals[other])), to, other}); }
            }
        }
    }
}

/// Ball pivoting (see `OverviewMeshMethod') of `positions[ids[k]]' at the scale of the points (`scale')
OverviewTriangles overviewBallPivot(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& ids,
    float scale, const OverviewMeshParams& params
){
    OverviewTriangles out = {};
    if(ids.size() < 3 || positions.size() >= OVERVIEW_IMMESH_MAX_POINTS || !(scale > 0.0f)){ return out; }
    const OverviewKdTree tree(positions, ids);
    std::vector<glm::vec3> normals = {};
    overviewOrientedNormals(positions, ids, tree, OVERVIEW_BALL_NORMAL_NEIGHBOURS, normals);

    // Edges: number of triangles (at most 2), and for an edge of a single triangle: its direction in
    // that triangle (from) and the third point (the ball pivots around it from there)
    struct EdgeState { uint8_t count = 0; uint32_t from = 0; uint32_t opposite = 0; };
    std::unordered_map<uint64_t, EdgeState> edges = {};
    std::unordered_set<uint64_t> triangles = {};
    std::vector<uint8_t> is_used(positions.size(), 0);
    // Front: edge (from, to) of triangle (from, to, opposite), ball centre of that triangle
    struct FrontEdge { uint32_t from, to, opposite; glm::dvec3 centre; };
    std::deque<FrontEdge> front = {};
    std::vector<std::pair<float, uint32_t>> candidates = {};

    const auto point = [&](uint32_t id){ return glm::dvec3(positions[id]); };
    // Centre of the ball of radius rho through a, b, c on the side of the normal of (a, b, c)
    const auto ball_centre = [&](uint32_t a, uint32_t b, uint32_t c, double rho, glm::dvec3& centre){
        const glm::dvec3 pa = point(a), ab = point(b) - pa, ac = point(c) - pa;
        const glm::dvec3 normal = glm::cross(ab, ac);
        const double normal2 = glm::dot(normal, normal);
        if(!(normal2 > 1e-24 * glm::dot(ab, ab) * glm::dot(ac, ac))){ return false; }
        const glm::dvec3 circumcentre = pa + (glm::cross(normal, ab) * glm::dot(ac, ac) + glm::cross(ac, normal) * glm::dot(ab, ab)) / (2.0 * normal2);
        const glm::dvec3 r = circumcentre - pa;
        const double height2 = rho * rho - glm::dot(r, r);
        if(height2 < 0.0){ return false; }
        centre = circumcentre + normal * (std::sqrt(height2) / std::sqrt(normal2));
        return true;
    };
    // The triangle agrees with the normals of its points: within 60 degrees of each (the paper only asks
    // for the same side; at the foot of walls, the large balls then join the ground to points up the
    // walls: spikes)
    const auto is_compatible = [&](uint32_t a, uint32_t b, uint32_t c){
        const glm::vec3 normal = glm::cross(positions[b] - positions[a], positions[c] - positions[a]);
        const float limit = OVERVIEW_BALL_MIN_COS * glm::length(normal);
        return glm::dot(normal, normals[a]) > limit && glm::dot(normal, normals[b]) > limit && glm::dot(normal, normals[c]) > limit;
    };
    // No other point inside the ball
    const auto is_empty = [&](const glm::dvec3& centre, double rho, uint32_t a, uint32_t b, uint32_t c){
        tree.within(glm::vec3(centre), float(rho * (1.0 - 1e-4)), candidates);
        for(const auto& [distance2, other] : candidates){
            if(other != a && other != b && other != c){ return false; }
        }
        return true;
    };
    // Triangle (a, b, c): kept if every edge has a single other triangle at most, in the opposite
    // direction (consistent orientation)
    const auto add_triangle = [&](uint32_t a, uint32_t b, uint32_t c, const glm::dvec3& centre){
        const uint64_t key = overviewTriangleKey(a, b, c);
        if(triangles.count(key)){ return false; }
        const uint32_t corners[3] = {a, b, c};
        for(uint32_t e = 0; e < 3; e++){
            const auto it = edges.find(overviewEdgeKey(corners[e], corners[(e + 1) % 3]));
            if(it == edges.end() || it->second.count == 0){ continue; }
            if(it->second.count >= 2 || it->second.from == corners[e]){ return false; }
        }
        triangles.insert(key);
        out.insert(out.end(), {a, b, c});
        for(uint32_t e = 0; e < 3; e++){
            const uint32_t from = corners[e], to = corners[(e + 1) % 3], opposite = corners[(e + 2) % 3];
            is_used[from] = 1;
            EdgeState& state = edges[overviewEdgeKey(from, to)];
            if(state.count == 0){
                state = {1, from, opposite};
                front.push_back({from, to, opposite, centre});
            } else {
                state.count = 2;
            }
        }
        return true;
    };
    // The ball on edge (from, to) of triangle (from, to, opposite) rolls over the edge: the first point it
    // touches makes triangle (to, from, k)
    const auto pivot = [&](const FrontEdge& edge, double rho){
        const auto it = edges.find(overviewEdgeKey(edge.from, edge.to));
        if(it == edges.end() || it->second.count != 1){ return; }
        const glm::dvec3 pi = point(edge.from), pj = point(edge.to);
        const glm::dvec3 middle = 0.5 * (pi + pj);
        const glm::dvec3 axis = glm::normalize(pj - pi);
        glm::dvec3 u = edge.centre - middle;
        const double radius = glm::length(u);
        if(!(radius > 0.0)){ return; }
        u /= radius;
        glm::dvec3 w = glm::cross(axis, u);
        if(glm::dot(w, point(edge.opposite) - middle) > 0.0){ w = -w; }   // away from the triangle
        tree.within(glm::vec3(middle), float(2.0 * rho), candidates);
        const std::vector<std::pair<float, uint32_t>> nearby = candidates;
        double best_angle = std::numeric_limits<double>::infinity();
        uint32_t best = 0;
        glm::dvec3 best_centre(0.0);
        const double max_distance2 = 4.0 * rho * rho;
        for(const auto& [distance2, k] : nearby){
            if(k == edge.from || k == edge.to || k == edge.opposite){ continue; }
            const glm::dvec3 pk = point(k);
            if(glm::dot(pk - pi, pk - pi) > max_distance2 || glm::dot(pk - pj, pk - pj) > max_distance2){ continue; }
            glm::dvec3 centre(0.0);
            if(!ball_centre(edge.to, edge.from, k, rho, centre) || !is_compatible(edge.to, edge.from, k)){ continue; }
            const glm::dvec3 d = centre - middle;
            double angle = std::atan2(glm::dot(d, w), glm::dot(d, u));
            if(angle < 0.0){ angle += 2.0 * 3.14159265358979323846; }
            if(angle < best_angle || (angle == best_angle && k < best)){
                best_angle = angle;
                best = k;
                best_centre = centre;
            }
        }
        if(std::isfinite(best_angle) && is_empty(best_centre, rho, edge.to, edge.from, best)){
            add_triangle(edge.to, edge.from, best, best_centre);
        }
    };
    // A first triangle at free point v: pairs of its nearest points, nearest first
    const auto seed = [&](uint32_t v, double rho){
        tree.within(positions[v], float(2.0 * rho), candidates);
        std::sort(candidates.begin(), candidates.end());
        std::vector<uint32_t> nearby = {};
        for(const auto& [distance2, other] : candidates){
            if(other != v && nearby.size() < OVERVIEW_BALL_SEED_NEIGHBOURS){ nearby.push_back(other); }
        }
        for(size_t i = 0; i < nearby.size(); i++){
            for(size_t j = i + 1; j < nearby.size(); j++){
                uint32_t a = nearby[i], b = nearby[j];
                if(glm::dot(glm::cross(positions[a] - positions[v], positions[b] - positions[v]), normals[v]) < 0.0f){ std::swap(a, b); }
                if(!is_compatible(v, a, b)){ continue; }
                if(edges.count(overviewEdgeKey(v, a)) || edges.count(overviewEdgeKey(a, b)) || edges.count(overviewEdgeKey(b, v))){ continue; }
                glm::dvec3 centre(0.0);
                if(!ball_centre(v, a, b, rho, centre) || !is_empty(centre, rho, v, a, b)){ continue; }
                if(add_triangle(v, a, b, centre)){ return true; }
            }
        }
        return false;
    };

    double rho = double(std::max(params.ball_radius_factor, 0.01f)) * double(scale);
    const uint32_t nb_passes = std::clamp<uint32_t>(params.ball_passes, 1, 8);
    for(uint32_t pass = 0; pass < nb_passes; pass++, rho *= 2.0){
        // The open edges of the passes before pivot again with the larger ball (sorted keys: the same
        // input gives the same triangles)
        if(pass > 0){
            std::vector<uint64_t> open = {};
            for(const auto& [key, state] : edges){ if(state.count == 1){ open.push_back(key); } }
            std::sort(open.begin(), open.end());
            for(const uint64_t key : open){
                const EdgeState& state = edges[key];
                const uint32_t to = (uint32_t(key) == state.from) ? uint32_t(key >> 32) : uint32_t(key);
                glm::dvec3 centre(0.0);
                if(ball_centre(state.from, to, state.opposite, rho, centre)){ front.push_back({state.from, to, state.opposite, centre}); }
            }
        }
        const auto expand = [&](){
            while(!front.empty()){
                const FrontEdge edge = front.front();
                front.pop_front();
                pivot(edge, rho);
            }
        };
        expand();
        for(const uint32_t v : ids){
            if(!is_used[v] && seed(v, rho)){ expand(); }
        }
    }
    return out;
}

OverviewFileMesh overviewTriangulateBallPivoting(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params){
    OverviewFileMesh mesh = {};
    const std::vector<uint32_t> ids = overviewFiniteIds(positions);
    if(ids.size() < 3 || positions.size() >= OVERVIEW_IMMESH_MAX_POINTS){ return mesh; }
    std::vector<float> distances = {};
    const float scale = overviewImMeshScale(positions, ids, distances);
    if(!(scale > 0.0f)){ return mesh; }
    // Isolated points dropped, as with ImMesh (their normal would be meaningless)
    std::vector<uint32_t> inliers = {};
    for(size_t i = 0; i < ids.size(); i++){
        if(!(params.outlier_factor > 0.0f) || distances[i] <= OVERVIEW_IMMESH_ISOLATED_FACTOR * scale){ inliers.push_back(ids[i]); }
    }
    const OverviewTriangles triangles = overviewBallPivot(positions, inliers, scale, params);
    // Edges are at most twice the largest ball: only the degenerate triangles go
    overviewFilterTriangles(positions, triangles, 0.0f, true, mesh.triangles);
    overviewFinishFileMesh(positions, mesh);
    return mesh;
}



/////////////////////////////////////////////////////////////////
////////////////////////// AUTO SPLATS //////////////////////////
/////////////////////////////////////////////////////////////////

OverviewFileMesh overviewTriangulateAutoSplats(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params){
    OverviewFileMesh mesh = {};
    const std::vector<uint32_t> ids = overviewFiniteIds(positions);
    if(ids.empty() || positions.size() >= OVERVIEW_SPLAT_FLAG){ return mesh; }
    const size_t k = std::max<uint32_t>(3, params.splat_neighbours);
    const OverviewKdTree tree(positions, ids);

    // Distance to the k-th nearest point (r_k) of every point
    std::vector<float> radii(ids.size(), 0.0f);
    std::vector<std::pair<float, uint32_t>> heap = {};
    for(size_t i = 0; i < ids.size(); i++){
        tree.nearest(positions[ids[i]], k + 1, heap);   // + the point itself
        radii[i] = std::sqrt(heap.front().first);
    }
    std::vector<float> positive = {};
    for(const float radius : radii){ if(radius > 0.0f){ positive.push_back(radius); } }
    const float median_radius = overviewQuantile(positive, 0.5);
    if(!(median_radius > 0.0f)){ return mesh; }

    mesh.triangles.reserve(3 * ids.size());
    for(size_t i = 0; i < ids.size(); i++){
        const uint32_t id = ids[i];
        // Isolated points (spikes) get no splat: it would be huge (Auto Splats clamps them too)
        if(!(radii[i] > 0.0f) || (params.outlier_factor > 0.0f && radii[i] > OVERVIEW_IMMESH_ISOLATED_FACTOR * median_radius)){ continue; }
        tree.nearest(positions[id], k + 1, heap);
        glm::dvec3 centre(0.0);
        for(const auto& [distance2, other] : heap){ centre += glm::dvec3(positions[other]); }
        centre /= double(heap.size());
        double covariance[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for(const auto& [distance2, other] : heap){
            const glm::dvec3 d = glm::dvec3(positions[other]) - centre;
            for(int a = 0; a < 3; a++){ for(int b = 0; b < 3; b++){ covariance[a][b] += d[a] * d[b]; } }
        }
        double values[3], vectors[3][3];
        overviewEigenSymmetric3(covariance, values, vectors);
        OverviewSplat splat = {};
        splat.normal = glm::vec3(float(vectors[0][0]), float(vectors[1][0]), float(vectors[2][0]));
        splat.major_axis = glm::vec3(float(vectors[0][2]), float(vectors[1][2]), float(vectors[2][2]));
        // Auto Splats: r = sqrt(r_k^2 / k) (area per point), minor radius 2 r, major radius from the ratio
        // of the two largest eigenvalues
        const float area_radius = radii[i] / std::sqrt(float(k));
        const double ratio = (values[1] > 0.0) ? std::sqrt(std::max(values[2], 0.0) / values[1]) : 1e30;
        splat.minor_radius = params.splat_radius_factor * area_radius;
        splat.major_radius = splat.minor_radius * float(std::clamp(ratio, 1.0, double(std::max(params.splat_max_anisotropy, 1.0f))));
        uint32_t word_normal = 0, word_shape = 0;
        overviewSplatEncode(splat, word_normal, word_shape);
        mesh.triangles.insert(mesh.triangles.end(), {id | OVERVIEW_SPLAT_FLAG, word_normal, word_shape});
    }
    // No seams: the splats of neighbouring files overlap by themselves
    mesh.edge_scale = mesh.triangles.empty() ? 0.0f : median_radius;
    return mesh;
}


} // namespace


OverviewFileMesh overviewMeshTriangulateFile(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params){
    switch(params.method){
        case OverviewMeshDelaunayXY: return overviewTriangulateDelaunayXY(positions, params);
        case OverviewMeshImMesh: return overviewTriangulateImMesh(positions, params);
        case OverviewMeshBallPivoting: return overviewTriangulateBallPivoting(positions, params);
        case OverviewMeshAutoSplats: return overviewTriangulateAutoSplats(positions, params);
        default: return {};
    }
}


std::vector<uint32_t> overviewMeshTriangulateSeams(const std::vector<OverviewSeamVertex>& vertices,
    const std::vector<float>& group_edge_scales, const OverviewMeshParams& params
){
    std::vector<uint32_t> seams = {};
    if(params.method != OverviewMeshDelaunayXY && params.method != OverviewMeshImMesh && params.method != OverviewMeshBallPivoting){ return seams; }
    if(vertices.size() < 3){ return seams; }

    // At least two files, each with a known scale
    bool has_two_groups = false;
    for(const OverviewSeamVertex& vertex : vertices){
        if(vertex.group >= group_edge_scales.size() || !(group_edge_scales[vertex.group] > 0.0f)){ return seams; }
        has_two_groups = has_two_groups || (vertex.group != vertices.front().group);
    }
    if(!has_two_groups){ return seams; }

    std::vector<glm::vec3> positions(vertices.size());
    for(size_t i = 0; i < vertices.size(); i++){ positions[i] = vertices[i].position; }
    const std::vector<uint32_t> ids = overviewFiniteIds(positions);

    // The seam points of every file triangulated together with the method; only the triangles joining
    // points of at least two files are kept (the others duplicate a file's own surface), with the edge
    // filter relative to the files they join (no other edge filter: the seam points are not a uniform
    // sample, the quantiles of their triangles mean nothing)
    const bool is_3d = params.method != OverviewMeshDelaunayXY;
    auto keep_seams = [&](const OverviewTriangles& triangles, OverviewTriangles& kept){
        for(size_t t = 0; t + 2 < triangles.size(); t += 3){
            const uint32_t i0 = triangles[t], i1 = triangles[t + 1], i2 = triangles[t + 2];
            const uint32_t g0 = vertices[i0].group, g1 = vertices[i1].group, g2 = vertices[i2].group;
            if(g0 == g1 && g1 == g2){ continue; }
            const float scale = std::max({group_edge_scales[g0], group_edge_scales[g1], group_edge_scales[g2]});
            const float max_edge = (params.max_edge_factor > 0.0f) ? params.max_edge_factor * scale : 0.0f;
            if(!overviewIsTriangleKept(positions[i0], positions[i1], positions[i2], max_edge, scale, is_3d)){ continue; }
            kept.insert(kept.end(), {i0, i1, i2});
        }
    };
    OverviewTriangles kept = {};
    if(is_3d){
        // ImMesh: local triangles, then the gaps left between the kept ones (no isolated points to drop:
        // the seam points are vertices of the files' triangles)
        if(ids.size() >= OVERVIEW_IMMESH_MAX_POINTS){ return seams; }
        std::vector<float> distances = {};
        const float scale = overviewImMeshScale(positions, ids, distances);
        if(!(scale > 0.0f)){ return seams; }
        keep_seams(overviewImMesh(positions, ids, scale, params), kept);
        if(params.immesh_fill_gaps){
            OverviewTriangles fill = {};
            overviewFillGapsXY(positions, ids, kept, 0.0f, fill);
            keep_seams(fill, kept);
        }
    } else if(params.method == OverviewMeshBallPivoting){
        if(ids.size() >= OVERVIEW_IMMESH_MAX_POINTS){ return seams; }
        std::vector<float> distances = {};
        const float scale = overviewImMeshScale(positions, ids, distances);
        if(!(scale > 0.0f)){ return seams; }
        keep_seams(overviewBallPivot(positions, ids, scale, params), kept);
    } else {
        OverviewTriangles triangles = {};
        overviewDelaunayXY(positions, ids, triangles);
        keep_seams(triangles, kept);
    }

    seams.reserve(kept.size());
    for(const uint32_t i : kept){ seams.push_back(vertices[i].index); }
    return seams;
}


/////////////////////////////////////////////////////////////////
//////////////////////// COLOR SMOOTHING ////////////////////////
/////////////////////////////////////////////////////////////////

void overviewMeshSmoothColors(const std::vector<glm::vec3>& positions, std::vector<uint32_t>& colors,
    const std::vector<uint32_t>& triangles, const OverviewColorParams& params
){
    const size_t n = positions.size();
    if(params.method == OverviewColorNone || colors.size() != n || n == 0){ return; }
    try {
        std::vector<glm::vec3> rgb(n);
        for(size_t i = 0; i < n; i++){
            rgb[i] = glm::vec3(float(colors[i] & 0xFFu), float((colors[i] >> 8) & 0xFFu), float((colors[i] >> 16) & 0xFFu));
        }
        std::vector<glm::vec3> smoothed = rgb;

        if(params.method == OverviewColorLaplacian || params.method == OverviewColorWeightedLaplacian){
            // Neighbours in the triangles (the splat records and the indices out of range are skipped)
            OverviewTriangles valid = {};
            for(size_t t = 0; t + 2 < triangles.size(); t += 3){
                if((triangles[t] & OVERVIEW_SPLAT_FLAG) || triangles[t] >= n || triangles[t + 1] >= n || triangles[t + 2] >= n){ continue; }
                valid.insert(valid.end(), {triangles[t], triangles[t + 1], triangles[t + 2]});
            }
            const std::vector<std::pair<uint32_t, uint32_t>> edges = overviewUniqueEdges(valid);
            if(edges.empty()){ return; }
            std::vector<float> lengths(edges.size(), 0.0f);
            for(size_t e = 0; e < edges.size(); e++){ lengths[e] = glm::length(positions[edges[e].first] - positions[edges[e].second]); }
            std::vector<float> sorted_lengths = lengths;
            const float sigma = overviewQuantile(sorted_lengths, 0.5);
            // Weights: 1, or a Gaussian of the edge length (sigma: the median edge length)
            std::vector<float> weights(edges.size(), 1.0f);
            if(params.method == OverviewColorWeightedLaplacian && sigma > 0.0f && std::isfinite(sigma)){
                for(size_t e = 0; e < edges.size(); e++){
                    const float x = lengths[e] / sigma;
                    weights[e] = std::isfinite(x) ? std::exp(-x * x) : 0.0f;
                }
            }
            const uint32_t nb_iterations = std::clamp<uint32_t>(params.iterations, 1, 64);
            std::vector<glm::vec3> sums(n);
            std::vector<float> totals(n);
            for(uint32_t iteration = 0; iteration < nb_iterations; iteration++){
                std::fill(sums.begin(), sums.end(), glm::vec3(0.0f));
                std::fill(totals.begin(), totals.end(), 0.0f);
                for(size_t e = 0; e < edges.size(); e++){
                    const auto [a, b] = edges[e];
                    sums[a] += weights[e] * smoothed[b];
                    sums[b] += weights[e] * smoothed[a];
                    totals[a] += weights[e];
                    totals[b] += weights[e];
                }
                for(size_t i = 0; i < n; i++){
                    if(totals[i] > 0.0f){ smoothed[i] = 0.5f * (smoothed[i] + sums[i] / totals[i]); }
                }
            }
        } else if(params.method == OverviewColorGaussianKnn){
            // Gaussian mean of the k nearest points, sigma: median distance to the k-th nearest point
            const std::vector<uint32_t> ids = overviewFiniteIds(positions);
            if(ids.size() < 2){ return; }
            const size_t k = std::max<uint32_t>(2, params.neighbours);
            const OverviewKdTree tree(positions, ids);
            // Neighbourhoods in one array: k entries per point (fewer if there are fewer points)
            std::vector<std::pair<float, uint32_t>> neighbourhoods(ids.size() * k);
            std::vector<uint32_t> counts(ids.size(), 0);
            std::vector<std::pair<float, uint32_t>> heap = {};
            std::vector<float> farthest = {};
            farthest.reserve(ids.size());
            for(size_t i = 0; i < ids.size(); i++){
                tree.nearest(positions[ids[i]], k, heap);
                const float distance = std::sqrt(heap.front().first);
                if(distance > 0.0f){ farthest.push_back(distance); }
                counts[i] = static_cast<uint32_t>(heap.size());
                std::copy(heap.begin(), heap.end(), neighbourhoods.begin() + i * k);
            }
            const float sigma = overviewQuantile(farthest, 0.5);
            if(!(sigma > 0.0f)){ return; }
            for(size_t i = 0; i < ids.size(); i++){
                glm::vec3 sum(0.0f);
                float total = 0.0f;
                for(uint32_t j = 0; j < counts[i]; j++){
                    const auto& [distance2, other] = neighbourhoods[i * k + j];
                    const float weight = std::exp(-distance2 / (sigma * sigma));
                    sum += weight * rgb[other];
                    total += weight;
                }
                if(total > 0.0f){ smoothed[ids[i]] = sum / total; }
            }
        }

        for(size_t i = 0; i < n; i++){
            const glm::vec3 c = glm::clamp(smoothed[i], glm::vec3(0.0f), glm::vec3(255.0f)) + 0.5f;
            colors[i] = (colors[i] & 0xFF000000u) | uint32_t(c.x) | (uint32_t(c.y) << 8) | (uint32_t(c.z) << 16);
        }
    } catch(...){
        // Out of memory: the colors are left as they are
    }
}



/////////////////////////////////////////////////////////////////
///////////////////////// SPLAT PACKING /////////////////////////
/////////////////////////////////////////////////////////////////

void overviewSplatEncode(const OverviewSplat& splat, uint32_t& word_normal, uint32_t& word_shape){
    // Octahedral normal, 2 x 16-bit signed (same decoding as `overviewMeshDecodeSplat')
    glm::vec3 normal = splat.normal;
    const float length = glm::length(normal);
    normal = (length > 0.0f && std::isfinite(length)) ? normal / length : glm::vec3(0.0f, 0.0f, 1.0f);
    const float l1 = std::abs(normal.x) + std::abs(normal.y) + std::abs(normal.z);
    float ox = normal.x / l1, oy = normal.y / l1;
    if(normal.z < 0.0f){
        const float sx = (ox >= 0.0f) ? 1.0f : -1.0f, sy = (oy >= 0.0f) ? 1.0f : -1.0f;
        const float fx = (1.0f - std::abs(oy)) * sx, fy = (1.0f - std::abs(ox)) * sy;
        ox = fx;
        oy = fy;
    }
    const int32_t qx = int32_t(std::lround(std::clamp(ox, -1.0f, 1.0f) * 32767.0f));
    const int32_t qy = int32_t(std::lround(std::clamp(oy, -1.0f, 1.0f) * 32767.0f));
    word_normal = (uint32_t(qx) & 0xFFFFu) | ((uint32_t(qy) & 0xFFFFu) << 16);

    // The decoded normal and its tangent frame (Duff et al. 2017), as the device sees them
    float dx = float(int16_t(word_normal & 0xFFFFu)) / 32767.0f;
    float dy = float(int16_t(word_normal >> 16)) / 32767.0f;
    const float dz = 1.0f - std::abs(dx) - std::abs(dy);
    if(dz < 0.0f){
        const float sx = (dx >= 0.0f) ? 1.0f : -1.0f, sy = (dy >= 0.0f) ? 1.0f : -1.0f;
        const float fx = (1.0f - std::abs(dy)) * sx, fy = (1.0f - std::abs(dx)) * sy;
        dx = fx;
        dy = fy;
    }
    const glm::vec3 decoded = glm::normalize(glm::vec3(dx, dy, dz));
    const float sign = (decoded.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + decoded.z);
    const float b = decoded.x * decoded.y * a;
    const glm::vec3 b1(1.0f + sign * decoded.x * decoded.x * a, sign * b, -sign * decoded.x);
    const glm::vec3 b2(b, sign + decoded.y * decoded.y * a, -decoded.y);

    // Angle of the major axis in that frame, in [0, pi) (an ellipse is symmetric)
    double angle = std::atan2(double(glm::dot(splat.major_axis, b2)), double(glm::dot(splat.major_axis, b1)));
    if(!std::isfinite(angle)){ angle = 0.0; }
    if(angle < 0.0){ angle += 3.14159265358979323846; }
    const uint32_t q_angle = uint32_t(std::lround(angle / 3.14159265358979323846 * 256.0)) & 0xFFu;
    const float minor = (splat.minor_radius > 0.0f && std::isfinite(splat.minor_radius)) ? splat.minor_radius : 0.0f;
    const float ratio = (minor > 0.0f) ? std::clamp(splat.major_radius / minor, 1.0f, 4.0f) : 1.0f;
    const uint32_t q_ratio = uint32_t(std::lround((ratio - 1.0f) / 3.0f * 255.0f));
    const uint32_t q_radius = (minor > 0.0f)
        ? uint32_t(std::clamp(std::lround((std::log2(double(minor)) + 32.0) * 1024.0), 0L, 65535L))
        : 0u;
    word_shape = q_radius | (q_ratio << 16) | (q_angle << 24);
}
