#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

/// Overview surface: the chunk points of every dropped file are triangulated as soon as they are read,
/// and the triangles are drawn until the regular batches of their region are inserted in the octree
/// (see `LoaderGpuVersion::initMesh' and `kernel_draw_overview_mesh' in render.cu)
/// CPU part only (no CUDA): the triangulation of the chunk points of a file, and the seams between the
/// files of a drop, and the smoothing of the colors of a drop. Methods (`OverviewMeshMethod',
/// `OocSimLodSettings::OVERVIEW_MESH_METHOD'):
///  - Delaunay XY: LidarScout's first stage without its network, a 2D Delaunay triangulation of the
///    points in the XY plane (a 2.5D surface: terrain)
///  - ImMesh-based (Lin et al., "ImMesh: An Immediate LiDAR Localization and Meshing Framework", T-RO
///    2023, github.com/hku-mars/ImMesh): its voxel-wise meshing on one file at a time, every voxel
///    gathers its points and their nearest neighbours, projects them onto their PCA plane and
///    triangulates them in 2D. Local planes: true 3D surfaces (facades, objects). Adapted to chunk
///    points, which are sparse and irregular (one point per 50000, clustered along the flight lines)
///    where ImMesh expects dense scans:
///     . scale: median distance to the 6th nearest point (the nearest one is far too small on
///       clustered points), voxels of `immesh_voxel_factor' scales
///     . neighbourhoods: the `immesh_max_neighbours' nearest points, without ImMesh's radius limit
///       (which left most of the voxels with too few points), doubled up to twice while they are
///       nearly collinear (points along a flight line: the PCA plane would be wrong)
///     . a triangle is taken from the voxel of its first point only: ImMesh's commit (a voxel removes
///       the earlier triangles among its points that it doesn't reproduce) punched holes on such sparse
///       points, and taking every triangle of every voxel overlapped them (twice as many triangles)
///     . isolated points (6th nearest point beyond 4 scales: spikes) are dropped, unless
///       `outlier_factor' is 0: they would drag the PCA plane of their voxel upright
///     . the gaps left between the neighbourhoods (large on chunk points) are filled with the Delaunay
///       XY triangles that no local triangle covers, unless they are steeper than 60 degrees (they would
///       make "tents" from the ground up to the walls) (`immesh_fill_gaps')
///     . at most 2 triangles per edge, the best shaped first: the local triangulations of neighbouring
///       voxels disagree and overlap (overlapping triangles of different colors at nearly the same depth
///       look speckled)
///    A temporary surface: where the local planes are unreliable, fewer triangles rather than wrong ones
///  - Ball pivoting (Bernardini et al., "The Ball-Pivoting Algorithm for Surface Reconstruction", TVCG
///    1999): a ball of radius r rolls over the points, every three points it touches without containing
///    another one make a triangle (if it is within 60 degrees of their normals: no spikes from the ground
///    up the walls); several passes with a ball twice as large each time. Normals from the
///    PCA of the nearest points, oriented consistently by propagation (Hoppe et al. 1992). No gap
///    filling: where the ball falls through, the file stays open (as tried by LidarScout)
///  - Auto splats (Preiner et al., "Auto Splats: Dynamic Point Cloud Visualization on the GPU", EGPGV
///    2012), computed once per file instead of every frame: every point gets an opaque ellipse in the
///    PCA plane of its nearest points, sized by their distance; no triangle at all (records with
///    `OVERVIEW_SPLAT_FLAG', see `overviewSplatEncode')

/// Same values as `OocSimLodSettings::OVERVIEW_MESH_*' (the settings header is also compiled as
/// device code: it can't include this one)
enum OverviewMeshMethod : uint32_t {
    OverviewMeshNone = 0,
    OverviewMeshDelaunayXY = 1,
    OverviewMeshImMesh = 2,
    OverviewMeshBallPivoting = 3,
    OverviewMeshAutoSplats = 4,
};

/// A record of the triangle buffer is a splat when its first word has this bit (the index of its vertex in
/// the other bits); its two other words are the packed normal and the packed radii and orientation (see
/// `overviewSplatEncode'). The vertex indices of the triangles stay below it
constexpr uint32_t OVERVIEW_SPLAT_FLAG = 0x80000000u;

struct OverviewMeshParams {
    uint32_t method = OverviewMeshDelaunayXY;   // `OverviewMeshMethod'
    /// Both: a triangle with an edge (in 3D) longer than this many times the 95th percentile of the edge
    /// lengths is dropped: only the extreme slivers along the outline of a file. Not the median: on chunk
    /// points the gaps of the sampling are as long as the real empty areas (water), any tighter limit
    /// cuts holes in the land; the triangles over water disappear with their batches anyway. 0 = no limit
    float max_edge_factor = 3.0f;
    /// Delaunay XY: a point further than this many times the median edge length from the median height
    /// of its Delaunay neighbours is dropped. ImMesh: a point further than this many times the scale
    /// from the PCA plane of a voxel is not triangulated by that voxel. 0 = every point is kept
    float outlier_factor = 1.0f;
    /// ImMesh: voxel side, in scales (median distance to the 6th nearest point)
    float immesh_voxel_factor = 1.0f;
    /// ImMesh: neighbours of every point of a voxel (the nearest ones)
    uint32_t immesh_max_neighbours = 20;
    /// ImMesh: a triangle with an angle above this (degrees, in the projection plane) is dropped
    float immesh_max_angle = 170.0f;
    /// ImMesh: fill the gaps between the local triangulations with Delaunay XY triangles
    bool immesh_fill_gaps = true;
    /// Ball pivoting: radius of the first ball, in scales (median distance to the 6th nearest point), and
    /// number of passes (each with a ball twice as large)
    float ball_radius_factor = 0.5f;
    uint32_t ball_passes = 4;
    /// Auto splats: nearest points of every splat (k), radius factor (the minor radius of a splat is this
    /// x sqrt(r_k^2 / k), r_k: distance to the k-th nearest point; 2 in the paper), and largest ratio of
    /// the major to the minor radius (1: disks)
    uint32_t splat_neighbours = 10;
    float splat_radius_factor = 2.0f;
    float splat_max_anisotropy = 2.0f;
};

/// Triangulation of the chunk points of one file
struct OverviewFileMesh {
    /// Kept triangles: indices into the points of the file, 3 per triangle (auto splats: one splat record
    /// of 3 words per point instead, see `OVERVIEW_SPLAT_FLAG')
    std::vector<uint32_t> triangles = {};
    /// Points on the boundary of the kept triangles (tile outline, holes left by the filters) and their
    /// neighbours in the triangles, sorted, each once: the seams between the files are made from them.
    /// The neighbours too: the outline of a file is long edges between few points, and the seams (an
    /// unconstrained triangulation) would cut across them, leaving holes along the files' borders
    std::vector<uint32_t> boundary = {};
    /// Scale of the triangles: 95th percentile of their edge lengths (the limit of the seams joining
    /// the file); 0 if the file could not be triangulated
    float edge_scale = 0.0f;
};

/// Triangulate the chunk points of a file with `params.method' (`OverviewMeshNone': nothing)
///  Delaunay XY:
///   1. 2D Delaunay of the points in the XY plane (relative to their centre, in double precision)
///   2. if `outlier_factor' > 0: the points far from the median height of their Delaunay neighbours (at
///      least 3) are dropped, and the others are triangulated again (a chunk point is an arbitrary
///      point of the cloud: it can be a noise return far above or below the surface)
///   3. edge filter (`max_edge_factor')
///  ImMesh: see `OverviewMeshMethod'; with the edge filter
///  Ball pivoting, auto splats: see `OverviewMeshMethod'
/// Points that are not finite are ignored. Never throws: a file that can't be triangulated gets no
/// triangle
OverviewFileMesh overviewMeshTriangulateFile(const std::vector<glm::vec3>& positions, const OverviewMeshParams& params);

/// A boundary point of a file, for the seams
struct OverviewSeamVertex {
    glm::vec3 position = glm::vec3(0.0f);
    uint32_t group = 0;     // file of the point (index into the edge scales of `overviewMeshTriangulateSeams')
    uint32_t index = 0;     // index returned in the seam triangles (its global vertex index)
};

/// Seams between the files of a drop (Delaunay XY, ImMesh, ball pivoting; none for the splats): the
/// boundary points of every file are triangulated together with the same method, and only the triangles joining points of at least two files are kept (the others
/// duplicate a file's own surface), with the edge filter (limit: `max_edge_factor' x the largest
/// edge scale of the files of the triangle)
/// Returns the `index' of the points, 3 per triangle. Never throws
std::vector<uint32_t> overviewMeshTriangulateSeams(const std::vector<OverviewSeamVertex>& vertices,
    const std::vector<float>& group_edge_scales, const OverviewMeshParams& params);

/// Smoothing of the colors of a drop's vertices (`OocSimLodSettings::OVERVIEW_MESH_COLOR_SMOOTHING')
enum OverviewColorSmoothing : uint32_t {
    OverviewColorNone = 0,                // colors of the chunk points
    OverviewColorLaplacian = 1,           // mean of the neighbours in the triangles (seams included)
    OverviewColorWeightedLaplacian = 2,   // same, Gaussian weights of the edge lengths
    OverviewColorGaussianKnn = 3,         // Gaussian mean of the nearest points (independent of the triangles)
};

struct OverviewColorParams {
    uint32_t method = OverviewColorNone;   // `OverviewColorSmoothing'
    /// Laplacians: iterations of c <- (c + mean of the neighbours) / 2
    uint32_t iterations = 2;
    /// Gaussian kNN: nearest points (the point itself included)
    uint32_t neighbours = 8;
};

/// Smooth the colors (`colors[i]' of `positions[i]': R | G << 8 | B << 16, the 4th byte is kept as it is)
/// with `params.method'. `triangles': 3 vertex indices per record, the records with `OVERVIEW_SPLAT_FLAG'
/// are ignored (the laplacians change nothing without triangles). Never throws (colors unchanged if
/// memory runs out)
void overviewMeshSmoothColors(const std::vector<glm::vec3>& positions, std::vector<uint32_t>& colors,
    const std::vector<uint32_t>& triangles, const OverviewColorParams& params);

/// A splat record, after its first word (see `OVERVIEW_SPLAT_FLAG')
struct OverviewSplat {
    glm::vec3 normal = glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec3 major_axis = glm::vec3(1.0f, 0.0f, 0.0f);    // unit, orthogonal to the normal
    float major_radius = 0.0f;
    float minor_radius = 0.0f;
};

/// Packed words 1 and 2 of a splat record: the normal (octahedral, 2 x 16 bits), and the minor radius
/// (16 bits, logarithmic: 1/1024 of an octave), the ratio major / minor (8 bits, 1 to 4) and the angle
/// of the major axis in the tangent frame of the normal (8 bits, 0 to pi; the frame of Duff et al.,
/// "Building an Orthonormal Basis, Revisited", JCGT 2017). Decoded by `overviewMeshDecodeSplat'
/// (overviewMeshRaster.cuh, device code)
void overviewSplatEncode(const OverviewSplat& splat, uint32_t& word_normal, uint32_t& word_shape);
