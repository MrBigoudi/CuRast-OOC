#pragma once

#include "gpuVersion.h"
#include "../kernels/ooc/RenderInterface.h"

/// What the renderer shows in the overlay / stats (main thread)
struct RendererStats {
    /// Last statistics of the device (level of detail, render cache), read back asynchronously
    CRenderStats device = {};
    /// Streaming: nodes / bytes uploaded since the start, uploads in progress, recent rate
    uint64_t nb_uploaded_nodes = 0;
    uint64_t nb_uploaded_bytes = 0;
    uint32_t nb_uploads_in_flight = 0;
    uint32_t nb_nodes_in_flight = 0;
    double upload_bytes_per_second = 0.0;
};

/// Renderer of the out-of-core octree (host side, main thread): see RenderInterface.h for the principles
///  - every frame: the level of detail kernels, the maintenance of the render cache and the draws of
///    the cut and of the points not in the octree yet (render.cu)
///  - streaming: the requests of the level of detail are read back; the most important ones are read
///    from host RAM / disk by reader threads into a pinned staging buffer (one per upload slot), copied
///    to the device on a copy stream, and appended to the render cache by `kernel_render_cache_commit'
///    (on the default stream, after the copy). `RENDER_NB_UPLOAD_SLOTS' uploads overlap
///    (reading / copying / committing)
/// IO: a node is read once when it enters the render cache and then only for what it gains (usually
/// nothing: the eviction pass appends on the device what a cached node sends to the host); only the
/// nodes the level of detail needs (and, when the cache has room, the ones it will likely need next) are
/// read, the most important first. Memory: the render cache (device) and the staging buffers (pinned)
/// are allocated once
struct OctreeRenderer {
    static void init();
    static void destroy();
    /// Wait for the reader threads (they use the host RAM nodes and the staging buffers)
    static void waitForReaders();
    /// Draw the frame into `target' (after the octree update of the frame)
    static void render(RenderTarget& target);

    static inline RendererStats stats = {};

    private:
        static void launchLevelOfDetail();
        static void drawCut();
        static void drawNotInsertedPoints();
        static void updateStreaming();
        static void updateStats();
};
