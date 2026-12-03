# delaunator-cpp

2D Delaunay triangulation (sweep-hull, port of mapbox/delaunator), used by the overview surface
(`src/ooc_structures/overviewMesh.cpp`, header-only mode: `delaunator-header-only.hpp`). Kept in its own
subfolder: CMake only globs `src/ooc_structures/*.[ch]pp`, so `delaunator.cpp` is not compiled on its own (it is
included by `delaunator-header-only.hpp`).

Vendored unmodified from https://github.com/abellgithub/delaunator-cpp (the maintained fork used by
PDAL), commit 21687ad "Handle degenerate cases." (2025-04-18), files `include/delaunator.hpp`,
`include/delaunator.cpp`, `include/delaunator-header-only.hpp` and `LICENSE` (MIT).
