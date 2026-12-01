cmake_minimum_required(VERSION 3.5)

set(TARGET_NAME CuRast) 
project(${TARGET_NAME} LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# nvcc may need an older host compiler than the C++ compiler, e.g. CUDA 12.x only
# supports GCC <= 14 (-DCMAKE_CUDA_HOST_COMPILER=g++-14) while CMAKE_CXX_COMPILER is GCC 15.
# The executable is linked by the C++ compiler, so do not add the library directories of
# nvcc's host compiler: they would link its older libstdc++ instead of the C++ compiler's.
if (CMAKE_CUDA_HOST_COMPILER AND NOT CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
	set(CURAST_CUDA_LINK_DIRECTORIES "")
	foreach(dir IN LISTS CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES)
		if (dir IN_LIST CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES OR dir IN_LIST CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
			list(APPEND CURAST_CUDA_LINK_DIRECTORIES "${dir}")
		endif()
	endforeach()
	set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES ${CURAST_CUDA_LINK_DIRECTORIES})
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/common.cmake)

# --------------------------------------------------------
# Build options
# --------------------------------------------------------
# CURAST_LEGACY_GPU: build for GPUs older than Turing (e.g. Pascal / GTX 10xx).
#   - requires a CUDA 12.x toolkit (CUDA 13 dropped Maxwell, Pascal and Volta)
#   - disables the LibTorch neural network (CURAST_ENABLE_NEURAL)
#   - nvcc-compiled .cu files target sm_61 by default (see CURAST_CUDA_ARCHITECTURES)
option(CURAST_LEGACY_GPU "Build for GPUs older than Turing (Pascal, GTX 10xx) with a CUDA 12.x toolkit, without LibTorch" OFF)
include(CMakeDependentOption)
cmake_dependent_option(CURAST_ENABLE_NEURAL "Build the LibTorch neural hole filling (needs LibTorch in libs/libtorch)" ON
	"NOT CURAST_LEGACY_GPU" OFF)

if (CURAST_LEGACY_GPU)
	# cuMemcpyBatchAsync needs CUDA 12.8
	set(CURAST_CUDA_MIN_VERSION 12.8)
	set(CURAST_DEFAULT_CUDA_ARCHITECTURES 61)
else()
	set(CURAST_CUDA_MIN_VERSION 13.1)
	set(CURAST_DEFAULT_CUDA_ARCHITECTURES 86;120)
endif()

# Architectures of the .cu files compiled by nvcc at build time. The kernels compiled
# at runtime with NVRTC always target the GPU in use.
if (NOT DEFINED CURAST_CUDA_ARCHITECTURES)
	set(CURAST_CUDA_ARCHITECTURES ${CURAST_DEFAULT_CUDA_ARCHITECTURES})
endif()

message(STATUS "CURAST_LEGACY_GPU:            ${CURAST_LEGACY_GPU}")
message(STATUS "CURAST_ENABLE_NEURAL:         ${CURAST_ENABLE_NEURAL}")
message(STATUS "CURAST_CUDA_ARCHITECTURES:    ${CURAST_CUDA_ARCHITECTURES}")

# Libtorch
if (CURAST_ENABLE_NEURAL)
	if (WIN32)
	    set(LIBTORCH_DIR "${CMAKE_SOURCE_DIR}/libs/libtorch/windows/libtorch")
	elseif (LINUX)
	    set(LIBTORCH_DIR "${CMAKE_SOURCE_DIR}/libs/libtorch/linux/libtorch")
	endif()

	list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}")
	find_package(Torch REQUIRED)
	message(STATUS "LibTorch found: ${Torch_DIR}")
	message(STATUS "LibTorch libraries: ${TORCH_LIBRARIES}")
endif()



# Paths to TurboJPEG
if (WIN32)
	set(TURBOJPEG_LIBRARY "${CMAKE_SOURCE_DIR}/libs/jpg/turbojpeg-static.lib")
endif()
if (LINUX)
	find_path(TURBOJPEG_INCLUDE_DIR
		NAMES turbojpeg.h
	)
	find_library(TURBOJPEG_LIBRARY
		NAMES turbojpeg
	)
	find_package(TBB REQUIRED)
endif()

# --------------------------------------------------------
# Source files (C++ and CUDA)
# --------------------------------------------------------
file(GLOB PROJECT_SOURCES CONFIGURE_DEPENDS 
	src/*.[ch]pp
	src/*.cu
	src/ooc_structures/*.[ch]pp
	src/kernels/textureTools.cu
	src/kernels/lines.cu
	#src/kernels/rasterization_utils.cu
)

if (NOT CURAST_ENABLE_NEURAL)
	list(FILTER PROJECT_SOURCES EXCLUDE REGEX ".*/ooc_structures/neural\\.cpp$")
endif()

add_executable(${TARGET_NAME} ${PROJECT_SOURCES})
if (MSVC)
	target_compile_options(${TARGET_NAME} PRIVATE
		$<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler /Zc:preprocessor>
	)
endif()
target_compile_definitions(${TARGET_NAME} PUBLIC
	IMGUI_DEFINE_MATH_OPERATORS
	_HAS_STD_BYTE=0
)
if (CURAST_ENABLE_NEURAL)
	target_compile_definitions(${TARGET_NAME} PRIVATE CURAST_WITH_NEURAL=1)
else()
	target_compile_definitions(${TARGET_NAME} PRIVATE CURAST_WITH_NEURAL=0)
endif()
if (WIN32)
	target_compile_definitions(${TARGET_NAME} PUBLIC VK_USE_PLATFORM_WIN32_KHR)
	set_property(TARGET ${TARGET_NAME} PROPERTY VS_DEBUGGER_WORKING_DIRECTORY "$(SolutionDir)..")
endif()

target_compile_definitions(${TARGET_NAME}
    PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

# Include paths
target_include_directories(${TARGET_NAME} PRIVATE
	./src
	./libs
	./libs/container_hash/include
	${TURBOJPEG_INCLUDE_DIR}
)

set(MY_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
add_subdirectory(libs/laszip)
set(CMAKE_BUILD_TYPE "${MY_BUILD_TYPE}" CACHE STRING "" FORCE)


if (WIN32)
	target_link_libraries(${TARGET_NAME} PRIVATE 
		${TURBOJPEG_LIBRARY}
		laszip
	)
elseif (LINUX)
	target_link_libraries(${TARGET_NAME} PRIVATE 
		${TURBOJPEG_LIBRARY}
		laszip
		stdc++exp
		TBB::tbb
	)
endif()
if (CURAST_ENABLE_NEURAL)
	target_link_libraries(${TARGET_NAME} PRIVATE ${TORCH_LIBRARIES})
endif()

# Add other third-party libs
ADD_CUDA(${TARGET_NAME})
ADD_VULKAN(${TARGET_NAME})
ADD_GLM(${TARGET_NAME})
ADD_IMGUI(${TARGET_NAME})

# --------------------------------------------------------
# CUDA configuration
# --------------------------------------------------------
# Choose GPU architectures (adjust for your machine)
# set(CMAKE_CUDA_ARCHITECTURES 75 86 89 90)
set_property(TARGET ${TARGET_NAME}
    PROPERTY CUDA_ARCHITECTURES ${CURAST_CUDA_ARCHITECTURES})

# Enable separable compilation (for multi-file CUDA builds)
set_target_properties(${TARGET_NAME} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Treat warnings as errors (optional)
# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Werror all-warnings")

# set proper startup project
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${TARGET_NAME})







# Second project
add_executable(PlyToGlb 
	src/tools/PlyToGlb.cpp
	src/unsuck_platform_specific.cpp
)


if (CURAST_ENABLE_NEURAL)
	if (WIN32)
	    add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
	        COMMAND ${CMAKE_COMMAND} -E copy_directory
	            "${LIBTORCH_DIR}/bin"
	            "$<TARGET_FILE_DIR:${TARGET_NAME}>"
	    )
	elseif (LINUX)
	    set_target_properties(${TARGET_NAME} PROPERTIES
	        BUILD_RPATH "${LIBTORCH_DIR}/lib"
	    )
	endif()
endif()


# target_include_directories(PlyToGlb PRIVATE libs/glm)
target_include_directories(PlyToGlb PRIVATE
	./src
	./libs
)
if (WIN32)
	target_link_libraries(PlyToGlb PRIVATE glfw)
elseif (LINUX)
	target_link_libraries(PlyToGlb PRIVATE glfw TBB::tbb)
endif()