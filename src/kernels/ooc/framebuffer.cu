#include "utils.cuh"

// Framebuffer utilities that are not part of the octree renderer (render.cu): screenshots and the
// conversions between the color buffers and the tensors of the hole-filling network (neural.cpp)
// (moved unchanged from the former render.cu)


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
