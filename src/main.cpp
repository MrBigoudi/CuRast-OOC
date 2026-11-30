// CuRast includes
#include <cstdio>
#include <format>
#include <print>
#include <filesystem>
#include <string>
#include <queue>
#include <vector>
#include <algorithm>
#include <execution>
#include <thread>
#include <unordered_set>

#include "unsuck.hpp"

#include "cuda.h"
#include "cuda_runtime.h"
#include "CudaModularProgram.h"
#include "CudaVulkanSharedMemory.h"
#include "VulkanCudaSharedMemory.h"
#include "jpeg/JPEGIndexer.h"

#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/matrix_decompose.hpp>

#include "Runtime.h"
#include "stb/stb_image.h"
#include "stb/stb_image_write.h"
#include "json/json.hpp"
#include "CuRast.h"
#include "MappedFile.h"
#include "GLTFLoader.h"
#include "LargeGlbLoader.h"
#include "PlyLoader.h"
#include "laszip/laszip_api.h"
#include "CuRast_render.h"



CUcontext context;


void initCuda() {
	cuInit(0);
	CUctxCreateParams creation_params = {};
	cuDeviceGet(&CURuntime::device, 0);
	cuCtxCreate(&context, &creation_params, 0, CURuntime::device);
}



bool isPointCloudFile(const string& file){
	return iEndsWith(file, ".las") || iEndsWith(file, ".laz");
}

void fileDropCallback(vector<string> files){	
	for(string& file : files){
		if(isPointCloudFile(file)){
			println("File `{}' dropped", file);
		}
	}
}



void initApp(CuRast* instance, CUcontext* context) {
	// Init CuRast
	initCuda();
	VKRenderer::init();
	CuRast::setup();

	// Init custom callbacks
	VKRenderer::onFileDrop([&](vector<string> files){fileDropCallback(files);});
}



void update(CuRast* instance, CUcontext* context){
	instance->update();

	// DeviceState* state = instance->deviceState;
	// double stage1_millies = double(state->nanotime_stage_1 - state->nanotime_start) / 1'000'000.0;
	// double stage2_millies = double(state->nanotime_stage_2 - state->nanotime_stage_1) / 1'000'000.0;
	// double stage3_millies = double(state->nanotime_stage_3 - state->nanotime_stage_2) / 1'000'000.0;
	// Runtime::debugValues["stage 1"] = format("{:.3f}", stage1_millies);
	// Runtime::debugValues["stage 2"] = format("{:.3f}", stage2_millies);
	// Runtime::debugValues["stage 3"] = format("{:.3f}", stage3_millies);
}



void clean(std::vector<std::thread*> all_threads){
	for(std::thread* thread : all_threads){
		if(thread){
			thread->join();
			delete(thread);
		}
	}

	cudaDeviceSynchronize();
	VKRenderer::destroy();
}



int main(int argc, char** argv){
	try {
		// Initialisation
		initApp(CuRast::instance, &context);

		// Main loop
		VKRenderer::loop(
			[&]() { update(CuRast::instance, &context); },
			[&]() { CuRast::instance->render(); },
			[&]() { CuRast::instance->postFrame(); }
		);

	} catch(int) {
	}
}