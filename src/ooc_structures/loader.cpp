#include "loader.h"
#include "overviewMesh.h"

// The settings header is also compiled as device code: it can't include overviewMesh.h
static_assert(OocSimLodSettings::OVERVIEW_MESH_NONE == OverviewMeshNone, "OVERVIEW_MESH_NONE");
static_assert(OocSimLodSettings::OVERVIEW_MESH_DELAUNAY_XY == OverviewMeshDelaunayXY, "OVERVIEW_MESH_DELAUNAY_XY");
static_assert(OocSimLodSettings::OVERVIEW_MESH_IMMESH == OverviewMeshImMesh, "OVERVIEW_MESH_IMMESH");
static_assert(OocSimLodSettings::OVERVIEW_MESH_BALL_PIVOTING == OverviewMeshBallPivoting, "OVERVIEW_MESH_BALL_PIVOTING");
static_assert(OocSimLodSettings::OVERVIEW_MESH_AUTO_SPLATS == OverviewMeshAutoSplats, "OVERVIEW_MESH_AUTO_SPLATS");
static_assert(OocSimLodSettings::OVERVIEW_MESH_COLOR_NONE == OverviewColorNone, "OVERVIEW_MESH_COLOR_NONE");
static_assert(OocSimLodSettings::OVERVIEW_MESH_COLOR_LAPLACIAN == OverviewColorLaplacian, "OVERVIEW_MESH_COLOR_LAPLACIAN");
static_assert(OocSimLodSettings::OVERVIEW_MESH_COLOR_WEIGHTED_LAPLACIAN == OverviewColorWeightedLaplacian, "OVERVIEW_MESH_COLOR_WEIGHTED_LAPLACIAN");
static_assert(OocSimLodSettings::OVERVIEW_MESH_COLOR_GAUSSIAN_KNN == OverviewColorGaussianKnn, "OVERVIEW_MESH_COLOR_GAUSSIAN_KNN");
static_assert(OVERVIEW_SPLAT_FLAG == OVERVIEW_MESH_SPLAT_FLAG, "OVERVIEW_SPLAT_FLAG");

#include <functional>
#include <limits>
#include <random>
#include <unordered_map>

#if defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif


/////////////////////////////////////////////////////////////////
////////////////////////// GPU VERSION //////////////////////////
/////////////////////////////////////////////////////////////////

vec3 LoaderGpuVersion::batchHeaderCenter(const laszip_header& h){
    return vec3(
        static_cast<float>((h.min_x + h.max_x) * 0.5),
        static_cast<float>((h.min_y + h.max_y) * 0.5),
        static_cast<float>((h.min_z + h.max_z) * 0.5)
    );
}


void LoaderGpuVersion::updateCameraSnapshot(){
    const mat4 view = VKRenderer::view.view;
    vec3 pos = vec3(glm::inverse(view) * vec4(0.0f, 0.0f, 0.0f, 1.0f));
    cameraPosX.store(pos.x, std::memory_order_relaxed);
    cameraPosY.store(pos.y, std::memory_order_relaxed);
    cameraPosZ.store(pos.z, std::memory_order_relaxed);

    // Full camera for the screen-space priorities (read by the loading thread)
    CameraState state = {};
    state.view_proj = mat4(VKRenderer::view.proj) * view;
    state.position = pos;
    state.width = std::max(1.0f, static_cast<float>(VKRenderer::width));
    state.height = std::max(1.0f, static_cast<float>(VKRenderer::height));
    std::lock_guard<std::mutex> lock(cameraStateMtx);
    cameraState = state;
}

LoaderGpuVersion::CameraState LoaderGpuVersion::getCameraState(){
    std::lock_guard<std::mutex> lock(cameraStateMtx);
    return cameraState;
}

LoaderGpuVersion::LoadPriority LoaderGpuVersion::loadPriority(const BatchBounds& bounds, const CameraState& camera){
    LoadPriority priority = {};
    if(!bounds.isValid()){ return priority; }   // tier 2: unknown

    // Distance from the camera to the box (0 inside)
    const glm::vec3 closest = glm::clamp(camera.position, bounds.mins, bounds.maxs);
    const float distance = glm::length(camera.position - closest);
    if(distance == 0.0f){
        priority.tier = 0;
        priority.key = -INFINITY;   // the camera is inside: first
        return priority;
    }

    // Projected screen rectangle of the box (same idea as the visibility priority on the device)
    float min_x =  INFINITY, min_y =  INFINITY;
    float max_x = -INFINITY, max_y = -INFINITY;
    bool any_behind = false;
    bool all_behind = true;
    for(uint32_t corner = 0; corner < 8; corner++){
        const glm::vec4 p = glm::vec4(
            (corner & 1) ? bounds.maxs.x : bounds.mins.x,
            (corner & 2) ? bounds.maxs.y : bounds.mins.y,
            (corner & 4) ? bounds.maxs.z : bounds.mins.z,
            1.0f
        );
        const glm::vec4 clip = camera.view_proj * p;
        if(!(clip.w > 1e-6f)){ any_behind = true; continue; }
        all_behind = false;
        const float ndc_x = clip.x / clip.w;
        const float ndc_y = clip.y / clip.w;
        min_x = std::min(min_x, ndc_x); max_x = std::max(max_x, ndc_x);
        min_y = std::min(min_y, ndc_y); max_y = std::max(max_y, ndc_y);
    }

    priority.tier = 1;
    priority.key = distance;
    if(all_behind){ return priority; }
    if(any_behind){
        // Crosses the camera plane: right next to the camera
        priority.tier = 0;
        priority.key = -1.0f / (distance * distance);
        return priority;
    }

    // Visible part of the rectangle
    const float x0 = std::max(min_x, -1.0f), x1 = std::min(max_x, 1.0f);
    const float y0 = std::max(min_y, -1.0f), y1 = std::min(max_y, 1.0f);
    if(!(x0 < x1 && y0 < y1)){ return priority; }   // outside of the view

    // Screen-space size of the data at the box's nearest point (~ 1 / distance^2), not the projected
    // area of the whole box: before loading, a box is only the hull of the few chunk points of the
    // batch, so its area is a noisy estimate, while its nearest point is well estimated; and a batch
    // spread over a large area must not win over a closer one just for being large
    const float size = 1.0f / (distance * distance);

    // Centre weighting on the clipped rectangle's centre (as `getVisibilityPriority' on the device)
    const glm::vec2 centre = glm::vec2(
        0.5f * (x0 + x1) * 0.5f * camera.width,
        0.5f * (y0 + y1) * 0.5f * camera.height
    );
    const float r_norm = std::clamp(glm::length(centre) / (0.5f * glm::length(glm::vec2(camera.width, camera.height))), 0.0f, 1.0f);
    const float score = size * (1.0f - OocSimLodSettings::LOAD_CENTER_WEIGHT * r_norm);

    priority.tier = 0;
    priority.key = std::isfinite(score) ? -score : 0.0f;
    return priority;
}

vec3 LoaderGpuVersion::getCameraSnapshot(){
    return vec3(
        cameraPosX.load(std::memory_order_relaxed),
        cameraPosY.load(std::memory_order_relaxed),
        cameraPosZ.load(std::memory_order_relaxed)
    );
}



void LoaderGpuVersion::init(){
    CURuntime::assertCudaSuccess(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CURuntime::assertCudaSuccess(cuEventCreate(&eventLoadComplete, CU_EVENT_DISABLE_TIMING));
    initPreview();
    initOverview();
    initMesh();
    autoFocusOnDrop = OocSimLodSettings::AUTO_FOCUS_ON_DROP;
    overviewFillOrder = OocSimLodSettings::OVERVIEW_FILL_ORDER;
    loadBatchesDuringOverview = OocSimLodSettings::LOAD_BATCHES_DURING_OVERVIEW;
    loadOverviewOnly = OocSimLodSettings::LOAD_OVERVIEW_ONLY;

	batchesQueue = std::deque<std::shared_ptr<PointBatch>>(OocSimLodSettings::BATCHES_LIST_SIZE, nullptr);
    batchesQueueMutexes = std::deque<std::mutex>(OocSimLodSettings::BATCHES_LIST_SIZE);
    slotsBounds = std::vector<BatchBounds>(OocSimLodSettings::BATCHES_LIST_SIZE);

	batchesOnGpu = std::vector<uint32_t>(OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE, -1);
	batchesOnGpuStatus = GpuVersion::allocHost<uint32_t>(OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE);
	for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
		((uint32_t*)(batchesOnGpuStatus))[i] = BatchHandled;
	}

	statusReadbackEligible = std::vector<uint8_t>(OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE, 0);
	deviceSlotIsOutOfView = std::vector<uint8_t>(OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE, 0);
	CURuntime::assertCudaSuccess(cuStreamCreate(&statusStream, CU_STREAM_NON_BLOCKING));
	CURuntime::assertCudaSuccess(cuEventCreate(&eventBatchesReset, CU_EVENT_DISABLE_TIMING));
	CURuntime::assertCudaSuccess(cuEventCreate(&eventStatusReadback, CU_EVENT_DISABLE_TIMING));
	isStatusReadbackInFlight = false;
	isStatusReadbackRequested = false;
	lastStatusReadback = std::chrono::steady_clock::now();
}

void LoaderGpuVersion::destroy(){
    // The loading workers first (they use the queues)
    stopLoading();
    destroyPreview();
    destroyOverview();
    destroyMesh();

    // The uploads and the readback in flight use the batches and the pinned status buffer
    CURuntime::assertCudaSuccess(cuStreamSynchronize(stream));
    if(isStatusReadbackInFlight){
        CURuntime::assertCudaSuccess(cuEventSynchronize(eventStatusReadback));
        isStatusReadbackInFlight = false;
    }
    for(LoaderSendRecord& record : sendsInFlight){ freeSendEvents.push_back(record.event); }
    sendsInFlight.clear();
    for(CUevent event : freeSendEvents){ CURuntime::assertCudaSuccess(cuEventDestroy(event)); }
    freeSendEvents.clear();
    CURuntime::assertCudaSuccess(cuEventDestroy(eventStatusReadback));
    CURuntime::assertCudaSuccess(cuEventDestroy(eventBatchesReset));
    CURuntime::assertCudaSuccess(cuStreamDestroy(statusStream));

    CURuntime::assertCudaSuccess(cuEventDestroy(eventLoadComplete));
    CURuntime::assertCudaSuccess(cuMemFreeHost(batchesOnGpuStatus));
    CURuntime::assertCudaSuccess(cuStreamDestroy(stream));
}

bool LoaderGpuVersion::isUploadInFlight(const PointBatch* batch){
	for(const LoaderSendRecord& record : sendsInFlight){
		for(const std::shared_ptr<PointBatch>& sent : record.batches){
			if(sent.get() == batch){ return true; }
		}
	}
	return false;
}

void LoaderGpuVersion::onBatchesReset(){
	// After `kernel_reset_batches' in the default stream: the only kernel that marks slots
	// `BatchHandled'
	CURuntime::assertCudaSuccess(cuEventRecord(eventBatchesReset, 0));
	isStatusReadbackRequested = true;
	queueStatusReadback();   // now, unless a readback is still in flight (then by `fetchFromDevice')
}

void LoaderGpuVersion::queueStatusReadback(){
	if(isStatusReadbackInFlight || !isStatusReadbackRequested){return;}
	isStatusReadbackRequested = false;

	// Every occupied slot: its upload was queued before this copy, which waits for it
	bool has_eligible = false;
	for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
		statusReadbackEligible[i] = (batchesOnGpu[i] != uint32_t(-1)) ? 1 : 0;
		has_eligible = has_eligible || statusReadbackEligible[i];
	}
	if(!has_eligible){return;}

	// On its own stream: after the last `kernel_reset_batches' (latest record of the event) and after
	// the uploads queued so far (the last one: same stream as the others), nothing else
	CURuntime::assertCudaSuccess(cuStreamWaitEvent(statusStream, eventBatchesReset, 0));
	if(!sendsInFlight.empty()){
		CURuntime::assertCudaSuccess(cuStreamWaitEvent(statusStream, sendsInFlight.back().event, 0));
	}
	CURuntime::assertCudaSuccess(cuMemcpyDtoHAsync(
		batchesOnGpuStatus,
		(CUdeviceptr)GpuVersion::hostStaging.batchesAddedMask,
		OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE * sizeof(uint32_t),
		statusStream
	));
	CURuntime::assertCudaSuccess(cuEventRecord(eventStatusReadback, statusStream));
	isStatusReadbackInFlight = true;
	lastStatusReadback = std::chrono::steady_clock::now();
}

/// Hand the device batch slots whose batch was inserted back to `sendToDevice', without blocking:
/// it used to synchronise the loading stream (the uploads of the previous frames) and read the mask
/// with a synchronous copy, i.e. wait for every octree update kernel queued on the default stream
///  1. completed uploads are released (the preview draws their device slot from now on)
///  2. a completed readback of the mask (queued by `onBatchesReset' right after the update marked
///     its batches `BatchHandled') frees their slots
///  3. a readback requested while the previous one was in flight is queued
void LoaderGpuVersion::fetchFromDevice(){
	const auto now = std::chrono::steady_clock::now();

	// 1. Uploads complete, in order (same stream)
	while(!sendsInFlight.empty()){
		const CUresult res = cuEventQuery(sendsInFlight.front().event);
		if(res == CUDA_ERROR_NOT_READY){break;}
		CURuntime::assertCudaSuccess(res);
		freeSendEvents.push_back(sendsInFlight.front().event);
		sendsInFlight.pop_front();   // releases the batches it kept alive
	}

	// 2. Readback of the mask
	if(isStatusReadbackInFlight){
		const CUresult res = cuEventQuery(eventStatusReadback);
		if(res == CUDA_ERROR_NOT_READY){return;}   // one readback at a time
		CURuntime::assertCudaSuccess(res);
		isStatusReadbackInFlight = false;

		const uint32_t* status = reinterpret_cast<const uint32_t*>(batchesOnGpuStatus);
		for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
			if(!statusReadbackEligible[i] || status[i] != BatchHandled){continue;}
			const uint32_t real_index = batchesOnGpu[i];
			batchesOnGpu[i] = -1;
			deviceSlotIsOutOfView[i] = 0;
			if(real_index == uint32_t(-1)){continue;}

			std::lock_guard<std::mutex> lock(batchesQueueMutexes[real_index]);
			std::shared_ptr<PointBatch>& batch = batchesQueue[real_index];
			if(!batch){continue;}
			batch->state = BatchState::ToRemove;
			{
				std::lock_guard<std::mutex> lock_record(filesRecordMtx);
				filesRecord[*batch->file].nb_batches_inserted.fetch_add(1);
			}
			if(!batch->is_overview){
				nbPointsInserted.fetch_add(batch->count, std::memory_order_relaxed);
				// The octree draws its points from now on: the triangles of the overview surface that
				// only wait for it are no longer drawn
				meshMarkInserted(batch->mesh_batch_id);
			}
		}
	}

	// 3. A readback requested meanwhile, or the fallback
	bool has_occupied_slot = false;
	for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
		has_occupied_slot = has_occupied_slot || (batchesOnGpu[i] != uint32_t(-1));
	}
	if(!isStatusReadbackRequested && has_occupied_slot
		&& std::chrono::duration<double>(now - lastStatusReadback).count() > OocSimLodSettings::STATUS_READBACK_FALLBACK_SECONDS
	){
		CURuntime::assertCudaSuccess(cuEventRecord(eventBatchesReset, 0));
		isStatusReadbackRequested = true;
	}
	queueStatusReadback();
}

bool LoaderGpuVersion::sendToDevice(){
	bool has_send_new_points = false;

    std::vector<CUdeviceptr> srcs_host;
    std::vector<CUdeviceptr> dsts_device;
    std::vector<uint64_t> sizes;
	std::vector<CUdeviceptr> mask_srcs_host;
    std::vector<CUdeviceptr> mask_dsts_device;
    std::vector<uint64_t> mask_sizes;

    std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> ready;
    std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> overview;
    {
        std::lock_guard<std::mutex> lock(loadedBatchesMtx);
        std::swap(ready, loadedBatches);
        std::swap(overview, loadedOverviewBatches);
    }

	// Same priority as the loading (in view by screen-space size, then out of view by distance), with the
	// exact bounds of the loaded batches (written before they were published in `loadedBatches')
	const CameraState camera = getCameraState();
	std::vector<std::pair<LoadPriority, uint32_t>> ranked(ready.size());
	for(uint32_t k = 0; k < ready.size(); k++){
		ranked[k] = {loadPriority(slotsBounds[ready[k].first], camera), k};
	}
	std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b){
		if(a.first < b.first){ return true; }
		if(b.first < a.first){ return false; }
		return a.second < b.second;
	});
	std::vector<LoadPriority> ready_priorities(ready.size());
	{
		std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> sorted(ready.size());
		for(uint32_t k = 0; k < ranked.size(); k++){
			sorted[k] = std::move(ready[ranked[k].second]);
			ready_priorities[k] = ranked[k].first;
		}
		ready = std::move(sorted);
	}

	// Free device batch slots (freed by `fetchFromDevice' once the device has inserted their batch)
	std::vector<uint32_t> free_device_slots = {};
	for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
		if(batchesOnGpu[i] == -1){ free_device_slots.push_back(i); }
	}

	// While a batch in view is still pending or being loaded, the out-of-view batches are held back:
	// once sent, a batch belongs to the device update until it completes, so sending them would spend
	// a whole update on data the camera left. They stay loaded (the workers can still demote them
	// for better batches: a batch in view is always clearly better) and are sent once nothing in
	// view is left to load
	bool hold_back_out_of_view = false;
	if(!free_device_slots.empty()){
		const bool has_out_of_view = std::any_of(ready_priorities.begin(), ready_priorities.end(),
			[](const LoadPriority& priority){ return priority.tier != 0; }
		);
		if(has_out_of_view){ hold_back_out_of_view = hasInViewWork(camera); }
	}

	uint32_t nb_used_device_slots = 0;
	std::vector<uint32_t> sent_device_slots = {};
	std::vector<std::shared_ptr<PointBatch>> sent_batches = {};
	// Out-of-view batches already on the device (see `MAX_OUT_OF_VIEW_DEVICE_SLOTS')
	uint32_t nb_out_of_view_slots = 0;
	for(uint32_t i = 0; i < OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE; i++){
		if(batchesOnGpu[i] != uint32_t(-1) && deviceSlotIsOutOfView[i]){ nb_out_of_view_slots++; }
	}
	auto send = [&](uint32_t slot, const std::shared_ptr<PointBatch>& batch, bool is_out_of_view){
		if(is_out_of_view){ nb_out_of_view_slots++; }
		const uint32_t i = free_device_slots[nb_used_device_slots++];
        batchesOnGpu[i] = slot;
        deviceSlotIsOutOfView[i] = is_out_of_view ? 1 : 0;
        sent_device_slots.push_back(i);
        sent_batches.push_back(batch);
        {
            // Under the slot's mutex, like every other access to the state of a queued batch
            std::lock_guard<std::mutex> lock(batchesQueueMutexes[slot]);
            batch->state = BatchState::Sent;
        }
		{
			std::lock_guard<std::mutex> lock(filesRecordMtx);
			filesRecord[*batch->file].nb_batches_on_device.fetch_add(1);
		}

        dsts_device.push_back(((CUdeviceptr*)(GpuVersion::batchesToAddPointsPointers))[i]);
        srcs_host.push_back((CUdeviceptr)(batch->points->data()));
        sizes.push_back(batch->count * sizeof(CPoint));

        dsts_device.push_back((CUdeviceptr)(GpuVersion::hostStaging.batchesToAddCounts) + i * sizeof(uint32_t));
        srcs_host.push_back((CUdeviceptr)(&batch->count));
        sizes.push_back(sizeof(uint32_t));

        mask_dsts_device.push_back((CUdeviceptr)(GpuVersion::hostStaging.batchesAddedMask) + i * sizeof(uint32_t));
        mask_srcs_host.push_back((CUdeviceptr)&GpuVersion::RESET); // == BatchToHandle
        mask_sizes.push_back(sizeof(uint32_t));

        has_send_new_points = true;
	};

	// The overview batches go before everything else (see `createNewBatchesFromFiles'), then the
	// loaded batches by priority. What is not sent goes back (the overview ones in their own list,
	// so that they stay first)
	std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> kept_overview = {};
	std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> kept_ready = {};
	for(auto& entry : overview){
		if(nb_used_device_slots < free_device_slots.size()){ send(entry.first, entry.second, false); }
		else { kept_overview.push_back(std::move(entry)); }
	}
	for(uint32_t k = 0; k < ready.size(); k++){
		// A previewed batch is never held back: its preview is only released once it is sent
		const bool is_out_of_view = ready_priorities[k].tier != 0;
		const bool is_capped = OocSimLodSettings::MAX_OUT_OF_VIEW_DEVICE_SLOTS > 0 && nb_out_of_view_slots >= OocSimLodSettings::MAX_OUT_OF_VIEW_DEVICE_SLOTS;
		const bool is_held_back = is_out_of_view && (hold_back_out_of_view || is_capped)
			&& !ready[k].second->is_previewed;
		if(!is_held_back && nb_used_device_slots < free_device_slots.size()){ send(ready[k].first, ready[k].second, is_out_of_view); }
		else { kept_ready.push_back(std::move(ready[k])); }
	}

    if(!kept_overview.empty() || !kept_ready.empty()){
        std::lock_guard<std::mutex> lock(loadedBatchesMtx);
        loadedOverviewBatches.insert(loadedOverviewBatches.begin(), kept_overview.begin(), kept_overview.end());
        loadedBatches.insert(loadedBatches.begin(), kept_ready.begin(), kept_ready.end());
    }

    if(has_send_new_points){
        CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
            dsts_device.data(), srcs_host.data(), sizes.data(), 
			sizes.size(),
            loadingAttributes.data(),
            loadingAttributesIndices.data(),
            loadingAttributes.size(),
            stream
        ));
		CURuntime::assertCudaSuccess(cuCompatMemcpyBatchAsync(
            mask_dsts_device.data(), mask_srcs_host.data(), mask_sizes.data(), 
			mask_sizes.size(),
            loadingAttributes.data(),
            loadingAttributesIndices.data(),
            loadingAttributes.size(),
            stream
        ));
        // CURuntime::assertCudaSuccess(cuEventRecord(eventLoadComplete, stream));
        // cudaStreamWaitEvent(0, eventLoadComplete);

        // Completion of this upload, checked without blocking by `fetchFromDevice' (the batches stay
        // alive until then: their host points are the source of the copies)
        LoaderSendRecord record = {};
        if(!freeSendEvents.empty()){
            record.event = freeSendEvents.back();
            freeSendEvents.pop_back();
        } else {
            CURuntime::assertCudaSuccess(cuEventCreate(&record.event, CU_EVENT_DISABLE_TIMING));
        }
        CURuntime::assertCudaSuccess(cuEventRecord(record.event, stream));
        record.device_slots = std::move(sent_device_slots);
        record.batches = std::move(sent_batches);
        sendsInFlight.push_back(std::move(record));
    }

    return has_send_new_points;
}

void LoaderGpuVersion::clearUnusedBatches(){
	for(uint32_t i=0; i<OocSimLodSettings::BATCHES_LIST_SIZE; i++){
		std::lock_guard<std::mutex> lock(batchesQueueMutexes[i]);
		if(batchesQueue[i] && batchesQueue[i]->state == BatchState::ToRemove){
			batchesQueue[i] = nullptr;
		}
	}
}

namespace {
/// Stop and join the preview thread (`destroyPreview', and at exit: a joinable `std::thread' left at
/// the destruction of the static data would terminate the program)
void loaderStopPreviewThread(){
    {
        std::lock_guard<std::mutex> lock(LoaderGpuVersion::previewJobsMtx);
        LoaderGpuVersion::stopPreviewThread = true;
        LoaderGpuVersion::previewJobs.clear();
    }
    LoaderGpuVersion::previewJobsCv.notify_all();
    if(LoaderGpuVersion::previewThread.joinable()){ LoaderGpuVersion::previewThread.join(); }
}
}

void LoaderGpuVersion::initPreview(){
    const uint32_t nb_regions = std::min(OocSimLodSettings::PREVIEW_NB_REGIONS, LOADER_PREVIEW_MAX_REGIONS);
    previewPointsPerRegion = OocSimLodSettings::PREVIEW_POINTS_PER_REGION;
    if(!OocSimLodSettings::PREVIEW_ENABLED || nb_regions == 0 || previewPointsPerRegion == 0){ return; }

    const uint64_t nb_points = uint64_t(nb_regions) * previewPointsPerRegion;
    CUdeviceptr device_points = 0;
    CURuntime::assertCudaSuccess(cuMemAlloc(&device_points, nb_points * sizeof(CPoint)));
    previewDevicePoints = reinterpret_cast<CPoint*>(device_points);
    void* pinned_points = nullptr;
    CURuntime::assertCudaSuccess(cuMemAllocHost(&pinned_points, nb_points * sizeof(CPoint)));
    previewPinnedPoints = reinterpret_cast<CPoint*>(pinned_points);

    CURuntime::assertCudaSuccess(cuStreamCreate(&previewStream, CU_STREAM_NON_BLOCKING));
    CURuntime::assertCudaSuccess(cuEventCreate(&previewDrawnEvent, CU_EVENT_DISABLE_TIMING));
    previewRegions = std::vector<LoaderPreviewRegion>(nb_regions);
    for(LoaderPreviewRegion& region : previewRegions){
        CURuntime::assertCudaSuccess(cuEventCreate(&region.upload_event, CU_EVENT_DISABLE_TIMING));
    }
    previewRegionSubmitted = std::make_unique<std::atomic<bool>[]>(nb_regions);
    for(uint32_t r = 0; r < nb_regions; r++){ previewRegionSubmitted[r] = false; }

    // Uploads on a background thread, in the same context
    CURuntime::assertCudaSuccess(cuCtxGetCurrent(&previewContext));
    stopPreviewThread = false;
    previewThread = std::thread(previewUploadRoutine);
    static bool is_registered = false;
    if(!is_registered){
        std::atexit(loaderStopPreviewThread);
        is_registered = true;
    }
}

namespace {
/// Even subsample of `source' into `destination' (`nb_points' <= source size): point
/// floor(j * size / nb_points) for every j, with a 32.32 fixed-point step instead of a 64-bit
/// division per point; a plain copy when every point fits
void loaderPreviewSubsample(const std::vector<CPoint>& source, CPoint* destination, uint32_t nb_points){
    const uint64_t nb_source = source.size();
    if(nb_points == 0 || nb_source == 0){return;}
    if(nb_points >= nb_source){
        std::memcpy(static_cast<void*>(destination), static_cast<const void*>(source.data()), nb_source * sizeof(CPoint));
        return;
    }
    const CPoint* src = source.data();
    const uint64_t step = (nb_source << 32) / nb_points;   // nb_source < 2^32 (a batch)
    uint64_t position = 0;
    for(uint32_t j = 0; j < nb_points; j++){
        destination[j] = src[position >> 32];
        position += step;
    }
}
}

void LoaderGpuVersion::previewUploadRoutine(){
    CURuntime::assertCudaSuccess(cuCtxSetCurrent(previewContext));
    while(true){
        LoaderPreviewUploadJob job = {};
        {
            std::unique_lock<std::mutex> lock(previewJobsMtx);
            previewJobsCv.wait(lock, []{ return stopPreviewThread || !previewJobs.empty(); });
            if(stopPreviewThread){return;}
            job = std::move(previewJobs.front());
            previewJobs.pop_front();
        }

        // The region's staging is free: the region is only assigned again once its previous copy is
        // complete (`updatePreview')
        CPoint* pinned = previewPinnedPoints + uint64_t(job.region) * previewPointsPerRegion;
        loaderPreviewSubsample(*job.points, pinned, job.nb_points);
        job.points.reset();

        // The draws launched before may still read this region (drawn for another batch by the frames
        // in flight): the copy waits for them (a later record of the event only waits for more draws)
        CURuntime::assertCudaSuccess(cuStreamWaitEvent(previewStream, previewDrawnEvent, 0));
        const CUdeviceptr destination = reinterpret_cast<CUdeviceptr>(previewDevicePoints + uint64_t(job.region) * previewPointsPerRegion);
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(destination, pinned, uint64_t(job.nb_points) * sizeof(CPoint), previewStream));
        CURuntime::assertCudaSuccess(cuEventRecord(job.upload_event, previewStream));
        previewRegionSubmitted[job.region].store(true, std::memory_order_release);
    }
}

void LoaderGpuVersion::destroyPreview(){
    if(!previewDevicePoints){ return; }
    loaderStopPreviewThread();
    CURuntime::assertCudaSuccess(cuStreamSynchronize(previewStream));
    for(LoaderPreviewRegion& region : previewRegions){
        CURuntime::assertCudaSuccess(cuEventDestroy(region.upload_event));
    }
    previewRegions.clear();
    CURuntime::assertCudaSuccess(cuEventDestroy(previewDrawnEvent));
    CURuntime::assertCudaSuccess(cuStreamDestroy(previewStream));
    CURuntime::assertCudaSuccess(cuMemFreeHost(previewPinnedPoints));
    CURuntime::assertCudaSuccess(cuMemFree(reinterpret_cast<CUdeviceptr>(previewDevicePoints)));
    previewPinnedPoints = nullptr;
    previewDevicePoints = nullptr;
}

void LoaderGpuVersion::updatePreview(){
    if(!previewDevicePoints){ return; }

    // 1. Completed uploads become visible (if their batch is still previewed); an upload is only
    //    complete once the preview thread has recorded it and its event is reached
    for(uint32_t r = 0; r < previewRegions.size(); r++){
        LoaderPreviewRegion& region = previewRegions[r];
        if(!region.is_uploading){continue;}
        if(!previewRegionSubmitted[r].load(std::memory_order_acquire)){continue;}
        const CUresult res = cuEventQuery(region.upload_event);
        if(res == CUDA_ERROR_NOT_READY){continue;}
        CURuntime::assertCudaSuccess(res);
        region.is_uploading = false;
        region.is_visible = (region.batch != nullptr);
        region.drawn_points = region.is_visible ? region.nb_points : 0;
    }

    // What has been drawn once is never lost: a region keeps its batch, whatever the camera does,
    // until that batch is sent to the device. From the next frame on, `kernel_draw_pending_batches'
    // draws it from its device slot, then the octree once it is inserted.
    // For that, a previewed batch is never demoted back to the pending batches (its points would be
    // dropped while the preview still shows them, see `loaderDemoteWorstLoaded') nor held back at send
    // time (`sendToDevice'): it always goes on to the device, and its region is always freed.
    struct Upload {
        uint32_t region = 0;
        std::shared_ptr<PointBatch> batch = nullptr;
        std::shared_ptr<vector<CPoint>> points = nullptr;   // kept alive while it is copied
    };
    std::vector<Upload> uploads = {};
    {
        // Under `loadedBatchesMtx': the batches leave the loaded lists only under it (sent by the main
        // thread, demoted by the workers), `is_previewed' is set under it too, so a batch is either
        // demoted before it is previewed, or previewed and never demoted.
        // `batch->points' of a published batch is only written under it; so is `slotsBounds' read here
        std::lock_guard<std::mutex> lock(loadedBatchesMtx);
        // The progressive previews (lock order: loaded -> partial; the workers never take
        // `loadedBatchesMtx' while holding `partialPreviewMtx'): a worker can't cancel a batch while
        // it is given a region, and `partial_points' / `partial_version' are read under it
        std::lock_guard<std::mutex> lock_partial(partialPreviewMtx);

        std::unordered_set<const PointBatch*> loaded = {};
        for(const auto& [slot, batch] : loadedOverviewBatches){ loaded.insert(batch.get()); }
        for(const auto& [slot, batch] : loadedBatches){ loaded.insert(batch.get()); }

        // 2. Regions of the batches that left the loaded lists: sent (a previewed batch is never
        //    demoted), and whose upload is complete (`fetchFromDevice' checked the uploads just
        //    before): their device slot is complete and drawn from this frame on. A batch still being
        //    decoded (progressive preview) keeps its region
        //    (a batch whose decoding failed is released too: its preview disappears, a rare exception)
        for(LoaderPreviewRegion& region : previewRegions){
            if(!region.batch || loaded.contains(region.batch.get())){continue;}
            if(region.batch->is_decoding){continue;}
            if(isUploadInFlight(region.batch.get())){continue;}
            region.batch->is_previewed = false;
            region.batch.reset();
            region.is_visible = false;
            region.nb_points = 0;
            region.drawn_points = 0;
            region.is_partial = false;
        }

        // 2b. Progressive previews: once the batch is loaded, its region shows the whole batch; while
        //     it is decoded, every new version of its partial points (a region is refreshed once its
        //     previous copy is complete; it keeps drawing its previous content meanwhile)
        for(uint32_t r = 0; r < previewRegions.size(); r++){
            LoaderPreviewRegion& region = previewRegions[r];
            if(!region.batch || !region.is_partial || region.is_uploading){continue;}
            if(loaded.contains(region.batch.get())){
                if(region.batch->points && !region.batch->points->empty()){
                    region.is_partial = false;
                    uploads.push_back({r, region.batch, region.batch->points});
                }
            } else if(region.batch->partial_points && region.batch->partial_version != region.partial_version){
                region.partial_version = region.batch->partial_version;
                uploads.push_back({r, region.batch, region.batch->partial_points});
            }
        }

        // 3. New previews: the best loaded batches in view without a region, as many as free regions
        //    (a region released while its copy is in flight is free once the copy is complete)
        uint32_t nb_free = 0;
        for(const LoaderPreviewRegion& region : previewRegions){
            if(!region.batch && !region.is_uploading){ nb_free++; }
        }
        if(OocSimLodSettings::PREVIEW_ENABLED && nb_free > 0){
            struct Candidate {
                LoadPriority priority = {};
                std::shared_ptr<PointBatch> batch = nullptr;
                bool is_partial = false;   // being decoded: its partial points are drawn
            };
            std::vector<Candidate> candidates = {};
            const CameraState camera = getCameraState();
            auto add = [&](const std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>>& list){
                for(const auto& [slot, batch] : list){
                    if(!batch || batch->is_previewed || !batch->points || batch->points->empty()){continue;}
                    const LoadPriority priority = loadPriority(slotsBounds[slot], camera);
                    if(priority.tier != 0){continue;}
                    candidates.push_back({priority, batch});
                }
            };
            // The overview batches are drawn by the progressive overview until they are inserted
            if(!overviewDevicePoints){ add(loadedOverviewBatches); }
            add(loadedBatches);
            if(OocSimLodSettings::PREVIEW_PROGRESSIVE){
                for(const LoaderPartialPreview& entry : partialPreviews){
                    const std::shared_ptr<PointBatch>& batch = entry.batch;
                    if(!batch || batch->is_previewed || !batch->partial_points || batch->partial_points->empty()){continue;}
                    if(loaded.contains(batch.get())){continue;}   // just loaded: listed above
                    const LoadPriority priority = loadPriority(entry.bounds, camera);
                    if(priority.tier != 0){continue;}
                    candidates.push_back({priority, batch, true});
                }
            }
            std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b){
                return a.priority < b.priority;
            });

            uint32_t next_region = 0;
            for(const Candidate& candidate : candidates){
                while(next_region < previewRegions.size()
                    && (previewRegions[next_region].batch || previewRegions[next_region].is_uploading)
                ){ next_region++; }
                if(next_region == previewRegions.size()){break;}

                // Previewed from now on: not cancelled, not demoted anymore, not held back at send time
                candidate.batch->is_previewed = true;
                LoaderPreviewRegion& region = previewRegions[next_region];
                region.batch = candidate.batch;
                region.nb_points = 0;
                region.drawn_points = 0;
                region.is_visible = false;
                region.is_partial = candidate.is_partial;
                if(candidate.is_partial){
                    region.partial_version = candidate.batch->partial_version;
                    uploads.push_back({next_region, candidate.batch, candidate.batch->partial_points});
                } else {
                    uploads.push_back({next_region, candidate.batch, candidate.batch->points});
                }
                next_region++;
            }
        }
    }

    // 4. Copies: an even subsample of the batch into its region, done by the preview thread (it used to
    //    be done here, on the main thread); the region is drawn once the copy is complete (step 1 of a
    //    next frame). If the batch is sent meanwhile, its region is released before it was ever drawn:
    //    nothing disappears
    if(uploads.empty()){return;}
    {
        std::lock_guard<std::mutex> lock(previewJobsMtx);
        for(Upload& upload : uploads){
            LoaderPreviewRegion& region = previewRegions[upload.region];
            const uint32_t nb_points = static_cast<uint32_t>(std::min<uint64_t>(upload.points->size(), previewPointsPerRegion));
            region.nb_points = nb_points;
            region.is_uploading = true;
            previewRegionSubmitted[upload.region].store(false, std::memory_order_relaxed);
            previewJobs.push_back({upload.region, nb_points, std::move(upload.points), region.upload_event});
        }
    }
    previewJobsCv.notify_one();
}

bool LoaderGpuVersion::previewDrawCounts(LoaderPreviewCounts& counts){
    counts = {};
    bool has_visible = false;
    for(uint32_t r = 0; r < previewRegions.size() && r < LOADER_PREVIEW_MAX_REGIONS; r++){
        const LoaderPreviewRegion& region = previewRegions[r];
        if(!region.is_visible){continue;}
        counts.counts[r] = region.drawn_points;
        has_visible = has_visible || (region.drawn_points > 0);
    }
    return has_visible;
}

void LoaderGpuVersion::previewRecordDrawn(){
    if(!previewDevicePoints){ return; }
    // Same stream as the draws (the default stream)
    CURuntime::assertCudaSuccess(cuEventRecord(previewDrawnEvent, 0));
}




/////////////////////////////////////////////////////////////////
///////////////////// PROGRESSIVE OVERVIEW //////////////////////
/////////////////////////////////////////////////////////////////

void LoaderGpuVersion::initOverview(){
    overviewCapacity = OocSimLodSettings::OVERVIEW_BUFFER_MAX_POINTS;
    if(overviewCapacity == 0){ return; }

    CUdeviceptr device_points = 0;
    CURuntime::assertCudaSuccess(cuMemAlloc(&device_points, overviewCapacity * sizeof(CPoint)));
    void* pinned_points = nullptr;
    CURuntime::assertCudaSuccess(cuMemAllocHost(&pinned_points, overviewCapacity * sizeof(CPoint)));
    CURuntime::assertCudaSuccess(cuStreamCreate(&overviewStream, CU_STREAM_NON_BLOCKING));
    CURuntime::assertCudaSuccess(cuEventCreate(&overviewUploadEvent, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&overviewDrawnEvent, CU_EVENT_DISABLE_TIMING));

    std::lock_guard<std::mutex> lock(overviewMtx);
    overviewDevicePoints = reinterpret_cast<CPoint*>(device_points);
    overviewPinnedPoints = reinterpret_cast<CPoint*>(pinned_points);
    overviewWritten = 0;
    overviewDrops.clear();
    overviewUploaded = 0;
    overviewUploadEnd = 0;
    isOverviewUploadInFlight = false;
    overviewDrawBegin = 0;
}

void LoaderGpuVersion::destroyOverview(){
    if(!overviewDevicePoints){ return; }
    CURuntime::assertCudaSuccess(cuStreamSynchronize(overviewStream));
    CPoint* pinned_points = nullptr;
    {
        // A drop thread may still be reading files: it finds no buffer from now on
        std::lock_guard<std::mutex> lock(overviewMtx);
        pinned_points = overviewPinnedPoints;
        overviewPinnedPoints = nullptr;
        overviewDrops.clear();
        overviewWritten = 0;
    }
    CURuntime::assertCudaSuccess(cuEventDestroy(overviewUploadEvent));
    CURuntime::assertCudaSuccess(cuEventDestroy(overviewDrawnEvent));
    CURuntime::assertCudaSuccess(cuStreamDestroy(overviewStream));
    CURuntime::assertCudaSuccess(cuMemFreeHost(pinned_points));
    CURuntime::assertCudaSuccess(cuMemFree(reinterpret_cast<CUdeviceptr>(overviewDevicePoints)));
    overviewDevicePoints = nullptr;
    overviewCapacity = 0;
    isOverviewUploadInFlight = false;
}

uint32_t LoaderGpuVersion::overviewBeginDrop(uint64_t estimated_points){
    std::lock_guard<std::mutex> lock(overviewMtx);
    const uint32_t id = overviewNextDropId++;   // also names the drop for the camera moves
    if(!overviewPinnedPoints){ return id; }

    LoaderOverviewDrop drop = {};
    drop.id = id;
    drop.first = overviewWritten;
    // When the drop would not fit in what is left of the buffer, an even subsample of its chunk
    // points is drawn (they all go to the octree anyway)
    const uint64_t free_points = overviewCapacity > overviewWritten ? overviewCapacity - overviewWritten : 0;
    if(free_points == 0){
        drop.keep_stride = std::numeric_limits<uint32_t>::max();
    } else {
        const uint64_t stride = (estimated_points + free_points - 1) / free_points;
        drop.keep_stride = static_cast<uint32_t>(std::clamp<uint64_t>(stride, 1, std::numeric_limits<uint32_t>::max()));
    }
    overviewDrops.push_back(std::move(drop));
    return id;
}

void LoaderGpuVersion::overviewAppend(uint32_t drop_id, const CPoint* points, uint64_t nb_points){
    if(nb_points == 0){ return; }
    std::lock_guard<std::mutex> lock(overviewMtx);
    if(!overviewPinnedPoints){ return; }
    LoaderOverviewDrop* drop = nullptr;
    for(LoaderOverviewDrop& candidate : overviewDrops){
        if(candidate.id == drop_id){ drop = &candidate; break; }
    }
    if(!drop){ return; }

    // Append-only: the main thread uploads [uploaded, written), never what is written here
    for(uint64_t i = 0; i < nb_points; i++){
        const bool is_kept = (drop->nb_offered++ % drop->keep_stride) == 0;
        if(!is_kept){ continue; }
        if(overviewWritten >= overviewCapacity){ break; }   // full (estimate too low): not drawn before the octree
        overviewPinnedPoints[overviewWritten++] = points[i];
    }
}

void LoaderGpuVersion::overviewEndDrop(uint32_t drop_id, const std::string& record_name){
    std::lock_guard<std::mutex> lock(overviewMtx);
    for(LoaderOverviewDrop& drop : overviewDrops){
        if(drop.id != drop_id){ continue; }
        drop.is_ended = true;
        drop.record_name = record_name;
        return;
    }
}

void LoaderGpuVersion::updateOverview(){
    if(!overviewDevicePoints){ return; }

    // 1. The upload in flight is complete: its points are drawn from now on
    if(isOverviewUploadInFlight){
        const CUresult res = cuEventQuery(overviewUploadEvent);
        if(res != CUDA_ERROR_NOT_READY){
            CURuntime::assertCudaSuccess(res);
            isOverviewUploadInFlight = false;
            overviewUploaded = overviewUploadEnd;
        }
    }

    // 2. Retire the drops the octree draws: every overview batch of the drop inserted (`fetchFromDevice'
    //    counted them just before; an inserted batch is in the resident nodes, drawn by the device
    //    from the same frame on). In order: the oldest drop starts the drawn range
    while(true){
        LoaderOverviewDrop front = {};
        {
            std::lock_guard<std::mutex> lock(overviewMtx);
            if(overviewDrops.empty()){ break; }
            front = overviewDrops.front();
        }
        if(!front.is_ended){ break; }
        bool is_in_octree = true;   // a drop without chunk points has no overview batch
        if(!front.record_name.empty()){
            std::lock_guard<std::mutex> lock(filesRecordMtx);
            auto it = filesRecord.find(front.record_name);
            is_in_octree = (it == filesRecord.end())
                || (it->second.nb_batches_inserted.load() >= it->second.nb_batches);
        }
        if(!is_in_octree){ break; }
        std::lock_guard<std::mutex> lock(overviewMtx);
        if(!overviewDrops.empty() && overviewDrops.front().id == front.id){ overviewDrops.pop_front(); }
    }

    // 3. Every drop retired: the buffer starts again from 0 (nothing of it is drawn anymore; the
    //    next upload waits for the draws still in flight, see `overviewDrawnEvent')
    uint64_t written = 0;
    {
        std::lock_guard<std::mutex> lock(overviewMtx);
        if(overviewDrops.empty() && !isOverviewUploadInFlight && overviewWritten > 0){
            overviewWritten = 0;
            overviewUploaded = 0;
            overviewUploadEnd = 0;
        }
        written = overviewWritten;
        overviewDrawBegin = overviewDrops.empty() ? written : overviewDrops.front().first;
    }

    // 4. Upload what was appended since the last upload (one copy in flight at a time)
    if(!isOverviewUploadInFlight && written > overviewUploaded){
        CURuntime::assertCudaSuccess(cuStreamWaitEvent(overviewStream, overviewDrawnEvent, 0));
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(
            reinterpret_cast<CUdeviceptr>(overviewDevicePoints + overviewUploaded),
            overviewPinnedPoints + overviewUploaded,
            (written - overviewUploaded) * sizeof(CPoint),
            overviewStream
        ));
        CURuntime::assertCudaSuccess(cuEventRecord(overviewUploadEvent, overviewStream));
        overviewUploadEnd = written;
        isOverviewUploadInFlight = true;
    }
}

bool LoaderGpuVersion::overviewDrawRange(uint64_t& first, uint32_t& nb_points){
    first = 0;
    nb_points = 0;
    if(!overviewDevicePoints || overviewUploaded <= overviewDrawBegin){ return false; }
    first = overviewDrawBegin;
    nb_points = static_cast<uint32_t>(std::min<uint64_t>(overviewUploaded - overviewDrawBegin, std::numeric_limits<uint32_t>::max()));
    return true;
}

void LoaderGpuVersion::overviewRecordDrawn(){
    if(!overviewDevicePoints){ return; }
    // Same stream as the draws (the default stream)
    CURuntime::assertCudaSuccess(cuEventRecord(overviewDrawnEvent, 0));
}




/////////////////////////////////////////////////////////////////
/////////////////////// OVERVIEW SURFACE ////////////////////////
/////////////////////////////////////////////////////////////////

/// Triangulation parameters of `method' (`OocSimLodSettings::OVERVIEW_MESH_*')
static OverviewMeshParams loaderMeshParams(uint32_t method){
    OverviewMeshParams params = {};
    params.method = method;
    params.max_edge_factor = OocSimLodSettings::OVERVIEW_MESH_MAX_EDGE_FACTOR;
    params.outlier_factor = OocSimLodSettings::OVERVIEW_MESH_OUTLIER_FACTOR;
    params.immesh_voxel_factor = OocSimLodSettings::OVERVIEW_MESH_IMMESH_VOXEL_FACTOR;
    params.immesh_max_neighbours = OocSimLodSettings::OVERVIEW_MESH_IMMESH_MAX_NEIGHBOURS;
    params.immesh_max_angle = OocSimLodSettings::OVERVIEW_MESH_IMMESH_MAX_ANGLE;
    params.immesh_fill_gaps = OocSimLodSettings::OVERVIEW_MESH_IMMESH_FILL_GAPS;
    params.ball_radius_factor = OocSimLodSettings::OVERVIEW_MESH_BALL_RADIUS_FACTOR;
    params.ball_passes = OocSimLodSettings::OVERVIEW_MESH_BALL_PASSES;
    params.splat_neighbours = OocSimLodSettings::OVERVIEW_MESH_SPLAT_NEIGHBOURS;
    params.splat_radius_factor = OocSimLodSettings::OVERVIEW_MESH_SPLAT_RADIUS_FACTOR;
    params.splat_max_anisotropy = OocSimLodSettings::OVERVIEW_MESH_SPLAT_MAX_ANISOTROPY;
    return params;
}

/// Color smoothing parameters of `method' (`OocSimLodSettings::OVERVIEW_MESH_COLOR_*')
static OverviewColorParams loaderColorParams(uint32_t method){
    OverviewColorParams params = {};
    params.method = method;
    params.iterations = OocSimLodSettings::OVERVIEW_MESH_COLOR_ITERATIONS;
    params.neighbours = OocSimLodSettings::OVERVIEW_MESH_COLOR_NEIGHBOURS;
    return params;
}

/// The smoothing uses the triangles (they change: the colors are smoothed again)
static bool loaderColorUsesTriangles(uint32_t method){
    return method == OverviewColorLaplacian || method == OverviewColorWeightedLaplacian;
}

/// Record of the triangle buffer from a record of a file (`local': indices into the file's points; a
/// splat record has only its first word as an index, see `OVERVIEW_SPLAT_FLAG') whose first vertex is
/// `vertex_base'
static COverviewMeshTriangle loaderMeshRecord(const uint32_t* local, uint32_t vertex_base){
    COverviewMeshTriangle record = {};
    if(local[0] & OVERVIEW_SPLAT_FLAG){
        record.vertices[0] = ((local[0] & ~OVERVIEW_SPLAT_FLAG) + vertex_base) | OVERVIEW_SPLAT_FLAG;
        record.vertices[1] = local[1];
        record.vertices[2] = local[2];
    } else {
        for(uint32_t i = 0; i < 3; i++){ record.vertices[i] = vertex_base + local[i]; }
    }
    return record;
}

/// A rebuild of the overview surface with one method (see `LoaderGpuVersion::meshStartRemesh'): inputs
/// copied by the main thread, outputs written by the job thread, read by the main thread once `is_done'
struct LoaderMeshRemeshJob {
    /// A file to triangulate again
    struct File {
        uint32_t drop_id = 0;
        uint32_t file = 0;                    // index in `LoaderMeshDrop::files'
        std::vector<glm::vec3> positions = {};
        OverviewFileMesh mesh = {};           // output
    };
    /// A file of a drop whose seams are made again: its seam points come from `files[remeshed]' if it
    /// is triangulated again, from the copy otherwise
    struct SeamFile {
        uint32_t vertex_base = 0;
        int64_t remeshed = -1;
        float edge_scale = 0.0f;
        std::vector<uint32_t> seam_points = {};
        std::vector<glm::vec3> seam_positions = {};
    };
    /// The seams of an ended drop
    struct Seams {
        uint32_t drop_id = 0;
        std::vector<SeamFile> files = {};
        std::vector<uint32_t> triangles = {};     // output: global vertex indices
    };
    /// A file of a drop whose colors are smoothed again
    struct ColorFile {
        uint32_t vertex_base = 0;
        std::vector<glm::vec3> positions = {};
        std::vector<uint32_t> colors = {};        // of its chunk points
        int64_t remeshed = -1;                    // its triangles: `files[remeshed]' or `triangles'
        std::vector<uint32_t> triangles = {};     // current records (global indices; laplacians only)
        std::vector<uint32_t> smoothed = {};      // output
    };
    /// The colors of an ended drop
    struct Colors {
        uint32_t drop_id = 0;
        std::vector<ColorFile> files = {};
        int64_t seams = -1;                       // its seams: `seams[this]' or `seam_triangles'
        std::vector<uint32_t> seam_triangles = {};
    };
    uint32_t method = 0;
    uint32_t color_method = 0;
    OverviewMeshParams params = {};
    OverviewColorParams color_params = {};
    std::vector<File> files = {};
    std::vector<Seams> seams = {};
    std::vector<Colors> colors = {};
    std::atomic<bool> is_done{false};

    /// Job thread: everything (the files on every core, then the seams)
    void run(){
        // Out of memory anywhere: no triangle at all (an empty result still replaces the old method)
        std::atomic<bool> has_failed{false};
        const auto parallel_for = [&](size_t count, auto func){
            const size_t nb_threads = std::min<size_t>(count, std::max(1u, std::thread::hardware_concurrency()));
            std::atomic<size_t> next{0};
            const auto work = [&](){
                for(size_t k = next++; k < count; k = next++){
                    try { func(k); } catch(...){ has_failed = true; }
                }
            };
            std::vector<std::thread> threads = {};
            try {
                for(size_t t = 1; t < nb_threads; t++){ threads.emplace_back(work); }
            } catch(...){}   // fewer threads
            work();
            for(std::thread& thread : threads){ thread.join(); }
        };
        parallel_for(files.size(), [&](size_t k){
            files[k].mesh = overviewMeshTriangulateFile(files[k].positions, params);
        });
        parallel_for(seams.size(), [&](size_t k){
            Seams& drop = seams[k];
            std::vector<OverviewSeamVertex> vertices = {};
            std::vector<float> edge_scales(drop.files.size(), 0.0f);
            for(uint32_t group = 0; group < drop.files.size(); group++){
                const SeamFile& file = drop.files[group];
                if(file.remeshed >= 0){
                    const File& remeshed = files[size_t(file.remeshed)];
                    edge_scales[group] = remeshed.mesh.edge_scale;
                    for(const uint32_t point : remeshed.mesh.boundary){
                        vertices.push_back({remeshed.positions[point], group, file.vertex_base + point});
                    }
                } else {
                    edge_scales[group] = file.edge_scale;
                    for(size_t p = 0; p < file.seam_points.size(); p++){
                        vertices.push_back({file.seam_positions[p], group, file.vertex_base + file.seam_points[p]});
                    }
                }
            }
            drop.triangles = overviewMeshTriangulateSeams(vertices, edge_scales, params);
        });
        // Colors, once the triangles are known: the drop's vertices, file after file, local indices
        parallel_for(colors.size(), [&](size_t k){
            Colors& drop = colors[k];
            std::vector<glm::vec3> positions = {};
            std::vector<uint32_t> values = {};
            std::vector<uint32_t> offsets = {};       // first local index of every file
            for(const ColorFile& file : drop.files){
                offsets.push_back(static_cast<uint32_t>(positions.size()));
                positions.insert(positions.end(), file.positions.begin(), file.positions.end());
                values.insert(values.end(), file.colors.begin(), file.colors.end());
            }
            std::vector<uint32_t> triangles = {};
            if(loaderColorUsesTriangles(color_method)){
                // Global vertex index -> local index (the files' ranges, sorted)
                std::vector<std::pair<uint32_t, uint32_t>> ranges = {};   // vertex base, file
                for(uint32_t f = 0; f < drop.files.size(); f++){ ranges.push_back({drop.files[f].vertex_base, f}); }
                std::sort(ranges.begin(), ranges.end());
                const auto to_local = [&](uint32_t global, uint32_t& local){
                    auto it = std::upper_bound(ranges.begin(), ranges.end(), std::make_pair(global, std::numeric_limits<uint32_t>::max()));
                    if(it == ranges.begin()){ return false; }
                    --it;
                    const ColorFile& file = drop.files[it->second];
                    if(global - file.vertex_base >= file.positions.size()){ return false; }
                    local = offsets[it->second] + (global - file.vertex_base);
                    return true;
                };
                const auto add_global = [&](const std::vector<uint32_t>& records){
                    for(size_t t = 0; t + 2 < records.size(); t += 3){
                        if(records[t] & OVERVIEW_SPLAT_FLAG){ continue; }
                        uint32_t a = 0, b = 0, c = 0;
                        if(to_local(records[t], a) && to_local(records[t + 1], b) && to_local(records[t + 2], c)){ triangles.insert(triangles.end(), {a, b, c}); }
                    }
                };
                for(uint32_t f = 0; f < drop.files.size(); f++){
                    const ColorFile& file = drop.files[f];
                    if(file.remeshed < 0){ add_global(file.triangles); continue; }
                    const std::vector<uint32_t>& local = files[size_t(file.remeshed)].mesh.triangles;
                    for(size_t t = 0; t + 2 < local.size(); t += 3){
                        if(local[t] & OVERVIEW_SPLAT_FLAG){ continue; }
                        triangles.insert(triangles.end(), {offsets[f] + local[t], offsets[f] + local[t + 1], offsets[f] + local[t + 2]});
                    }
                }
                add_global(drop.seams >= 0 ? seams[size_t(drop.seams)].triangles : drop.seam_triangles);
            }
            overviewMeshSmoothColors(positions, values, triangles, color_params);
            for(uint32_t f = 0; f < drop.files.size(); f++){
                ColorFile& file = drop.files[f];
                file.smoothed.assign(values.begin() + offsets[f], values.begin() + offsets[f] + file.colors.size());
            }
        });
        if(has_failed){
            for(File& file : files){ file.mesh = {}; }
            for(Seams& drop : seams){ drop.triangles = {}; }
            // The colors of the chunk points
            for(Colors& drop : colors){ for(ColorFile& file : drop.files){ file.smoothed = file.colors; } }
        }
        is_done = true;
    }
};

void LoaderGpuVersion::initMesh(){
    drawOverviewMesh = OocSimLodSettings::OVERVIEW_MESH_DRAW;
    overviewMeshMethod = OocSimLodSettings::OVERVIEW_MESH_METHOD;
    overviewMeshColorSmoothing = OocSimLodSettings::OVERVIEW_MESH_COLOR_SMOOTHING;
    // No surface: nothing is allocated (the toolbar can't switch it on then)
    if(OocSimLodSettings::OVERVIEW_MESH_METHOD == OocSimLodSettings::OVERVIEW_MESH_NONE){ return; }
    // Vertex indices and triangle counts are 32-bit (`OVERVIEW_MESH_NO_BATCH' is never a valid index), the
    // vertex indices below `OVERVIEW_SPLAT_FLAG' (the splat records)
    constexpr uint64_t MAX_ELEMENTS = 0x7FFF'0000ull;
    meshVertexCapacity = std::min<uint64_t>(OocSimLodSettings::OVERVIEW_MESH_MAX_VERTICES, MAX_ELEMENTS);
    if(meshVertexCapacity == 0){ return; }
    meshTriangleCapacity = std::min<uint64_t>(MAX_ELEMENTS,
        uint64_t(std::ceil(double(meshVertexCapacity) * OocSimLodSettings::OVERVIEW_MESH_TRIANGLES_PER_VERTEX)));
    // Whole 32-bit words, at least one
    meshBatchIdCapacity = static_cast<uint32_t>(std::clamp<uint64_t>(
        (uint64_t(OocSimLodSettings::OVERVIEW_MESH_MAX_BATCH_IDS) + 31) / 32 * 32, 32, 0xFFFF'FFE0ull));
    const uint64_t nb_words = meshBatchIdCapacity / 32;

    CUdeviceptr device_vertices = 0;
    CUdeviceptr device_triangles = 0;
    CUdeviceptr device_bits = 0;
    CURuntime::assertCudaSuccess(cuMemAlloc(&device_vertices, meshVertexCapacity * sizeof(COverviewMeshVertex)));
    CURuntime::assertCudaSuccess(cuMemAlloc(&device_triangles, meshTriangleCapacity * sizeof(COverviewMeshTriangle)));
    CURuntime::assertCudaSuccess(cuMemAlloc(&device_bits, nb_words * sizeof(uint32_t)));
    CURuntime::assertCudaSuccess(cuMemsetD32(device_bits, 0, nb_words));
    void* pinned_vertices = nullptr;
    void* pinned_triangles = nullptr;
    void* pinned_bits = nullptr;
    CURuntime::assertCudaSuccess(cuMemAllocHost(&pinned_vertices, meshVertexCapacity * sizeof(COverviewMeshVertex)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&pinned_triangles, meshTriangleCapacity * sizeof(COverviewMeshTriangle)));
    CURuntime::assertCudaSuccess(cuMemAllocHost(&pinned_bits, nb_words * sizeof(uint32_t)));
    CURuntime::assertCudaSuccess(cuStreamCreate(&meshStream, CU_STREAM_NON_BLOCKING));
    CURuntime::assertCudaSuccess(cuEventCreate(&meshUploadEvent, CU_EVENT_DISABLE_TIMING));
    CURuntime::assertCudaSuccess(cuEventCreate(&meshDrawnEvent, CU_EVENT_DISABLE_TIMING));

    meshDeviceVertices = reinterpret_cast<COverviewMeshVertex*>(device_vertices);
    meshDeviceTriangles = reinterpret_cast<COverviewMeshTriangle*>(device_triangles);
    meshDeviceBits = reinterpret_cast<uint32_t*>(device_bits);
    meshPinnedBits = reinterpret_cast<uint32_t*>(pinned_bits);
    meshInsertedBits = std::vector<uint32_t>(nb_words, 0);
    meshBitsDirtyBegin = 0;
    meshBitsDirtyEnd = 0;
    meshVerticesUploaded = 0;
    meshTrianglesUploaded = 0;
    meshVerticesUploadEnd = 0;
    meshTrianglesUploadEnd = 0;
    isMeshUploadInFlight = false;

    std::lock_guard<std::mutex> lock(meshMtx);
    meshPinnedVertices = reinterpret_cast<COverviewMeshVertex*>(pinned_vertices);
    meshPinnedTriangles = reinterpret_cast<COverviewMeshTriangle*>(pinned_triangles);
    meshVerticesWritten = 0;
    meshTrianglesWritten = 0;
    meshDrops.clear();
}

void LoaderGpuVersion::destroyMesh(){
    if(!meshDeviceVertices){ return; }
    CURuntime::assertCudaSuccess(cuStreamSynchronize(meshStream));
    COverviewMeshVertex* pinned_vertices = nullptr;
    COverviewMeshTriangle* pinned_triangles = nullptr;
    {
        // A drop thread may still be triangulating files: it finds no buffer from now on
        std::lock_guard<std::mutex> lock(meshMtx);
        pinned_vertices = meshPinnedVertices;
        pinned_triangles = meshPinnedTriangles;
        meshPinnedVertices = nullptr;
        meshPinnedTriangles = nullptr;
        meshDrops.clear();
        meshRemeshJob = nullptr;    // a job still running only holds its own data
        meshVerticesWritten = 0;
        meshTrianglesWritten = 0;
    }
    CURuntime::assertCudaSuccess(cuEventDestroy(meshUploadEvent));
    CURuntime::assertCudaSuccess(cuEventDestroy(meshDrawnEvent));
    CURuntime::assertCudaSuccess(cuStreamDestroy(meshStream));
    CURuntime::assertCudaSuccess(cuMemFreeHost(pinned_vertices));
    CURuntime::assertCudaSuccess(cuMemFreeHost(pinned_triangles));
    CURuntime::assertCudaSuccess(cuMemFreeHost(meshPinnedBits));
    CURuntime::assertCudaSuccess(cuMemFree(reinterpret_cast<CUdeviceptr>(meshDeviceVertices)));
    CURuntime::assertCudaSuccess(cuMemFree(reinterpret_cast<CUdeviceptr>(meshDeviceTriangles)));
    CURuntime::assertCudaSuccess(cuMemFree(reinterpret_cast<CUdeviceptr>(meshDeviceBits)));
    meshDeviceVertices = nullptr;
    meshDeviceTriangles = nullptr;
    meshDeviceBits = nullptr;
    meshPinnedBits = nullptr;
    meshInsertedBits = {};
    meshVertexCapacity = 0;
    meshTriangleCapacity = 0;
    meshBatchIdCapacity = 0;
    isMeshUploadInFlight = false;
}

uint32_t LoaderGpuVersion::meshReserveBatchIds(uint64_t nb_batches){
    // Under the lock, like every entry point of the drop threads (`destroyMesh' may run meanwhile at exit)
    std::lock_guard<std::mutex> lock(meshMtx);
    if(!meshPinnedVertices || meshBatchIdCapacity == 0 || nb_batches == 0){ return OVERVIEW_MESH_NO_BATCH; }
    // 64-bit counter: never wraps around, the ids beyond the capacity are simply not given
    const uint64_t base = meshNextBatchId.fetch_add(nb_batches);
    if(base + nb_batches > meshBatchIdCapacity){ return OVERVIEW_MESH_NO_BATCH; }
    return static_cast<uint32_t>(base);
}

uint32_t LoaderGpuVersion::meshBeginDrop(){
    std::lock_guard<std::mutex> lock(meshMtx);
    if(!meshPinnedVertices){ return 0; }
    LoaderMeshDrop drop = {};
    drop.id = meshNextDropId++;
    meshDrops.push_back(drop);
    return drop.id;
}

bool LoaderGpuVersion::meshAppendFile(uint32_t drop_id, const std::vector<CPoint>& samples, uint64_t stride,
    uint32_t batch_id_base, uint64_t nb_file_batches, uint32_t method, OverviewFileMesh&& mesh
){
    if(drop_id == 0 || samples.empty()){ return false; }
    const bool has_batch_ids = batch_id_base != OVERVIEW_MESH_NO_BATCH && stride > 0 && nb_file_batches > 0;
    const uint64_t batch_size = std::max<uint64_t>(1, OocSimLodSettings::MAX_POINTS_PER_BATCHES);

    std::lock_guard<std::mutex> lock(meshMtx);
    if(!meshPinnedVertices){ return false; }
    LoaderMeshDrop* drop = nullptr;
    for(LoaderMeshDrop& candidate : meshDrops){
        if(candidate.id == drop_id){ drop = &candidate; break; }
    }
    if(!drop){ return false; }

    // All or nothing: a file is drawn entirely or not at all. Its vertices are appended even without
    // triangles (method none, or a triangulation that failed): a switch of the method rebuilds them
    const uint64_t nb_triangles = mesh.triangles.size() / 3;
    if(meshVerticesWritten + samples.size() > meshVertexCapacity
        || meshTrianglesWritten + nb_triangles > meshTriangleCapacity
    ){ return false; }

    // Append-only: the main thread uploads [uploaded, written), never what is written here
    const uint32_t base = static_cast<uint32_t>(meshVerticesWritten);
    for(uint64_t k = 0; k < samples.size(); k++){
        COverviewMeshVertex& vertex = meshPinnedVertices[base + k];
        vertex.position = samples[k].position;
        vertex.color = samples[k].color;
        // Chunk point k is point k x stride of the file: in the regular batch starting at the multiple of
        // MAX_POINTS_PER_BATCHES below it (see `loaderCreateFileBatches')
        const uint64_t batch = (k * stride) / batch_size;
        vertex.batch_id = (has_batch_ids && batch < nb_file_batches)
            ? batch_id_base + static_cast<uint32_t>(batch)
            : OVERVIEW_MESH_NO_BATCH;
    }
    for(uint64_t t = 0; t < nb_triangles; t++){
        meshPinnedTriangles[meshTrianglesWritten + t] = loaderMeshRecord(&mesh.triangles[3 * t], base);
    }

    LoaderMeshFile file = {};
    file.vertex_base = base;
    file.nb_vertices = static_cast<uint32_t>(samples.size());
    file.triangle_begin = static_cast<uint32_t>(meshTrianglesWritten);
    file.nb_triangles = static_cast<uint32_t>(nb_triangles);
    file.method = method;
    file.edge_scale = mesh.edge_scale;
    file.seam_points = std::move(mesh.boundary);
    file.colors.resize(samples.size());
    for(uint64_t k = 0; k < samples.size(); k++){ file.colors[k] = samples[k].color; }
    drop->files.push_back(std::move(file));
    meshVerticesWritten += samples.size();
    meshTrianglesWritten += nb_triangles;

    if(has_batch_ids){
        drop->ranges.push_back({batch_id_base, batch_id_base + static_cast<uint32_t>(nb_file_batches)});
    } else {
        drop->is_permanent = true;
    }
    return true;
}

void LoaderGpuVersion::meshEndDrop(uint32_t drop_id){
    if(drop_id == 0){ return; }
    std::lock_guard<std::mutex> lock(meshMtx);
    for(LoaderMeshDrop& drop : meshDrops){
        if(drop.id == drop_id){ drop.is_ended = true; return; }
    }
}

void LoaderGpuVersion::meshStartRemesh(){
    if(meshRemeshJob || !meshPinnedVertices){ return; }
    const uint32_t method = overviewMeshMethod.load();
    const uint32_t color_method = overviewMeshColorSmoothing.load();
    // Anything to do? (every frame: no allocation when not)
    bool has_work = false;
    for(const LoaderMeshDrop& drop : meshDrops){
        has_work = has_work || (drop.is_ended && (drop.seam_method != method || drop.color_method != color_method));
        for(const LoaderMeshFile& file : drop.files){ has_work = has_work || (file.method != method); }
        if(has_work){ break; }
    }
    if(!has_work){ return; }
    std::shared_ptr<LoaderMeshRemeshJob> job = std::make_shared<LoaderMeshRemeshJob>();
    // The current records of [begin, begin + count) (global indices)
    const auto current_records = [&](uint32_t begin, uint32_t count){
        std::vector<uint32_t> records(3 * size_t(count));
        for(uint32_t t = 0; t < count; t++){
            for(uint32_t i = 0; i < 3; i++){ records[3 * size_t(t) + i] = meshPinnedTriangles[begin + t].vertices[i]; }
        }
        return records;
    };
    for(const LoaderMeshDrop& drop : meshDrops){
        const size_t first_file = job->files.size();
        for(uint32_t f = 0; f < drop.files.size(); f++){
            const LoaderMeshFile& file = drop.files[f];
            if(file.method == method){ continue; }
            LoaderMeshRemeshJob::File work = {};
            work.drop_id = drop.id;
            work.file = f;
            // The vertices of a drawn file are never written again before the buffers start from 0,
            // which they don't while the job exists
            work.positions.resize(file.nb_vertices);
            for(uint32_t k = 0; k < file.nb_vertices; k++){ work.positions[k] = meshPinnedVertices[file.vertex_base + k].position; }
            job->files.push_back(std::move(work));
        }
        const bool has_remeshed_files = job->files.size() > first_file;
        if(!drop.is_ended){ continue; }

        // Seams
        const bool has_new_seams = drop.seam_method != method || has_remeshed_files;
        if(has_new_seams){
            LoaderMeshRemeshJob::Seams seams = {};
            seams.drop_id = drop.id;
            size_t remeshed = first_file;
            for(uint32_t f = 0; f < drop.files.size(); f++){
                const LoaderMeshFile& file = drop.files[f];
                LoaderMeshRemeshJob::SeamFile seam_file = {};
                seam_file.vertex_base = file.vertex_base;
                if(file.method != method){
                    seam_file.remeshed = static_cast<int64_t>(remeshed++);
                } else {
                    seam_file.edge_scale = file.edge_scale;
                    seam_file.seam_points = file.seam_points;
                    seam_file.seam_positions.resize(file.seam_points.size());
                    for(size_t p = 0; p < file.seam_points.size(); p++){
                        seam_file.seam_positions[p] = meshPinnedVertices[file.vertex_base + file.seam_points[p]].position;
                    }
                }
                seams.files.push_back(std::move(seam_file));
            }
            job->seams.push_back(std::move(seams));
        }

        // Colors: another smoothing, or new triangles under a laplacian
        const bool uses_triangles = loaderColorUsesTriangles(color_method);
        if(drop.color_method == color_method && !(uses_triangles && has_new_seams)){ continue; }
        LoaderMeshRemeshJob::Colors colors = {};
        colors.drop_id = drop.id;
        size_t remeshed = first_file;
        for(uint32_t f = 0; f < drop.files.size(); f++){
            const LoaderMeshFile& file = drop.files[f];
            LoaderMeshRemeshJob::ColorFile color_file = {};
            color_file.vertex_base = file.vertex_base;
            color_file.colors = file.colors;
            color_file.positions.resize(file.nb_vertices);
            for(uint32_t k = 0; k < file.nb_vertices; k++){ color_file.positions[k] = meshPinnedVertices[file.vertex_base + k].position; }
            if(file.method != method){
                color_file.remeshed = static_cast<int64_t>(remeshed++);
            } else if(uses_triangles){
                color_file.triangles = current_records(file.triangle_begin, file.nb_triangles);
            }
            colors.files.push_back(std::move(color_file));
        }
        if(has_new_seams){
            colors.seams = static_cast<int64_t>(job->seams.size() - 1);
        } else if(uses_triangles && drop.seam_method != LOADER_MESH_NO_SEAMS){
            colors.seam_triangles = current_records(drop.seam_triangle_begin, drop.nb_seam_triangles);
        }
        job->colors.push_back(std::move(colors));
    }
    job->method = method;
    job->color_method = color_method;
    job->params = loaderMeshParams(method);
    job->color_params = loaderColorParams(color_method);
    // Detached: the job owns its data (shared), it outlives `destroyMesh' harmlessly. No thread
    // available: tried again next frame
    try {
        std::thread([job](){ job->run(); }).detach();
        meshRemeshJob = job;
    } catch(...){}
}

void LoaderGpuVersion::meshApplyRemesh(LoaderMeshRemeshJob& job){
    std::unordered_map<uint64_t, LoaderMeshRemeshJob::File*> files = {};
    for(LoaderMeshRemeshJob::File& file : job.files){ files[(uint64_t(file.drop_id) << 32) | file.file] = &file; }
    std::unordered_map<uint32_t, LoaderMeshRemeshJob::Seams*> seams = {};
    for(LoaderMeshRemeshJob::Seams& drop : job.seams){ seams[drop.drop_id] = &drop; }

    // The triangle buffer again, drop after drop (the retired drops are left out: nothing of them is
    // drawn anymore): the triangles of the job for its files and seams, the current ones otherwise.
    // What doesn't fit anymore (a method making more triangles) gets none, file by file
    std::vector<COverviewMeshTriangle> rebuilt = {};
    rebuilt.reserve(meshTrianglesWritten);
    const auto append = [&](uint32_t& begin, uint32_t& count, auto&& write, uint64_t nb_triangles){
        begin = static_cast<uint32_t>(rebuilt.size());
        count = 0;
        if(rebuilt.size() + nb_triangles > meshTriangleCapacity){ return; }
        write();
        count = static_cast<uint32_t>(nb_triangles);
    };
    const auto append_current = [&](uint32_t& begin, uint32_t& count){
        const uint32_t old_begin = begin;
        const uint32_t old_count = count;
        append(begin, count, [&](){
            rebuilt.insert(rebuilt.end(), meshPinnedTriangles + old_begin, meshPinnedTriangles + old_begin + old_count);
        }, old_count);
    };
    const auto append_new = [&](uint32_t& begin, uint32_t& count, const std::vector<uint32_t>& triangles, uint32_t vertex_base){
        append(begin, count, [&](){
            for(size_t t = 0; t + 2 < triangles.size(); t += 3){ rebuilt.push_back(loaderMeshRecord(&triangles[t], vertex_base)); }
        }, triangles.size() / 3);
    };
    for(LoaderMeshDrop& drop : meshDrops){
        for(uint32_t f = 0; f < drop.files.size(); f++){
            LoaderMeshFile& file = drop.files[f];
            const auto it = files.find((uint64_t(drop.id) << 32) | f);
            if(it == files.end()){
                append_current(file.triangle_begin, file.nb_triangles);
                continue;
            }
            OverviewFileMesh& mesh = it->second->mesh;
            append_new(file.triangle_begin, file.nb_triangles, mesh.triangles, file.vertex_base);
            file.method = job.method;
            file.edge_scale = mesh.edge_scale;
            file.seam_points = std::move(mesh.boundary);
        }
        const auto it = seams.find(drop.id);
        if(it == seams.end()){
            if(drop.seam_method != LOADER_MESH_NO_SEAMS){ append_current(drop.seam_triangle_begin, drop.nb_seam_triangles); }
            continue;
        }
        append_new(drop.seam_triangle_begin, drop.nb_seam_triangles, it->second->triangles, 0);
        drop.seam_method = job.method;
    }

    // Uploaded again from 0 (the upload waits for the draws reading the old triangles: `meshDrawnEvent');
    // nothing is drawn until it is complete. Not when nothing changed (a job of colors only)
    if(!job.files.empty() || !job.seams.empty()){
        if(!rebuilt.empty()){ std::memcpy(meshPinnedTriangles, rebuilt.data(), rebuilt.size() * sizeof(COverviewMeshTriangle)); }
        meshTrianglesWritten = rebuilt.size();
        meshTrianglesUploaded = 0;
        meshTrianglesUploadEnd = 0;
    }

    // Colors of the vertices of the drops (still drawn), uploaded again: only the colors change, the
    // draws meanwhile read the old or the new color of a vertex
    bool has_new_colors = false;
    for(LoaderMeshRemeshJob::Colors& colors : job.colors){
        for(LoaderMeshDrop& drop : meshDrops){
            if(drop.id != colors.drop_id){ continue; }
            if(drop.files.size() == colors.files.size()){
                for(size_t f = 0; f < drop.files.size(); f++){
                    const LoaderMeshFile& file = drop.files[f];
                    const std::vector<uint32_t>& smoothed = colors.files[f].smoothed;
                    if(smoothed.size() != file.nb_vertices){ continue; }
                    for(uint32_t k = 0; k < file.nb_vertices; k++){ meshPinnedVertices[file.vertex_base + k].color = smoothed[k]; }
                }
                has_new_colors = true;
            }
            drop.color_method = job.color_method;
            break;
        }
    }
    if(has_new_colors){
        meshVerticesUploaded = 0;
        meshVerticesUploadEnd = 0;
    }
}

void LoaderGpuVersion::meshMarkInserted(uint32_t batch_id){
    if(batch_id == OVERVIEW_MESH_NO_BATCH || batch_id >= meshBatchIdCapacity){ return; }
    const uint32_t word = batch_id >> 5;
    meshInsertedBits[word] |= (1u << (batch_id & 31u));
    if(meshBitsDirtyBegin == meshBitsDirtyEnd){
        meshBitsDirtyBegin = word;
        meshBitsDirtyEnd = word + 1;
    } else {
        meshBitsDirtyBegin = std::min(meshBitsDirtyBegin, word);
        meshBitsDirtyEnd = std::max(meshBitsDirtyEnd, word + 1);
    }
}

void LoaderGpuVersion::updateMesh(){
    if(!meshDeviceVertices){ return; }

    // 1. The upload in flight is complete: its triangles are drawn from now on
    if(isMeshUploadInFlight){
        const CUresult res = cuEventQuery(meshUploadEvent);
        if(res != CUDA_ERROR_NOT_READY){
            CURuntime::assertCudaSuccess(res);
            isMeshUploadInFlight = false;
            meshVerticesUploaded = meshVerticesUploadEnd;
            meshTrianglesUploaded = meshTrianglesUploadEnd;
        }
    }

    uint64_t vertices_written = 0;
    uint64_t triangles_written = 0;
    {
        std::lock_guard<std::mutex> lock(meshMtx);

        // 2. A rebuild is finished: its triangles and colors replace the current ones (not while an
        //    upload reads the pinned buffers), unless the method or the smoothing was switched again
        //    meanwhile (wasted: the next job makes the new ones)
        if(meshRemeshJob && meshRemeshJob->is_done.load() && !isMeshUploadInFlight){
            if(meshRemeshJob->method == overviewMeshMethod.load() && meshRemeshJob->color_method == overviewMeshColorSmoothing.load()){
                meshApplyRemesh(*meshRemeshJob);
            }
            meshRemeshJob = nullptr;
        }

        // 3. Retire the drops whose regular batches are all inserted (`fetchFromDevice' set their bits
        //    just before): the octree draws all of them, none of their triangles is drawn anymore
        auto is_inserted = [](uint32_t id){ return ((meshInsertedBits[id >> 5] >> (id & 31u)) & 1u) != 0; };
        std::erase_if(meshDrops, [&](LoaderMeshDrop& drop){
            if(!drop.is_ended || drop.is_permanent){ return false; }
            bool is_complete = true;
            for(LoaderMeshBatchRange& range : drop.ranges){
                while(range.next < range.end && is_inserted(range.next)){ range.next++; }
                is_complete = is_complete && (range.next == range.end);
            }
            return is_complete;
        });

        // 4. Every drop retired: the buffers start again from 0 (nothing of them is drawn anymore; the
        //    next upload waits for the draws still in flight, see `meshDrawnEvent'). Not while a rebuild
        //    job exists (it would apply triangles of the old vertices)
        if(meshDrops.empty() && !isMeshUploadInFlight && !meshRemeshJob && (meshVerticesWritten > 0 || meshTrianglesWritten > 0)){
            meshVerticesWritten = 0;
            meshTrianglesWritten = 0;
            meshVerticesUploaded = 0;
            meshTrianglesUploaded = 0;
            meshVerticesUploadEnd = 0;
            meshTrianglesUploadEnd = 0;
        }

        // 5. Files or seams without triangles of the current method: a rebuild job
        meshStartRemesh();

        vertices_written = meshVerticesWritten;
        triangles_written = meshTrianglesWritten;
    }

    // 6. Upload what was appended since the last upload, and the inserted batches (one copy in flight
    //    at a time: the pinned bits are only written while none is)
    const bool are_bits_dirty = meshBitsDirtyBegin < meshBitsDirtyEnd;
    if(isMeshUploadInFlight || (vertices_written <= meshVerticesUploaded && triangles_written <= meshTrianglesUploaded && !are_bits_dirty)){
        return;
    }
    CURuntime::assertCudaSuccess(cuStreamWaitEvent(meshStream, meshDrawnEvent, 0));
    if(vertices_written > meshVerticesUploaded){
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(
            reinterpret_cast<CUdeviceptr>(meshDeviceVertices + meshVerticesUploaded),
            meshPinnedVertices + meshVerticesUploaded,
            (vertices_written - meshVerticesUploaded) * sizeof(COverviewMeshVertex),
            meshStream
        ));
    }
    if(triangles_written > meshTrianglesUploaded){
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(
            reinterpret_cast<CUdeviceptr>(meshDeviceTriangles + meshTrianglesUploaded),
            meshPinnedTriangles + meshTrianglesUploaded,
            (triangles_written - meshTrianglesUploaded) * sizeof(COverviewMeshTriangle),
            meshStream
        ));
    }
    if(are_bits_dirty){
        const uint32_t begin = meshBitsDirtyBegin;
        const uint32_t nb_words = meshBitsDirtyEnd - meshBitsDirtyBegin;
        std::memcpy(meshPinnedBits + begin, meshInsertedBits.data() + begin, nb_words * sizeof(uint32_t));
        CURuntime::assertCudaSuccess(cuMemcpyHtoDAsync(
            reinterpret_cast<CUdeviceptr>(meshDeviceBits + begin), meshPinnedBits + begin,
            nb_words * sizeof(uint32_t), meshStream
        ));
        meshBitsDirtyBegin = 0;
        meshBitsDirtyEnd = 0;
    }
    CURuntime::assertCudaSuccess(cuEventRecord(meshUploadEvent, meshStream));
    meshVerticesUploadEnd = vertices_written;
    meshTrianglesUploadEnd = triangles_written;
    isMeshUploadInFlight = true;
}

uint32_t LoaderGpuVersion::meshDrawCount(){
    if(!meshDeviceVertices || !drawOverviewMesh){ return 0; }
    return static_cast<uint32_t>(meshTrianglesUploaded);
}

void LoaderGpuVersion::meshRecordDrawn(){
    if(!meshDeviceVertices){ return; }
    // Same stream as the draws (the default stream)
    CURuntime::assertCudaSuccess(cuEventRecord(meshDrawnEvent, 0));
}


void LoaderGpuVersion::requestFocus(const LoaderFocusRequest& request){
    std::lock_guard<std::mutex> lock(focusRequestMtx);
    LoaderFocusRequest next = request;
    // The first move of the same drop was not applied yet: the correction replaces it, as a first move
    if(next.is_refinement && focusRequest && focusRequest->drop_id == next.drop_id && !focusRequest->is_refinement){
        next.is_refinement = false;
    }
    focusRequest = next;
}

void LoaderGpuVersion::applyFocusRequest(){
    std::optional<LoaderFocusRequest> request = std::nullopt;
    {
        std::lock_guard<std::mutex> lock(focusRequestMtx);
        request.swap(focusRequest);
    }
    if(!request || !autoFocusOnDrop){ return; }

    auto& controls = *Runtime::controls;
    if(request->is_refinement){
        // Only if the camera is still where the first move of this drop put it: never fight the user
        const bool is_untouched = lastAutoFocus.is_valid && lastAutoFocus.drop_id == request->drop_id
            && controls.yaw == lastAutoFocus.yaw && controls.pitch == lastAutoFocus.pitch
            && controls.radius == lastAutoFocus.radius && controls.target == lastAutoFocus.target;
        if(!is_untouched){ return; }
    }

    glm::vec3 mins = request->mins;
    glm::vec3 maxs = request->maxs;
    if(!(glm::length(maxs - mins) > 1e-6f)){   // a single point: some room around it
        mins -= glm::vec3(1.0f);
        maxs += glm::vec3(1.0f);
    }
    println("Focusing on the dropped files: ({}, {}, {}) - ({}, {}, {})", mins.x, mins.y, mins.z, maxs.x, maxs.y, maxs.z);
    controls.focus(mins, maxs, 1.f);
    lastAutoFocus = {true, request->drop_id, controls.yaw, controls.pitch, controls.radius, controls.target};
}



namespace {
/// True on a thread while it runs `loadingRoutine' (`stopLoading' must not wait for itself)
thread_local bool loaderIsInsideLoadingRoutine = false;
}

void LoaderGpuVersion::loadingRoutine(){
	// Once the loading is stopped (program exit), the loader's static data may be being destroyed:
	// do nothing (main.cpp's loading thread may still be looping when the program exits on an error)
	if(stopLoadingWorkers){
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
		return;
	}
	nbLoadingRoutinesRunning++;
	loaderIsInsideLoadingRoutine = true;
	if(!stopLoadingWorkers){
		// Clear completed batches
		clearUnusedBatches();
		// Load the highest priority batches from disk
		loadPendingBatches();
	}
	loaderIsInsideLoadingRoutine = false;
	nbLoadingRoutinesRunning--;
}

bool LoaderGpuVersion::run(CuRast* editor, CUcontext* context){
	// Camera move asked by a drop (before the snapshot: the loader ranks with the new camera)
	applyFocusRequest();
	updateCameraSnapshot();

	// Check if batches are done on GPU side
	fetchFromDevice();

	// Chunk points of the drops being read (see `initOverview'): after `fetchFromDevice', which
	// counts the inserted overview batches
	updateOverview();

	// Overview surface (see `initMesh'): after `fetchFromDevice', which marks the inserted batches
	updateMesh();

	// Preview of the loaded batches in view (before sending: see `updatePreview')
	updatePreview();

	// Get the batches to send to device side
	return sendToDevice();
}


namespace {

/// A file registered for loading (header read, file mutex and record created)
struct LoaderFileEntry {
	std::shared_ptr<std::string> file = nullptr;
	std::shared_ptr<laszip_header> header = nullptr;
	uint64_t num_points = 0;
};

/// Read the header of `file' and register it (first half of the former `createNewBatches')
std::optional<LoaderFileEntry> loaderRegisterFile(const std::string& file){
	// Basic checks
	if(!fs::exists(file)){
		println("ERROR: file '{}' does not exist", file);
		return std::nullopt;
	}
	if(!iEndsWith(file, "las") && !iEndsWith(file, "laz")){
		println("ERROR: file '{}' doesn't have a supported file type", file);
		return std::nullopt;
	}

	// Load header
	laszip_POINTER laszip_reader;
	if(laszip_create(&laszip_reader)){
		println("ERROR: creating laszip reader for '{}'", file);
		return std::nullopt;
	}
	laszip_BOOL is_compressed = 0;
	{
        std::lock_guard<std::mutex> lock(LoaderGpuVersion::laszipReaderMtx);
        if(laszip_open_reader(laszip_reader, file.c_str(), &is_compressed)){
            laszip_destroy(laszip_reader);
            return std::nullopt;
        }
    }
	laszip_header* header;
	if(laszip_get_header_pointer(laszip_reader, &header)){
		println("ERROR: getting laszip header pointer for '{}'", file);
		laszip_close_reader(laszip_reader);
		laszip_destroy(laszip_reader);
		return std::nullopt;
	}
	LoaderFileEntry entry = {};
	entry.header = std::make_shared<laszip_header>(*header);
	entry.file = std::make_shared<string>(file);
	laszip_close_reader(laszip_reader);
	laszip_destroy(laszip_reader);
	header = nullptr;

	entry.num_points = entry.header->number_of_point_records 
		? entry.header->number_of_point_records 
		: entry.header->extended_number_of_point_records
	;

	{
		std::lock_guard<std::mutex> lock(LoaderGpuVersion::perFileMutexesMtx);
		LoaderGpuVersion::perFileMutexes.try_emplace(*entry.file);
		{
			std::lock_guard<std::mutex> lock_record(LoaderGpuVersion::filesRecordMtx);
			LoaderGpuVersion::filesRecord[file].header = entry.header;
			uint32_t nb_batches = (entry.num_points + OocSimLodSettings::MAX_POINTS_PER_BATCHES - 1) / OocSimLodSettings::MAX_POINTS_PER_BATCHES;
			LoaderGpuVersion::filesRecord[file].nb_batches += nb_batches;
		}
	}
	return entry;
}

/// Create the regular batches of a registered file (second half of the former `createNewBatches')
/// Their bounds are estimated from the overview sample: `samples[k]' is point `k * stride' of the
/// file, so the samples in [first, first + count) outline the batch (else the header bounds)
/// Batch b (points [b x MAX_POINTS_PER_BATCHES, ...)) gets the global id `batch_id_base' + b of the
/// overview surface (none if `OVERVIEW_MESH_NO_BATCH', see `LoaderGpuVersion::initMesh')
void loaderCreateFileBatches(const LoaderFileEntry& entry, const std::vector<CPoint>& samples, uint64_t stride,
	uint32_t batch_id_base = OVERVIEW_MESH_NO_BATCH
){
	LoaderGpuVersion::BatchBounds header_bounds = {};
	header_bounds.extend(glm::vec3(float(entry.header->min_x), float(entry.header->min_y), float(entry.header->min_z)));
	header_bounds.extend(glm::vec3(float(entry.header->max_x), float(entry.header->max_y), float(entry.header->max_z)));

	std::lock_guard<std::mutex> lock(LoaderGpuVersion::pendingBatchesMtx);
	for(uint64_t first_point = 0; first_point < entry.num_points; first_point += OocSimLodSettings::MAX_POINTS_PER_BATCHES){

		std::shared_ptr<PointBatch> new_batch = std::make_shared<PointBatch>();
		new_batch->file = entry.file;
		new_batch->header = entry.header;
		new_batch->first = first_point;
		new_batch->count = std::min(entry.num_points - first_point, uint64_t(OocSimLodSettings::MAX_POINTS_PER_BATCHES));
		new_batch->state = BatchState::ToLoad;
		if(batch_id_base != OVERVIEW_MESH_NO_BATCH){
			new_batch->mesh_batch_id = batch_id_base + static_cast<uint32_t>(first_point / OocSimLodSettings::MAX_POINTS_PER_BATCHES);
		}

		LoaderGpuVersion::PendingBatch pending = {};
		pending.batch = new_batch;
		if(stride > 0){
			const uint64_t last_point = first_point + new_batch->count;   // excluded
			for(uint64_t k = (first_point + stride - 1) / stride; k < samples.size() && k * stride < last_point; k++){
				pending.bounds.extend(samples[k].position);
			}
		}
		if(!pending.bounds.isValid()){ pending.bounds = header_bounds; }
		LoaderGpuVersion::pendingBatches.push_back(std::move(pending));
	}
	LoaderGpuVersion::nbPointsToLoad.fetch_add(entry.num_points, std::memory_order_relaxed);
}

/// Chunk size of a LAZ file, read from its LASzip VLR ("laszip encoded", record 22204: the chunk
/// size is the U32 at byte 12 of the payload)
/// The VLR is read from the file itself: the LASzip DLL may remove it from the header it exposes
/// Returns 0 if not found (uncompressed file, unreadable file), U32_MAX for variable-size chunks
uint32_t loaderReadLazChunkSize(const std::string& file){
	std::ifstream stream(file, std::ios::binary);
	if(!stream.is_open()){return 0;}

	auto read_bytes = [&](uint64_t offset, void* dst, uint64_t size) -> bool {
		stream.seekg(static_cast<std::streamoff>(offset));
		stream.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(size));
		return static_cast<uint64_t>(stream.gcount()) == size;
	};

	// Public header block: signature, header size (offset 94), number of VLRs (offset 100)
	char signature[4] = {};
	uint16_t header_size = 0;
	uint32_t nb_vlrs = 0;
	if(!read_bytes(0, signature, 4) || std::memcmp(signature, "LASF", 4) != 0){return 0;}
	if(!read_bytes(94, &header_size, sizeof(header_size))){return 0;}
	if(!read_bytes(100, &nb_vlrs, sizeof(nb_vlrs))){return 0;}

	// VLR header: reserved U16, user_id char[16], record_id U16, record_length_after_header U16,
	// description char[32] (54 bytes)
	uint64_t offset = header_size;
	for(uint32_t i = 0; i < nb_vlrs; i++){
		uint8_t vlr_header[54] = {};
		if(!read_bytes(offset, vlr_header, sizeof(vlr_header))){return 0;}
		char user_id[17] = {};
		std::memcpy(user_id, vlr_header + 2, 16);
		uint16_t record_id = 0;
		uint16_t record_length = 0;
		std::memcpy(&record_id, vlr_header + 18, sizeof(record_id));
		std::memcpy(&record_length, vlr_header + 20, sizeof(record_length));

		if(std::strncmp(user_id, "laszip encoded", 16) == 0 && record_id == 22204 && record_length >= 16){
			uint32_t chunk_size = 0;
			if(!read_bytes(offset + 54 + 12, &chunk_size, sizeof(chunk_size))){return 0;}
			return chunk_size;
		}
		offset += 54 + uint64_t(record_length);
	}
	return 0;
}

/// LAS / LAZ point to `CPoint': the header fields are resolved once (per file or batch), not per point,
/// and the points are written in place into their destination (no temporary, no conversion)
struct LoaderPointConverter {
	double scale_x = 1.0, scale_y = 1.0, scale_z = 1.0;
	double offset_x = 0.0, offset_y = 0.0, offset_z = 0.0;
	bool has_rgb = false;

	explicit LoaderPointConverter(const laszip_header& header)
		: scale_x(header.x_scale_factor), scale_y(header.y_scale_factor), scale_z(header.z_scale_factor)
		, offset_x(header.x_offset), offset_y(header.y_offset), offset_z(header.z_offset)
	{
		const uint8_t fmt = header.point_data_format;
		has_rgb = (fmt == 2 || fmt == 3 || fmt == 5 || fmt == 7 || fmt == 8 || fmt == 10);
	}

	/// Color bytes in memory: R, G, B, then A = 0 (the alpha byte is left at 0, as before; it holds the
	/// overview tag of the chunk points, set by `loaderReadChunkPoints', see `COLOR_OVERVIEW_TAG_SHIFT')
	void operator()(const laszip_point* laz_point, CPoint& out) const {
		out.position = glm::vec3(
			static_cast<float>(laz_point->X * scale_x + offset_x),
			static_cast<float>(laz_point->Y * scale_y + offset_y),
			static_cast<float>(laz_point->Z * scale_z + offset_z)
		);

		uint32_t r, g, b;
		if(has_rgb){
			// 16-bit channels (or 8-bit values stored as is)
			auto to8 = [](uint16_t c) -> uint32_t { return c > 255 ? uint32_t(c >> 8) : uint32_t(c); };
			r = to8(laz_point->rgb[0]);
			g = to8(laz_point->rgb[1]);
			b = to8(laz_point->rgb[2]);
		} else {
			r = g = b = uint32_t(laz_point->intensity >> 8);
		}
		out.color = r | (g << 8) | (b << 16);
	}
};

/// The progressive overview gets the chunk points of a large file every this many points, or every
/// `LOADER_OVERVIEW_PUBLISH_SECONDS' (one seek per point: slow on a hard drive), and at its end
constexpr uint64_t LOADER_OVERVIEW_PUBLISH_INTERVAL = 4096;
constexpr double LOADER_OVERVIEW_PUBLISH_SECONDS = 0.05;

/// Overview tag of the chunk points of a file (see `COLOR_OVERVIEW_TAG_SHIFT'): 1-255 from a hash of its
/// path (FNV-1a), so that a file keeps its color in the per-file overview color mode from one run to
/// the next. 255 values: some files share a tag (only their color in that mode)
uint32_t loaderOverviewTag(const std::string& file){
	uint32_t hash = 2166136261u;
	for(const unsigned char c : file){
		hash ^= c;
		hash *= 16777619u;
	}
	return 1u + hash % 255u;
}

/// The overview sample of a file: the first point of every LAZ chunk (stored uncompressed, so
/// seeking to it and reading it decompresses nothing else), or every `OVERVIEW_FALLBACK_STRIDE'-th
/// point for uncompressed LAS files and LAZ files with variable-size chunks
/// Every point carries the overview tag of the file (`loaderOverviewTag'), in its alpha byte
/// `on_points' (if set) receives the points as they are read (see `LoaderGpuVersion::overviewAppend')
std::vector<CPoint> loaderReadChunkPoints(const LoaderFileEntry& entry, uint64_t& stride_out,
	const std::function<void(const CPoint*, uint64_t)>& on_points = nullptr
){
	stride_out = 0;
	std::vector<CPoint> points = {};
	if(entry.num_points == 0){return points;}

	std::mutex* file_mutex = nullptr;
	{
		std::lock_guard<std::mutex> lock(LoaderGpuVersion::perFileMutexesMtx);
		file_mutex = &LoaderGpuVersion::perFileMutexes[*entry.file];
	}
	std::lock_guard<std::mutex> file_lock(*file_mutex);

	laszip_POINTER laszip_reader;
	if(laszip_create(&laszip_reader)){return points;}
	laszip_BOOL is_compressed = 0;
	{
		std::lock_guard<std::mutex> lock(LoaderGpuVersion::laszipReaderMtx);
		if(laszip_open_reader(laszip_reader, entry.file->c_str(), &is_compressed)){
			laszip_destroy(laszip_reader);
			return points;
		}
	}
	laszip_point* laz_point = nullptr;
	if(laszip_get_point_pointer(laszip_reader, &laz_point)){
		laszip_close_reader(laszip_reader);
		laszip_destroy(laszip_reader);
		return points;
	}

	uint64_t stride = OocSimLodSettings::OVERVIEW_FALLBACK_STRIDE;
	if(is_compressed){
		const uint32_t chunk_size = loaderReadLazChunkSize(*entry.file);
		if(chunk_size != 0 && chunk_size != std::numeric_limits<uint32_t>::max()){
			stride = chunk_size;
		}
	}
	stride = std::max<uint64_t>(stride, 1);
	stride_out = stride;

	const LoaderPointConverter convert(*entry.header);
	const uint32_t overview_tag_bits = loaderOverviewTag(*entry.file) << COLOR_OVERVIEW_TAG_SHIFT;
	points.reserve((entry.num_points + stride - 1) / stride);
	uint64_t nb_published = 0;
	auto last_publish = std::chrono::steady_clock::now();
	auto publish = [&](){
		if(!on_points || points.size() == nb_published){return;}
		on_points(points.data() + nb_published, points.size() - nb_published);
		nb_published = points.size();
		last_publish = std::chrono::steady_clock::now();
	};
	for(uint64_t index = 0; index < entry.num_points; index += stride){
		// The first decoding reads the chunk table and may log (LASzip logging is global and not
		// thread-safe): serialised like the opening
		std::unique_lock<std::mutex> first_lock(LoaderGpuVersion::laszipReaderMtx, std::defer_lock);
		if(index == 0){ first_lock.lock(); }
		if(laszip_seek_point(laszip_reader, static_cast<laszip_I64>(index))){break;}
		if(laszip_read_point(laszip_reader)){break;}
		convert(laz_point, points.emplace_back());
		points.back().color |= overview_tag_bits;   // before `on_points': the overview buffer has it too
		if(on_points && (points.size() - nb_published >= LOADER_OVERVIEW_PUBLISH_INTERVAL
			|| std::chrono::duration<double>(std::chrono::steady_clock::now() - last_publish).count() >= LOADER_OVERVIEW_PUBLISH_SECONDS)
		){ publish(); }
	}
	publish();

	laszip_close_reader(laszip_reader);
	laszip_destroy(laszip_reader);
	return points;
}

/// True if the bounding box of the header is usable
bool loaderHeaderBoundsAreValid(const laszip_header& h){
	return std::isfinite(h.min_x) && std::isfinite(h.min_y) && std::isfinite(h.min_z)
		&& std::isfinite(h.max_x) && std::isfinite(h.max_y) && std::isfinite(h.max_z)
		&& h.min_x <= h.max_x && h.min_y <= h.max_y && h.min_z <= h.max_z;
}

/// Union of the header bounding boxes of the registered files (headers with invalid bounds are
/// skipped, and counted in `nb_invalid'); false if there is none
bool loaderHeadersBounds(const std::vector<std::optional<LoaderFileEntry>>& entries,
	glm::vec3& mins, glm::vec3& maxs, uint32_t* nb_invalid = nullptr
){
	double min_x =  std::numeric_limits<double>::infinity(), min_y = min_x, min_z = min_x;
	double max_x = -std::numeric_limits<double>::infinity(), max_y = max_x, max_z = max_x;
	bool has_bounds = false;
	if(nb_invalid){ *nb_invalid = 0; }
	for(const std::optional<LoaderFileEntry>& entry : entries){
		if(!entry){continue;}
		const laszip_header& h = *entry->header;
		if(!loaderHeaderBoundsAreValid(h)){
			println("WARNING: '{}' has invalid header bounds, not used for the initial octree root", *entry->file);
			if(nb_invalid){ (*nb_invalid)++; }
			continue;
		}
		min_x = std::min(min_x, h.min_x); min_y = std::min(min_y, h.min_y); min_z = std::min(min_z, h.min_z);
		max_x = std::max(max_x, h.max_x); max_y = std::max(max_y, h.max_y); max_z = std::max(max_z, h.max_z);
		has_bounds = true;
	}
	if(!has_bounds){return false;}
	// Same conversion as the points (double to float)
	mins = glm::vec3(static_cast<float>(min_x), static_cast<float>(min_y), static_cast<float>(min_z));
	maxs = glm::vec3(static_cast<float>(max_x), static_cast<float>(max_y), static_cast<float>(max_z));
	return true;
}

/// Bounds of the first overview ("Overview 0"), for the "Zoom to overview" button of the toolbar: the
/// exact bounds of its chunk points (the header bounds may be missing or inaccurate)
/// Function-local static: built on first use, whatever the initialisation order of this file
struct LoaderFirstOverview {
	std::mutex mtx;
	bool is_valid = false;
	glm::vec3 mins = glm::vec3(0.0f);
	glm::vec3 maxs = glm::vec3(0.0f);
};
LoaderFirstOverview& loaderFirstOverview(){
	static LoaderFirstOverview first_overview;
	return first_overview;
}

/// Mix the overview samples of all the files into batches that are sent before any other batch
/// Returns the `filesRecord' entry of these batches ("" if there are none)
std::string loaderCreateOverviewBatches(const std::vector<std::optional<LoaderFileEntry>>& entries,
	const std::vector<std::vector<CPoint>>& samples
){
	uint64_t nb_samples = 0;
	for(const std::vector<CPoint>& file_samples : samples){ nb_samples += file_samples.size(); }
	if(nb_samples == 0){return {};}

	// All the samples, shuffled so that every overview batch spans every file
	std::vector<CPoint> all_samples = {};
	all_samples.reserve(nb_samples);
	for(const std::vector<CPoint>& file_samples : samples){
		all_samples.insert(all_samples.end(), file_samples.begin(), file_samples.end());
	}
	std::shuffle(all_samples.begin(), all_samples.end(), std::minstd_rand(0x5EEDu));

	// Header covering every file: lets the file explorer frame the whole data set
	uint32_t nb_files = 0;
	std::shared_ptr<laszip_header> overview_header = nullptr;
	for(const std::optional<LoaderFileEntry>& entry : entries){
		if(!entry){continue;}
		nb_files++;
		const laszip_header& h = *entry->header;
		if(!overview_header){
			overview_header = std::make_shared<laszip_header>(h);
			// Not owned by this copy
			overview_header->number_of_variable_length_records = 0;
			overview_header->vlrs = nullptr;
			overview_header->user_data_in_header_size = 0;
			overview_header->user_data_in_header = nullptr;
			overview_header->user_data_after_header_size = 0;
			overview_header->user_data_after_header = nullptr;
			continue;
		}
		overview_header->min_x = std::min(overview_header->min_x, h.min_x);
		overview_header->min_y = std::min(overview_header->min_y, h.min_y);
		overview_header->min_z = std::min(overview_header->min_z, h.min_z);
		overview_header->max_x = std::max(overview_header->max_x, h.max_x);
		overview_header->max_y = std::max(overview_header->max_y, h.max_y);
		overview_header->max_z = std::max(overview_header->max_z, h.max_z);
	}

	// Even split: every batch holds at most MAX_POINTS_PER_BATCHES points
	const uint64_t batch_size = OocSimLodSettings::MAX_POINTS_PER_BATCHES;
	const uint64_t nb_batches = (nb_samples + batch_size - 1) / batch_size;

	// A record of its own in the file explorer (the batches belong to no single file)
	// Numbered from 0: "Overview 0" is the overview of the first dropped files
	static std::atomic<uint32_t> nb_overviews{0};
	const uint32_t overview_index = nb_overviews.fetch_add(1);
	const std::string name = format("[Overview #{}]/{} chunk points of {} files",
		overview_index, nb_samples, nb_files
	);

	// The first overview's bounds, for the "Zoom to overview" button of the toolbar
	if(overview_index == 0){
		LoaderGpuVersion::BatchBounds bounds = {};
		for(const CPoint& point : all_samples){ bounds.extend(point.position); }
		if(bounds.isValid()){
			LoaderFirstOverview& first_overview = loaderFirstOverview();
			std::lock_guard<std::mutex> lock(first_overview.mtx);
			first_overview.mins = bounds.mins;
			first_overview.maxs = bounds.maxs;
			first_overview.is_valid = true;
		}
	}
	std::shared_ptr<std::string> shared_name = std::make_shared<std::string>(name);
	{
		std::lock_guard<std::mutex> lock(LoaderGpuVersion::filesRecordMtx);
		LoaderGpuVersion::filesRecord[name].header = overview_header;
		LoaderGpuVersion::filesRecord[name].nb_batches += static_cast<uint32_t>(nb_batches);
		LoaderGpuVersion::filesRecord[name].nb_batches_loaded.fetch_add(static_cast<uint32_t>(nb_batches));
	}

	std::vector<std::pair<uint32_t, std::shared_ptr<PointBatch>>> overview_batches = {};
	for(uint64_t b = 0; b < nb_batches; b++){
		const uint64_t begin = (b * nb_samples) / nb_batches;
		const uint64_t end = ((b + 1) * nb_samples) / nb_batches;

		std::shared_ptr<PointBatch> new_batch = std::make_shared<PointBatch>();
		new_batch->file = shared_name;
		new_batch->header = overview_header;
		new_batch->first = 0;
		new_batch->count = static_cast<uint32_t>(end - begin);
		new_batch->is_overview = true;
		// Already in memory: never picked by the disk loader (only `ToLoad' batches are), it goes
		// through the same states as a loaded batch from here (Sent, ToRemove)
		new_batch->state = BatchState::Loading;
		new_batch->points = std::make_shared<vector<CPoint>>(all_samples.begin() + begin, all_samples.begin() + end);

		// A slot in the batches queue (the device side refers to batches by slot)
		while(true){
			bool found = false;
			for(uint32_t i = 0; i < OocSimLodSettings::BATCHES_LIST_SIZE; i++){
				std::lock_guard<std::mutex> lock(LoaderGpuVersion::batchesQueueMutexes[i]);
				if(LoaderGpuVersion::batchesQueue[i]){continue;}
				LoaderGpuVersion::batchesQueue[i] = new_batch;
				LoaderGpuVersion::slotsBounds[i] = {};
				for(const CPoint& point : *new_batch->points){ LoaderGpuVersion::slotsBounds[i].extend(point.position); }
				overview_batches.push_back({i, new_batch});
				found = true;
				break;
			}
			if(found){break;}
			// Wait for the queue to be emptied
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
	}

	// All at once, so that they are sent together
	{
		std::lock_guard<std::mutex> lock(LoaderGpuVersion::loadedBatchesMtx);
		LoaderGpuVersion::loadedOverviewBatches.insert(LoaderGpuVersion::loadedOverviewBatches.end(),
			overview_batches.begin(), overview_batches.end()
		);
	}
	return name;
}

} // namespace


uint32_t LoaderGpuVersion::nbLoadingThreads(){
	const uint32_t nb_cores = std::max(1u, std::thread::hardware_concurrency());
	uint32_t nb_threads = OocSimLodSettings::MAX_LOADING_THREADS;
	if(nb_threads == 0){ nb_threads = nb_cores / 4; }   // automatic: quarter of the cores
	nb_threads = std::min(nb_threads, nb_cores);
	nb_threads = std::min(nb_threads, std::max(1u, OocSimLodSettings::MAX_BATCHES_PER_LOAD));
	return std::clamp(nb_threads, 1u, 4096u);
}

uint32_t LoaderGpuVersion::nbLoadsDuringOverview(){
	const uint32_t nb_loading = nbLoadingThreads();
	const uint32_t requested = OocSimLodSettings::LOADING_THREADS_DURING_OVERVIEW;
	return std::clamp(requested > 0 ? requested : nb_loading / 2, 1u, nb_loading);
}

namespace {

/// Bounds the LASzip decoding of the loading workers: at most `nbLoadingThreads()' cores decode at
/// once (the overview of newly dropped files is read with every core instead, see
/// `createNewBatchesFromFiles': one seek and one point per chunk, a short burst)
std::counting_semaphore<4096>& loaderDecodingSlots(){
	static std::counting_semaphore<4096> slots(static_cast<std::ptrdiff_t>(LoaderGpuVersion::nbLoadingThreads()));
	return slots;
}

/// Holds one decoding slot for its lifetime. Taken before any per-file mutex, everywhere
struct LoaderDecodingSlot {
	LoaderDecodingSlot(){ loaderDecodingSlots().acquire(); }
	~LoaderDecodingSlot(){ loaderDecodingSlots().release(); }
	LoaderDecodingSlot(const LoaderDecodingSlot&) = delete;
	LoaderDecodingSlot& operator=(const LoaderDecodingSlot&) = delete;
};

} // namespace


void LoaderGpuVersion::createNewBatchesFromFiles(std::vector<std::string> files){
	// Overview only (`loadOverviewOnly'): read once, the whole drop follows the value it had when it
	// started; its regular batches are never created (neither during the overview nor after it)
	const bool is_overview_only = loadOverviewOnly.load();

	std::vector<uint32_t> indices(files.size());
	std::iota(indices.begin(), indices.end(), 0u);
	// The overview (headers + one point per LAZ chunk of every file) is created with the full
	// parallelism: every core. Only this step: the regular batches are then loaded by the
	// `nbLoadingThreads()' loading workers, as before
	const uint32_t nb_cores = std::max(1u, std::thread::hardware_concurrency());
	uint32_t nb_overview_threads = nb_cores;
	auto for_each_file = [&](const std::vector<uint32_t>& order, auto func){
		const uint32_t nb_threads = std::max(1u, std::min<uint32_t>(nb_overview_threads, static_cast<uint32_t>(order.size())));
		std::atomic<uint32_t> next{0};
		auto work = [&](){
			for(uint32_t k = next.fetch_add(1); k < order.size(); k = next.fetch_add(1)){
				func(order[k]);
			}
		};
		std::vector<std::thread> pool;
		pool.reserve(nb_threads);
		for(uint32_t t = 1; t < nb_threads; t++){ pool.emplace_back(work); }
		work();   // the calling thread takes part
		for(std::thread& t : pool){ t.join(); }
	};

	// 1. Register every file (headers)
	std::vector<std::optional<LoaderFileEntry>> entries(files.size());
	for_each_file(indices, [&](uint32_t i){ entries[i] = loaderRegisterFile(files[i]); });

	// The first dropped files give the initial bounding volume of the octree root (the union of their
	// header bounding boxes), before any of their batches is queued: the root is built from it
	// instead of from the first points (only the first proposal counts, see `proposeInitialAABB')
	glm::vec3 header_mins = glm::vec3(0.0f);
	glm::vec3 header_maxs = glm::vec3(0.0f);
	uint32_t nb_invalid_headers = 0;
	const bool has_header_bounds = loaderHeadersBounds(entries, header_mins, header_maxs, &nb_invalid_headers);
	if(has_header_bounds){
		GpuVersion::proposeInitialAABB(header_mins, header_maxs);
	}

	// The progressive overview of this drop (see `initOverview'): about one chunk point per
	// `OVERVIEW_FALLBACK_STRIDE' points (the LASzip default chunk size) is expected
	uint64_t nb_expected_samples = 0;
	for(const std::optional<LoaderFileEntry>& entry : entries){
		if(!entry){continue;}
		const uint64_t stride = std::max<uint64_t>(1, OocSimLodSettings::OVERVIEW_FALLBACK_STRIDE);
		nb_expected_samples += (entry->num_points + stride - 1) / stride;
	}
	const uint32_t drop_id = overviewBeginDrop(nb_expected_samples);
	// Its overview surface (see `initMesh'; 0: no surface buffers). Whatever the method, none too: the
	// toolbar can switch it while the drop is drawn
	const uint32_t mesh_drop_id = meshBeginDrop();

	// The camera frames the dropped files now, before any of their points is read (main thread, next
	// frame, if `autoFocusOnDrop'): the overview fills the view as it is read
	if(has_header_bounds){
		requestFocus({drop_id, header_mins, header_maxs, false});
	}

	// Order of the files for the overview (`overviewFillOrder'; approximate: every core reads files)
	std::vector<uint32_t> overview_order = {};
	for(uint32_t i : indices){ if(entries[i]){ overview_order.push_back(i); } }
	const uint32_t fill_order = overviewFillOrder.load();
	if(fill_order == OocSimLodSettings::OVERVIEW_FILL_SHUFFLED){
		std::shuffle(overview_order.begin(), overview_order.end(), std::mt19937(std::random_device{}()));
	} else if(fill_order == OocSimLodSettings::OVERVIEW_FILL_CENTER_FIRST && has_header_bounds){
		// By distance of the centre of each file (header) to the centre of the drop; the files without
		// valid header bounds last
		const glm::dvec3 centre = 0.5 * (glm::dvec3(header_mins) + glm::dvec3(header_maxs));
		std::vector<double> distances(files.size(), std::numeric_limits<double>::infinity());
		for(uint32_t i : overview_order){
			const laszip_header& h = *entries[i]->header;
			if(!loaderHeaderBoundsAreValid(h)){continue;}
			const glm::dvec3 file_centre = 0.5 * glm::dvec3(h.min_x + h.max_x, h.min_y + h.max_y, h.min_z + h.max_z);
			distances[i] = glm::length(file_centre - centre);
		}
		std::stable_sort(overview_order.begin(), overview_order.end(), [&](uint32_t a, uint32_t b){
			return distances[a] < distances[b];
		});
	}

	// Regular batches during the overview (`loadBatchesDuringOverview'): each file gets its batches as
	// soon as its chunk points are read (their bounds come from them), and the loading workers start
	// on them while the other files are read. Not when the octree root is still unknown: a first drop
	// without valid header bounds gets its root from its overview batches (the first batches
	// inserted), so its regular batches wait for them, as before
	bool is_root_known = has_header_bounds || nbOverviewsCreated.load() > 0;
	if(!is_root_known){
		std::lock_guard<std::mutex> lock(GpuVersion::initialAABBMtx);
		is_root_known = GpuVersion::hasInitialAABB;
	}
	// Overview only: no regular batch at all, the overview reads with every core
	const bool loads_batches_during_overview = !is_overview_only && loadBatchesDuringOverview.load() && is_root_known;
	if(loads_batches_during_overview){
		// The overview reads with the cores the loading workers leave (see `nbLoadsDuringOverview')
		nb_overview_threads = std::max(1u, nb_cores - std::min(nb_cores - 1, nbLoadsDuringOverview()));
		nbOverviewsLoadingBatches++;
	}
	struct LoadingDuringOverviewGuard {
		bool is_active = false;
		~LoadingDuringOverviewGuard(){ if(is_active){ LoaderGpuVersion::nbOverviewsLoadingBatches--; } }
	} loading_guard{loads_batches_during_overview};

	// 2. Overview: the chunk points of every file, drawn as they are read (progressive overview), then
	//    inserted in the octree before anything else once every file is read
	std::vector<std::vector<CPoint>> samples(files.size());
	std::vector<uint64_t> strides(files.size(), 0);
	auto on_points = [drop_id](const CPoint* points, uint64_t nb_points){
		LoaderGpuVersion::overviewAppend(drop_id, points, nb_points);
	};
	// Overview surface, per file (each entry written by the thread of its file only): global id of its
	// first regular batch (`OVERVIEW_MESH_NO_BATCH': none)
	std::vector<uint32_t> mesh_batch_id_bases(files.size(), OVERVIEW_MESH_NO_BATCH);
	// Full parallelism: no decoding slot here (the slots only limit the loading workers)
	for_each_file(overview_order, [&](uint32_t i){
		samples[i] = loaderReadChunkPoints(*entries[i], strides[i], on_points);
		// The surface of the file, before its regular batches exist (a batch inserted first would retire
		// its triangles as soon as they are uploaded anyway: the inserted bits are kept)
		if(mesh_drop_id != 0 && !samples[i].empty()){
			const uint64_t batch_size = std::max<uint64_t>(1, OocSimLodSettings::MAX_POINTS_PER_BATCHES);
			const uint64_t nb_file_batches = (entries[i]->num_points + batch_size - 1) / batch_size;
			// Overview only: no regular batch will ever replace its triangles
			if(!is_overview_only){ mesh_batch_id_bases[i] = meshReserveBatchIds(nb_file_batches); }
			// The method now (switched meanwhile: the file is rebuilt with the new one by a rebuild job)
			const uint32_t mesh_method = overviewMeshMethod.load();
			std::vector<glm::vec3> positions(samples[i].size());
			for(size_t k = 0; k < samples[i].size(); k++){ positions[k] = samples[i][k].position; }
			meshAppendFile(mesh_drop_id, samples[i], strides[i], mesh_batch_id_bases[i], nb_file_batches,
				mesh_method, overviewMeshTriangulateFile(positions, loaderMeshParams(mesh_method)));
		}
		if(loads_batches_during_overview){
			loaderCreateFileBatches(*entries[i], samples[i], strides[i], mesh_batch_id_bases[i]);
			// The summary of the pending batches (send-time hold back, cancellations) sees them now
			std::lock_guard<std::mutex> lock(pendingSummaryMtx);
			pendingSummaryIsValid = false;
		}
	});
	// Every file is read: the loading workers get every decoding slot again
	if(loading_guard.is_active){
		loading_guard.is_active = false;
		nbOverviewsLoadingBatches--;
	}
	const std::string overview_record = loaderCreateOverviewBatches(entries, samples);
	if(!overview_record.empty()){ nbOverviewsCreated++; }
	overviewEndDrop(drop_id, overview_record);

	// Every file of the overview surface is appended: the next rebuild job joins them (seams, see
	// `meshStartRemesh')
	meshEndDrop(mesh_drop_id);

	// Exact bounds of the drop, from its chunk points: the camera moves again if the header bounds
	// were missing, invalid or wrong (only if it is still where the first move put it)
	{
		BatchBounds bounds = {};
		for(const std::vector<CPoint>& file_samples : samples){
			for(const CPoint& point : file_samples){ bounds.extend(point.position); }
		}
		if(bounds.isValid()){
			bool is_header_wrong = !has_header_bounds || nb_invalid_headers > 0;
			if(!is_header_wrong){
				const glm::vec3 margin = glm::vec3(0.01f * glm::length(header_maxs - header_mins) + 1e-3f);
				const glm::vec3 lo = header_mins - margin;
				const glm::vec3 hi = header_maxs + margin;
				is_header_wrong = glm::any(glm::lessThan(bounds.mins, lo)) || glm::any(glm::greaterThan(bounds.maxs, hi));
			}
			if(is_header_wrong){
				requestFocus({drop_id, bounds.mins, bounds.maxs, has_header_bounds});
			}
		}
	}

	// 3. The regular batches of every file (already created during the overview otherwise; never with
	//    overview only: the octree then only receives the overview batches)
	if(!loads_batches_during_overview && !is_overview_only){
		for(uint32_t i = 0; i < entries.size(); i++){
			if(entries[i]){ loaderCreateFileBatches(*entries[i], samples[i], strides[i], mesh_batch_id_bases[i]); }
		}
	}
}


void LoaderGpuVersion::createNewBatches(std::string file){
	createNewBatchesFromFiles({file});
}


bool LoaderGpuVersion::isClearlyBetter(const LoadPriority& a, const LoadPriority& b){
    if(a.tier != b.tier){ return a.tier < b.tier; }
    if(a.tier == 0){ return a.key < OocSimLodSettings::PREEMPTION_FACTOR * b.key; }          // keys are -scores: a's score > factor x b's
    if(a.tier == 1){ return a.key * OocSimLodSettings::PREEMPTION_FACTOR < b.key; }          // keys are distances
    return false;
}

int64_t LoaderGpuVersion::selectBestPending(const CameraState& camera, LoadPriority& best_priority){
    int64_t best = -1;
    best_priority = {};
    for(uint32_t i = 0; i < pendingBatches.size(); i++){
        if(OocSimLodSettings::MAX_READERS_PER_FILE > 0){
            auto busy = filesBeingRead.find(*pendingBatches[i].batch->file);
            if(busy != filesBeingRead.end() && busy->second >= OocSimLodSettings::MAX_READERS_PER_FILE){continue;}
        }
        const LoadPriority priority = loadPriority(pendingBatches[i].bounds, camera);
        if(best < 0 || priority < best_priority){ best = i; best_priority = priority; }
    }
    return best;
}

LoaderGpuVersion::PendingSummary LoaderGpuVersion::getPendingSummary(){
    const auto now = std::chrono::steady_clock::now();
    const auto max_age = std::chrono::duration<double>(OocSimLodSettings::PENDING_SUMMARY_REFRESH_SECONDS);
    {
        std::lock_guard<std::mutex> lock(pendingSummaryMtx);
        if(pendingSummaryIsValid && (now - pendingSummaryTime) < max_age){ return pendingSummary; }
    }

    // Scanned and stored under `pendingBatchesMtx' (lock order: pending -> summary), so that a pick
    // (which invalidates the summary under the same lock) can't be overwritten by an older scan
    const CameraState camera = getCameraState();
    std::lock_guard<std::mutex> lock(pendingBatchesMtx);
    PendingSummary summary = {};
    LoadPriority best = {};
    summary.has_any = selectBestPending(camera, best) >= 0;
    summary.best = best;
    std::lock_guard<std::mutex> lock_summary(pendingSummaryMtx);
    pendingSummary = summary;
    pendingSummaryTime = now;
    pendingSummaryIsValid = true;
    return summary;
}

bool LoaderGpuVersion::hasInViewWork(const CameraState& camera){
    const PendingSummary summary = getPendingSummary();
    if(summary.has_any && summary.best.tier == 0){ return true; }
    std::lock_guard<std::mutex> lock(pendingBatchesMtx);
    for(const auto& [batch, bounds] : loadsInFlightBounds){
        if(loadPriority(bounds, camera).tier == 0){ return true; }
    }
    return false;
}

namespace {

/// Demote the worst loaded (not yet sent) batch if `candidate' is clearly better than it: back to
/// the pending batches (in `demoted', with its exact bounds), its memory and queue slot freed
/// The previewed batches are never demoted (see `updatePreview')
/// `pendingBatchesMtx' and `loadedBatchesMtx' must be held (lock order: pending -> loaded -> slot)
bool loaderDemoteWorstLoaded(
    const LoaderGpuVersion::LoadPriority& candidate,
    const LoaderGpuVersion::CameraState& camera,
    std::vector<LoaderGpuVersion::PendingBatch>& demoted
){
    int64_t worst = -1;
    LoaderGpuVersion::LoadPriority worst_priority = {};
    for(uint32_t k = 0; k < LoaderGpuVersion::loadedBatches.size(); k++){
        // A previewed batch is drawn: it must go on to the device (see `updatePreview')
        if(LoaderGpuVersion::loadedBatches[k].second->is_previewed){continue;}
        const LoaderGpuVersion::LoadPriority priority = LoaderGpuVersion::loadPriority(
            LoaderGpuVersion::slotsBounds[LoaderGpuVersion::loadedBatches[k].first], camera
        );
        if(worst < 0 || worst_priority < priority){ worst = k; worst_priority = priority; }
    }
    if(worst < 0 || !LoaderGpuVersion::isClearlyBetter(candidate, worst_priority)){ return false; }

    const auto [slot, batch] = LoaderGpuVersion::loadedBatches[worst];   // copy: erased below
    LoaderGpuVersion::loadedBatches.erase(LoaderGpuVersion::loadedBatches.begin() + worst);
    LoaderGpuVersion::PendingBatch back = {};
    back.batch = batch;
    back.bounds = LoaderGpuVersion::slotsBounds[slot];
    {
        std::lock_guard<std::mutex> lock_slot(LoaderGpuVersion::batchesQueueMutexes[slot]);
        batch->points.reset();
        batch->state = BatchState::ToLoad;
        LoaderGpuVersion::batchesQueue[slot] = nullptr;
    }
    demoted.push_back(std::move(back));
    return true;
}

} // namespace

namespace {
/// Ask the OS to read the part of `file' holding points [first, first + count) ahead (estimated in
/// proportion of the point data, with one default LAZ chunk of margin), plus the header and the
/// end of the file (the LAZ chunk table, read when the reader is opened)
void loaderReadAhead(const std::string& file, const laszip_header& header, uint64_t first, uint64_t count){
#if defined(__linux__) || defined(__unix__)
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if(fd < 0){return;}
    struct stat info = {};
    if(::fstat(fd, &info) == 0 && info.st_size > 0){
        const uint64_t size = static_cast<uint64_t>(info.st_size);
        const uint64_t data_start = std::min<uint64_t>(header.offset_to_point_data, size);
        const uint64_t nb_points = header.number_of_point_records
            ? header.number_of_point_records
            : header.extended_number_of_point_records;
        if(nb_points > 0 && size > data_start){
            const double bytes_per_point = double(size - data_start) / double(nb_points);
            const uint64_t margin = static_cast<uint64_t>(bytes_per_point * 50000.0) + (uint64_t(1) << 20);
            const uint64_t begin_estimate = data_start + static_cast<uint64_t>(bytes_per_point * double(first));
            const uint64_t begin = (begin_estimate > data_start + margin) ? begin_estimate - margin : data_start;
            const uint64_t end = std::min<uint64_t>(size,
                data_start + static_cast<uint64_t>(bytes_per_point * double(first + count)) + margin);
            if(end > begin){
                ::posix_fadvise(fd, static_cast<off_t>(begin), static_cast<off_t>(end - begin), POSIX_FADV_WILLNEED);
            }
            const uint64_t tail = std::min<uint64_t>(size - data_start, uint64_t(1) << 20);
            ::posix_fadvise(fd, static_cast<off_t>(size - tail), static_cast<off_t>(tail), POSIX_FADV_WILLNEED);
        }
        ::posix_fadvise(fd, 0, static_cast<off_t>(data_start + 8), POSIX_FADV_WILLNEED);
    }
    ::close(fd);
#else
    (void)file; (void)header; (void)first; (void)count;
#endif
}
}

bool LoaderGpuVersion::loadOneBatch(){
    const CameraState camera = getCameraState();
    const uint32_t max_ahead = std::max<uint32_t>(1u,
        OocSimLodSettings::LOAD_AHEAD_FACTOR * OocSimLodSettings::MAX_BATCHES_PER_OCTREE_UPDATE + nbLoadingWorkers
    );

    // Demoted batches are back in `pendingBatches' (under its lock); their file records after
    std::vector<PendingBatch> demoted = {};
    auto record_demoted = [&](){
        for(const PendingBatch& back : demoted){
            std::lock_guard<std::mutex> lock(filesRecordMtx);
            filesRecord[*back.batch->file].nb_batches_loaded.fetch_sub(1);
        }
        demoted.clear();
    };

    // 1. Pick a batch (lock order everywhere: pending -> loaded -> slot; pending -> summary)
    PendingBatch picked = {};
    LoadPriority picked_priority = {};
    {
        std::lock_guard<std::mutex> lock(pendingBatchesMtx);
        if(pendingBatches.empty()){ return false; }

        // An overview is read while its batches are loaded (`LOAD_BATCHES_DURING_OVERVIEW'): fewer
        // loads at once, the overview keeps most of the cores and of the disk (`nbLoadsInFlight' only
        // grows under this lock: the limit is exact)
        if(nbOverviewsLoadingBatches.load() > 0 && nbLoadsInFlight.load() >= nbLoadsDuringOverview()){ return false; }

        // Best batch overall (several workers may read the same file, up to `MAX_READERS_PER_FILE')
        const int64_t chosen = selectBestPending(camera, picked_priority);
        if(chosen < 0){ return false; }

        // Throttle: at most `max_ahead' batches loaded (not yet sent) or being loaded. When full, a
        // clearly better batch replaces the worst loaded one (stale after a camera move, or held back
        // by `sendToDevice' because it is out of view), which goes back to the pending batches
        {
            std::lock_guard<std::mutex> lock_loaded(loadedBatchesMtx);
            const uint32_t nb_ahead = static_cast<uint32_t>(loadedBatches.size() + loadedOverviewBatches.size()) + nbLoadsInFlight.load();
            if(nb_ahead >= max_ahead && !loaderDemoteWorstLoaded(picked_priority, camera, demoted)){
                return false;
            }
        }

        picked = std::move(pendingBatches[chosen]);
        pendingBatches[chosen] = std::move(pendingBatches.back());
        pendingBatches.pop_back();
        pendingBatches.insert(pendingBatches.end(), demoted.begin(), demoted.end());
        filesBeingRead[*picked.batch->file]++;
        loadsInFlightBounds[picked.batch.get()] = picked.bounds;
        nbLoadsInFlight++;

        // The summary may name the batch just picked: scanned again on its next use
        std::lock_guard<std::mutex> lock_summary(pendingSummaryMtx);
        pendingSummaryIsValid = false;
    }
    record_demoted();

    // Undo the bookkeeping of step 1, and put the batch back into the pending batches if asked
    // (in the same critical section: another worker may pick it right away)
    auto finish = [&](bool back_to_pending){
        // No progressive preview anymore: loaded (its preview region shows the whole batch from now
        // on), or not loaded (its region, if any, is released)
        {
            std::lock_guard<std::mutex> lock(partialPreviewMtx);
            std::erase_if(partialPreviews, [&](const LoaderPartialPreview& entry){ return entry.batch == picked.batch; });
            picked.batch->partial_points.reset();
        }
        picked.batch->is_decoding = false;

        std::lock_guard<std::mutex> lock(pendingBatchesMtx);
        filesBeingRead[*picked.batch->file]--;
        loadsInFlightBounds.erase(picked.batch.get());
        nbLoadsInFlight--;
        if(back_to_pending){ pendingBatches.push_back(picked); }
    };

    // 2. A queue slot (the device side refers to batches by slot)
    auto take_slot = [&]() -> uint32_t {
        for(uint32_t i = 0; i < OocSimLodSettings::BATCHES_LIST_SIZE; i++){
            std::lock_guard<std::mutex> lock(batchesQueueMutexes[i]);
            if(batchesQueue[i]){continue;}
            picked.batch->state = BatchState::Loading;
            batchesQueue[i] = picked.batch;
            slotsBounds[i] = picked.bounds;
            return i;
        }
        return OocSimLodSettings::BATCHES_LIST_SIZE;
    };
    uint32_t slot = take_slot();
    if(slot == OocSimLodSettings::BATCHES_LIST_SIZE){
        // Every slot is taken: free the slot of the worst loaded batch if this one is clearly better
        // (the batches held back by `sendToDevice' must never block a batch in view)
        bool has_demoted = false;
        {
            std::lock_guard<std::mutex> lock(pendingBatchesMtx);
            std::lock_guard<std::mutex> lock_loaded(loadedBatchesMtx);
            has_demoted = loaderDemoteWorstLoaded(picked_priority, camera, demoted);
            pendingBatches.insert(pendingBatches.end(), demoted.begin(), demoted.end());
        }
        record_demoted();
        if(has_demoted){ slot = take_slot(); }
    }
    if(slot == OocSimLodSettings::BATCHES_LIST_SIZE){
        // No free slot: back to the pending batches for later
        finish(true);
        return false;
    }
    const std::shared_ptr<PointBatch>& batch = picked.batch;
    batch->is_decoding = true;

    // 3. Load it into a local buffer: nothing is published unless the whole batch was read
    //    (after a LAZ decoding error, the points decoded just before it can't be trusted)
    auto release_slot = [&](){
        std::lock_guard<std::mutex> lock(batchesQueueMutexes[slot]);
        batchesQueue[slot] = nullptr;
    };
    auto fail = [&](const char* reason){
        release_slot();
        picked.nb_failures++;
        const bool will_retry = picked.nb_failures < OocSimLodSettings::MAX_LOAD_ATTEMPTS;
        if(will_retry){
            println("WARNING: {} for '{}' (points {} to {}), attempt {}/{}; the batch will be loaded again",
                reason, *batch->file, batch->first, batch->first + batch->count, picked.nb_failures, OocSimLodSettings::MAX_LOAD_ATTEMPTS
            );
            batch->points.reset();
            batch->state = BatchState::ToLoad;
        } else {
            println("ERROR: {} for '{}' (points {} to {}), {} attempts failed; the batch is skipped",
                reason, *batch->file, batch->first, batch->first + batch->count, picked.nb_failures
            );
            if(!batch->is_overview){
                nbPointsSkipped.fetch_add(batch->count, std::memory_order_relaxed);
            }
        }
        finish(will_retry);
    };
    // Cancelled because a pending batch became clearly better (camera move): nothing of it was
    // published, it goes back to the pending batches as it was (not a failure)
    auto cancel = [&](){
        release_slot();
        batch->points.reset();
        batch->state = BatchState::ToLoad;
        finish(true);
    };
    auto should_cancel = [&]() -> bool {
        if(stopLoadingWorkers){ return true; }
        const LoadPriority mine = loadPriority(picked.bounds, getCameraState());
        const PendingSummary summary = getPendingSummary();
        if(!(summary.has_any && isClearlyBetter(summary.best, mine))){ return false; }
        // A batch whose progressive preview is drawn in view is not cancelled (what is drawn is not
        // lost); out of view, it is (its region is released: nothing visible disappears, and the
        // worker moves on to the new view). Decided under the preview lock, so that the preview can't
        // pick it meanwhile
        std::lock_guard<std::mutex> lock(partialPreviewMtx);
        if(batch->is_previewed && mine.tier == 0){ return false; }
        std::erase_if(partialPreviews, [&](const LoaderPartialPreview& entry){ return entry.batch == batch; });
        batch->partial_points.reset();
        return true;
    };

    // Progressive preview of a batch in view: an even subsample of the points decoded so far (the
    // ones within the file's extent, as kept below), published for `updatePreview'
    const bool is_progressive = OocSimLodSettings::PREVIEW_PROGRESSIVE && previewDevicePoints && previewPointsPerRegion > 0
        && picked_priority.tier == 0;
    glm::vec3 extent_lo = glm::vec3(0.0f);
    glm::vec3 extent_hi = glm::vec3(0.0f);
    {
        const laszip_header& h = *batch->header;
        const double tolerance_x = 2.0 * h.x_scale_factor + 1e-3 * (h.max_x - h.min_x);
        const double tolerance_y = 2.0 * h.y_scale_factor + 1e-3 * (h.max_y - h.min_y);
        const double tolerance_z = 2.0 * h.z_scale_factor + 1e-3 * (h.max_z - h.min_z);
        extent_lo = glm::vec3(float(h.min_x - tolerance_x), float(h.min_y - tolerance_y), float(h.min_z - tolerance_z));
        extent_hi = glm::vec3(float(h.max_x + tolerance_x), float(h.max_y + tolerance_y), float(h.max_z + tolerance_z));
    }
    auto publish_partial = [&](const std::vector<CPoint>& decoded){
        const uint64_t nb_decoded = decoded.size();
        const uint32_t nb_wanted = static_cast<uint32_t>(std::min<uint64_t>(nb_decoded, previewPointsPerRegion));
        if(nb_wanted == 0){return;}
        auto subsample = std::make_shared<std::vector<CPoint>>();
        subsample->reserve(nb_wanted);
        const uint64_t step = (nb_decoded << 32) / nb_wanted;   // 32.32 fixed point
        uint64_t position = 0;
        for(uint32_t j = 0; j < nb_wanted; j++){
            const CPoint& point = decoded[position >> 32];
            position += step;
            const glm::vec3& p = point.position;
            if(p.x >= extent_lo.x && p.x <= extent_hi.x && p.y >= extent_lo.y && p.y <= extent_hi.y
                && p.z >= extent_lo.z && p.z <= extent_hi.z
            ){ subsample->push_back(point); }
        }
        if(subsample->empty()){return;}
        std::lock_guard<std::mutex> lock(partialPreviewMtx);
        batch->partial_points = std::move(subsample);
        batch->partial_version++;
        const bool is_registered = std::any_of(partialPreviews.begin(), partialPreviews.end(),
            [&](const LoaderPartialPreview& entry){ return entry.batch == batch; });
        if(!is_registered){ partialPreviews.push_back({batch, picked.bounds}); }
    };

    std::vector<CPoint> points = {};
    const char* failure = nullptr;
    bool is_cancelled = false;
    {
        // At most `nbLoadingThreads()' decodings at once
        // (no per-file lock: every worker has its own LASzip reader, so several workers can decode
        // different batches of the same file, see `MAX_READERS_PER_FILE')
        LoaderDecodingSlot decoding_slot;
        // Closed and destroyed on every exit of this scope, exceptions included (an escaping
        // exception used to leak the reader, its file, the slot and the in-flight counters)
        struct ReaderGuard {
            laszip_POINTER reader = nullptr;
            bool is_open = false;
            ~ReaderGuard(){
                if(is_open){ laszip_close_reader(reader); }
                if(reader){ laszip_destroy(reader); }
            }
        } guard;
        laszip_point* laz_point = nullptr;
        if(OocSimLodSettings::READ_AHEAD){ loaderReadAhead(*batch->file, *batch->header, batch->first, batch->count); }
        {
            // LASzip's logging (lasmessage.cpp) is global and not thread-safe: opening a file and the
            // first decoding (which reads the chunk table) may log, so they are serialised
            std::lock_guard<std::mutex> lock(laszipReaderMtx);
            laszip_BOOL is_compressed = 0;
            if(laszip_create(&guard.reader)){
                guard.reader = nullptr;
                failure = "creating the laszip reader";
            } else if(laszip_open_reader(guard.reader, (*batch->file).c_str(), &is_compressed)){
                failure = "opening the file";
            } else {
                guard.is_open = true;
                if(laszip_get_point_pointer(guard.reader, &laz_point) || laszip_read_point(guard.reader)){
                    failure = "initialising the decoder";
                }
            }
        }

        if(!failure && laszip_seek_point(guard.reader, static_cast<laszip_I64>(batch->first))){
            failure = "seeking the first point";
        }
        if(!failure){
            // The batch size is read once: nothing may change it while it is being loaded
            const uint64_t nb_points_to_read = batch->count;
            const uint64_t check_interval = std::max<uint64_t>(1, OocSimLodSettings::CANCEL_CHECK_INTERVAL);
            const LoaderPointConverter convert(*batch->header);
            try {
                points.reserve(nb_points_to_read);
                uint64_t next_partial = std::max<uint64_t>(1, OocSimLodSettings::PREVIEW_PROGRESSIVE_FIRST_POINTS);
                for(uint64_t i = 0; i < nb_points_to_read; i++){
                    // Still worth it with the current camera? (not once half of it is decoded)
                    if(i > 0 && (i % check_interval) == 0 && 2 * i < nb_points_to_read && should_cancel()){
                        is_cancelled = true;
                        break;
                    }
                    if(laszip_read_point(guard.reader)){
                        failure = "reading a point";
                        break;
                    }
                    convert(laz_point, points.emplace_back());   // written in place (capacity reserved)
                    if(is_progressive && i + 1 == next_partial && i + 1 < nb_points_to_read){
                        publish_partial(points);
                        next_partial += std::max<uint64_t>(1, OocSimLodSettings::PREVIEW_PROGRESSIVE_INTERVAL);
                    }
                }
            } catch(const std::bad_alloc&){
                failure = "out of host memory";
                points = {};
            }
        }
    }
    if(failure){ fail(failure); return true; }
    if(is_cancelled){ cancel(); return true; }

    // Points outside of the file's extent can only be decoding garbage (a corrupted LAZ chunk is only
    // detected some points after the decoder started producing garbage, possibly in the next batch):
    // dropped. The tolerance covers the quantisation of the coordinates and a slightly stale header.
    {
        const laszip_header& h = *batch->header;
        const double tolerance_x = 2.0 * h.x_scale_factor + 1e-3 * (h.max_x - h.min_x);
        const double tolerance_y = 2.0 * h.y_scale_factor + 1e-3 * (h.max_y - h.min_y);
        const double tolerance_z = 2.0 * h.z_scale_factor + 1e-3 * (h.max_z - h.min_z);
        const glm::vec3 lo = glm::vec3(float(h.min_x - tolerance_x), float(h.min_y - tolerance_y), float(h.min_z - tolerance_z));
        const glm::vec3 hi = glm::vec3(float(h.max_x + tolerance_x), float(h.max_y + tolerance_y), float(h.max_z + tolerance_z));
        const size_t nb_read = points.size();
        points.erase(std::remove_if(points.begin(), points.end(), [&](const CPoint& point){
            const glm::vec3& p = point.position;
            return !(p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z);
        }), points.end());
        if(points.size() != nb_read){
            static std::mutex warned_mtx;
            static std::unordered_set<std::string> warned_files;
            std::lock_guard<std::mutex> lock(warned_mtx);
            if(warned_files.insert(*batch->file).second){
                println("WARNING: '{}' (points {} to {}): {} points outside of the file's extent were dropped; the file may be corrupted (further cases for this file not reported)",
                    *batch->file, batch->first, batch->first + batch->count, nb_read - points.size()
                );
            }
        }
    }
    // The dropped points will never be inserted: counted as skipped by the loading progress
    if(!batch->is_overview && points.size() < batch->count){
        nbPointsSkipped.fetch_add(batch->count - points.size(), std::memory_order_relaxed);
    }
    if(points.empty()){
        // Nothing valid: free the slot, nothing to send
        release_slot();
        finish(false);
        return true;
    }
    batch->count = static_cast<uint32_t>(points.size());

    BatchBounds loaded_bounds = {};
    for(const CPoint& point : points){
        loaded_bounds.extend(point.position);
    }
    try {
        batch->points = std::make_shared<vector<CPoint>>(std::move(points));
    } catch(const std::bad_alloc&){
        fail("out of host memory");
        return true;
    }

    // 4. Publish it, with its exact bounds (written before it is visible in `loadedBatches')
    slotsBounds[slot] = loaded_bounds;
    {
        std::lock_guard<std::mutex> lock(loadedBatchesMtx);
        loadedBatches.push_back({slot, batch});
    }
    {
        std::lock_guard<std::mutex> lock(filesRecordMtx);
        filesRecord[*batch->file].nb_batches_loaded.fetch_add(1);
    }
    finish(false);
    return true;
}

void LoaderGpuVersion::loadPendingBatches(){
    // Parallel: persistent workers, each loading the current best batch as soon as it is free
    // (no round waiting for its slowest batch, decisions taken with the camera of the moment)
    {
        std::lock_guard<std::mutex> lock(loadingWorkersMtx);
        if(loadingWorkers.empty() && !stopLoadingWorkers){
            // Not every core: see `nbLoadingThreads' (`MAX_LOADING_THREADS' in settings.toml)
            const uint32_t nb_workers = nbLoadingThreads();
            nbLoadingWorkers = nb_workers;
            // Joined before the static data they use is destroyed, however the program exits: an
            // `atexit' handler registered now runs before the destructors of the statics constructed
            // earlier (an error elsewhere used to destroy `filesBeingRead' under a running worker)
            static std::once_flag exit_handler_flag;
            std::call_once(exit_handler_flag, [](){ std::atexit([](){ LoaderGpuVersion::stopLoading(); }); });
            for(uint32_t w = 0; w < nb_workers; w++){
                loadingWorkers.emplace_back([](){
                    while(!stopLoadingWorkers){
                        bool has_loaded = false;
                        try {
                            has_loaded = loadOneBatch();
                        } catch(const std::exception& e){
                            println("ERROR: loading worker: {}", e.what());
                        } catch(...){
                            println("ERROR: loading worker: unknown exception");
                        }
                        if(!has_loaded){
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    }
                });
            }
        }
    }
    // The calling loop (`loadingRoutine') keeps clearing the inserted batches
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

void LoaderGpuVersion::stopLoading(){
    stopLoadingWorkers = true;
    {
        std::lock_guard<std::mutex> lock(loadingWorkersMtx);
        for(std::thread& worker : loadingWorkers){
            if(worker.joinable()){ worker.join(); }
        }
        loadingWorkers.clear();
    }
    // Wait for the calls of `loadingRoutine' in progress on other threads (they check
    // `stopLoadingWorkers' after announcing themselves, so none can start after this)
    const uint32_t own = loaderIsInsideLoadingRoutine ? 1u : 0u;
    while(nbLoadingRoutinesRunning.load() > own){
        std::this_thread::yield();
    }
}









namespace {
/// Folder tree of `LoaderGpuVersion::filesRecordUi' (main thread only): rebuilt when the number of
/// files changes. The `FileInfo' pointers stay valid: `filesRecord' never erases an entry, and an
/// `unordered_map' keeps its elements in place when it grows
struct LoaderFilesTreeCache {
    struct File {
        std::string name = "";
        std::string full_path = "";
        const LoaderGpuVersion::FileInfo* info = nullptr;
    };
    struct Dir {
        std::string path = "";
        std::vector<File> files = {};
    };
    std::vector<Dir> dirs = {};
    size_t nb_files = 0;
};
LoaderFilesTreeCache& loaderFilesTreeCache(){
    static LoaderFilesTreeCache cache = {};
    return cache;
}
}

LoaderProgress LoaderGpuVersion::loadingProgress(){
    LoaderProgress progress = {};
    progress.nb_points_to_load = nbPointsToLoad.load(std::memory_order_relaxed);
    progress.nb_points_inserted = nbPointsInserted.load(std::memory_order_relaxed);
    progress.nb_points_skipped = nbPointsSkipped.load(std::memory_order_relaxed);

    // Insertion rate: measured once per period of `LOAD_RATE_WINDOW_SECONDS' (points inserted during
    // the period / its duration) and shown unchanged until the next period ends
    static auto period_start = std::chrono::steady_clock::now();
    static uint64_t period_start_points = progress.nb_points_inserted;
    static double rate = 0.0;
    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - period_start).count();
    if(elapsed >= OocSimLodSettings::LOAD_RATE_WINDOW_SECONDS){
        const uint64_t done = progress.nb_points_inserted;
        rate = (done >= period_start_points) ? double(done - period_start_points) / elapsed : 0.0;
        period_start = now;
        period_start_points = done;
    }
    progress.points_per_second = rate;
    return progress;
}

void LoaderGpuVersion::overviewToolbarUi(){
    // Same look as the widget buttons of the toolbar: highlighted when active
    auto highlighted_button = [](const char* label, bool is_active){
        ImGui::PushStyleColor(ImGuiCol_Button, is_active ? ImVec4(0.06f, 0.53f, 0.98f, 1.00f) : ImGui::GetStyle().Colors[ImGuiCol_Button]);
        const bool is_pressed = ImGui::Button(label);
        ImGui::PopStyleColor(1);
        return is_pressed;
    };

    // Row 1: the File Explorer window, the camera on the first overview, the camera move on a drop
    if (highlighted_button("File explorer##overview", CuRastSettings::showFileExplorer)) {
        CuRastSettings::showFileExplorer = !CuRastSettings::showFileExplorer;
    }
    if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Show / hide the File Explorer window (dropped files and their loading)"); }
    ImGui::SameLine();
    {
        // Zoom on the first overview (the chunk points of the first dropped files)
        bool has_first_overview = false;
        glm::vec3 mins = glm::vec3(0.0f);
        glm::vec3 maxs = glm::vec3(0.0f);
        {
            LoaderFirstOverview& first_overview = loaderFirstOverview();
            std::lock_guard<std::mutex> lock(first_overview.mtx);
            has_first_overview = first_overview.is_valid;
            mins = first_overview.mins;
            maxs = first_overview.maxs;
        }
        ImGui::BeginDisabled(!has_first_overview);
        if (ImGui::Button("Zoom to overview##overview") && has_first_overview) {
            printf("Zooming out on the entire cloud\n");
            Runtime::controls->focus(mins, maxs, 1.f);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) { ImGui::SetTooltip("Frame the overview of the first dropped files"); }
    }
    // Drops: camera move and order of the progressive overview (settings.toml: AUTO_FOCUS_ON_DROP,
    // OVERVIEW_FILL_ORDER); they apply to the next drop
    ImGui::SameLine();
    ImGui::Checkbox("Auto focus##overview", &autoFocusOnDrop);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Move the camera onto the dropped files as soon as their headers are read");
    }

    // Row 2: how the next drops are loaded
    const char* fill_orders[] = {"As dropped", "Shuffled", "Center first"};
    int fill_order = static_cast<int>(std::min<uint32_t>(overviewFillOrder.load(), 2u));
    ImGui::SetNextItemWidth(110.0f);
    if (ImGui::Combo("##overview_fill_order", &fill_order, fill_orders, IM_ARRAYSIZE(fill_orders))) {
        overviewFillOrder = static_cast<uint32_t>(fill_order);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Order in which the files of a drop are read for the overview:\n"
            "  As dropped: folder order (a tiled dataset fills tile after tile)\n"
            "  Shuffled: random, the whole area fills evenly\n"
            "  Center first: from the centre of the dropped area outwards");
    }
    ImGui::SameLine();
    bool load_overview_only = loadOverviewOnly.load();
    // No effect with overview only (no regular batch is created)
    ImGui::BeginDisabled(load_overview_only);
    bool load_batches_during_overview = loadBatchesDuringOverview.load();
    if (ImGui::Checkbox("Batches during overview##overview", &load_batches_during_overview)) {
        loadBatchesDuringOverview = load_batches_during_overview;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Load batches during the overview: the files already read by the overview are loaded\n"
            "(the closest first) while it reads the others (applies to the next drop)");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Checkbox("Overview only##overview", &load_overview_only)) {
        loadOverviewOnly = load_overview_only;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Load the overview only: only the chunk points (one per LAZ chunk) go into the octree, the\n"
            "regular batches of the next drops are never created, nothing else of their files is loaded");
    }

    // Row 3: overview surface (settings.toml: OVERVIEW_MESH_*): drawn or not, method (a switch rebuilds
    // the drawn drops), how full its buffers are. The methods share the buffers: switching allocates nothing. With
    // OVERVIEW_MESH_METHOD = "none" there are no buffers: disabled
    const bool has_mesh = meshDeviceVertices != nullptr;
    uint64_t nb_vertices = 0, nb_triangles = 0;
    if (has_mesh) {
        std::lock_guard<std::mutex> lock(meshMtx);
        nb_vertices = meshVerticesWritten;
        nb_triangles = meshTrianglesWritten;
    }
    ImGui::BeginDisabled(!has_mesh);
    ImGui::Checkbox("Surface##overview", &drawOverviewMesh);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        if (has_mesh) {
            ImGui::SetTooltip("Draw the overview surface: triangles of the chunk points of every file, drawn until the\n"
                "real points of their region are inserted in the octree\n"
                "%llu / %llu vertices, %llu / %llu triangles in use",
                (unsigned long long)nb_vertices, (unsigned long long)meshVertexCapacity,
                (unsigned long long)nb_triangles, (unsigned long long)meshTriangleCapacity);
        } else {
            ImGui::SetTooltip("No overview surface: OVERVIEW_MESH_METHOD = \"none\" (or OVERVIEW_MESH_MAX_VERTICES = 0)\n"
                "in settings.toml, nothing is allocated");
        }
    }
    ImGui::SameLine();
    const char* mesh_methods[] = {"None", "Delaunay XY", "ImMesh", "Ball pivoting", "Auto splats"};
    int mesh_method = static_cast<int>(std::min<uint32_t>(overviewMeshMethod.load(), 4u));
    ImGui::SetNextItemWidth(110.0f);
    ImGui::BeginDisabled(!has_mesh);
    if (ImGui::Combo("##overview_mesh_method", &mesh_method, mesh_methods, IM_ARRAYSIZE(mesh_methods))) {
        overviewMeshMethod = static_cast<uint32_t>(mesh_method);
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Surface of the chunk points (a switch rebuilds the surface of the drops already drawn, in\n"
            "the background, in the same buffers):\n"
            "  None: no surface\n"
            "  Delaunay XY: LidarScout's first stage (2D Delaunay in the XY plane): terrain\n"
            "  ImMesh: voxel-wise local planes (ImMesh): 3D surfaces too, slower to build\n"
            "  Ball pivoting: a ball rolling over the points: 3D, open where the points are too sparse\n"
            "  Auto splats: an opaque ellipse per chunk point (Auto Splats, once per file): no triangle");
    }
    ImGui::SameLine();
    const char* color_methods[] = {"Raw colors", "Laplacian", "Weighted laplacian", "Gaussian kNN"};
    int color_method = static_cast<int>(std::min<uint32_t>(overviewMeshColorSmoothing.load(), 3u));
    ImGui::SetNextItemWidth(130.0f);
    ImGui::BeginDisabled(!has_mesh);
    if (ImGui::Combo("##overview_mesh_colors", &color_method, color_methods, IM_ARRAYSIZE(color_methods))) {
        overviewMeshColorSmoothing = static_cast<uint32_t>(color_method);
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Colors of the surface, smoothed once all the files of a drop are read (a switch applies to the\n"
            "drops already drawn, in the background; the colors of the chunk points are kept):\n"
            "  Raw colors: the colors of the chunk points\n"
            "  Laplacian: mean of the neighbours in the triangles, across the files (OVERVIEW_MESH_COLOR_ITERATIONS)\n"
            "  Weighted laplacian: same, nearer neighbours count more (uneven sampling)\n"
            "  Gaussian kNN: Gaussian mean of the nearest points, whatever the surface (splats too;\n"
            "    OVERVIEW_MESH_COLOR_NEIGHBOURS)");
    }
    // A rebuild job is running (main thread only, like the job pointer)
    if (meshRemeshJob) {
        ImGui::SameLine();
        ImGui::TextDisabled("rebuilding...");
    }
}

void LoaderGpuVersion::filesRecordUi(){
    // Shown / hidden from the toolbar (Overview section) or with its close button
    if (!CuRastSettings::showFileExplorer) { return; }
	ImGui::SetNextWindowSize(ImVec2(500, 400), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("File Explorer", &CuRastSettings::showFileExplorer)) {
        ImGui::End();
        return;
    }

    // Folder tree of the files, cached (see `LoaderFilesTreeCache'): rebuilt only when files were
    // added (`filesRecord' entries are never erased), instead of every frame
    LoaderFilesTreeCache& tree = loaderFilesTreeCache();
    {
        std::lock_guard<std::mutex> lock(filesRecordMtx);
        if(filesRecord.size() != tree.nb_files){
            std::map<std::string, std::vector<LoaderFilesTreeCache::File>> dirs = {};
            for(auto& [full_path, info] : filesRecord){
                const fs::path path(full_path);
                dirs[path.parent_path().string()].push_back({path.filename().string(), full_path, &info});
            }
            tree.dirs.clear();
            tree.dirs.reserve(dirs.size());
            for(auto& [dir, files] : dirs){
                std::sort(files.begin(), files.end(), [](const auto& a, const auto& b){ return a.name < b.name; });
                tree.dirs.push_back({dir, std::move(files)});
            }
            tree.nb_files = filesRecord.size();
        }
    }

    // Render tree
    for(const LoaderFilesTreeCache::Dir& dir : tree.dirs){
        // Use the directory path as the tree node label
        // Collapsed when it first appears (no `ImGuiTreeNodeFlags_DefaultOpen'): ImGui then keeps
        // the open / closed state chosen by the user (the label is the node id)
        if(!ImGui::TreeNodeEx(dir.path.c_str(), ImGuiTreeNodeFlags_SpanAvailWidth)){continue;}

        // Only the files in the visible part of the window are drawn (every file has the same
        // height: the clipper measures the first one)
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(dir.files.size()));
        while(clipper.Step()){
            const int first = clipper.DisplayStart;
            const int last = clipper.DisplayEnd;

            // Snapshot of the visible files, under a single lock (the header and `nb_batches' are
            // written under it when a file is registered again; the other counters are atomics)
            struct Row {
                bool has_header = false;
                glm::vec3 mins = glm::vec3(0.0f);
                glm::vec3 maxs = glm::vec3(0.0f);
                uint32_t nb_batches = 0;
            };
            std::vector<Row> rows(static_cast<size_t>(std::max(0, last - first)));
            {
                std::lock_guard<std::mutex> lock(filesRecordMtx);
                for(int k = first; k < last; k++){
                    const FileInfo& info = *dir.files[k].info;
                    Row& row = rows[k - first];
                    row.nb_batches = info.nb_batches;
                    if(info.header){
                        row.has_header = true;
                        row.mins = glm::vec3(float(info.header->min_x), float(info.header->min_y), float(info.header->min_z));
                        row.maxs = glm::vec3(float(info.header->max_x), float(info.header->max_y), float(info.header->max_z));
                    }
                }
            }

            for(int k = first; k < last; k++){
                const LoaderFilesTreeCache::File& file = dir.files[k];
                const Row& row = rows[k - first];
                const uint32_t nb_batches           = row.nb_batches;
                const uint32_t nb_batches_loaded    = file.info->nb_batches_loaded.load(std::memory_order_relaxed);
                const uint32_t nb_batches_on_device = file.info->nb_batches_on_device.load(std::memory_order_relaxed);
                const uint32_t nb_batches_inserted  = file.info->nb_batches_inserted.load(std::memory_order_relaxed);

                // --- Clickable file label ---
                ImGui::PushID(file.full_path.c_str());

                if(ImGui::Selectable(file.name.c_str(), false, ImGuiSelectableFlags_None, ImVec2(0, 0)) && row.has_header){
                    printf("Zooming in on: %s\n", file.full_path.c_str());
                    Runtime::controls->focus(row.mins, row.maxs, 1.f);
                }

                // --- Progress bars ---
                const ImVec4 bar_color = ImVec4(0.2f, 0.8f, 0.3f, 1.0f);
                auto bar = [&](const char* label, uint32_t value){
                    const float fraction = (nb_batches > 0)
                        ? static_cast<float>(value) / static_cast<float>(nb_batches)
                        : 0.0f;
                    char overlay[64];
                    snprintf(overlay, sizeof(overlay), "%s %u / %u", label, value, nb_batches);
                    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, bar_color);
                    ImGui::ProgressBar(fraction, ImVec2(-1.0f, 0.0f), overlay);
                    ImGui::PopStyleColor();
                };
                bar("Loaded:", nb_batches_loaded);
                bar("On device:", nb_batches_on_device);
                bar("Inserted: ", nb_batches_inserted);

                ImGui::Separator();
                ImGui::PopID();
            }
        }

        ImGui::TreePop();
    }

    ImGui::End();
}