#pragma once

// Fallbacks for warp-level primitives that need compute capability 7.0+
// (__match_any_sync, and through it cg::labeled_partition / coalesced_group::match_any).
// On Volta and newer the cooperative groups functions are used unchanged; on older GPUs
// (e.g. Pascal, compute_61) the same results are computed with shuffles and ballots.

#include <cooperative_groups.h>

namespace warp_compat {

namespace cg = cooperative_groups;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700

__device__ inline uint32_t lane_id(){
	uint32_t lane;
	asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
	return lane;
}

// Mask of the lanes in <active> whose <key> equals the calling lane's key (__match_any_sync)
template<typename T>
__device__ inline uint32_t match_any_lanes(uint32_t active, T key){
	uint32_t remaining = active;
	uint32_t result = 0;
	while(remaining){
		int leader = __ffs(remaining) - 1;
		T leaderKey = __shfl_sync(active, key, leader);
		uint32_t equal = __ballot_sync(active, key == leaderKey);
		if(key == leaderKey) result = equal;
		remaining &= ~equal;
	}
	return result;
}

// Bits of <lanes> moved to the rank (index among the <active> lanes) of each lane
__device__ inline uint32_t pack_lanes(uint32_t active, uint32_t lanes){
	uint32_t packed = 0;
	uint32_t rank = 0;
	for(uint32_t m = active; m != 0; m &= m - 1){
		uint32_t bit = m & (~m + 1);
		if(lanes & bit) packed |= (1u << rank);
		rank++;
	}
	return packed;
}

// Subset of cg::labeled_partition's group interface used by the kernels
struct LabeledGroup{
	uint32_t lanes;
	uint32_t lane;

	__device__ uint32_t thread_rank() const { return __popc(lanes & ((1u << lane) - 1u)); }
	__device__ uint32_t num_threads() const { return __popc(lanes); }
	__device__ uint32_t size() const { return num_threads(); }

	template<typename T>
	__device__ T shfl(T value, uint32_t srcRank) const {
		uint32_t m = lanes;
		for(uint32_t i = 0; i < srcRank; i++) m &= m - 1;
		return __shfl_sync(lanes, value, __ffs(m) - 1);
	}
};

#endif

// Same as group.match_any(key): mask of the group ranks holding the same key
template<typename T>
__device__ inline uint32_t match_any(const cg::coalesced_group& group, T key){
#if __CUDA_ARCH__ >= 700
	return group.match_any(key);
#else
	uint32_t active = __activemask();
	return pack_lanes(active, match_any_lanes(active, key));
#endif
}

// Same as cg::labeled_partition(group, label)
template<typename T>
__device__ inline auto labeled_partition(const cg::coalesced_group& group, T label){
#if __CUDA_ARCH__ >= 700
	return cg::labeled_partition(group, label);
#else
	uint32_t active = __activemask();
	return LabeledGroup{match_any_lanes(active, label), lane_id()};
#endif
}

}
