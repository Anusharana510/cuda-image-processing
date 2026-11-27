#include "kernels.cuh"

#include "image_math.h"

namespace gpu_batch {
namespace {

constexpr int kBlockDim = 16;  // 16x16 = 256 threads = one per histogram bin.
constexpr int kSobelTile = kBlockDim;
constexpr int kSobelHalo = 1;

__device__ __forceinline__ int Clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void HistogramKernel(const uint8_t* src, size_t pitch, int width,
                                int height, uint32_t* histogram) {
  __shared__ uint32_t local_bins[kHistogramBins];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  local_bins[tid] = 0;
  __syncthreads();

  // Grid-stride loop so a modest grid can cover very large images.
  for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height;
       y += blockDim.y * gridDim.y) {
    const uint8_t* row = src + y * pitch;
    for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width;
         x += blockDim.x * gridDim.x) {
      atomicAdd(&local_bins[row[x]], 1u);
    }
  }
  __syncthreads();

  const uint32_t count = local_bins[tid];
  if (count > 0) atomicAdd(&histogram[tid], count);
}

__global__ void BuildEqualizationLutKernel(const uint32_t* histogram,
                                           uint32_t pixel_count,
                                           uint8_t* lut) {
  __shared__ uint32_t cdf[kHistogramBins];
  __shared__ int first_nonzero_bin;
  const int i = threadIdx.x;

  if (i == 0) first_nonzero_bin = kHistogramBins - 1;
  cdf[i] = histogram[i];
  __syncthreads();
  if (cdf[i] > 0) atomicMin(&first_nonzero_bin, i);

  // Hillis-Steele inclusive scan (log2(256) = 8 steps).
  for (int offset = 1; offset < kHistogramBins; offset <<= 1) {
    const uint32_t addend = (i >= offset) ? cdf[i - offset] : 0u;
    __syncthreads();
    cdf[i] += addend;
    __syncthreads();
  }

  const uint32_t cdf_min = cdf[first_nonzero_bin];
  lut[i] = EqualizedValue(i, cdf[i], cdf_min, pixel_count);
}

__global__ void ApplyLutKernel(const uint8_t* src, size_t src_pitch,
                               const uint8_t* lut, int width, int height,
                               uint8_t* dst, size_t dst_pitch) {
  __shared__ uint8_t shared_lut[kHistogramBins];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  shared_lut[tid] = lut[tid];
  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height) {
    dst[y * dst_pitch + x] = shared_lut[src[y * src_pitch + x]];
  }
}

__global__ void SobelKernel(const uint8_t* src, size_t src_pitch, int width,
                            int height, int threshold, uint8_t* dst,
                            size_t dst_pitch, uint32_t* edge_count) {
  constexpr int kTileSpan = kSobelTile + 2 * kSobelHalo;
  __shared__ int tile[kTileSpan][kTileSpan];
  __shared__ uint32_t block_edges;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  if (tx == 0 && ty == 0) block_edges = 0;

  // Cooperative load of the tile plus halo, clamping reads at image borders.
  const int origin_x = blockIdx.x * kSobelTile - kSobelHalo;
  const int origin_y = blockIdx.y * kSobelTile - kSobelHalo;
  for (int ly = ty; ly < kTileSpan; ly += blockDim.y) {
    const int gy = Clamp(origin_y + ly, 0, height - 1);
    for (int lx = tx; lx < kTileSpan; lx += blockDim.x) {
      const int gx = Clamp(origin_x + lx, 0, width - 1);
      tile[ly][lx] = src[gy * src_pitch + gx];
    }
  }
  __syncthreads();

  const int x = blockIdx.x * kSobelTile + tx;
  const int y = blockIdx.y * kSobelTile + ty;
  if (x < width && y < height) {
    int neighbourhood[9];
    for (int dy = 0; dy < 3; ++dy) {
      for (int dx = 0; dx < 3; ++dx) {
        neighbourhood[dy * 3 + dx] = tile[ty + dy][tx + dx];
      }
    }
    const uint8_t magnitude = SobelMagnitude(neighbourhood);
    dst[y * dst_pitch + x] = magnitude;
    if (magnitude >= threshold) atomicAdd(&block_edges, 1u);
  }
  __syncthreads();

  if (tx == 0 && ty == 0 && block_edges > 0) {
    atomicAdd(edge_count, block_edges);
  }
}

dim3 GridFor(int width, int height) {
  return dim3((width + kBlockDim - 1) / kBlockDim,
              (height + kBlockDim - 1) / kBlockDim);
}

}  // namespace

void LaunchHistogram(const uint8_t* src, size_t pitch, int width, int height,
                     uint32_t* histogram, cudaStream_t stream) {
  // Cap the grid; each thread then handles several pixels, which amortizes
  // the shared-memory flush cost per block.
  constexpr int kMaxGridDim = 32;
  dim3 grid = GridFor(width, height);
  grid.x = grid.x > kMaxGridDim ? kMaxGridDim : grid.x;
  grid.y = grid.y > kMaxGridDim ? kMaxGridDim : grid.y;
  HistogramKernel<<<grid, dim3(kBlockDim, kBlockDim), 0, stream>>>(
      src, pitch, width, height, histogram);
}

void LaunchBuildEqualizationLut(const uint32_t* histogram,
                                uint32_t pixel_count, uint8_t* lut,
                                cudaStream_t stream) {
  BuildEqualizationLutKernel<<<1, kHistogramBins, 0, stream>>>(
      histogram, pixel_count, lut);
}

void LaunchApplyLut(const uint8_t* src, size_t src_pitch, const uint8_t* lut,
                    int width, int height, uint8_t* dst, size_t dst_pitch,
                    cudaStream_t stream) {
  ApplyLutKernel<<<GridFor(width, height), dim3(kBlockDim, kBlockDim), 0,
                   stream>>>(src, src_pitch, lut, width, height, dst,
                             dst_pitch);
}

void LaunchSobelMagnitude(const uint8_t* src, size_t src_pitch, int width,
                          int height, int threshold, uint8_t* dst,
                          size_t dst_pitch, uint32_t* edge_count,
                          cudaStream_t stream) {
  SobelKernel<<<GridFor(width, height), dim3(kBlockDim, kBlockDim), 0,
                stream>>>(src, src_pitch, width, height, threshold, dst,
                          dst_pitch, edge_count);
}

}  // namespace gpu_batch
