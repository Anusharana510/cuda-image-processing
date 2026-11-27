// Host-side launch wrappers for the custom CUDA kernels. All launches are
// asynchronous on the given stream.

#ifndef SRC_KERNELS_CUH_
#define SRC_KERNELS_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gpu_batch {

// Accumulates a 256-bin histogram of `src` into `histogram` (which must be
// zeroed beforehand). Uses per-block shared-memory privatization to keep
// global atomic traffic low.
void LaunchHistogram(const uint8_t* src, size_t pitch, int width, int height,
                     uint32_t* histogram, cudaStream_t stream);

// Builds the 256-entry equalization lookup table from `histogram` with a
// single-block parallel prefix sum.
void LaunchBuildEqualizationLut(const uint32_t* histogram,
                                uint32_t pixel_count, uint8_t* lut,
                                cudaStream_t stream);

// dst[p] = lut[src[p]] for every pixel; the LUT is staged in shared memory.
void LaunchApplyLut(const uint8_t* src, size_t src_pitch, const uint8_t* lut,
                    int width, int height, uint8_t* dst, size_t dst_pitch,
                    cudaStream_t stream);

// Writes the Sobel gradient magnitude of `src` to `dst` using a shared-memory
// tile with a one-pixel halo (clamp-to-edge borders). Pixels whose magnitude
// is >= `threshold` are counted into `edge_count` (must be zeroed first).
void LaunchSobelMagnitude(const uint8_t* src, size_t src_pitch, int width,
                          int height, int threshold, uint8_t* dst,
                          size_t dst_pitch, uint32_t* edge_count,
                          cudaStream_t stream);

}  // namespace gpu_batch

#endif  // SRC_KERNELS_CUH_
