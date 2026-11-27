// Per-pixel math shared by the CUDA kernels and the CPU reference
// implementation. Keeping a single definition guarantees that the GPU output
// can be checked bit-for-bit against the CPU in --verify mode.

#ifndef SRC_IMAGE_MATH_H_
#define SRC_IMAGE_MATH_H_

#include <cstdint>

#ifdef __CUDACC__
#define GPU_BATCH_HOST_DEVICE __host__ __device__
#else
#include <cmath>
#define GPU_BATCH_HOST_DEVICE
#endif

namespace gpu_batch {

inline constexpr int kHistogramBins = 256;

// Classic histogram-equalization mapping:
//   lut[v] = round((cdf[v] - cdf_min) / (pixel_count - cdf_min) * 255)
// computed in 64-bit integer arithmetic so CPU and GPU agree exactly.
// For a constant image (pixel_count == cdf_min) the identity map is used.
GPU_BATCH_HOST_DEVICE inline uint8_t EqualizedValue(int value, uint32_t cdf,
                                                    uint32_t cdf_min,
                                                    uint32_t pixel_count) {
  if (pixel_count <= cdf_min) return static_cast<uint8_t>(value);
  if (cdf < cdf_min) return 0;
  const uint64_t denominator = pixel_count - cdf_min;
  const uint64_t numerator = static_cast<uint64_t>(cdf - cdf_min) * 255u;
  return static_cast<uint8_t>((numerator + denominator / 2) / denominator);
}

// Sobel gradient magnitude of a 3x3 neighbourhood given in row-major order
// (n[4] is the centre pixel). Result is truncated and saturated to 8 bits.
GPU_BATCH_HOST_DEVICE inline uint8_t SobelMagnitude(const int n[9]) {
  const int gx = (n[2] + 2 * n[5] + n[8]) - (n[0] + 2 * n[3] + n[6]);
  const int gy = (n[6] + 2 * n[7] + n[8]) - (n[0] + 2 * n[1] + n[2]);
  const float squared = static_cast<float>(gx * gx + gy * gy);
#ifdef __CUDA_ARCH__
  const float magnitude = sqrtf(squared);
#else
  const float magnitude = std::sqrt(squared);
#endif
  return magnitude >= 255.0f ? 255 : static_cast<uint8_t>(magnitude);
}

}  // namespace gpu_batch

#endif  // SRC_IMAGE_MATH_H_
