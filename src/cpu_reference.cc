#include "cpu_reference.h"

#include <algorithm>
#include <cstdlib>

#include "image_math.h"

namespace gpu_batch {

GrayImage EqualizeHistogramCpu(const GrayImage& input) {
  uint32_t histogram[kHistogramBins] = {0};
  for (uint8_t p : input.pixels) ++histogram[p];

  uint32_t cdf[kHistogramBins];
  uint32_t running = 0;
  int first_nonzero_bin = kHistogramBins - 1;
  for (int v = 0; v < kHistogramBins; ++v) {
    if (histogram[v] > 0 && v < first_nonzero_bin) first_nonzero_bin = v;
    running += histogram[v];
    cdf[v] = running;
  }
  const uint32_t pixel_count = static_cast<uint32_t>(input.PixelCount());
  const uint32_t cdf_min = cdf[first_nonzero_bin];

  uint8_t lut[kHistogramBins];
  for (int v = 0; v < kHistogramBins; ++v) {
    lut[v] = EqualizedValue(v, cdf[v], cdf_min, pixel_count);
  }

  GrayImage output = input;
  for (uint8_t& p : output.pixels) p = lut[p];
  return output;
}

GrayImage SobelMagnitudeCpu(const GrayImage& input) {
  GrayImage output = input;
  const int w = input.width;
  const int h = input.height;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int neighbourhood[9];
      for (int dy = -1; dy <= 1; ++dy) {
        const int sy = std::clamp(y + dy, 0, h - 1);
        for (int dx = -1; dx <= 1; ++dx) {
          const int sx = std::clamp(x + dx, 0, w - 1);
          neighbourhood[(dy + 1) * 3 + (dx + 1)] =
              input.pixels[static_cast<size_t>(sy) * w + sx];
        }
      }
      output.pixels[static_cast<size_t>(y) * w + x] =
          SobelMagnitude(neighbourhood);
    }
  }
  return output;
}

int MaxAbsDifference(const GrayImage& a, const GrayImage& b) {
  if (a.width != b.width || a.height != b.height) return -1;
  int worst = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) {
    worst = std::max(worst, std::abs(a.pixels[i] - b.pixels[i]));
  }
  return worst;
}

}  // namespace gpu_batch
