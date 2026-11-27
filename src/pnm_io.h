// Minimal reader/writer for Netpbm images (PGM/PPM), so the project has no
// third-party image library dependency in the lab environment.

#ifndef SRC_PNM_IO_H_
#define SRC_PNM_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace gpu_batch {

// An 8-bit, single-channel image stored row-major with no padding.
struct GrayImage {
  std::string name;  // File stem, used to name the outputs.
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;

  size_t PixelCount() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

// Reads a P2/P5 (gray) or P3/P6 (RGB) Netpbm file. RGB input is converted to
// luma with the ITU-R BT.601 weights. Returns false and fills `error` on
// failure.
bool ReadPnm(const std::string& path, GrayImage* image, std::string* error);

// Writes `image` as a binary (P5) PGM file. Returns false and fills `error`
// on failure.
bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error);

}  // namespace gpu_batch

#endif  // SRC_PNM_IO_H_
