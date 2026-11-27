#include "pnm_io.h"

#include <cctype>
#include <fstream>
#include <limits>

namespace gpu_batch {
namespace {

// Skips whitespace and '#' comments in a Netpbm header.
void SkipSeparators(std::istream& in) {
  while (in.good()) {
    const int c = in.peek();
    if (c == '#') {
      in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    } else if (std::isspace(c)) {
      in.get();
    } else {
      return;
    }
  }
}

bool ReadHeaderInt(std::istream& in, int* value) {
  SkipSeparators(in);
  in >> *value;
  return static_cast<bool>(in);
}

uint8_t ScaleSample(int sample, int max_value) {
  if (max_value == 255) return static_cast<uint8_t>(sample);
  return static_cast<uint8_t>((sample * 255 + max_value / 2) / max_value);
}

uint8_t Luma(int r, int g, int b) {
  // BT.601 weights in fixed point (sum = 1000).
  return static_cast<uint8_t>((299 * r + 587 * g + 114 * b + 500) / 1000);
}

}  // namespace

bool ReadPnm(const std::string& path, GrayImage* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  char magic[2] = {0, 0};
  in.read(magic, 2);
  if (!in || magic[0] != 'P' ||
      (magic[1] != '2' && magic[1] != '3' && magic[1] != '5' &&
       magic[1] != '6')) {
    *error = path + ": unsupported format (expected P2/P3/P5/P6)";
    return false;
  }
  const bool is_rgb = (magic[1] == '3' || magic[1] == '6');
  const bool is_binary = (magic[1] == '5' || magic[1] == '6');

  int width = 0;
  int height = 0;
  int max_value = 0;
  if (!ReadHeaderInt(in, &width) || !ReadHeaderInt(in, &height) ||
      !ReadHeaderInt(in, &max_value) || width <= 0 || height <= 0 ||
      max_value <= 0 || max_value > 65535) {
    *error = path + ": malformed header";
    return false;
  }
  in.get();  // Exactly one whitespace byte separates header and raster.

  const int channels = is_rgb ? 3 : 1;
  const size_t pixel_count =
      static_cast<size_t>(width) * static_cast<size_t>(height);
  const size_t sample_count = pixel_count * channels;
  std::vector<int> samples(sample_count);

  if (is_binary) {
    const int bytes_per_sample = max_value > 255 ? 2 : 1;
    std::vector<uint8_t> raw(sample_count * bytes_per_sample);
    in.read(reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(raw.size()));
    if (static_cast<size_t>(in.gcount()) != raw.size()) {
      *error = path + ": truncated raster";
      return false;
    }
    for (size_t i = 0; i < sample_count; ++i) {
      samples[i] = bytes_per_sample == 1
                       ? raw[i]
                       : (raw[2 * i] << 8) | raw[2 * i + 1];  // Big endian.
    }
  } else {
    for (size_t i = 0; i < sample_count; ++i) {
      if (!ReadHeaderInt(in, &samples[i])) {
        *error = path + ": truncated ASCII raster";
        return false;
      }
    }
  }

  image->width = width;
  image->height = height;
  image->pixels.resize(pixel_count);
  for (size_t i = 0; i < pixel_count; ++i) {
    if (is_rgb) {
      image->pixels[i] = Luma(ScaleSample(samples[3 * i], max_value),
                              ScaleSample(samples[3 * i + 1], max_value),
                              ScaleSample(samples[3 * i + 2], max_value));
    } else {
      image->pixels[i] = ScaleSample(samples[i], max_value);
    }
  }
  return true;
}

bool WritePgm(const std::string& path, const GrayImage& image,
              std::string* error) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    *error = "cannot create " + path;
    return false;
  }
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  if (!out) {
    *error = "write failed for " + path;
    return false;
  }
  return true;
}

}  // namespace gpu_batch
