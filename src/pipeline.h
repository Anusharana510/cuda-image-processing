// Multi-stream batch pipeline: for every image it runs
//   histogram -> equalization LUT -> apply LUT        (custom CUDA kernels)
//   -> Gaussian blur                                   (NPP)
//   -> Sobel magnitude + edge count                    (custom CUDA kernel)
// Images are distributed round-robin across CUDA streams so that host<->device
// copies of one image overlap with kernels of another.

#ifndef SRC_PIPELINE_H_
#define SRC_PIPELINE_H_

#include <cuda_runtime.h>
#include <npp.h>

#include <vector>

#include "pnm_io.h"

namespace gpu_batch {

struct PipelineOptions {
  int num_streams = 4;
  int blur_mask = 5;        // 0 (disabled), 3, 5 or 7.
  int edge_threshold = 64;  // Sobel magnitude counted as an edge pixel.
};

struct ImageResult {
  GrayImage equalized;
  GrayImage blurred;
  GrayImage edges;
  uint32_t edge_pixels = 0;
  float stream_ms = 0.0f;  // H2D copy through D2H copy, as seen by its stream.
};

class BatchPipeline {
 public:
  // Allocates per-stream device and pinned host buffers large enough for an
  // image of max_width x max_height.
  BatchPipeline(const PipelineOptions& options, int max_width,
                int max_height);
  ~BatchPipeline();

  BatchPipeline(const BatchPipeline&) = delete;
  BatchPipeline& operator=(const BatchPipeline&) = delete;

  // Processes all `inputs`; `results` is resized to match. Blocks until done.
  void Run(const std::vector<GrayImage>& inputs,
           std::vector<ImageResult>* results);

 private:
  struct StreamSlot {
    cudaStream_t stream = nullptr;
    NppStreamContext npp_context{};
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    // Device buffers (all share `pitch`).
    uint8_t* d_input = nullptr;
    uint8_t* d_equalized = nullptr;
    uint8_t* d_blurred = nullptr;
    uint8_t* d_edges = nullptr;
    uint32_t* d_histogram = nullptr;
    uint8_t* d_lut = nullptr;
    uint32_t* d_edge_count = nullptr;
    size_t pitch = 0;
    // Pinned host staging buffers, enabling truly asynchronous copies.
    uint8_t* h_input = nullptr;
    uint8_t* h_equalized = nullptr;
    uint8_t* h_blurred = nullptr;
    uint8_t* h_edges = nullptr;
    uint32_t* h_edge_count = nullptr;
    int image_index = -1;  // Image currently in flight, or -1 when idle.
  };

  void Enqueue(const GrayImage& image, StreamSlot* slot);
  void Collect(const std::vector<GrayImage>& inputs, StreamSlot* slot,
               std::vector<ImageResult>* results);

  PipelineOptions options_;
  int max_width_;
  int max_height_;
  std::vector<StreamSlot> slots_;
};

}  // namespace gpu_batch

#endif  // SRC_PIPELINE_H_
