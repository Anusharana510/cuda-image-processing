#include "pipeline.h"

#include <cstring>

#include "cuda_check.h"
#include "image_math.h"
#include "kernels.cuh"

namespace gpu_batch {
namespace {

// Fills an NppStreamContext by hand. The *_Ctx NPP entry points take this
// struct so each call is bound to our stream instead of NPP's global stream.
NppStreamContext MakeNppContext(cudaStream_t stream) {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));

  NppStreamContext context{};
  context.hStream = stream;
  context.nCudaDeviceId = device;
  context.nMultiProcessorCount = props.multiProcessorCount;
  context.nMaxThreadsPerMultiProcessor = props.maxThreadsPerMultiProcessor;
  context.nMaxThreadsPerBlock = props.maxThreadsPerBlock;
  context.nSharedMemPerBlock = props.sharedMemPerBlock;
  context.nCudaDevAttrComputeCapabilityMajor = props.major;
  context.nCudaDevAttrComputeCapabilityMinor = props.minor;
  CUDA_CHECK(cudaStreamGetFlags(stream, &context.nStreamFlags));
  return context;
}

NppiMaskSize ToNppMask(int blur_mask) {
  switch (blur_mask) {
    case 3:
      return NPP_MASK_SIZE_3_X_3;
    case 7:
      return NPP_MASK_SIZE_7_X_7;
    default:
      return NPP_MASK_SIZE_5_X_5;
  }
}

}  // namespace

BatchPipeline::BatchPipeline(const PipelineOptions& options, int max_width,
                             int max_height)
    : options_(options),
      max_width_(max_width),
      max_height_(max_height),
      slots_(options.num_streams) {
  const size_t row_bytes = static_cast<size_t>(max_width_);
  const size_t host_bytes = row_bytes * static_cast<size_t>(max_height_);
  for (StreamSlot& slot : slots_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking));
    slot.npp_context = MakeNppContext(slot.stream);
    CUDA_CHECK(cudaEventCreate(&slot.start));
    CUDA_CHECK(cudaEventCreate(&slot.stop));

    // Identical widths give identical pitches, so one pitch serves all four.
    CUDA_CHECK(cudaMallocPitch(&slot.d_input, &slot.pitch, row_bytes,
                               max_height_));
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&slot.d_equalized, &pitch, row_bytes,
                               max_height_));
    CUDA_CHECK(cudaMallocPitch(&slot.d_blurred, &pitch, row_bytes,
                               max_height_));
    CUDA_CHECK(cudaMallocPitch(&slot.d_edges, &pitch, row_bytes,
                               max_height_));
    CUDA_CHECK(cudaMalloc(&slot.d_histogram,
                          kHistogramBins * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&slot.d_lut, kHistogramBins));
    CUDA_CHECK(cudaMalloc(&slot.d_edge_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMallocHost(&slot.h_input, host_bytes));
    CUDA_CHECK(cudaMallocHost(&slot.h_equalized, host_bytes));
    CUDA_CHECK(cudaMallocHost(&slot.h_blurred, host_bytes));
    CUDA_CHECK(cudaMallocHost(&slot.h_edges, host_bytes));
    CUDA_CHECK(cudaMallocHost(&slot.h_edge_count, sizeof(uint32_t)));
  }
}

BatchPipeline::~BatchPipeline() {
  // Destructors must not exit, so errors here are deliberately ignored.
  for (StreamSlot& slot : slots_) {
    cudaStreamSynchronize(slot.stream);
    cudaFree(slot.d_input);
    cudaFree(slot.d_equalized);
    cudaFree(slot.d_blurred);
    cudaFree(slot.d_edges);
    cudaFree(slot.d_histogram);
    cudaFree(slot.d_lut);
    cudaFree(slot.d_edge_count);
    cudaFreeHost(slot.h_input);
    cudaFreeHost(slot.h_equalized);
    cudaFreeHost(slot.h_blurred);
    cudaFreeHost(slot.h_edges);
    cudaFreeHost(slot.h_edge_count);
    cudaEventDestroy(slot.start);
    cudaEventDestroy(slot.stop);
    cudaStreamDestroy(slot.stream);
  }
}

void BatchPipeline::Run(const std::vector<GrayImage>& inputs,
                        std::vector<ImageResult>* results) {
  results->assign(inputs.size(), ImageResult());
  for (size_t i = 0; i < inputs.size(); ++i) {
    StreamSlot& slot = slots_[i % slots_.size()];
    // Wait only for this slot's previous image; other streams keep running
    // while we copy the next input into pinned memory.
    if (slot.image_index >= 0) Collect(inputs, &slot, results);
    std::memcpy(slot.h_input, inputs[i].pixels.data(),
                inputs[i].pixels.size());
    slot.image_index = static_cast<int>(i);
    Enqueue(inputs[i], &slot);
  }
  for (StreamSlot& slot : slots_) {
    if (slot.image_index >= 0) Collect(inputs, &slot, results);
  }
}

void BatchPipeline::Enqueue(const GrayImage& image, StreamSlot* slot) {
  const int w = image.width;
  const int h = image.height;
  const size_t width_bytes = static_cast<size_t>(w);
  cudaStream_t stream = slot->stream;

  CUDA_CHECK(cudaEventRecord(slot->start, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(slot->d_input, slot->pitch, slot->h_input,
                               width_bytes, width_bytes, h,
                               cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(slot->d_histogram, 0,
                             kHistogramBins * sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(slot->d_edge_count, 0, sizeof(uint32_t),
                             stream));

  // Stage 1: histogram equalization (custom kernels).
  LaunchHistogram(slot->d_input, slot->pitch, w, h, slot->d_histogram,
                  stream);
  LaunchBuildEqualizationLut(slot->d_histogram,
                             static_cast<uint32_t>(image.PixelCount()),
                             slot->d_lut, stream);
  LaunchApplyLut(slot->d_input, slot->pitch, slot->d_lut, w, h,
                 slot->d_equalized, slot->pitch, stream);
  CUDA_CHECK(cudaGetLastError());

  // Stage 2: Gaussian noise suppression (NPP).
  const NppiSize size = {w, h};
  if (options_.blur_mask > 0) {
    NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
        slot->d_equalized, static_cast<int>(slot->pitch), size, {0, 0},
        slot->d_blurred, static_cast<int>(slot->pitch), size,
        ToNppMask(options_.blur_mask), NPP_BORDER_REPLICATE,
        slot->npp_context));
  } else {
    CUDA_CHECK(cudaMemcpy2DAsync(slot->d_blurred, slot->pitch,
                                 slot->d_equalized, slot->pitch, width_bytes,
                                 h, cudaMemcpyDeviceToDevice, stream));
  }

  // Stage 3: Sobel edge magnitude (custom kernel).
  LaunchSobelMagnitude(slot->d_blurred, slot->pitch, w, h,
                       options_.edge_threshold, slot->d_edges, slot->pitch,
                       slot->d_edge_count, stream);
  CUDA_CHECK(cudaGetLastError());

  // Results back to pinned host memory.
  CUDA_CHECK(cudaMemcpy2DAsync(slot->h_equalized, width_bytes,
                               slot->d_equalized, slot->pitch, width_bytes, h,
                               cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(slot->h_blurred, width_bytes, slot->d_blurred,
                               slot->pitch, width_bytes, h,
                               cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(slot->h_edges, width_bytes, slot->d_edges,
                               slot->pitch, width_bytes, h,
                               cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->h_edge_count, slot->d_edge_count,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaEventRecord(slot->stop, stream));
}

void BatchPipeline::Collect(const std::vector<GrayImage>& inputs,
                            StreamSlot* slot,
                            std::vector<ImageResult>* results) {
  CUDA_CHECK(cudaStreamSynchronize(slot->stream));
  const GrayImage& input = inputs[slot->image_index];
  ImageResult& result = (*results)[slot->image_index];
  const size_t bytes = input.PixelCount();

  auto copy_out = [&input, bytes](const uint8_t* src, GrayImage* dst) {
    dst->name = input.name;
    dst->width = input.width;
    dst->height = input.height;
    dst->pixels.assign(src, src + bytes);
  };
  copy_out(slot->h_equalized, &result.equalized);
  copy_out(slot->h_blurred, &result.blurred);
  copy_out(slot->h_edges, &result.edges);
  result.edge_pixels = *slot->h_edge_count;
  CUDA_CHECK(cudaEventElapsedTime(&result.stream_ms, slot->start, slot->stop));
  slot->image_index = -1;
}

}  // namespace gpu_batch
