// Single-threaded CPU implementations of the custom GPU stages, used by
// --verify to check correctness and to give a CPU timing baseline.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include "pnm_io.h"

namespace gpu_batch {

// Histogram equalization; output has the same name and size as `input`.
GrayImage EqualizeHistogramCpu(const GrayImage& input);

// Sobel gradient magnitude with clamp-to-edge borders.
GrayImage SobelMagnitudeCpu(const GrayImage& input);

// Returns the largest absolute per-pixel difference between `a` and `b`, or
// -1 if their sizes differ.
int MaxAbsDifference(const GrayImage& a, const GrayImage& b);

}  // namespace gpu_batch

#endif  // SRC_CPU_REFERENCE_H_
