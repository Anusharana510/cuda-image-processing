// Error-checking helpers for CUDA runtime and NPP calls. A failure is fatal:
// the message names the failing call and its source location.

#ifndef SRC_CUDA_CHECK_H_
#define SRC_CUDA_CHECK_H_

#include <cuda_runtime.h>
#include <npp.h>

#include <cstdio>
#include <cstdlib>

namespace gpu_batch {

inline void CheckCuda(cudaError_t status, const char* call, const char* file,
                      int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s at %s:%d in %s\n",
                 cudaGetErrorString(status), file, line, call);
    std::exit(EXIT_FAILURE);
  }
}

inline void CheckNpp(NppStatus status, const char* call, const char* file,
                     int line) {
  if (status < NPP_SUCCESS) {  // Positive values are warnings.
    std::fprintf(stderr, "NPP error %d at %s:%d in %s\n",
                 static_cast<int>(status), file, line, call);
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace gpu_batch

#define CUDA_CHECK(call) ::gpu_batch::CheckCuda((call), #call, __FILE__, __LINE__)
#define NPP_CHECK(call) ::gpu_batch::CheckNpp((call), #call, __FILE__, __LINE__)

#endif  // SRC_CUDA_CHECK_H_
