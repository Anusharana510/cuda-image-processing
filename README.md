# GPU Batch Image Enhancement & Edge Detection (CUDA + NPP)

A CUDA at Scale independent project. One run of the program takes **hundreds
of images** (generated low-contrast scenes, optionally plus real USC-SIPI
photos) and
passes each one through a three-stage GPU pipeline. Work is spread across
several CUDA streams so the copies for one image overlap with the kernels for
another.

```
            ┌──────────── custom CUDA kernels ────────────┐   ┌── NPP ──┐   ┌─ custom CUDA ─┐
 input ──►  histogram  ──►  prefix-sum LUT  ──►  apply LUT  ──►  Gaussian  ──►  Sobel magnitude ──► edges
 (PGM)     (shared-mem      (1 block, scan)     (LUT in        blur 5x5      (shared tile +        + edge count
            atomics)                             shared mem)   (_Ctx API)     halo)
                                                     │
                                                     └──────────────────────────────────────────► equalized
```

## Why

Large archives of scanned or aerial images often have poor contrast, and
later steps such as segmentation or feature matching need a normalized
image plus an edge map. Doing this one image at a time on the CPU is slow.
The work is embarrassingly parallel both *within* an image (per pixel) and
*across* images (per stream), which makes it a good fit for a GPU.

## Algorithms and kernels

| Stage | Implementation | GPU technique |
|---|---|---|
| Histogram | `HistogramKernel` ([src/kernels.cu](src/kernels.cu)) | Each block keeps a private 256-bin histogram in shared memory (`atomicAdd` on shared memory is fast). Blocks merge into global memory once at the end. The grid is capped and uses a grid-stride loop, so a 5-megapixel aerial photo does not cause millions of global atomics. |
| Equalization LUT | `BuildEqualizationLutKernel` | A single 256-thread block runs a Hillis–Steele inclusive scan to get the CDF. `atomicMin` finds the first non-empty bin (`cdf_min`). Each thread then computes `round((cdf-cdf_min)/(N-cdf_min)*255)` in 64-bit integer math. |
| Apply LUT | `ApplyLutKernel` | The LUT is copied into shared memory, so each pixel needs one global read and one global write. |
| Gaussian blur | `nppiFilterGaussBorder_8u_C1R_Ctx` ([src/pipeline.cu](src/pipeline.cu)) | NPP with replicate borders. The `_Ctx` variant takes an `NppStreamContext`, so each NPP call runs on that image's stream instead of NPP's global stream. |
| Sobel magnitude | `SobelKernel` | A 16×16 output tile loads an 18×18 shared tile, including a 1-pixel clamp-to-edge halo, so each input pixel is read from global memory once instead of 9 times. Edge pixels are counted per block in shared memory, then added to the global count with one atomic per block. |

**Concurrency** ([src/pipeline.cu](src/pipeline.cu)): `BatchPipeline` owns
N stream "slots". Each slot has its own pitched device buffers
(`cudaMallocPitch`), pinned host staging buffers (`cudaMallocHost`), an NPP
context and timing events. Images are assigned to slots round-robin. The host
waits only on the slot it is about to reuse, so while the CPU fills the next
pinned buffer, the other streams keep copying and computing.

**Correctness** ([src/image_math.h](src/image_math.h)): the per-pixel math
(equalization mapping and Sobel magnitude) lives in one
`__host__ __device__` header shared by the kernels and the CPU reference in
[src/cpu_reference.cc](src/cpu_reference.cc). `--verify N` re-runs those
stages on the CPU and requires a **bit-exact** match. The Sobel check takes
the GPU's NPP-blurred image as its input, so it tests our kernel separately
from NPP's Gaussian coefficients.

## Repository layout

```
src/main.cu            CLI parsing, loading, timing, CSV log, verification
src/pipeline.{h,cu}    Multi-stream BatchPipeline (CUDA runtime + NPP)
src/kernels.{cuh,cu}   Custom CUDA kernels and launch wrappers
src/image_math.h       Shared host/device per-pixel math
src/cpu_reference.*    CPU reference for --verify
src/pnm_io.*           Dependency-free PGM/PPM reader/writer
src/cuda_check.h       CUDA_CHECK / NPP_CHECK error handling
scripts/generate_synthetic.py  200 deterministic low-contrast test images
scripts/fetch_sipi.sh          Downloads USC-SIPI textures/misc/aerials -> PGM
scripts/make_contact_sheet.py  PNG grid input|equalized|edges (proof artifact)
Makefile, run.sh       Build and end-to-end run
output/                Results committed as proof of execution
```

The code follows the Google C++ Style Guide: `CamelCase` types and functions,
`snake_case` variables, `kConstant` constants, trailing `_` on members,
`SRC_FILE_H_` include guards, a project namespace, 80-column lines, and no
non-const reference out-parameters.

## Requirements

- An NVIDIA GPU and CUDA Toolkit 11.0 or newer, including NPP (`libnppif`,
  `libnppc`)
- A C++17 host compiler (g++ 9 or newer)
- Python 3 (standard library only) for the data and contact-sheet scripts
- Optional: `curl` plus ImageMagick or Pillow, to fetch and convert USC-SIPI
  TIFFs

## Build and run

```bash
bash run.sh              # build, get data, run everything, write proof artifacts
```

or step by step:

```bash
make                     # -> bin/batch_image_pipeline
make data                # 200 synthetic images + USC-SIPI (if reachable)
make run                 # process data/input -> output/ with --verify 10
make CUDA_PATH=/usr/local/cuda-12.2 ARCH=-arch=sm_75   # custom toolkit/arch
```

### Command-line interface

```
bin/batch_image_pipeline --input DIR --output DIR [options]

  --input DIR           Directory of .pgm/.ppm/.pnm images (default data/input)
  --output DIR          Output directory (default output)
  --streams N           Number of CUDA streams, 1-32 (default 4)
  --blur K              Gaussian mask: 0 (off), 3, 5, 7 (default 5)
  --edge-threshold T    Sobel magnitude counted as edge, 1-255 (default 64)
  --max-images N        Process at most N images (default all)
  --verify N            Bit-exact check of first N results against the CPU
  --save-blurred        Also write the blurred intermediate images
  --log FILE            Per-image CSV (default OUTPUT/run_log.csv)
  --help
```

Example: `bin/batch_image_pipeline --input data/input --output output --streams 8 --blur 3 --verify 20`

## Data

- **USC-SIPI Image Database** (textures, misc and aerials volumes,
  roughly 140 real images from 256×256 up to 2250×2250, color converted to
  grayscale), downloaded by `scripts/fetch_sipi.sh`.
- **200 synthetic 256×256 images** from `scripts/generate_synthetic.py`
  (fixed seed). Each mixes gradients, textures, shapes and noise, squeezed
  into a 30–70-level intensity band, so equalization clearly helps.

The recorded lab run processed the 200 synthetic images in one execution.
With SIPI included, a run covers about 340 images, both "many small images"
and "some large images".

## Proof of execution

These files come from the run on the Coursera lab's NVIDIA L4 and are
committed in `output/`:

| Artifact | What it shows |
|---|---|
| [output/run_console.log](output/run_console.log) | GPU name/driver, the 200 images loaded in a single execution, throughput, the bit-exact CPU verification result, and the 1/2/4/8-stream scaling runs |
| [output/run_log.csv](output/run_log.csv) | One row for each of the 200 images: size, mean/std before and after equalization, edge pixel count and fraction, per-stream latency |
| [output/contact_sheet.png](output/contact_sheet.png) | 8 rows sampled across the batch: *input \| equalized \| edges* |
| `output/samples/before/`, `after_equalized/`, `after_edges/` | 20 full-resolution before/after PGM sets |

`bash run.sh` writes every output image to `output/equalized/` and
`output/edges/`. Only the samples above are committed, to keep the repo small.

![Contact sheet: input | equalized | edges](output/contact_sheet.png)

### Results (Coursera lab run, 2026-11-27)

| Metric | Value |
|---|---|
| GPU | NVIDIA L4 (compute 8.9, 58 SMs, 22 GiB), CUDA 11.3, NPP 11.3.3 |
| Images in one run | 200 (256×256, 13.11 megapixels total) |
| GPU time for the whole batch (4 streams) | 91.7 ms → 2,181 images/s, 142.9 MP/s |
| Streams 1 / 2 / 4 / 8 | 94.5 / 92.3 / 90.5 / 93.1 ms |
| CPU verification | 10/10 images bit-exact (max difference 0 for equalization and Sobel) |
| One-off GPU setup (allocations, streams) | 123.2 ms |

The full console output is in [output/run_console.log](output/run_console.log).
That run used the 200 synthetic images; the SIPI download is optional and
adds larger real photos.

**Interpreting the stream results.** The four stream counts differ by only
about 4%. Each 256×256 image is small: its kernels take microseconds and
use only a small part of the L4's 58 SMs. So the batch time is dominated by
per-image fixed costs: copying into pinned buffers and copying results out
on the host, plus about 10 kernel/NPP launches and 5 transfers per image.
Extra streams can only overlap GPU work that is already tiny. Eight streams
were slightly slower than four, because of more host bookkeeping and
contention for the copy engines. Faster small-image throughput would need
batching: packing many images into one buffer and processing them with one
launch per stage, which cuts launch overhead roughly 200×. Streams pay off
more on large images, where each kernel keeps the GPU busy.

## Lessons learned and challenges

- **Contention in histogram atomics.** One global `atomicAdd` per pixel
  serializes heavily on low-contrast images, because almost every pixel hits
  the same few bins, which is exactly the input this project targets.
  Privatizing the histogram in shared memory and capping the grid turns that
  into at most 256 global atomics per block.
- **NPP and streams.** Plain NPP calls run on a global NPP stream, which
  quietly serializes a multi-stream design. Switching to the `_Ctx` API with
  an `NppStreamContext` per stream was needed for real overlap. The context is
  filled by hand from `cudaGetDeviceProperties`, so the code does not depend
  on helper functions that have changed between toolkit versions.
- **Pinned memory is required for overlap.** `cudaMemcpyAsync` from pageable
  memory is effectively synchronous. Per-slot pinned staging buffers let the
  host prepare image *i+N* while image *i* is still running.
- **Exact verification required integer math.** With a floating-point LUT
  formula, CPU and GPU can round differently (FMA contraction, `rintf`
  versus `+0.5`), so values land one level apart. Doing the mapping in 64-bit
  integer arithmetic inside a shared `__host__ __device__` header makes the
  results bit-identical by design, so `--verify` can require a max
  difference of 0.
- **Mixed image sizes.** SIPI images vary in size by about 80×. Buffers are
  sized once for the largest image, and pitched allocations keep rows
  aligned. This trades some memory for no reallocations in the hot loop.
- **Streams are not a free speed-up.** I expected more streams to scale
  throughput. The measurements (94.5 → 90.5 ms going from 1 to 4 streams, then
  93.1 ms at 8) showed that for small images the pipeline is limited by
  launch overhead and host-side work, not by GPU compute. The next step
  would be batching many small images into one launch per stage.
