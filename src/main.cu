// batch_image_pipeline: GPU batch processing of hundreds of grayscale images.
//
// Usage: batch_image_pipeline --input DIR --output DIR [options]
// Run with --help for the full option list.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "cuda_check.h"
#include "pipeline.h"
#include "pnm_io.h"

namespace fs = std::filesystem;

namespace gpu_batch {
namespace {

struct CommandLine {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::string log_path;  // Defaults to <output_dir>/run_log.csv.
  int max_images = 0;    // 0 = all images in input_dir.
  int verify_count = 0;  // Number of images to check against the CPU.
  bool save_blurred = false;
  PipelineOptions pipeline;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --input DIR --output DIR [options]\n\n"
      "Batch GPU pipeline: histogram equalization (CUDA) -> Gaussian blur\n"
      "(NPP) -> Sobel edge magnitude (CUDA), over every .pgm/.ppm/.pnm in\n"
      "DIR, using several CUDA streams.\n\n"
      "Options:\n"
      "  --input DIR           Directory of input images (default data/input)\n"
      "  --output DIR          Output directory (default output)\n"
      "  --streams N           Number of CUDA streams, 1-32 (default 4)\n"
      "  --blur K              Gaussian mask size: 0 (off), 3, 5, 7 "
      "(default 5)\n"
      "  --edge-threshold T    Sobel magnitude counted as edge, 1-255 "
      "(default 64)\n"
      "  --max-images N        Process at most N images (default all)\n"
      "  --verify N            Check the first N results against the CPU\n"
      "  --save-blurred        Also write the blurred intermediate images\n"
      "  --log FILE            Per-image CSV log (default OUTPUT/run_log.csv)\n"
      "  --help                Show this message\n",
      program);
}

bool ParseInt(const char* text, int lo, int hi, int* value) {
  char* end = nullptr;
  const long parsed = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || parsed < lo || parsed > hi) return false;
  *value = static_cast<int>(parsed);
  return true;
}

// Returns false (after printing a message) if the arguments are invalid.
bool ParseCommandLine(int argc, char** argv, CommandLine* cli) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    }
    if (flag == "--save-blurred") {
      cli->save_blurred = true;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "Missing value for %s\n", flag.c_str());
      return false;
    }
    const char* value = argv[++i];
    bool ok = true;
    if (flag == "--input") {
      cli->input_dir = value;
    } else if (flag == "--output") {
      cli->output_dir = value;
    } else if (flag == "--log") {
      cli->log_path = value;
    } else if (flag == "--streams") {
      ok = ParseInt(value, 1, 32, &cli->pipeline.num_streams);
    } else if (flag == "--blur") {
      ok = ParseInt(value, 0, 7, &cli->pipeline.blur_mask) &&
           (cli->pipeline.blur_mask == 0 || cli->pipeline.blur_mask == 3 ||
            cli->pipeline.blur_mask == 5 || cli->pipeline.blur_mask == 7);
    } else if (flag == "--edge-threshold") {
      ok = ParseInt(value, 1, 255, &cli->pipeline.edge_threshold);
    } else if (flag == "--max-images") {
      ok = ParseInt(value, 0, 1 << 30, &cli->max_images);
    } else if (flag == "--verify") {
      ok = ParseInt(value, 0, 1 << 30, &cli->verify_count);
    } else {
      std::fprintf(stderr, "Unknown option %s (try --help)\n", flag.c_str());
      return false;
    }
    if (!ok) {
      std::fprintf(stderr, "Invalid value '%s' for %s\n", value, flag.c_str());
      return false;
    }
  }
  if (cli->log_path.empty()) {
    cli->log_path = (fs::path(cli->output_dir) / "run_log.csv").string();
  }
  return true;
}

std::vector<fs::path> ListImages(const std::string& dir, int max_images) {
  std::vector<fs::path> paths;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (ext == ".pgm" || ext == ".ppm" || ext == ".pnm") {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  if (max_images > 0 && static_cast<int>(paths.size()) > max_images) {
    paths.resize(max_images);
  }
  return paths;
}

double MeanIntensity(const GrayImage& image) {
  uint64_t sum = 0;
  for (uint8_t p : image.pixels) sum += p;
  return image.pixels.empty() ? 0.0
                              : static_cast<double>(sum) / image.pixels.size();
}

double StdDevIntensity(const GrayImage& image) {
  const double mean = MeanIntensity(image);
  double accum = 0.0;
  for (uint8_t p : image.pixels) accum += (p - mean) * (p - mean);
  return image.pixels.empty() ? 0.0 : std::sqrt(accum / image.pixels.size());
}

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

void PrintDeviceInfo() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  int runtime_version = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  const NppLibraryVersion* npp = nppGetLibVersion();
  std::printf("GPU: %s (compute %d.%d, %d SMs, %.1f GiB)\n", props.name,
              props.major, props.minor, props.multiProcessorCount,
              props.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA runtime %d.%d, NPP %d.%d.%d\n", runtime_version / 1000,
              (runtime_version % 1000) / 10, npp->major, npp->minor,
              npp->build);
}

// Compares GPU results with the CPU reference for the first `count` images.
// Returns the number of mismatching images.
int VerifyAgainstCpu(const std::vector<GrayImage>& inputs,
                     const std::vector<ImageResult>& results, int count) {
  count = std::min<int>(count, static_cast<int>(inputs.size()));
  int failures = 0;
  double cpu_ms = 0.0;
  for (int i = 0; i < count; ++i) {
    const auto start = std::chrono::steady_clock::now();
    const GrayImage cpu_equalized = EqualizeHistogramCpu(inputs[i]);
    // The Sobel check uses the GPU's NPP-blurred image as input, so it tests
    // our kernel in isolation from NPP's Gaussian coefficients.
    const GrayImage cpu_edges = SobelMagnitudeCpu(results[i].blurred);
    cpu_ms += MillisecondsSince(start);

    const int eq_diff = MaxAbsDifference(cpu_equalized, results[i].equalized);
    const int edge_diff = MaxAbsDifference(cpu_edges, results[i].edges);
    const bool ok = eq_diff == 0 && edge_diff == 0;
    if (!ok) ++failures;
    std::printf("  verify %-28s equalize maxdiff=%d sobel maxdiff=%d %s\n",
                inputs[i].name.c_str(), eq_diff, edge_diff,
                ok ? "OK" : "MISMATCH");
  }
  std::printf("Verification: %d/%d images match the CPU reference "
              "(CPU equalize+sobel took %.1f ms)\n",
              count - failures, count, cpu_ms);
  return failures;
}

int Run(const CommandLine& cli) {
  PrintDeviceInfo();

  // ---- Load ----
  auto phase_start = std::chrono::steady_clock::now();
  const std::vector<fs::path> paths = ListImages(cli.input_dir, cli.max_images);
  if (paths.empty()) {
    std::fprintf(stderr, "No .pgm/.ppm/.pnm images found in %s\n",
                 cli.input_dir.c_str());
    return EXIT_FAILURE;
  }
  std::vector<GrayImage> inputs;
  inputs.reserve(paths.size());
  int max_width = 0;
  int max_height = 0;
  size_t total_pixels = 0;
  for (const fs::path& path : paths) {
    GrayImage image;
    std::string error;
    if (!ReadPnm(path.string(), &image, &error)) {
      std::fprintf(stderr, "Skipping: %s\n", error.c_str());
      continue;
    }
    image.name = path.stem().string();
    max_width = std::max(max_width, image.width);
    max_height = std::max(max_height, image.height);
    total_pixels += image.PixelCount();
    inputs.push_back(std::move(image));
  }
  const double load_ms = MillisecondsSince(phase_start);
  std::printf("Loaded %zu images (%.2f megapixels, largest %dx%d) from %s "
              "in %.1f ms\n",
              inputs.size(), total_pixels / 1e6, max_width, max_height,
              cli.input_dir.c_str(), load_ms);
  if (inputs.empty()) return EXIT_FAILURE;

  // ---- GPU ----
  std::printf("Pipeline: streams=%d blur=%d edge-threshold=%d\n",
              cli.pipeline.num_streams, cli.pipeline.blur_mask,
              cli.pipeline.edge_threshold);
  std::vector<ImageResult> results;
  phase_start = std::chrono::steady_clock::now();
  {
    BatchPipeline pipeline(cli.pipeline, max_width, max_height);
    const double setup_ms = MillisecondsSince(phase_start);
    phase_start = std::chrono::steady_clock::now();
    pipeline.Run(inputs, &results);
    const double gpu_ms = MillisecondsSince(phase_start);
    std::printf("GPU setup (allocations, streams) %.1f ms\n", setup_ms);
    std::printf("GPU processed %zu images in %.1f ms: %.1f images/s, "
                "%.1f megapixels/s\n",
                inputs.size(), gpu_ms, inputs.size() / (gpu_ms / 1000.0),
                total_pixels / 1e6 / (gpu_ms / 1000.0));
  }

  // ---- Save ----
  phase_start = std::chrono::steady_clock::now();
  const fs::path out_dir(cli.output_dir);
  fs::create_directories(out_dir / "equalized");
  fs::create_directories(out_dir / "edges");
  if (cli.save_blurred) fs::create_directories(out_dir / "blurred");

  std::ofstream log(cli.log_path);
  log << "image,width,height,mean_in,std_in,mean_equalized,std_equalized,"
         "edge_pixels,edge_fraction,stream_ms\n";
  int write_failures = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const ImageResult& r = results[i];
    std::string error;
    const std::string file = inputs[i].name + ".pgm";
    bool ok = WritePgm((out_dir / "equalized" / file).string(), r.equalized,
                       &error) &&
              WritePgm((out_dir / "edges" / file).string(), r.edges, &error);
    if (ok && cli.save_blurred) {
      ok = WritePgm((out_dir / "blurred" / file).string(), r.blurred, &error);
    }
    if (!ok) {
      std::fprintf(stderr, "%s\n", error.c_str());
      ++write_failures;
    }
    log << inputs[i].name << ',' << inputs[i].width << ','
        << inputs[i].height << ',' << MeanIntensity(inputs[i]) << ','
        << StdDevIntensity(inputs[i]) << ',' << MeanIntensity(r.equalized)
        << ',' << StdDevIntensity(r.equalized) << ',' << r.edge_pixels << ','
        << static_cast<double>(r.edge_pixels) / inputs[i].PixelCount() << ','
        << r.stream_ms << '\n';
  }
  std::printf("Wrote %zu equalized + %zu edge images to %s, log %s "
              "(%.1f ms)\n",
              inputs.size() - write_failures, inputs.size() - write_failures,
              cli.output_dir.c_str(), cli.log_path.c_str(),
              MillisecondsSince(phase_start));

  int verify_failures = 0;
  if (cli.verify_count > 0) {
    verify_failures = VerifyAgainstCpu(inputs, results, cli.verify_count);
  }
  return (write_failures == 0 && verify_failures == 0) ? EXIT_SUCCESS
                                                       : EXIT_FAILURE;
}

}  // namespace
}  // namespace gpu_batch

int main(int argc, char** argv) {
  gpu_batch::CommandLine cli;
  if (!gpu_batch::ParseCommandLine(argc, argv, &cli)) return EXIT_FAILURE;
  return gpu_batch::Run(cli);
}
