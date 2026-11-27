# Build and run the GPU batch image pipeline.
#
#   make            build bin/batch_image_pipeline
#   make data       generate synthetic images (and try to fetch USC-SIPI)
#   make run        process data/input -> output/, with CPU verification
#   make clean      remove build products
#
# Override e.g. CUDA_PATH=/usr/local/cuda-12.2 or ARCH="-arch=sm_75".

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(CUDA_PATH)/bin/nvcc
ARCH      ?=
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo $(ARCH)
INCLUDES  := -I$(CUDA_PATH)/include -Isrc
LDFLAGS   := -L$(CUDA_PATH)/lib64
LDLIBS    := -lnppif -lnppc -lcudart

BIN       := bin/batch_image_pipeline
SRCS      := src/main.cu src/pipeline.cu src/kernels.cu \
             src/pnm_io.cc src/cpu_reference.cc
HDRS      := $(wildcard src/*.h src/*.cuh)

INPUT     ?= data/input
OUTPUT    ?= output
ARGS      ?= --streams 4 --blur 5 --edge-threshold 64 --verify 10

.PHONY: all build data run clean

all: build

build: $(BIN)

$(BIN): $(SRCS) $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) $(SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

data:
	python3 scripts/generate_synthetic.py --out $(INPUT) --count 200
	-bash scripts/fetch_sipi.sh $(INPUT)

run: $(BIN)
	./$(BIN) --input $(INPUT) --output $(OUTPUT) $(ARGS)

clean:
	rm -rf bin
