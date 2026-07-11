CUTLASS_DIR ?= /root/.cuda/sglang/.venv/lib/python3.12/site-packages/flashinfer/data/cutlass
NVCC ?= nvcc
ARCH ?= sm_89

CXXFLAGS = -O3 -arch=$(ARCH) --expt-relaxed-constexpr
INCLUDES = -I$(CUTLASS_DIR)/include
LIBS = -lcublas -lcublasLt
SRCS = thread_tile.cu thread_tile_cutlass.cu thread_tile_cublaslt.cu

thread_tile: $(SRCS) thread_tile_cutlass.h thread_tile_cublaslt.h
	$(NVCC) $(CXXFLAGS) $(INCLUDES) $(SRCS) -o thread_tile $(LIBS)

clean:
	rm -f thread_tile

.PHONY: clean
