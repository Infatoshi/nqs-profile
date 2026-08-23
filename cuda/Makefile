CUDA_HOME := /usr/local/cuda-13.2
NVCC := $(CUDA_HOME)/bin/nvcc
ARCH ?= sm_120
INC := -I$(CUDA_HOME)/targets/x86_64-linux/include -I. -I../golden
LIB := -L$(CUDA_HOME)/targets/x86_64-linux/lib -lcublas -lcusolver -lcurand

CXXFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -fopenmp

.PHONY: all clean

all: nqs_vmc

nqs_vmc: nqs.cu nqs.h ../golden/params_layout.h
	$(NVCC) $(CXXFLAGS) $(INC) nqs.cu -o nqs_vmc $(LIB)

clean:
	rm -f nqs_vmc
