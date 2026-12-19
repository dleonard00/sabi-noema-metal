CXX      := clang++
OBJCXX   := clang++
METAL    := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

CXXFLAGS   := -O3 -std=c++20 -arch arm64 -I native -I src
OBJCFLAGS  := -O3 -std=c++20 -arch arm64 -fobjc-arc -I native
METALFLAGS := -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS    := -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/sabi-test build/libsabi_metal.dylib build/sabi-http
dylib: build/libsabi_metal.dylib
test: build/sabi-test
http: build/sabi-http
metallib: build/sabi.metallib

build:
	mkdir -p build

build/kernels_sabi.air: metal/kernels_sabi.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_sabi.metal -o $@

build/sabi.metallib: build/kernels_sabi.air | build
	$(METALLIB) build/kernels_sabi.air -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCFLAGS) -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/http_server.o: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/sabi-test: build/test_main.o build/metal_bridge.o | build
	$(CXX) -O3 -std=c++20 -arch arm64 build/test_main.o build/metal_bridge.o $(LDFLAGS) -o $@

build/libsabi_metal.dylib: build/c_api.o build/metal_bridge.o | build
	$(CXX) -O3 -std=c++20 -arch arm64 -shared build/c_api.o build/metal_bridge.o $(LDFLAGS) -o $@

build/sabi-http: build/http_server.o build/metal_bridge.o | build
	$(CXX) -O3 -std=c++20 -arch arm64 build/http_server.o build/metal_bridge.o $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all dylib test http metallib clean
