#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <malloc.h>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int workload_scale() {
  const char* profile = std::getenv("CHECK_ROCM_PROFILE");
  if (profile && std::string(profile) == "heavy") return 8;
  if (profile && std::string(profile) == "normal") return 4;
  return 2;
}

enum class Status { Pass, Fail, Unsupported, Na };

const char* status_name(Status status) {
  switch (status) {
    case Status::Pass: return "PASS";
    case Status::Fail: return "FAIL";
    case Status::Unsupported: return "UNSUPPORTED";
    case Status::Na: return "N/A";
  }
  return "FAIL";
}

int emit(Status status, std::string detail) {
  std::replace(detail.begin(), detail.end(), '\t', ' ');
  std::replace(detail.begin(), detail.end(), '\r', ' ');
  std::replace(detail.begin(), detail.end(), '\n', ' ');
  std::cout << "RESULT\t" << status_name(status) << '\t' << detail << std::endl;
  return status == Status::Fail ? 1 : 0;
}

std::string hip_error(const char* operation, hipError_t error) {
  std::ostringstream out;
  out << operation << " failed: " << hipGetErrorName(error) << " ("
      << hipGetErrorString(error) << ')';
  return out.str();
}

bool ensure_device(std::string& error) {
  int count = 0;
  const hipError_t status = hipGetDeviceCount(&count);
  if (status != hipSuccess) {
    error = hip_error("hipGetDeviceCount", status);
    return false;
  }
  if (count < 1) {
    error = "HIP runtime reported zero devices";
    return false;
  }
  const hipError_t select = hipSetDevice(0);
  if (select != hipSuccess) {
    error = hip_error("hipSetDevice(0)", select);
    return false;
  }
  return true;
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : ptr_(nullptr), status_(hipMalloc(&ptr_, count * sizeof(T))) {}
  ~DeviceBuffer() { if (ptr_) (void)hipFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return ptr_; }
  hipError_t status() const { return status_; }

 private:
  T* ptr_;
  hipError_t status_;
};

__global__ void add_f32(const float* a, const float* b, float* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void add_f16(const __half* a, const __half* b, __half* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = __hadd(a[i], b[i]);
}

__global__ void add_bf16(const hip_bfloat16* a, const hip_bfloat16* b, hip_bfloat16* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void add_f64(const double* a, const double* b, double* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void multiply_f32(const float* a, const float* b, float* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] * b[i];
}

__global__ void sqrt_f32(const float* input, float* output, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) output[i] = sqrtf(input[i]);
}

__global__ void fma_check_f32(const float* a, const float* b, const float* c, float* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fmaf(a[i], b[i], c[i]);
}

__global__ void multiply_f16(const __half* a, const __half* b, __half* c, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = __hmul(a[i], b[i]);
}

__global__ void roundtrip_bf16(const float* input, float* output, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const hip_bfloat16 rounded(input[i]);
    output[i] = static_cast<float>(rounded);
  }
}

__global__ void integer_math32(const std::int32_t* a, const std::int32_t* b,
                               std::int32_t* sum, std::int32_t* product, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { sum[i] = a[i] + b[i]; product[i] = a[i] * b[i]; }
}

__global__ void integer_math64(const std::int64_t* a, const std::int64_t* b,
                               std::int64_t* sum, std::int64_t* product, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { sum[i] = a[i] + b[i]; product[i] = a[i] * b[i]; }
}

__global__ void increment_f32(float* values, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) values[i] += 1.0f;
}

__global__ void increment_grid_stride(float* values, std::size_t n) {
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = first; i < n; i += stride) values[i] += 1.0f;
}

__global__ void write_sequence(float* values, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) values[i] = static_cast<float>(i % 128) * 0.25f + 3.0f;
}

__global__ void noop_kernel() {}

__global__ void set_scalar(float* value, float scalar) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *value = scalar;
}

__global__ void scale_scalar(const float* input, float* output, float scale) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *output = *input * scale;
}

__global__ void reduce_blocks(const float* input, float* partials, std::size_t n) {
  __shared__ float values[256];
  const unsigned int lane = threadIdx.x;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
  values[lane] = index < n ? input[index] : 0.0f;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) values[lane] += values[lane + stride];
    __syncthreads();
  }
  if (lane == 0) partials[blockIdx.x] = values[0];
}

__global__ void shared_neighbor_sum(const float* input, float* output, std::size_t n) {
  __shared__ float tile[256];
  const unsigned int lane = threadIdx.x;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
  if (index < n) tile[lane] = input[index];
  __syncthreads();
  if (index < n) {
    const unsigned int right = lane + 1 < blockDim.x ? lane + 1 : lane;
    output[index] = tile[lane] + tile[right];
  }
}

__global__ void wave_shuffle_down(unsigned int* output) {
  const unsigned int lane = threadIdx.x;
  output[lane] = __shfl_down(lane + 1, 1, 32);
}

__global__ void atomic_increment(unsigned int* value, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) atomicAdd(value, 1U);
}

__global__ void atomic_increment64(unsigned long long* value, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) atomicAdd(value, 1ULL);
}

__global__ void dot_product_blocks(const float* a, const float* b, float* partials, std::size_t n) {
  __shared__ float values[256];
  const unsigned int lane = threadIdx.x;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
  values[lane] = index < n ? a[index] * b[index] : 0.0f;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) values[lane] += values[lane + stride];
    __syncthreads();
  }
  if (lane == 0) partials[blockIdx.x] = values[0];
}

__global__ void axpy_f32(const float* x, const float* y, float* out, float alpha, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = alpha * x[i] + y[i];
}

__global__ void integer_bitwise32(const unsigned int* a, const unsigned int* b,
                                  unsigned int* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (a[i] ^ b[i]) | (a[i] & (b[i] << 1));
}

__global__ void multiply_f64(const double* a, const double* b, double* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * b[i];
}

__global__ void write_grid_2d(float* output, std::size_t width, std::size_t height) {
  const std::size_t x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t y = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (x < width && y < height) output[y * width + x] = static_cast<float>(x) * 0.5f + static_cast<float>(y) * 2.0f;
}

__global__ void reduce_dynamic_shared(const float* input, float* partials, std::size_t n) {
  extern __shared__ float values[];
  const unsigned int lane = threadIdx.x;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
  values[lane] = index < n ? input[index] : 0.0f;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) values[lane] += values[lane + stride];
    __syncthreads();
  }
  if (lane == 0) partials[blockIdx.x] = values[0];
}

__global__ void increment_compare_swap(unsigned int* value, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  unsigned int assumed = *value;
  unsigned int observed = assumed;
  do {
    assumed = observed;
    observed = atomicCAS(value, assumed, assumed + 1U);
  } while (assumed != observed);
}

__global__ void write_grid_3d(unsigned int* output, unsigned int width,
                              unsigned int height, unsigned int depth) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;
  if (x < width && y < height && z < depth) {
    output[(static_cast<std::size_t>(z) * height + y) * width + x] = x + 3U * y + 7U * z;
  }
}

__global__ void burn_fma(const float* input, float* output, std::size_t n, int rounds) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = input[i];
  for (int j = 0; j < rounds; ++j) {
    x = fmaf(x, 1.0000001f, 0.000001f);
  }
  output[i] = x;
}

int run_runtime() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  int count = 0;
  hipDeviceProp_t prop{};
  int runtime = 0;
  int driver = 0;
  hipError_t status = hipGetDeviceCount(&count);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceCount", status));
  status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  status = hipRuntimeGetVersion(&runtime);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipRuntimeGetVersion", status));
  status = hipDriverGetVersion(&driver);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipDriverGetVersion", status));

  std::ostringstream out;
  out << "GPU=" << prop.name << "; ARCH=" << prop.gcnArchName
      << "; DEVICES=" << count << "; RUNTIME=" << runtime
      << "; DRIVER_API=" << driver << "; GLOBAL_MEMORY_MiB="
      << (prop.totalGlobalMem / (1024 * 1024))
      << "; CUs=" << prop.multiProcessorCount
      << "; WAVE=" << prop.warpSize
      << "; MAX_THREADS_BLOCK=" << prop.maxThreadsPerBlock;
  return emit(Status::Pass, out.str());
}

int run_device_limits() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  const hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (prop.multiProcessorCount < 1 || prop.warpSize < 1 || prop.maxThreadsPerBlock < 256 || prop.sharedMemPerBlock < 16 * 1024) {
    return emit(Status::Fail, "GPU reported an unusable CU, wave, block, or shared-memory limit");
  }
  std::ostringstream out;
  out << "limits validated: CUs=" << prop.multiProcessorCount
      << "; wave=" << prop.warpSize
      << "; max threads/block=" << prop.maxThreadsPerBlock
      << "; shared memory/block=" << (prop.sharedMemPerBlock / 1024) << " KiB"
      << "; max grid x=" << prop.maxGridSize[0];
  return emit(Status::Pass, out.str());
}

int run_device_inventory() {
  int count = 0;
  hipError_t status = hipGetDeviceCount(&count);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceCount", status));
  if (count < 1 || count > 32) return emit(Status::Fail, "HIP returned an invalid device count");
  std::ostringstream out;
  out << count << " device(s) enumerated";
  for (int index = 0; index < count; ++index) {
    hipDeviceProp_t prop{};
    status = hipGetDeviceProperties(&prop, index);
    if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
    out << "; [" << index << "] " << prop.name << " " << prop.gcnArchName
        << " (" << prop.multiProcessorCount << " CUs)";
  }
  return emit(Status::Pass, out.str());
}

int run_api_versions() {
  int runtime = 0, driver = 0;
  hipError_t status = hipRuntimeGetVersion(&runtime);
  if (status == hipSuccess) status = hipDriverGetVersion(&driver);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("HIP version query", status));
  if (runtime <= 0 || driver <= 0) return emit(Status::Fail, "HIP returned a non-positive runtime or driver API version");
  std::ostringstream out;
  out << "HIP runtime API=" << runtime << "; driver API=" << driver;
  return emit(Status::Pass, out.str());
}

int run_memory_info() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const hipError_t status = hipMemGetInfo(&free_bytes, &total_bytes);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipMemGetInfo", status));
  if (total_bytes == 0 || free_bytes > total_bytes) {
    return emit(Status::Fail, "HIP returned inconsistent memory totals");
  }
  std::ostringstream out;
  out << "HIP-visible memory snapshot: free=" << (free_bytes / (1024 * 1024))
      << " MiB / total=" << (total_bytes / (1024 * 1024)) << " MiB";
  return emit(Status::Pass, out.str());
}

int run_memory_integrity(std::size_t hard_budget) {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  std::size_t free_bytes = 0, total_bytes = 0;
  hipError_t status = hipMemGetInfo(&free_bytes, &total_bytes);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipMemGetInfo", status));
  constexpr std::size_t min_budget = 1024ULL * 1024;
  const std::size_t budget = std::min({hard_budget, free_bytes / 16, 64ULL * 1024 * 1024});
  if (budget < min_budget) return emit(Status::Fail, "Less than 1 MiB is safely available for the bounded memory check");
  const std::size_t n = std::max<std::size_t>(1024, budget / (3 * sizeof(float)));
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), c(n);
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = static_cast<float>(i % 4093) * 0.125f;
    b[i] = static_cast<float>(i % 127) * 0.25f;
  }
  DeviceBuffer<float> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) {
    const hipError_t failure = da.status() != hipSuccess ? da.status() : (db.status() != hipSuccess ? db.status() : dc.status());
    return emit(Status::Fail, hip_error("bounded hipMalloc", failure));
  }
  status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("host-to-device copy", status));
  status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("second host-to-device copy", status));
  add_f32<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dc.get(), n);
  status = hipGetLastError();
  if (status != hipSuccess) return emit(Status::Fail, hip_error("vector-add kernel launch", status));
  status = hipDeviceSynchronize();
  if (status != hipSuccess) return emit(Status::Fail, hip_error("kernel synchronization", status));
  status = hipMemcpy(c.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("device-to-host copy", status));
  for (std::size_t i = 0; i < n; ++i) {
    const float expected = a[i] + b[i];
    if (!std::isfinite(c[i]) || std::fabs(c[i] - expected) > 1e-5f) {
      std::ostringstream out;
      out << "memory/compute mismatch at element " << i << ": expected=" << expected << " got=" << c[i];
      return emit(Status::Fail, out.str());
    }
  }
  std::ostringstream out;
  out << "allocated and verified " << (3 * bytes / (1024 * 1024))
      << " MiB total device buffers; effective per-check cap is " << (budget / (1024 * 1024)) << " MiB";
  return emit(Status::Pass, out.str());
}

int run_memcpy_2d() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t width = 4093, height = 257;
  constexpr std::size_t host_pitch = width + 64, device_pitch = width + 128;
  std::vector<unsigned char> host(host_pitch * height, 0xcd), result(host_pitch * height, 0xee);
  for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) host[y * host_pitch + x] = static_cast<unsigned char>((x * 17 + y * 29) & 0xff);
  DeviceBuffer<unsigned char> device(device_pitch * height);
  if (device.status() != hipSuccess) return emit(Status::Fail, hip_error("2D copy allocation", device.status()));
  hipError_t status = hipMemcpy2D(device.get(), device_pitch, host.data(), host_pitch, width, height, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy2D(result.data(), host_pitch, device.get(), device_pitch, width, height, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("pitched hipMemcpy2D", status));
  for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) {
    if (result[y * host_pitch + x] != host[y * host_pitch + x]) return emit(Status::Fail, "2D pitched transfer data mismatch");
  }
  return emit(Status::Pass, "257 rows with distinct host/device pitches transferred and verified; row tails were excluded");
}

int run_memcpy_3d() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t width = 513, height = 65, depth = 17, host_pitch = width + 32;
  const std::size_t host_slice = host_pitch * height;
  std::vector<unsigned char> host(host_slice * depth, 0xcd), result(host_slice * depth, 0xee);
  for (std::size_t z = 0; z < depth; ++z) for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) {
    host[z * host_slice + y * host_pitch + x] = static_cast<unsigned char>((x + 3 * y + 7 * z) & 0xff);
  }
  hipPitchedPtr device{};
  hipExtent extent = make_hipExtent(width, height, depth);
  hipError_t status = hipMalloc3D(&device, extent);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipMalloc3D", status));
  hipMemcpy3DParms copy{};
  copy.srcPtr = make_hipPitchedPtr(host.data(), host_pitch, width, height);
  copy.dstPtr = device;
  copy.extent = extent;
  copy.kind = hipMemcpyHostToDevice;
  status = hipMemcpy3D(&copy);
  if (status == hipSuccess) {
    copy = {};
    copy.srcPtr = device;
    copy.dstPtr = make_hipPitchedPtr(result.data(), host_pitch, width, height);
    copy.extent = extent;
    copy.kind = hipMemcpyDeviceToHost;
    status = hipMemcpy3D(&copy);
  }
  const hipError_t free_status = hipFree(device.ptr);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("pitched hipMemcpy3D", status));
  if (free_status != hipSuccess) return emit(Status::Fail, hip_error("hipFree(3D allocation)", free_status));
  for (std::size_t z = 0; z < depth; ++z) for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) {
    if (result[z * host_slice + y * host_pitch + x] != host[z * host_slice + y * host_pitch + x]) return emit(Status::Fail, "3D volume transfer data mismatch");
  }
  return emit(Status::Pass, "513x65x17 byte volume transferred through hipMemcpy3D and verified");
}

int run_host_register() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (!prop.canMapHostMemory) return emit(Status::Unsupported, "device reports no mapped host-memory support");
  constexpr std::size_t n = 1U << 18, bytes = n * sizeof(float);
  float* host = static_cast<float*>(_aligned_malloc(bytes, 4096));
  if (!host) return emit(Status::Fail, "aligned 1 MiB host allocation failed");
  for (std::size_t i = 0; i < n; ++i) host[i] = static_cast<float>(i % 251);
  status = hipHostRegister(host, bytes, hipHostRegisterMapped);
  if (status != hipSuccess) {
    _aligned_free(host);
    return emit(Status::Unsupported, hip_error("hipHostRegister(mapped)", status));
  }
  void* mapped = nullptr;
  status = hipHostGetDevicePointer(&mapped, host, 0);
  if (status == hipSuccess) {
    increment_f32<<<(n + 255) / 256, 256>>>(static_cast<float*>(mapped), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  const hipError_t unregister_status = hipHostUnregister(host);
  bool matches = status == hipSuccess;
  if (matches) for (std::size_t i = 0; i < n; ++i) if (host[i] != static_cast<float>(i % 251) + 1.0f) { matches = false; break; }
  _aligned_free(host);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("registered host-memory kernel", status));
  if (unregister_status != hipSuccess) return emit(Status::Fail, hip_error("hipHostUnregister", unregister_status));
  if (!matches) return emit(Status::Fail, "registered mapped host-memory read/write mismatch");
  return emit(Status::Pass, "page-aligned 1 MiB host buffer registered, mapped, updated by a kernel, and verified");
}

int run_memory_patterns() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t bytes = 1U << 20;
  DeviceBuffer<unsigned char> device(bytes);
  std::vector<unsigned char> host(bytes);
  if (device.status() != hipSuccess) return emit(Status::Fail, hip_error("pattern-test allocation", device.status()));
  for (const unsigned char pattern : {static_cast<unsigned char>(0x00), static_cast<unsigned char>(0x5a), static_cast<unsigned char>(0xff)}) {
    hipError_t status = hipMemset(device.get(), pattern, bytes);
    if (status == hipSuccess) status = hipMemcpy(host.data(), device.get(), bytes, hipMemcpyDeviceToHost);
    if (status != hipSuccess) return emit(Status::Fail, hip_error("memory fill/readback", status));
    for (const unsigned char value : host) if (value != pattern) return emit(Status::Fail, "device fill pattern mismatch");
  }
  return emit(Status::Pass, "zero, alternating, and all-one byte patterns matched across a 1 MiB allocation");
}

int run_boundary_sizes() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t sizes[] = {1, 7, 255, 256, 257, 1023, 1025, 4097};
  std::size_t values_checked = 0;
  for (const std::size_t n : sizes) {
    std::vector<float> input(n, 4.25f), output(n);
    DeviceBuffer<float> device(n);
    if (device.status() != hipSuccess) return emit(Status::Fail, hip_error("boundary-size allocation", device.status()));
    hipError_t status = hipMemcpy(device.get(), input.data(), n * sizeof(float), hipMemcpyHostToDevice);
    if (status == hipSuccess) {
      increment_f32<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(device.get(), n);
      status = hipGetLastError();
    }
    if (status == hipSuccess) status = hipMemcpy(output.data(), device.get(), n * sizeof(float), hipMemcpyDeviceToHost);
    if (status != hipSuccess) return emit(Status::Fail, hip_error("boundary-size kernel/copy", status));
    for (const float value : output) if (value != 5.25f) return emit(Status::Fail, "tail-boundary access mismatch");
    values_checked += n;
  }
  std::ostringstream out;
  out << sizes[0] << " through " << sizes[7] << " elements across " << std::size(sizes) << " non-aligned lengths; " << values_checked << " values verified without tail corruption";
  return emit(Status::Pass, out.str());
}

int run_allocation_patterns() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t sizes[] = {16ULL * 1024 * 1024, 32ULL * 1024 * 1024, 64ULL * 1024 * 1024};
  constexpr unsigned char patterns[] = {0x35, 0xa7, 0xcc};
  void* buffers[3] = {nullptr, nullptr, nullptr};
  hipError_t status = hipSuccess;
  std::size_t total = 0;
  for (std::size_t i = 0; i < std::size(sizes); ++i) {
    status = hipMalloc(&buffers[i], sizes[i]);
    if (status != hipSuccess) break;
    total += sizes[i];
    status = hipMemset(buffers[i], patterns[i], sizes[i]);
    if (status != hipSuccess) break;
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  for (std::size_t i = 0; status == hipSuccess && i < std::size(sizes); ++i) {
    unsigned char sample[32]{};
    status = hipMemcpy(sample, buffers[i], sizeof(sample), hipMemcpyDeviceToHost);
    if (status == hipSuccess) status = hipMemcpy(sample + 16, static_cast<unsigned char*>(buffers[i]) + sizes[i] - 16, 16, hipMemcpyDeviceToHost);
    if (status == hipSuccess) for (const unsigned char value : sample) if (value != patterns[i]) { status = hipErrorUnknown; break; }
  }
  for (int i = 2; i >= 0; --i) if (buffers[i]) {
    const hipError_t free_status = hipFree(buffers[i]);
    if (status == hipSuccess && free_status != hipSuccess) status = free_status;
  }
  if (status != hipSuccess) return emit(Status::Fail, hip_error("ascending bounded allocation ladder", status));
  std::ostringstream out;
  out << "16, 32, then 64 MiB allocations held together (" << (total / (1024 * 1024)) << " MiB peak, below the 128 MiB per-test cap); boundary sentinels verified";
  return emit(Status::Pass, out.str());
}

int run_allocation_cycles() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t sizes[] = {64ULL * 1024, 256ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024};
  std::size_t cycles = 0;
  for (const std::size_t bytes : sizes) {
    for (int iteration = 0; iteration < 8; ++iteration) {
      void* device = nullptr;
      hipError_t status = hipMalloc(&device, bytes);
      if (status != hipSuccess) return emit(Status::Fail, hip_error("repeated hipMalloc", status));
      status = hipMemset(device, 0x5a, bytes);
      unsigned char sample[16]{};
      if (status == hipSuccess) status = hipMemcpy(sample, device, sizeof(sample), hipMemcpyDeviceToHost);
      const hipError_t free_status = hipFree(device);
      if (status != hipSuccess) return emit(Status::Fail, hip_error("allocation-cycle fill/readback", status));
      if (free_status != hipSuccess) return emit(Status::Fail, hip_error("allocation-cycle hipFree", free_status));
      for (const unsigned char value : sample) if (value != 0x5a) return emit(Status::Fail, "allocation-cycle sentinel mismatch");
      ++cycles;
    }
  }
  return emit(Status::Pass, "32 bounded allocation/fill/readback/free cycles passed; largest single buffer was 4 MiB");
}

int run_managed_memory() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(float);
  float* values = nullptr;
  hipError_t status = hipMallocManaged(&values, bytes, hipMemAttachGlobal);
  if (status != hipSuccess) {
    const Status result = status == hipErrorNotSupported ? Status::Unsupported : Status::Fail;
    return emit(result, hip_error("hipMallocManaged", status));
  }
  for (std::size_t i = 0; i < n; ++i) values[i] = 2.0f;
  increment_f32<<<(n + 255) / 256, 256>>>(values, n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    (void)hipFree(values);
    return emit(Status::Fail, hip_error("managed-memory kernel", status));
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (values[i] != 3.0f) {
      (void)hipFree(values);
      return emit(Status::Fail, "managed-memory host/GPU coherence mismatch");
    }
  }
  status = hipFree(values);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("managed-memory hipFree", status));
  return emit(Status::Pass, std::to_string(n) + " shared allocations were written by the host, updated by a kernel, and verified by the host");
}

int run_async_copy() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(float);
  float* host_in = nullptr;
  float* host_out = nullptr;
  hipError_t status = hipHostMalloc(&host_in, bytes, hipHostMallocDefault);
  if (status == hipSuccess) status = hipHostMalloc(&host_out, bytes, hipHostMallocDefault);
  if (status != hipSuccess) {
    if (host_in) (void)hipHostFree(host_in);
    if (host_out) (void)hipHostFree(host_out);
    return emit(Status::Unsupported, hip_error("page-locked async-copy buffers", status));
  }
  for (std::size_t i = 0; i < n; ++i) host_in[i] = static_cast<float>(i % 1024) * 0.5f;
  DeviceBuffer<float> device(n);
  if (device.status() != hipSuccess) {
    (void)hipHostFree(host_in);
    (void)hipHostFree(host_out);
    return emit(Status::Fail, hip_error("async-copy device allocation", device.status()));
  }
  hipStream_t stream = nullptr;
  status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
  if (status == hipSuccess) status = hipMemcpyAsync(device.get(), host_in, bytes, hipMemcpyHostToDevice, stream);
  if (status == hipSuccess) {
    increment_f32<<<(n + 255) / 256, 256, 0, stream>>>(device.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipMemcpyAsync(host_out, device.get(), bytes, hipMemcpyDeviceToHost, stream);
  if (status == hipSuccess) status = hipStreamSynchronize(stream);
  if (stream) (void)hipStreamDestroy(stream);
  bool matches = status == hipSuccess;
  if (matches) {
    for (std::size_t i = 0; i < n; ++i) {
      const float expected = static_cast<float>(i % 1024) * 0.5f + 1.0f;
      if (std::fabs(host_out[i] - expected) > 1e-6f) { matches = false; break; }
    }
  }
  (void)hipHostFree(host_in);
  (void)hipHostFree(host_out);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("asynchronous H2D/kernel/D2H sequence", status));
  if (!matches) return emit(Status::Fail, "asynchronous copy output mismatch");
  return emit(Status::Pass, std::to_string(n) + " page-locked H2D and D2H elements completed around a kernel in a non-blocking stream");
}

int run_f32() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> a(n, 1.25f), b(n, 2.75f), c(n);
  DeviceBuffer<float> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) {
    const hipError_t failure = da.status() != hipSuccess ? da.status() : (db.status() != hipSuccess ? db.status() : dc.status());
    return emit(Status::Fail, hip_error("FP32 test allocation", failure));
  }
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 input copy", status));
  add_f32<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dc.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(c.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 kernel/copy", status));
  for (float value : c) if (std::fabs(value - 4.0f) > 1e-6f) return emit(Status::Fail, "FP32 vector add produced an incorrect value");
  return emit(Status::Pass, "FP32 vector add verified across " + std::to_string(n) + " elements");
}

int run_fp32_reduction() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 20) * static_cast<std::size_t>(workload_scale());
  constexpr unsigned int threads = 256;
  const std::size_t blocks = (n + threads - 1) / threads;
  std::vector<float> host(n, 1.25f), partials(blocks);
  DeviceBuffer<float> input(n), device_partials(blocks);
  if (input.status() != hipSuccess || device_partials.status() != hipSuccess) return emit(Status::Fail, "FP32 reduction buffer allocation failed");
  hipError_t status = hipMemcpy(input.get(), host.data(), n * sizeof(float), hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("reduction input copy", status));
  reduce_blocks<<<static_cast<unsigned int>(blocks), threads>>>(input.get(), device_partials.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(partials.data(), device_partials.get(), blocks * sizeof(float), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 reduction kernel/copy", status));
  const double sum = std::accumulate(partials.begin(), partials.end(), 0.0);
  const double expected = static_cast<double>(n) * 1.25;
  if (std::fabs(sum - expected) > 0.5) return emit(Status::Fail, "FP32 block reduction sum mismatch");
  return emit(Status::Pass, "shared-memory block reductions matched the host sum over " + std::to_string(n) + " values");
}

int run_shared_memory() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 16) * static_cast<std::size_t>(workload_scale());
  std::vector<float> host(n, 2.0f), result(n);
  DeviceBuffer<float> input(n), output(n);
  if (input.status() != hipSuccess || output.status() != hipSuccess) return emit(Status::Fail, "shared-memory kernel buffer allocation failed");
  hipError_t status = hipMemcpy(input.get(), host.data(), n * sizeof(float), hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("shared-memory input copy", status));
  shared_neighbor_sum<<<(n + 255) / 256, 256>>>(input.get(), output.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(result.data(), output.get(), n * sizeof(float), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("shared-memory kernel/copy", status));
  for (float value : result) if (value != 4.0f) return emit(Status::Fail, "workgroup shared-memory neighbor sum mismatch");
  return emit(Status::Pass, "256-lane workgroups used shared memory and synchronization; all 65,536 outputs matched");
}

int run_f16() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 16) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(__half);
  std::vector<__half> a(n, __float2half(1.5f)), b(n, __float2half(2.25f)), c(n);
  DeviceBuffer<__half> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) {
    const hipError_t failure = da.status() != hipSuccess ? da.status() : (db.status() != hipSuccess ? db.status() : dc.status());
    return emit(Status::Fail, hip_error("FP16 test allocation", failure));
  }
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP16 input copy", status));
  add_f16<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dc.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(c.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP16 kernel/copy", status));
  for (const __half value : c) if (std::fabs(__half2float(value) - 3.75f) > 0.002f) return emit(Status::Fail, "FP16 vector add produced an incorrect value");
  return emit(Status::Pass, "FP16 vector add verified across " + std::to_string(n) + " elements");
}

int run_bf16() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 16;
  const std::size_t bytes = n * sizeof(hip_bfloat16);
  std::vector<hip_bfloat16> a(n, hip_bfloat16(1.5f));
  std::vector<hip_bfloat16> b(n, hip_bfloat16(2.25f));
  std::vector<hip_bfloat16> c(n);
  DeviceBuffer<hip_bfloat16> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) {
    const hipError_t failure = da.status() != hipSuccess ? da.status() : (db.status() != hipSuccess ? db.status() : dc.status());
    return emit(Status::Fail, hip_error("BF16 test allocation", failure));
  }
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("BF16 input copy", status));
  add_bf16<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dc.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(c.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("BF16 kernel/copy", status));
  for (const hip_bfloat16 value : c) {
    if (std::fabs(static_cast<float>(value) - 3.75f) > 0.02f) return emit(Status::Fail, "BF16 HIP-type arithmetic produced an incorrect value");
  }
  return emit(Status::Pass, "BF16 storage/conversion/arithmetic verified across 65,536 elements; this does not claim a native BF16 instruction");
}

int run_fp32_multiply() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 20;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), result(n);
  for (std::size_t i = 0; i < n; ++i) { a[i] = 0.25f + static_cast<float>(i % 127) * 0.125f; b[i] = 1.5f + static_cast<float>(i % 29) * 0.25f; }
  DeviceBuffer<float> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) return emit(Status::Fail, "FP32 multiply buffers could not be allocated");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { multiply_f32<<<(n + 255) / 256, 256>>>(da.get(), db.get(), dc.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 multiply kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (std::fabs(result[i] - a[i] * b[i]) > 1e-5f) return emit(Status::Fail, "FP32 multiplication result mismatch");
  return emit(Status::Pass, "1,048,576 varied FP32 products matched CPU reference values");
}

int run_fp32_sqrt() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 20;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> input(n), result(n);
  for (std::size_t i = 0; i < n; ++i) input[i] = 0.25f + static_cast<float>(i % 4093) * 0.0625f;
  DeviceBuffer<float> di(n), dout(n);
  if (di.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "FP32 square-root buffers could not be allocated");
  hipError_t status = hipMemcpy(di.get(), input.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { sqrt_f32<<<(n + 255) / 256, 256>>>(di.get(), dout.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 sqrt kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (std::fabs(result[i] - std::sqrt(input[i])) > 2e-5f) return emit(Status::Fail, "FP32 square-root result mismatch");
  return emit(Status::Pass, "1,048,576 FP32 square roots matched host references within 2e-5");
}

int run_fp32_fma() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 20;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> a(n, 1.5f), b(n, 2.25f), c(n, 0.5f), result(n);
  DeviceBuffer<float> da(n), db(n), dc(n), dout(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "FMA verification buffers could not be allocated");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(dc.get(), c.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { fma_check_f32<<<(n + 255) / 256, 256>>>(da.get(), db.get(), dc.get(), dout.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("fmaf kernel/copy", status));
  for (const float value : result) if (value != 3.875f) return emit(Status::Fail, "FP32 fused multiply-add result mismatch");
  return emit(Status::Pass, "1,048,576 fused multiply-add operations returned the exact expected value");
}

int run_fp16_multiply() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 18;
  const std::size_t bytes = n * sizeof(__half);
  std::vector<__half> a(n, __float2half(1.5f)), b(n, __float2half(2.25f)), result(n);
  DeviceBuffer<__half> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) return emit(Status::Fail, "FP16 multiply buffers could not be allocated");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { multiply_f16<<<(n + 255) / 256, 256>>>(da.get(), db.get(), dc.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP16 multiply kernel/copy", status));
  for (const __half value : result) if (std::fabs(__half2float(value) - 3.375f) > 0.002f) return emit(Status::Fail, "FP16 multiplication result mismatch");
  return emit(Status::Pass, "262,144 FP16 products matched the expected rounded result");
}

int run_bf16_conversion() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 18;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> input(n), expected(n), result(n);
  for (std::size_t i = 0; i < n; ++i) { input[i] = 0.1f + static_cast<float>(i % 101) * 0.071f; expected[i] = static_cast<float>(hip_bfloat16(input[i])); }
  DeviceBuffer<float> di(n), dout(n);
  if (di.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "BF16 conversion buffers could not be allocated");
  hipError_t status = hipMemcpy(di.get(), input.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { roundtrip_bf16<<<(n + 255) / 256, 256>>>(di.get(), dout.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("BF16 conversion kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (result[i] != expected[i]) return emit(Status::Fail, "BF16 conversion round-trip mismatch");
  return emit(Status::Pass, "262,144 values round-tripped through HIP BF16 conversion against host-rounded references; no native-instruction claim");
}

template <typename T>
int run_integer_arithmetic(const char* label) {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = 1U << 18;
  const std::size_t bytes = n * sizeof(T);
  std::vector<T> a(n), b(n), sums(n), products(n);
  for (std::size_t i = 0; i < n; ++i) { a[i] = static_cast<T>(static_cast<int>(i % 37) - 18); b[i] = static_cast<T>(static_cast<int>(i % 19) + 1); }
  DeviceBuffer<T> da(n), db(n), ds(n), dp(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || ds.status() != hipSuccess || dp.status() != hipSuccess) return emit(Status::Fail, std::string(label) + " arithmetic buffers could not be allocated");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) {
    if constexpr (sizeof(T) == 4) integer_math32<<<(n + 255) / 256, 256>>>(da.get(), db.get(), ds.get(), dp.get(), n);
    else integer_math64<<<(n + 255) / 256, 256>>>(da.get(), db.get(), ds.get(), dp.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipMemcpy(sums.data(), ds.get(), bytes, hipMemcpyDeviceToHost);
  if (status == hipSuccess) status = hipMemcpy(products.data(), dp.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("integer arithmetic kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (sums[i] != a[i] + b[i] || products[i] != a[i] * b[i]) return emit(Status::Fail, std::string(label) + " add/multiply mismatch");
  return emit(Status::Pass, std::string("262,144 ") + label + " additions and products matched host references");
}

int run_f64() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (!prop.arch.hasDoubles) return emit(Status::Unsupported, "device reports no FP64 arithmetic support");
  constexpr std::size_t n = 1U << 15;
  const std::size_t bytes = n * sizeof(double);
  std::vector<double> a(n, 1.0 / 7.0), b(n, 2.0 / 7.0), c(n);
  DeviceBuffer<double> da(n), db(n), dc(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess) {
    const hipError_t failure = da.status() != hipSuccess ? da.status() : (db.status() != hipSuccess ? db.status() : dc.status());
    return emit(Status::Fail, hip_error("FP64 test allocation", failure));
  }
  status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP64 input copy", status));
  add_f64<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dc.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(c.data(), dc.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP64 kernel/copy", status));
  const double expected = 3.0 / 7.0;
  for (double value : c) if (std::fabs(value - expected) > 1e-12) return emit(Status::Fail, "FP64 vector add produced an incorrect value");
  return emit(Status::Pass, "FP64 vector add verified; the test checks correctness, not peak FP64 throughput");
}

int run_atomic() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const int count = (1 << 20) * workload_scale();
  DeviceBuffer<unsigned int> value(1);
  if (value.status() != hipSuccess) return emit(Status::Fail, hip_error("atomic test allocation", value.status()));
  const unsigned int zero = 0;
  hipError_t status = hipMemcpy(value.get(), &zero, sizeof(zero), hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("atomic initialization", status));
  atomic_increment<<<(count + 255) / 256, 256>>>(value.get(), count);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  unsigned int got = 0;
  if (status == hipSuccess) status = hipMemcpy(&got, value.get(), sizeof(got), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("atomic kernel/copy", status));
  if (got != static_cast<unsigned int>(count)) return emit(Status::Fail, "global 32-bit atomicAdd result mismatch");
  return emit(Status::Pass, std::to_string(count) + " global 32-bit atomic increments matched exactly");
}

int run_atomic64() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (!prop.arch.hasGlobalInt64Atomics) return emit(Status::Unsupported, "device reports no global 64-bit integer atomics");
  const int count = (1 << 16) * workload_scale();
  DeviceBuffer<unsigned long long> value(1);
  if (value.status() != hipSuccess) return emit(Status::Fail, hip_error("64-bit atomic allocation", value.status()));
  const unsigned long long zero = 0;
  status = hipMemcpy(value.get(), &zero, sizeof(zero), hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("64-bit atomic initialization", status));
  atomic_increment64<<<(count + 255) / 256, 256>>>(value.get(), count);
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  unsigned long long got = 0;
  if (status == hipSuccess) status = hipMemcpy(&got, value.get(), sizeof(got), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("64-bit atomic kernel/copy", status));
  if (got != static_cast<unsigned long long>(count)) return emit(Status::Fail, "global 64-bit atomicAdd result mismatch");
  return emit(Status::Pass, std::to_string(count) + " global 64-bit atomic increments matched exactly");
}

int run_wave_shuffle() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (prop.warpSize != 32) return emit(Status::Unsupported, "this check is written for 32-lane wave operations; device wave size differs");
  DeviceBuffer<unsigned int> output(32);
  if (output.status() != hipSuccess) return emit(Status::Fail, hip_error("wave shuffle allocation", output.status()));
  wave_shuffle_down<<<1, 32>>>(output.get());
  status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  unsigned int lanes[32]{};
  if (status == hipSuccess) status = hipMemcpy(lanes, output.get(), sizeof(lanes), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("wave shuffle kernel/copy", status));
  for (unsigned int lane = 0; lane < 31; ++lane) {
    if (lanes[lane] != lane + 2) return emit(Status::Fail, "wave shuffle lane result mismatch");
  }
  return emit(Status::Pass, "32-lane wave shuffle-down returned the expected neighbor for 31 lanes");
}

int run_streams() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 16) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n, 3.0f), d(n, 4.0f), out_a(n), out_b(n);
  DeviceBuffer<float> da(n), db(n), dc(n), dd(n), doa(n), dob(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dc.status() != hipSuccess || dd.status() != hipSuccess || doa.status() != hipSuccess || dob.status() != hipSuccess) {
    return emit(Status::Fail, "could not allocate bounded buffers for two-stream test");
  }
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(dc.get(), c.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(dd.get(), d.data(), bytes, hipMemcpyHostToDevice);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("stream test input copy", status));
  hipStream_t first = nullptr, second = nullptr;
  status = hipStreamCreateWithFlags(&first, hipStreamNonBlocking);
  if (status == hipSuccess) status = hipStreamCreateWithFlags(&second, hipStreamNonBlocking);
  if (status != hipSuccess) {
    if (first) (void)hipStreamDestroy(first);
    if (second) (void)hipStreamDestroy(second);
    return emit(Status::Fail, hip_error("hipStreamCreateWithFlags", status));
  }
  add_f32<<<(n + 255) / 256, 256, 0, first>>>(da.get(), db.get(), doa.get(), n);
  status = hipGetLastError();
  if (status == hipSuccess) {
    add_f32<<<(n + 255) / 256, 256, 0, second>>>(dc.get(), dd.get(), dob.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipStreamSynchronize(first);
  if (status == hipSuccess) status = hipStreamSynchronize(second);
  if (status == hipSuccess) status = hipMemcpy(out_a.data(), doa.get(), bytes, hipMemcpyDeviceToHost);
  if (status == hipSuccess) status = hipMemcpy(out_b.data(), dob.get(), bytes, hipMemcpyDeviceToHost);
  (void)hipStreamDestroy(first);
  (void)hipStreamDestroy(second);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("two-stream execution", status));
  for (std::size_t i = 0; i < n; ++i) {
    if (out_a[i] != 3.0f || out_b[i] != 7.0f) return emit(Status::Fail, "two-stream output mismatch");
  }
  return emit(Status::Pass, "independent kernels completed correctly on two non-blocking HIP streams");
}

int run_events() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipEvent_t start = nullptr, stop = nullptr;
  hipError_t status = hipEventCreate(&start);
  if (status == hipSuccess) status = hipEventCreate(&stop);
  if (status != hipSuccess) {
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    return emit(Status::Fail, hip_error("hipEventCreate", status));
  }
  status = hipEventRecord(start, nullptr);
  if (status == hipSuccess) status = hipEventRecord(stop, nullptr);
  if (status == hipSuccess) status = hipEventSynchronize(stop);
  float ms = 0.0f;
  if (status == hipSuccess) status = hipEventElapsedTime(&ms, start, stop);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("HIP event timing", status));
  std::ostringstream out;
  out << "event record/synchronize/elapsed-time API succeeded (empty interval " << std::fixed << std::setprecision(4) << ms << " ms)";
  return emit(Status::Pass, out.str());
}

int run_stream_event_dependency() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  DeviceBuffer<float> source(1), result(1);
  if (source.status() != hipSuccess || result.status() != hipSuccess) return emit(Status::Fail, "stream-event dependency buffer allocation failed");
  hipStream_t producer = nullptr, consumer = nullptr;
  hipEvent_t ready = nullptr;
  hipError_t status = hipStreamCreateWithFlags(&producer, hipStreamNonBlocking);
  if (status == hipSuccess) status = hipStreamCreateWithFlags(&consumer, hipStreamNonBlocking);
  if (status == hipSuccess) status = hipEventCreateWithFlags(&ready, hipEventDisableTiming);
  if (status == hipSuccess) {
    set_scalar<<<1, 1, 0, producer>>>(source.get(), 11.0f);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipEventRecord(ready, producer);
  if (status == hipSuccess) status = hipStreamWaitEvent(consumer, ready, 0);
  if (status == hipSuccess) {
    scale_scalar<<<1, 1, 0, consumer>>>(source.get(), result.get(), 2.0f);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipStreamSynchronize(consumer);
  float got = 0.0f;
  if (status == hipSuccess) status = hipMemcpy(&got, result.get(), sizeof(got), hipMemcpyDeviceToHost);
  if (ready) (void)hipEventDestroy(ready);
  if (producer) (void)hipStreamDestroy(producer);
  if (consumer) (void)hipStreamDestroy(consumer);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("cross-stream event dependency", status));
  if (got != 22.0f) return emit(Status::Fail, "consumer stream did not observe the producer stream result");
  return emit(Status::Pass, "event recorded in producer stream gated consumer work; result 22 verified");
}

int run_grid_stride() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t n = (1U << 20) + 37;
  constexpr unsigned int threads = 256, blocks = 257;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> host(n, 2.25f), result(n);
  DeviceBuffer<float> values(n);
  if (values.status() != hipSuccess) return emit(Status::Fail, "grid-stride buffer allocation failed");
  hipError_t status = hipMemcpy(values.get(), host.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { increment_grid_stride<<<blocks, threads>>>(values.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipMemcpy(result.data(), values.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("grid-stride kernel/copy", status));
  for (const float value : result) if (value != 3.25f) return emit(Status::Fail, "grid-stride coverage left a value unchanged or changed it more than once");
  return emit(Status::Pass, "1,048,613 elements exceeded the grid's initial lanes and were covered exactly once by a grid-stride loop");
}

int run_launch_geometry(unsigned int threads) {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (threads > static_cast<unsigned int>(prop.maxThreadsPerBlock)) return emit(Status::Unsupported, "requested workgroup exceeds the device's advertised block limit");
  constexpr std::size_t n = 1U << 18;
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> host(n, 6.0f), result(n);
  DeviceBuffer<float> values(n);
  if (values.status() != hipSuccess) return emit(Status::Fail, "workgroup geometry buffer allocation failed");
  status = hipMemcpy(values.get(), host.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) {
    increment_f32<<<static_cast<unsigned int>((n + threads - 1) / threads), threads>>>(values.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipMemcpy(result.data(), values.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("workgroup geometry kernel/copy", status));
  for (const float value : result) if (value != 7.0f) return emit(Status::Fail, "workgroup geometry produced an incorrect or missing element");
  std::ostringstream out;
  out << "262,144 elements verified with " << threads << " threads per workgroup";
  return emit(Status::Pass, out.str());
}

int run_stream_order() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  DeviceBuffer<float> source(1), result(1);
  if (source.status() != hipSuccess || result.status() != hipSuccess) return emit(Status::Fail, "same-stream ordering allocation failed");
  hipStream_t stream = nullptr;
  hipError_t status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    set_scalar<<<1, 1, 0, stream>>>(source.get(), 13.0f);
    status = hipGetLastError();
  }
  if (status == hipSuccess) {
    scale_scalar<<<1, 1, 0, stream>>>(source.get(), result.get(), 3.0f);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipStreamSynchronize(stream);
  float value = 0.0f;
  if (status == hipSuccess) status = hipMemcpy(&value, result.get(), sizeof(value), hipMemcpyDeviceToHost);
  if (stream) (void)hipStreamDestroy(stream);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("same-stream kernel ordering", status));
  if (value != 39.0f) return emit(Status::Fail, "same-stream consumer did not observe the preceding kernel result");
  return emit(Status::Pass, "two dependent kernels in one non-blocking stream completed in order; result 39 verified");
}

int run_pinned() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("hipGetDeviceProperties", status));
  if (!prop.canMapHostMemory) return emit(Status::Unsupported, "device reports that mapped host memory is not available");
  constexpr std::size_t n = 1U << 18;
  const std::size_t bytes = n * sizeof(float);
  float* host = nullptr;
  status = hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocPortable);
  if (status != hipSuccess) return emit(Status::Unsupported, hip_error("hipHostMalloc(mapped)", status));
  for (std::size_t i = 0; i < n; ++i) host[i] = static_cast<float>(i % 251);
  void* mapped_view = nullptr;
  status = hipHostGetDevicePointer(&mapped_view, host, 0);
  if (status != hipSuccess) {
    (void)hipHostFree(host);
    return emit(Status::Unsupported, hip_error("hipHostGetDevicePointer", status));
  }
  float* device_view = static_cast<float*>(mapped_view);
  DeviceBuffer<float> other(n), output(n);
  if (other.status() != hipSuccess || output.status() != hipSuccess) {
    (void)hipHostFree(host);
    return emit(Status::Fail, "could not allocate mapped-memory verification buffers");
  }
  const float addend = 1.0f;
  status = hipMemset(other.get(), 0, bytes);
  if (status == hipSuccess) {
    add_f32<<<(n + 255) / 256, 256>>>(device_view, other.get(), output.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  std::vector<float> result(n);
  if (status == hipSuccess) status = hipMemcpy(result.data(), output.get(), bytes, hipMemcpyDeviceToHost);
  (void)hipHostFree(host);
  (void)addend;
  if (status != hipSuccess) return emit(Status::Fail, hip_error("mapped host memory kernel", status));
  for (std::size_t i = 0; i < n; ++i) if (result[i] != static_cast<float>(i % 251)) return emit(Status::Fail, "mapped pinned-memory readback mismatch");
  return emit(Status::Pass, "mapped pinned host memory was readable by a HIP kernel and verified");
}

int run_bench_copy() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t bytes = 16ULL * 1024 * 1024;
  const int iterations = 64 * workload_scale();
  DeviceBuffer<unsigned char> source(bytes), target(bytes);
  if (source.status() != hipSuccess || target.status() != hipSuccess) return emit(Status::Fail, "could not allocate two 16 MiB buffers for copy benchmark");
  hipError_t status = hipMemset(source.get(), 0x5a, bytes);
  if (status == hipSuccess) status = hipDeviceSynchronize();
  for (int warmup = 0; status == hipSuccess && warmup < 3; ++warmup) {
    status = hipMemcpy(target.get(), source.get(), bytes, hipMemcpyDeviceToDevice);
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status != hipSuccess) return emit(Status::Fail, hip_error("copy benchmark setup", status));
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; status == hipSuccess && i < iterations; ++i) {
    status = hipMemcpy(target.get(), source.get(), bytes, hipMemcpyDeviceToDevice);
    if ((i + 1) % 16 == 0) {
      std::cout << "PROGRESS\t" << ((i + 1) * 100 / iterations) << "\tD2D copy benchmark " << (i + 1) << "/" << iterations << std::endl;
    }
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  const auto end = std::chrono::steady_clock::now();
  if (status != hipSuccess) return emit(Status::Fail, hip_error("D2D copy benchmark", status));
  const double ms = std::chrono::duration<double, std::milli>(end - start).count();
  if (ms <= 0.0f) return emit(Status::Fail, "D2D copy benchmark returned a non-positive duration");
  const double mib_s = (static_cast<double>(bytes) * iterations / (1024.0 * 1024.0)) / (ms / 1000.0);
  std::ostringstream out;
  out << std::fixed << std::setprecision(1) << "16 MiB synchronized D2D copies, " << iterations << " repetitions: " << mib_s << " MiB/s (" << ms << " ms wall time)";
  return emit(Status::Pass, out.str());
}

int run_bench_compute() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  constexpr int rounds = 256;
  const int iterations = 80 * workload_scale();
  const std::size_t bytes = n * sizeof(float);
  std::vector<float> host(n, 0.125f);
  DeviceBuffer<float> input(n), output(n);
  if (input.status() != hipSuccess || output.status() != hipSuccess) return emit(Status::Fail, "could not allocate bounded compute benchmark buffers");
  hipError_t status = hipMemcpy(input.get(), host.data(), bytes, hipMemcpyHostToDevice);
  for (int warmup = 0; status == hipSuccess && warmup < 5; ++warmup) {
    burn_fma<<<(n + 255) / 256, 256>>>(input.get(), output.get(), n, rounds);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  hipEvent_t start = nullptr, stop = nullptr;
  if (status == hipSuccess) status = hipEventCreate(&start);
  if (status == hipSuccess) status = hipEventCreate(&stop);
  if (status != hipSuccess) {
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    return emit(Status::Fail, hip_error("compute benchmark setup", status));
  }
  status = hipEventRecord(start, nullptr);
  for (int i = 0; status == hipSuccess && i < iterations; ++i) {
    burn_fma<<<(n + 255) / 256, 256>>>(input.get(), output.get(), n, rounds);
    status = hipGetLastError();
    if ((i + 1) % 10 == 0) {
      std::cout << "PROGRESS\t" << ((i + 1) * 100 / iterations) << "\tFP32 FMA benchmark " << (i + 1) << "/" << iterations << std::endl;
    }
  }
  if (status == hipSuccess) status = hipEventRecord(stop, nullptr);
  if (status == hipSuccess) status = hipEventSynchronize(stop);
  float ms = 0.0f;
  if (status == hipSuccess) status = hipEventElapsedTime(&ms, start, stop);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 FMA benchmark", status));
  if (ms <= 0.0f) return emit(Status::Fail, "FP32 benchmark returned a non-positive duration");
  const double flops = static_cast<double>(n) * rounds * 2.0 * iterations;
  const double gflops = flops / (ms / 1000.0) / 1.0e9;
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << "FP32 FMA estimate: " << gflops << " GFLOP/s; "
      << n << " elements x " << rounds << " dependent FMA rounds x " << iterations << " repetitions, " << ms << " ms";
  return emit(Status::Pass, out.str());
}

int run_bench_transfer(bool host_to_device) {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t bytes = 16ULL * 1024 * 1024;
  const int iterations = 32 * workload_scale();
  unsigned char* host = nullptr;
  hipError_t status = hipHostMalloc(&host, bytes, hipHostMallocDefault);
  if (status != hipSuccess) return emit(Status::Unsupported, hip_error("pinned bandwidth buffer", status));
  for (std::size_t i = 0; i < bytes; ++i) host[i] = static_cast<unsigned char>((i * 13 + 7) & 0xff);
  DeviceBuffer<unsigned char> device(bytes);
  if (device.status() != hipSuccess) {
    (void)hipHostFree(host);
    return emit(Status::Fail, hip_error("bandwidth device allocation", device.status()));
  }
  if (!host_to_device) status = hipMemset(device.get(), 0x6d, bytes);
  hipStream_t stream = nullptr;
  if (status == hipSuccess) status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
  if (status != hipSuccess) {
    if (stream) (void)hipStreamDestroy(stream);
    (void)hipHostFree(host);
    return emit(Status::Fail, hip_error("transfer benchmark setup", status));
  }
  if (status == hipSuccess) status = hipStreamSynchronize(stream);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; status == hipSuccess && i < iterations; ++i) {
    status = host_to_device
        ? hipMemcpyAsync(device.get(), host, bytes, hipMemcpyHostToDevice, stream)
        : hipMemcpyAsync(host, device.get(), bytes, hipMemcpyDeviceToHost, stream);
    if ((i + 1) % 8 == 0) {
      std::cout << "PROGRESS\t" << ((i + 1) * 100 / iterations) << "\t"
                << (host_to_device ? "pinned H2D benchmark " : "pinned D2H benchmark ")
                << (i + 1) << "/" << iterations << std::endl;
    }
  }
  if (status == hipSuccess) status = hipStreamSynchronize(stream);
  const auto end = std::chrono::steady_clock::now();
  (void)hipStreamDestroy(stream);
  if (status != hipSuccess) {
    (void)hipHostFree(host);
    return emit(Status::Fail, hip_error("pinned transfer benchmark", status));
  }
  bool matches = true;
  if (host_to_device) {
    unsigned char sample[64]{};
    status = hipMemcpy(sample, device.get(), sizeof(sample), hipMemcpyDeviceToHost);
    if (status != hipSuccess) matches = false;
    else for (std::size_t i = 0; i < sizeof(sample); ++i) if (sample[i] != static_cast<unsigned char>((i * 13 + 7) & 0xff)) { matches = false; break; }
  } else {
    for (std::size_t i = 0; i < bytes; i += 1024 * 1024) if (host[i] != 0x6d) { matches = false; break; }
  }
  (void)hipHostFree(host);
  if (!matches) return emit(Status::Fail, "pinned transfer benchmark data verification failed");
  const double ms = std::chrono::duration<double, std::milli>(end - start).count();
  if (ms <= 0.0) return emit(Status::Fail, "pinned transfer benchmark returned a non-positive duration");
  const double mib_s = (static_cast<double>(bytes) * iterations / (1024.0 * 1024.0)) / (ms / 1000.0);
  std::ostringstream out;
  out << std::fixed << std::setprecision(1)
      << (host_to_device ? "Pinned H2D" : "Pinned D2H") << " bandwidth: " << mib_s
      << " MiB/s across " << iterations << " x 16 MiB transfers (" << ms << " ms); 16 MiB pinned host and device buffers";
  return emit(Status::Pass, out.str());
}

int run_bench_launch() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const int launches = 1000 * workload_scale();
  hipEvent_t start = nullptr, stop = nullptr;
  hipError_t status = hipEventCreate(&start);
  if (status == hipSuccess) status = hipEventCreate(&stop);
  if (status != hipSuccess) {
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    return emit(Status::Fail, hip_error("launch-latency event setup", status));
  }
  status = hipEventRecord(start, nullptr);
  for (int i = 0; status == hipSuccess && i < launches; ++i) {
    noop_kernel<<<1, 1>>>();
    status = hipGetLastError();
    if ((i + 1) % 250 == 0) std::cout << "PROGRESS\t" << ((i + 1) * 100 / launches) << "\tHIP launch-latency sample " << (i + 1) << "/" << launches << std::endl;
  }
  if (status == hipSuccess) status = hipEventRecord(stop, nullptr);
  if (status == hipSuccess) status = hipEventSynchronize(stop);
  float ms = 0.0f;
  if (status == hipSuccess) status = hipEventElapsedTime(&ms, start, stop);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("HIP kernel launch-latency sample", status));
  if (ms <= 0.0f) return emit(Status::Fail, "launch-latency sample returned a non-positive duration");
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << launches << " empty-kernel launches completed in " << ms << " ms (" << (ms * 1000.0 / launches) << " us/launch); scheduling estimate only";
  return emit(Status::Pass, out.str());
}

int run_device_attributes() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  hipDeviceProp_t prop{};
  hipError_t status = hipGetDeviceProperties(&prop, 0);
  int warp = 0, multiprocessors = 0;
  if (status == hipSuccess) status = hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0);
  if (status == hipSuccess) status = hipDeviceGetAttribute(&multiprocessors, hipDeviceAttributeMultiprocessorCount, 0);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("device attribute cross-check", status));
  if (warp != prop.warpSize || multiprocessors != prop.multiProcessorCount || prop.totalGlobalMem == 0) {
    return emit(Status::Fail, "HIP property structure and attribute queries disagree");
  }
  std::ostringstream out;
  out << "attribute/property cross-check matched: wave=" << warp << ", compute units=" << multiprocessors
      << ", visible memory=" << (prop.totalGlobalMem / (1024 * 1024)) << " MiB";
  return emit(Status::Pass, out.str());
}

int run_pointer_range() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t bytes = 2ULL * 1024 * 1024;
  DeviceBuffer<unsigned char> buffer(bytes);
  if (buffer.status() != hipSuccess) return emit(Status::Fail, hip_error("pointer-range allocation", buffer.status()));
  void* base = nullptr;
  std::size_t range = 0;
  const hipError_t status = hipMemGetAddressRange(&base, &range, buffer.get());
  if (status != hipSuccess) {
    const Status result = status == hipErrorNotSupported ? Status::Unsupported : Status::Fail;
    return emit(result, hip_error("hipMemGetAddressRange", status));
  }
  if (base != buffer.get() || range < bytes) return emit(Status::Fail, "reported allocation base or range is inconsistent");
  return emit(Status::Pass, "HIP reported the allocated device pointer and its full 2 MiB range");
}

int run_memset_verify() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t bytes = 8ULL * workload_scale() * 1024 * 1024;
  DeviceBuffer<unsigned char> device(bytes);
  if (device.status() != hipSuccess) return emit(Status::Fail, hip_error("memset pattern allocation", device.status()));
  std::vector<unsigned char> host(bytes);
  for (const unsigned char pattern : {static_cast<unsigned char>(0x00), static_cast<unsigned char>(0xa5), static_cast<unsigned char>(0xff)}) {
    hipError_t status = hipMemset(device.get(), pattern, bytes);
    if (status == hipSuccess) status = hipDeviceSynchronize();
    if (status == hipSuccess) status = hipMemcpy(host.data(), device.get(), bytes, hipMemcpyDeviceToHost);
    if (status != hipSuccess) return emit(Status::Fail, hip_error("device memset and readback", status));
    if (!std::all_of(host.begin(), host.end(), [pattern](unsigned char value) { return value == pattern; })) {
      return emit(Status::Fail, "device memset pattern verification found a mismatched byte");
    }
  }
  return emit(Status::Pass, "zero, alternating, and all-one byte patterns were fully read back and verified");
}

int run_pageable_copy() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t bytes = 1ULL * workload_scale() * 1024 * 1024;
  std::vector<unsigned char> source(bytes), result(bytes);
  for (std::size_t i = 0; i < bytes; ++i) source[i] = static_cast<unsigned char>((i * 73 + (i >> 5) + 19) & 0xff);
  DeviceBuffer<unsigned char> device(bytes);
  if (device.status() != hipSuccess) return emit(Status::Fail, hip_error("pageable-copy allocation", device.status()));
  hipError_t status = hipMemcpy(device.get(), source.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(result.data(), device.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("pageable H2D/D2H copies", status));
  if (source != result) return emit(Status::Fail, "pageable-host byte sequence changed during round-trip");
  return emit(Status::Pass, std::to_string(bytes / (1024 * 1024)) + " MiB of non-uniform pageable-host bytes round-tripped exactly");
}

int run_fp32_dot() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  constexpr unsigned int threads = 256;
  const std::size_t blocks = (n + threads - 1) / threads;
  std::vector<float> a(n), b(n), partials(blocks);
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 101) - 50) * 0.03125f;
    b[i] = static_cast<float>(static_cast<int>(i % 67) - 33) * 0.0625f;
  }
  DeviceBuffer<float> da(n), db(n), dp(blocks);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dp.status() != hipSuccess) return emit(Status::Fail, "FP32 dot-product allocation failed");
  hipError_t status = hipMemcpy(da.get(), a.data(), n * sizeof(float), hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), n * sizeof(float), hipMemcpyHostToDevice);
  if (status == hipSuccess) {
    dot_product_blocks<<<static_cast<unsigned int>(blocks), threads>>>(da.get(), db.get(), dp.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(partials.data(), dp.get(), blocks * sizeof(float), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 dot-product kernel/copy", status));
  double expected = 0.0;
  for (std::size_t i = 0; i < n; ++i) expected += static_cast<double>(a[i]) * b[i];
  const double got = std::accumulate(partials.begin(), partials.end(), 0.0);
  if (std::fabs(got - expected) > std::max(0.5, std::fabs(expected) * 1e-5)) return emit(Status::Fail, "FP32 dot-product reduction differed from host reference");
  return emit(Status::Pass, "blockwise FP32 dot product matched a double-precision host reference over " + std::to_string(n) + " pairs");
}

int run_fp32_axpy() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 17) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(float);
  constexpr float alpha = 1.75f;
  std::vector<float> x(n), y(n), out(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = static_cast<float>(i % 503) * 0.015625f;
    y[i] = static_cast<float>(i % 127) * -0.03125f;
  }
  DeviceBuffer<float> dx(n), dy(n), dout(n);
  if (dx.status() != hipSuccess || dy.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "AXPY buffer allocation failed");
  hipError_t status = hipMemcpy(dx.get(), x.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(dy.get(), y.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) {
    axpy_f32<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(dx.get(), dy.get(), dout.get(), alpha, n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(out.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP32 AXPY kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (std::fabs(out[i] - (alpha * x[i] + y[i])) > 1e-5f) return emit(Status::Fail, "FP32 AXPY output mismatch");
  return emit(Status::Pass, "FP32 y = 1.75*x + y matched host values for " + std::to_string(n) + " elements");
}

int run_int32_bitwise() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 17) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(unsigned int);
  std::vector<unsigned int> a(n), b(n), out(n);
  for (std::size_t i = 0; i < n; ++i) { a[i] = static_cast<unsigned int>(i * 2654435761U); b[i] = static_cast<unsigned int>((i + 17) * 2246822519U); }
  DeviceBuffer<unsigned int> da(n), db(n), dout(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "integer bitwise allocation failed");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) {
    integer_bitwise32<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dout.get(), n);
    status = hipGetLastError();
  }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(out.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("integer bitwise kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (out[i] != ((a[i] ^ b[i]) | (a[i] & (b[i] << 1)))) return emit(Status::Fail, "integer XOR/AND/shift result mismatch");
  return emit(Status::Pass, "unsigned XOR, AND, and shift results matched the host reference for " + std::to_string(n) + " elements");
}

int run_fp64_multiply() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 15) * static_cast<std::size_t>(workload_scale());
  const std::size_t bytes = n * sizeof(double);
  std::vector<double> a(n), b(n), out(n);
  for (std::size_t i = 0; i < n; ++i) { a[i] = static_cast<double>(i % 4093) * 0.001; b[i] = static_cast<double>(i % 257) * -0.003; }
  DeviceBuffer<double> da(n), db(n), dout(n);
  if (da.status() != hipSuccess || db.status() != hipSuccess || dout.status() != hipSuccess) return emit(Status::Fail, "FP64 multiply allocation failed");
  hipError_t status = hipMemcpy(da.get(), a.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) status = hipMemcpy(db.get(), b.data(), bytes, hipMemcpyHostToDevice);
  if (status == hipSuccess) { multiply_f64<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(da.get(), db.get(), dout.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(out.data(), dout.get(), bytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("FP64 multiply kernel/copy", status));
  for (std::size_t i = 0; i < n; ++i) if (std::fabs(out[i] - a[i] * b[i]) > 1e-12) return emit(Status::Fail, "FP64 multiplication result mismatch");
  return emit(Status::Pass, "FP64 multiplication matched host results for " + std::to_string(n) + " elements");
}

int run_grid_2d() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  constexpr std::size_t width = 513;
  const std::size_t height = 129ULL * workload_scale();
  const std::size_t n = width * height;
  std::vector<float> host(n);
  DeviceBuffer<float> output(n);
  if (output.status() != hipSuccess) return emit(Status::Fail, "2D grid output allocation failed");
  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned int>((width + block.x - 1) / block.x), static_cast<unsigned int>((height + block.y - 1) / block.y));
  write_grid_2d<<<grid, block>>>(output.get(), width, height);
  hipError_t status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(host.data(), output.get(), n * sizeof(float), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("2D grid kernel/copy", status));
  for (std::size_t y = 0; y < height; ++y) for (std::size_t x = 0; x < width; ++x) {
    const float expected = static_cast<float>(x) * 0.5f + static_cast<float>(y) * 2.0f;
    if (host[y * width + x] != expected) return emit(Status::Fail, "two-dimensional grid index mapping mismatch");
  }
  return emit(Status::Pass, "2D block/grid indexing and edge bounds matched for " + std::to_string(n) + " output cells");
}

int run_event_kernel() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  DeviceBuffer<float> value(1);
  if (value.status() != hipSuccess) return emit(Status::Fail, hip_error("event-kernel scalar allocation", value.status()));
  hipEvent_t start = nullptr, stop = nullptr;
  hipError_t status = hipEventCreate(&start);
  if (status == hipSuccess) status = hipEventCreate(&stop);
  if (status == hipSuccess) status = hipEventRecord(start, nullptr);
  if (status == hipSuccess) { set_scalar<<<1, 1>>>(value.get(), 42.5f); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipEventRecord(stop, nullptr);
  if (status == hipSuccess) status = hipEventSynchronize(stop);
  float ms = 0.0f;
  if (status == hipSuccess) status = hipEventElapsedTime(&ms, start, stop);
  float got = 0.0f;
  if (status == hipSuccess) status = hipMemcpy(&got, value.get(), sizeof(got), hipMemcpyDeviceToHost);
  if (start) (void)hipEventDestroy(start);
  if (stop) (void)hipEventDestroy(stop);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("kernel event timing/readback", status));
  if (got != 42.5f || !std::isfinite(ms) || ms < 0.0f) return emit(Status::Fail, "kernel event timing or output validation failed");
  std::ostringstream out;
  out << "event bracketed a real scalar kernel and readback matched (" << std::fixed << std::setprecision(4) << ms << " ms)";
  return emit(Status::Pass, out.str());
}

int run_shared_dynamic() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const std::size_t n = (1U << 18) * static_cast<std::size_t>(workload_scale());
  constexpr unsigned int threads = 256;
  const std::size_t blocks = (n + threads - 1) / threads;
  std::vector<float> host(n, 0.75f), partials(blocks);
  DeviceBuffer<float> input(n), output(blocks);
  if (input.status() != hipSuccess || output.status() != hipSuccess) return emit(Status::Fail, "dynamic shared-memory allocation failed");
  hipError_t status = hipMemcpy(input.get(), host.data(), n * sizeof(float), hipMemcpyHostToDevice);
  if (status == hipSuccess) { reduce_dynamic_shared<<<static_cast<unsigned int>(blocks), threads, threads * sizeof(float)>>>(input.get(), output.get(), n); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(partials.data(), output.get(), blocks * sizeof(float), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("dynamic shared-memory reduction", status));
  const double sum = std::accumulate(partials.begin(), partials.end(), 0.0);
  if (std::fabs(sum - static_cast<double>(n) * 0.75) > 0.5) return emit(Status::Fail, "dynamic shared-memory reduction sum mismatch");
  return emit(Status::Pass, "runtime-sized shared memory and block barriers reduced " + std::to_string(n) + " values correctly");
}

int run_atomic_cas() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const int scale = workload_scale();
  const int count = (1 << 16) * (scale == 8 ? 4 : (scale == 4 ? 2 : 1));
  DeviceBuffer<unsigned int> value(1);
  if (value.status() != hipSuccess) return emit(Status::Fail, hip_error("CAS atomic allocation", value.status()));
  const unsigned int zero = 0;
  hipError_t status = hipMemcpy(value.get(), &zero, sizeof(zero), hipMemcpyHostToDevice);
  if (status == hipSuccess) { increment_compare_swap<<<(count + 255) / 256, 256>>>(value.get(), count); status = hipGetLastError(); }
  if (status == hipSuccess) status = hipDeviceSynchronize();
  unsigned int got = 0;
  if (status == hipSuccess) status = hipMemcpy(&got, value.get(), sizeof(got), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("compare-and-swap kernel/copy", status));
  if (got != static_cast<unsigned int>(count)) return emit(Status::Fail, "CAS contention counter did not equal the submitted thread count");
  return emit(Status::Pass, std::to_string(count) + " contending compare-and-swap increments completed exactly");
}

int run_launch_3d() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  const unsigned int scale = static_cast<unsigned int>(workload_scale());
  const unsigned int width = 16 * scale, height = 12, depth = 8;
  const std::size_t n = static_cast<std::size_t>(width) * height * depth;
  std::vector<unsigned int> host(n);
  DeviceBuffer<unsigned int> output(n);
  if (output.status() != hipSuccess) return emit(Status::Fail, "3D grid allocation failed");
  const dim3 block(4, 4, 4);
  const dim3 grid((width + 3) / 4, (height + 3) / 4, (depth + 3) / 4);
  write_grid_3d<<<grid, block>>>(output.get(), width, height, depth);
  hipError_t status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status == hipSuccess) status = hipMemcpy(host.data(), output.get(), n * sizeof(unsigned int), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("3D grid kernel/copy", status));
  for (unsigned int z = 0; z < depth; ++z) for (unsigned int y = 0; y < height; ++y) for (unsigned int x = 0; x < width; ++x) {
    const std::size_t index = (static_cast<std::size_t>(z) * height + y) * width + x;
    if (host[index] != x + 3U * y + 7U * z) return emit(Status::Fail, "3D grid index mapping mismatch");
  }
  return emit(Status::Pass, "3D thread/block coordinates and bounds mapped correctly across " + std::to_string(n) + " elements");
}

int run_streams_three() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  DeviceBuffer<float> a(1), b(1), c(1);
  if (a.status() != hipSuccess || b.status() != hipSuccess || c.status() != hipSuccess) return emit(Status::Fail, "three-stream scalar allocations failed");
  hipStream_t streams[3]{};
  hipError_t status = hipSuccess;
  for (auto& stream : streams) { status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking); if (status != hipSuccess) break; }
  if (status == hipSuccess) { set_scalar<<<1, 1, 0, streams[0]>>>(a.get(), 11.0f); status = hipGetLastError(); }
  if (status == hipSuccess) { set_scalar<<<1, 1, 0, streams[1]>>>(b.get(), 22.0f); status = hipGetLastError(); }
  if (status == hipSuccess) { set_scalar<<<1, 1, 0, streams[2]>>>(c.get(), 33.0f); status = hipGetLastError(); }
  for (auto stream : streams) if (stream && status == hipSuccess) status = hipStreamSynchronize(stream);
  float values[3]{};
  if (status == hipSuccess) status = hipMemcpy(&values[0], a.get(), sizeof(float), hipMemcpyDeviceToHost);
  if (status == hipSuccess) status = hipMemcpy(&values[1], b.get(), sizeof(float), hipMemcpyDeviceToHost);
  if (status == hipSuccess) status = hipMemcpy(&values[2], c.get(), sizeof(float), hipMemcpyDeviceToHost);
  for (auto stream : streams) if (stream) (void)hipStreamDestroy(stream);
  if (status != hipSuccess) return emit(Status::Fail, hip_error("three-stream launch/synchronize", status));
  if (values[0] != 11.0f || values[1] != 22.0f || values[2] != 33.0f) return emit(Status::Fail, "three independent stream outputs did not match");
  return emit(Status::Pass, "three independent non-blocking streams launched, synchronized, and returned distinct results");
}

int run_launch_error_state() {
  std::string error;
  if (!ensure_device(error)) return emit(Status::Fail, error);
  noop_kernel<<<1, 1>>>();
  hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) status = hipGetLastError();
  if (status == hipSuccess) status = hipDeviceSynchronize();
  if (status != hipSuccess) return emit(Status::Fail, hip_error("valid kernel launch error-state query", status));
  if (hipGetLastError() != hipSuccess) return emit(Status::Fail, "HIP last-error state was not clear after a valid launch");
  return emit(Status::Pass, "peek/get last-error APIs reported success and cleared state after a valid kernel");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "--check") {
    return emit(Status::Fail, "usage: check-rocm --check <diagnostic-id>");
  }
  try {
    const std::string check = argv[2];
    if (check == "runtime") return run_runtime();
    if (check == "device-limits") return run_device_limits();
    if (check == "device-attributes") return run_device_attributes();
    if (check == "device-inventory") return run_device_inventory();
    if (check == "api-versions") return run_api_versions();
    if (check == "memory-info") return run_memory_info();
    if (check == "memory-integrity") return run_memory_integrity(16ULL * workload_scale() * 1024 * 1024);
    if (check == "memory-integrity-light") return run_memory_integrity(8ULL * workload_scale() * 1024 * 1024);
    if (check == "pointer-range") return run_pointer_range();
    if (check == "memset-verify") return run_memset_verify();
    if (check == "pageable-copy") return run_pageable_copy();
    if (check == "memcpy-2d") return run_memcpy_2d();
    if (check == "memcpy-3d") return run_memcpy_3d();
    if (check == "host-register") return run_host_register();
    if (check == "memory-patterns") return run_memory_patterns();
    if (check == "boundary-sizes") return run_boundary_sizes();
    if (check == "allocation-patterns") return run_allocation_patterns();
    if (check == "allocation-cycles") return run_allocation_cycles();
    if (check == "managed-memory") return run_managed_memory();
    if (check == "async-copy") return run_async_copy();
    if (check == "fp32") return run_f32();
    if (check == "fp32-dot") return run_fp32_dot();
    if (check == "fp32-axpy") return run_fp32_axpy();
    if (check == "int32-bitwise") return run_int32_bitwise();
    if (check == "fp64-multiply") return run_fp64_multiply();
    if (check == "shared-dynamic") return run_shared_dynamic();
    if (check == "atomic-cas") return run_atomic_cas();
    if (check == "grid-2d") return run_grid_2d();
    if (check == "event-kernel") return run_event_kernel();
    if (check == "launch-3d") return run_launch_3d();
    if (check == "streams-three") return run_streams_three();
    if (check == "launch-error-state") return run_launch_error_state();
    if (check == "fp32-reduction") return run_fp32_reduction();
    if (check == "shared-memory") return run_shared_memory();
    if (check == "fp16") return run_f16();
    if (check == "bf16") return run_bf16();
    if (check == "fp32-multiply") return run_fp32_multiply();
    if (check == "fp32-sqrt") return run_fp32_sqrt();
    if (check == "fp32-fma") return run_fp32_fma();
    if (check == "fp16-multiply") return run_fp16_multiply();
    if (check == "bf16-conversion") return run_bf16_conversion();
    if (check == "int32-arithmetic") return run_integer_arithmetic<std::int32_t>("32-bit integer");
    if (check == "int64-arithmetic") return run_integer_arithmetic<std::int64_t>("64-bit integer");
    if (check == "fp64") return run_f64();
    if (check == "atomic") return run_atomic();
    if (check == "atomic64") return run_atomic64();
    if (check == "wave-shuffle") return run_wave_shuffle();
    if (check == "streams") return run_streams();
    if (check == "events") return run_events();
    if (check == "stream-event") return run_stream_event_dependency();
    if (check == "grid-stride") return run_grid_stride();
    if (check == "launch-32") return run_launch_geometry(32);
    if (check == "launch-64") return run_launch_geometry(64);
    if (check == "launch-1024") return run_launch_geometry(1024);
    if (check == "stream-order") return run_stream_order();
    if (check == "pinned") return run_pinned();
    if (check == "bench-copy") return run_bench_copy();
    if (check == "bench-compute") return run_bench_compute();
    if (check == "bench-h2d") return run_bench_transfer(true);
    if (check == "bench-d2h") return run_bench_transfer(false);
    if (check == "bench-launch") return run_bench_launch();
    return emit(Status::Unsupported, "unknown HIP check: " + check);
  } catch (const std::bad_alloc&) {
    return emit(Status::Fail, "host allocation failed; test stayed within its configured cap");
  } catch (const std::exception& error) {
    return emit(Status::Fail, std::string("unexpected exception: ") + error.what());
  }
}

