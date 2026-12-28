#include "kernels.cuh"
#include "reference.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string kernel;
    int m = 1;
    int n = 4096;
    int k = 4096;
    std::string dtype = "fp32";
    int warmup = 10;
    int iters = 50;
    int repeat = 5;
    bool check = false;
    bool fused = false;
    std::string results = "results/benchmark.csv";
};

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double mean_abs = 0.0;
    bool passed = false;
};

struct TimingStats {
    double mean_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double tflops = 0.0;
    double bandwidth_gbps = 0.0;
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--kernel") options.kernel = value();
        else if (arg == "--m") options.m = std::stoi(value());
        else if (arg == "--n") options.n = std::stoi(value());
        else if (arg == "--k") options.k = std::stoi(value());
        else if (arg == "--dtype") options.dtype = value();
        else if (arg == "--warmup") options.warmup = std::stoi(value());
        else if (arg == "--iters") options.iters = std::stoi(value());
        else if (arg == "--repeat") options.repeat = std::stoi(value());
        else if (arg == "--check") options.check = true;
        else if (arg == "--fused") options.fused = true;
        else if (arg == "--results") options.results = value();
        else if (arg == "--help") {
            std::cout
                << "Usage: cuda_llm_gemm --kernel NAME --m M --n N --k K "
                   "--dtype fp32|bf16 [--warmup N] [--iters N] [--repeat N] "
                   "[--check] [--fused] [--results PATH]\n"
                << "Kernels: gemm_naive_fp32 gemm_coalesced_fp32 "
                   "gemm_shared_fp32 gemm_register_fp32 "
                   "gemm_vectorized_fp32 gemm_cp_async_fp32 "
                   "gemm_fp32_cpasync_f0_64x64x16 "
                   "gemm_fp32_cpasync_f1_64x128x16 "
                   "gemm_fp32_cpasync_f2_128x64x16 "
                   "gemm_fp32_cpasync_f3_128x128x16 "
                   "gemm_fp32_cpasync_f4_128x128x8 "
                   "gemm_fp32_cpasync_f5_128x128x32 "
                   "gemm_bf16_tensorcore "
                   "gemm_bf16_tensorcore_fused_bias_silu "
                   "bias_silu_separate cublas\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.kernel.empty()) throw std::runtime_error("--kernel is required");
    if (options.dtype != "fp32" && options.dtype != "bf16") {
        throw std::runtime_error("--dtype must be fp32 or bf16");
    }
    if (options.m <= 0 || options.n <= 0 || options.k <= 0) {
        throw std::runtime_error("M, N, K must be positive");
    }
    return options;
}

GemmKernel parse_kernel(const std::string& name, bool fused) {
    if (name == "gemm_naive_fp32") return GemmKernel::NaiveFp32;
    if (name == "gemm_coalesced_fp32") return GemmKernel::CoalescedFp32;
    if (name == "gemm_shared_fp32") return GemmKernel::SharedFp32;
    if (name == "gemm_register_fp32") return GemmKernel::RegisterFp32;
    if (name == "gemm_vectorized_fp32") return GemmKernel::VectorizedFp32;
    if (name == "gemm_cp_async_fp32") return GemmKernel::CpAsyncFp32;
    if (name == "gemm_fp32_cpasync_f0_64x64x16") return GemmKernel::Fp32SweepF0;
    if (name == "gemm_fp32_cpasync_f1_64x128x16") return GemmKernel::Fp32SweepF1;
    if (name == "gemm_fp32_cpasync_f2_128x64x16") return GemmKernel::Fp32SweepF2;
    if (name == "gemm_fp32_cpasync_f3_128x128x16") return GemmKernel::Fp32SweepF3;
    if (name == "gemm_fp32_cpasync_f4_128x128x8") return GemmKernel::Fp32SweepF4;
    if (name == "gemm_fp32_cpasync_f5_128x128x32") return GemmKernel::Fp32SweepF5;
    if (name == "gemm_bf16_tensorcore") {
        return fused ? GemmKernel::Bf16TensorCoreFusedBiasSilu
                     : GemmKernel::Bf16TensorCore;
    }
    if (name == "gemm_bf16_tensorcore_fused_bias_silu") {
        return GemmKernel::Bf16TensorCoreFusedBiasSilu;
    }
    if (name == "bias_silu_separate" ||
        name == "gemm_bf16_tensorcore_bias_silu_separate") {
        return GemmKernel::BiasSiluSeparate;
    }
    throw std::runtime_error("unknown kernel: " + name);
}

bool is_fp32_kernel(GemmKernel kernel) {
    return kernel <= GemmKernel::Fp32SweepF5;
}

template <typename T>
std::vector<T> random_matrix(std::size_t count, unsigned seed,
                             float scale = 0.125f) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-scale, scale);
    std::vector<T> result(count);
    for (auto& value : result) value = static_cast<T>(distribution(generator));
    return result;
}

template <>
std::vector<__nv_bfloat16> random_matrix<__nv_bfloat16>(
    std::size_t count, unsigned seed, float scale) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-scale, scale);
    std::vector<__nv_bfloat16> result(count);
    for (auto& value : result) {
        value = __float2bfloat16(distribution(generator));
    }
    return result;
}

std::vector<float> reference_cpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int m, int n, int k) {
    std::vector<float> c(static_cast<std::size_t>(m) * n, 0.0f);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                sum = std::fma(a[static_cast<std::size_t>(row) * k + kk],
                               b[static_cast<std::size_t>(kk) * n + col],
                               sum);
            }
            c[static_cast<std::size_t>(row) * n + col] = sum;
        }
    }
    return c;
}

ErrorStats compare(const std::vector<float>& actual,
                   const std::vector<float>& expected,
                   double abs_tol, double rel_tol) {
    ErrorStats stats;
    double sum_abs = 0.0;
    bool within_tolerance = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double abs_error = std::abs(
            static_cast<double>(actual[i]) - expected[i]);
        const double rel_error = abs_error /
            std::max(std::abs(static_cast<double>(expected[i])), 1e-4);
        stats.max_abs = std::max(stats.max_abs, abs_error);
        stats.max_rel = std::max(stats.max_rel, rel_error);
        sum_abs += abs_error;
        if (abs_error > abs_tol +
                rel_tol * std::abs(static_cast<double>(expected[i]))) {
            within_tolerance = false;
        }
    }
    stats.mean_abs = sum_abs / std::max<std::size_t>(actual.size(), 1);
    stats.passed = within_tolerance;
    return stats;
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const double position = (values.size() - 1) * fraction;
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) return values[lower];
    return values[lower] * (upper - position) +
           values[upper] * (position - lower);
}

TimingStats summarize_timing(const std::vector<double>& samples,
                             int m, int n, int k, int element_size) {
    TimingStats stats;
    double sum = 0.0;
    for (double value : samples) sum += value;
    stats.mean_ms = sum / samples.size();
    stats.p50_ms = percentile(samples, 0.50);
    stats.p95_ms = percentile(samples, 0.95);
    stats.min_ms = *std::min_element(samples.begin(), samples.end());
    stats.max_ms = *std::max_element(samples.begin(), samples.end());
    const double operations = 2.0 * m * n * k;
    stats.tflops = operations / (stats.mean_ms * 1e-3) / 1e12;
    const double logical_bytes =
        static_cast<double>(m) * k * element_size +
        static_cast<double>(k) * n * element_size +
        static_cast<double>(m) * n * sizeof(float);
    stats.bandwidth_gbps = logical_bytes / (stats.mean_ms * 1e-3) / 1e9;
    return stats;
}

std::array<std::string, 4> sample_gpu_status() {
    const char* command =
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem "
        "--format=csv,noheader,nounits 2>/dev/null";
    FILE* pipe = popen(command, "r");
    if (pipe == nullptr) return {"NA", "NA", "NA", "NA"};
    char buffer[256] = {};
    if (fgets(buffer, sizeof(buffer), pipe) == nullptr) {
        pclose(pipe);
        return {"NA", "NA", "NA", "NA"};
    }
    pclose(pipe);
    std::array<std::string, 4> values;
    std::stringstream stream(buffer);
    std::string item;
    int index = 0;
    while (std::getline(stream, item, ',') && index < 4) {
        item.erase(0, item.find_first_not_of(" \t"));
        item.erase(item.find_last_not_of(" \t") + 1);
        values[index++] = item;
    }
    while (index < 4) values[index++] = "NA";
    return values;
}

void append_csv(const Options& options, const std::string& kernel_name,
                const TimingStats& timing, const ErrorStats& error) {
    std::filesystem::path path(options.results);
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const bool write_header = !std::filesystem::exists(path) ||
                              std::filesystem::file_size(path) == 0;
    std::ofstream output(path, std::ios::app);
    if (write_header) {
        output << "kernel,m,n,k,dtype,fused,warmup,iters,repeat,"
                  "mean_ms,p50_ms,p95_ms,min_ms,max_ms,tflops,"
                  "effective_bandwidth_gbps,max_abs_error,max_rel_error,"
                  "mean_abs_error,check_passed,temperature_c,power_w,"
                  "sm_clock_mhz,mem_clock_mhz\n";
    }
    const auto gpu = sample_gpu_status();
    output << kernel_name << ',' << options.m << ',' << options.n << ','
           << options.k << ',' << options.dtype << ',' << options.fused << ','
           << options.warmup << ',' << options.iters << ',' << options.repeat
           << ',' << std::setprecision(10) << timing.mean_ms << ','
           << timing.p50_ms << ',' << timing.p95_ms << ','
           << timing.min_ms << ',' << timing.max_ms << ','
           << timing.tflops << ',' << timing.bandwidth_gbps << ','
           << error.max_abs << ',' << error.max_rel << ','
           << error.mean_abs << ',' << error.passed << ','
           << gpu[0] << ',' << gpu[1] << ',' << gpu[2] << ',' << gpu[3]
           << '\n';
}

template <typename Launch>
std::vector<double> time_launch(const Options& options, Launch launch) {
    for (int i = 0; i < options.warmup; ++i) launch();
    check_cuda(cudaDeviceSynchronize(), "warmup synchronize");
    std::vector<double> samples;
    samples.reserve(options.repeat);
    cudaEvent_t start;
    cudaEvent_t stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    for (int repeat = 0; repeat < options.repeat; ++repeat) {
        check_cuda(cudaDeviceSynchronize(), "pre-measure synchronize");
        check_cuda(cudaEventRecord(start), "cudaEventRecord start");
        for (int iteration = 0; iteration < options.iters; ++iteration) {
            launch();
        }
        check_cuda(cudaEventRecord(stop), "cudaEventRecord stop");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float elapsed = 0.0f;
        check_cuda(cudaEventElapsedTime(&elapsed, start, stop),
                   "cudaEventElapsedTime");
        samples.push_back(elapsed / options.iters);
    }
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    return samples;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
        const Options options = parse_args(argc, argv);
        const bool use_cublas = options.kernel == "cublas";
        const GemmKernel kernel = use_cublas
            ? GemmKernel::NaiveFp32
            : parse_kernel(options.kernel, options.fused);
        if (options.dtype == "fp32" && !use_cublas && !is_fp32_kernel(kernel)) {
            throw std::runtime_error("selected kernel requires --dtype bf16");
        }
        if (options.dtype == "bf16" && !use_cublas && is_fp32_kernel(kernel)) {
            throw std::runtime_error("selected FP32 kernel requires --dtype fp32");
        }

        const std::size_t a_count =
            static_cast<std::size_t>(options.m) * options.k;
        const std::size_t b_count =
            static_cast<std::size_t>(options.k) * options.n;
        const std::size_t c_count =
            static_cast<std::size_t>(options.m) * options.n;
        std::vector<float> bias(options.n);
        std::mt19937 bias_generator(20261115 + options.n);
        std::uniform_real_distribution<float> bias_dist(-0.125f, 0.125f);
        for (float& value : bias) value = bias_dist(bias_generator);

        std::vector<float> host_c(c_count);
        std::vector<float> host_expected(c_count);
        float* device_c = nullptr;
        check_cuda(cudaMalloc(&device_c, c_count * sizeof(float)), "cudaMalloc C");
        float* device_bias = nullptr;
        check_cuda(cudaMalloc(&device_bias, options.n * sizeof(float)),
                   "cudaMalloc bias");
        check_cuda(cudaMemcpy(device_bias, bias.data(),
                              options.n * sizeof(float), cudaMemcpyHostToDevice),
                   "copy bias");

        const bool use_cpu_reference =
            static_cast<std::uint64_t>(options.m) * options.n * options.k <=
            5000000ULL;
        float* device_ref = nullptr;
        if (!use_cpu_reference) {
            check_cuda(cudaMalloc(&device_ref, c_count * sizeof(float)),
                       "cudaMalloc reference");
        }

        std::vector<float> host_a_fp32;
        std::vector<float> host_b_fp32;
        std::vector<__nv_bfloat16> host_a_bf16;
        std::vector<__nv_bfloat16> host_b_bf16;
        void* device_a = nullptr;
        void* device_b = nullptr;

        if (options.dtype == "fp32") {
            host_a_fp32 = random_matrix<float>(a_count, 1001);
            host_b_fp32 = random_matrix<float>(b_count, 2002);
            check_cuda(cudaMalloc(&device_a, a_count * sizeof(float)), "malloc A");
            check_cuda(cudaMalloc(&device_b, b_count * sizeof(float)), "malloc B");
            check_cuda(cudaMemcpy(device_a, host_a_fp32.data(),
                                  a_count * sizeof(float), cudaMemcpyHostToDevice),
                       "copy A");
            check_cuda(cudaMemcpy(device_b, host_b_fp32.data(),
                                  b_count * sizeof(float), cudaMemcpyHostToDevice),
                       "copy B");
            if (use_cpu_reference) {
                host_expected = reference_cpu(
                    host_a_fp32, host_b_fp32, options.m, options.n, options.k);
            } else {
                cublas_gemm_fp32(
                    static_cast<float*>(device_a),
                    static_cast<float*>(device_b),
                    device_ref, options.m, options.n, options.k);
                check_cuda(cudaMemcpy(host_expected.data(), device_ref,
                                      c_count * sizeof(float),
                                      cudaMemcpyDeviceToHost),
                           "copy reference");
            }
        } else {
            host_a_bf16 = random_matrix<__nv_bfloat16>(a_count, 1001);
            host_b_bf16 = random_matrix<__nv_bfloat16>(b_count, 2002);
            host_a_fp32.resize(a_count);
            host_b_fp32.resize(b_count);
            for (std::size_t i = 0; i < a_count; ++i) {
                host_a_fp32[i] = __bfloat162float(host_a_bf16[i]);
            }
            for (std::size_t i = 0; i < b_count; ++i) {
                host_b_fp32[i] = __bfloat162float(host_b_bf16[i]);
            }
            check_cuda(cudaMalloc(&device_a, a_count * sizeof(__nv_bfloat16)),
                       "malloc A bf16");
            check_cuda(cudaMalloc(&device_b, b_count * sizeof(__nv_bfloat16)),
                       "malloc B bf16");
            check_cuda(cudaMemcpy(device_a, host_a_bf16.data(),
                                  a_count * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice), "copy A bf16");
            check_cuda(cudaMemcpy(device_b, host_b_bf16.data(),
                                  b_count * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice), "copy B bf16");
            if (use_cpu_reference) {
                host_expected = reference_cpu(
                    host_a_fp32, host_b_fp32, options.m, options.n, options.k);
            } else {
                cublas_gemm_bf16(
                    static_cast<__nv_bfloat16*>(device_a),
                    static_cast<__nv_bfloat16*>(device_b),
                    device_ref, options.m, options.n, options.k);
                check_cuda(cudaMemcpy(host_expected.data(), device_ref,
                                      c_count * sizeof(float),
                                      cudaMemcpyDeviceToHost),
                           "copy bf16 reference");
            }
            if (options.fused || kernel == GemmKernel::Bf16TensorCoreFusedBiasSilu ||
                kernel == GemmKernel::BiasSiluSeparate) {
                for (int row = 0; row < options.m; ++row) {
                    for (int col = 0; col < options.n; ++col) {
                        const auto idx = static_cast<std::size_t>(row) * options.n + col;
                        const float x = host_expected[idx] + bias[col];
                        host_expected[idx] = x / (1.0f + std::exp(-x));
                    }
                }
            }
        }

        auto launch_selected = [&]() {
            if (use_cublas) {
                if (options.dtype == "fp32") {
                    cublas_gemm_fp32(static_cast<float*>(device_a),
                                     static_cast<float*>(device_b),
                                     device_c, options.m, options.n, options.k);
                } else {
                    cublas_gemm_bf16(
                        static_cast<__nv_bfloat16*>(device_a),
                        static_cast<__nv_bfloat16*>(device_b),
                        device_c, options.m, options.n, options.k);
                }
                return;
            }
            switch (kernel) {
                case GemmKernel::NaiveFp32:
                    launch_naive_fp32(static_cast<float*>(device_a),
                                      static_cast<float*>(device_b),
                                      device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::CoalescedFp32:
                    launch_coalesced_fp32(static_cast<float*>(device_a),
                                          static_cast<float*>(device_b),
                                          device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::SharedFp32:
                    launch_shared_fp32(static_cast<float*>(device_a),
                                       static_cast<float*>(device_b),
                                       device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::RegisterFp32:
                    launch_register_fp32(static_cast<float*>(device_a),
                                         static_cast<float*>(device_b),
                                         device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::VectorizedFp32:
                    launch_vectorized_fp32(static_cast<float*>(device_a),
                                           static_cast<float*>(device_b),
                                           device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::CpAsyncFp32:
                    launch_cp_async_fp32(static_cast<float*>(device_a),
                                         static_cast<float*>(device_b),
                                         device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF0:
                    launch_cp_async_fp32_f0(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF1:
                    launch_cp_async_fp32_f1(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF2:
                    launch_cp_async_fp32_f2(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF3:
                    launch_cp_async_fp32_f3(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF4:
                    launch_cp_async_fp32_f4(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Fp32SweepF5:
                    launch_cp_async_fp32_f5(
                        static_cast<float*>(device_a),
                        static_cast<float*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Bf16TensorCore:
                    launch_bf16_tensorcore(
                        static_cast<__nv_bfloat16*>(device_a),
                        static_cast<__nv_bfloat16*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::Bf16TensorCoreFusedBiasSilu:
                    launch_bf16_tensorcore_fused_bias_silu(
                        static_cast<__nv_bfloat16*>(device_a),
                        static_cast<__nv_bfloat16*>(device_b),
                        device_bias, device_c,
                        options.m, options.n, options.k, 0);
                    break;
                case GemmKernel::BiasSiluSeparate:
                    launch_bf16_tensorcore(
                        static_cast<__nv_bfloat16*>(device_a),
                        static_cast<__nv_bfloat16*>(device_b),
                        device_c, options.m, options.n, options.k, 0);
                    launch_bias_silu_separate(
                        device_c, device_bias, c_count, options.n, 0);
                    break;
            }
        };

        ErrorStats error;
        if (options.check) {
            check_cuda(cudaMemset(device_c, 0, c_count * sizeof(float)), "clear C");
            launch_selected();
            check_cuda(cudaGetLastError(), "kernel launch");
            check_cuda(cudaDeviceSynchronize(), "correctness synchronize");
            check_cuda(cudaMemcpy(host_c.data(), device_c,
                                  c_count * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copy C");
            const bool bf16 = options.dtype == "bf16";
            error = compare(host_c, host_expected,
                            bf16 ? 0.05 : 1e-3,
                            bf16 ? 0.01 : 1e-4);
            std::cout << std::fixed << std::setprecision(8)
                      << "correctness kernel=" << options.kernel
                      << " m=" << options.m << " n=" << options.n
                      << " k=" << options.k << " max_abs=" << error.max_abs
                      << " max_rel=" << error.max_rel
                      << " mean_abs=" << error.mean_abs
                      << " passed=" << error.passed << '\n';
            std::cout << "sample actual/expected:";
            const std::size_t sample_count = std::min<std::size_t>(host_c.size(), 8);
            for (std::size_t i = 0; i < sample_count; ++i) {
                std::cout << " (" << host_c[i] << "," << host_expected[i] << ")";
            }
            std::cout << '\n';
            if (!error.passed && options.m >= 1 && options.n >= 1) {
                auto partial = [&](int begin, int end) {
                    float sum = 0.0f;
                    for (int kk = begin; kk < end; ++kk) {
                        sum = std::fma(
                            host_a_fp32[static_cast<std::size_t>(kk)],
                            host_b_fp32[static_cast<std::size_t>(kk) * options.n],
                            sum);
                    }
                    return sum;
                };
                std::cout << "debug c00 first16=" << partial(0, std::min(16, options.k))
                          << " last16=" << partial(std::max(0, options.k - 16), options.k)
                          << " full=" << host_expected[0] << '\n';
            }
            if (!error.passed) {
                return 2;
            }
        }

        if (options.warmup >= 0 && options.iters > 0 && options.repeat > 0) {
            const auto samples = time_launch(options, launch_selected);
            const int element_size = options.dtype == "bf16"
                ? sizeof(__nv_bfloat16) : sizeof(float);
            const TimingStats timing = summarize_timing(
                samples, options.m, options.n, options.k, element_size);
            if (!options.check) {
                error.passed = false;
            }
            append_csv(options, options.kernel, timing, error);
            std::cout << std::fixed << std::setprecision(6)
                      << "benchmark kernel=" << options.kernel
                      << " m=" << options.m << " n=" << options.n
                      << " k=" << options.k << " mean_ms=" << timing.mean_ms
                      << " p50_ms=" << timing.p50_ms
                      << " p95_ms=" << timing.p95_ms
                      << " tflops=" << timing.tflops
                      << " bandwidth_gbps=" << timing.bandwidth_gbps << '\n';
        }

        cudaFree(device_bias);
        cudaFree(device_c);
        cudaFree(device_a);
        cudaFree(device_b);
        if (device_ref != nullptr) cudaFree(device_ref);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
