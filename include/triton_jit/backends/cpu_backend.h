// Copyright 2026 FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <dlfcn.h>
#if __has_include(<ffi/ffi.h>)
#include <ffi/ffi.h>
#else
#include <ffi.h>
#endif
#if defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(TRITON_JIT_CPU_OPENMP)
#include <omp.h>
#endif

#include "triton_jit/backend_policy.h"

namespace triton_jit {

// CPU kernels are ordinary shared-library functions. Runtime arguments are
// followed by pid_x/y/z and grid_x/y/z, matching the Triton CPU ABI.
struct CpuBackend {
  using StreamType = void*;
  using ContextType = void*;

  struct KernelHandle {
    void* module = nullptr;
    void* function = nullptr;
  };

  static constexpr unsigned int WARP_SIZE = 1;

  enum class FastPath {
    none,
    three_pointers,
    four_pointers,
    five_pointers,
    six_pointers,
    two_pointers_i32_i32,
    three_pointers_i32_i32,
    four_pointers_i32_f32_i32_i32,
  };

  struct CallLayout {
    ffi_cif cif {};
    std::vector<ffi_type*> argument_types;
    size_t runtime_argument_count = 0;
    FastPath fast_path = FastPath::none;
  };

  struct LaunchOptions {
    std::shared_ptr<CallLayout> layout;
    bool dynamic_schedule = false;
    int dynamic_chunk = 32;
    bool partitioned_schedule = false;
    std::shared_ptr<const std::vector<uint32_t>> core_weights;
  };

  // Dynamic scheduling only pays for grids large enough to amortize its work
  // queue. Keep small and tail kernels on the existing static fast path.
  static constexpr uint64_t DYNAMIC_SCHEDULE_MIN_PROGRAMS = 4096;

  struct ModuleData {
    void* module = nullptr;
    void* function = nullptr;
  };

  static inline std::unordered_map<std::string, ModuleData> module_cache_;
  static inline std::unordered_map<std::string, std::shared_ptr<CallLayout>> layout_cache_;
  static inline std::mutex module_cache_mutex_;
  static inline std::mutex layout_cache_mutex_;

  static LaunchOptions prepare_launch(const std::string& /*dir*/,
                                      const std::string& name,
                                      unsigned int /*shared_mem*/,
                                      const std::string& signature,
                                      size_t num_args) {
    auto make_options = [&name](std::shared_ptr<CallLayout> layout) {
      LaunchOptions options {.layout = std::move(layout)};
      const char* partitioned_kernel =
          std::getenv("TRITON_JIT_CPU_PARTITIONED_KERNEL");
      if (partitioned_kernel != nullptr &&
          (name == partitioned_kernel ||
           std::string_view(partitioned_kernel) == "*")) {
        options.core_weights = configured_core_weights();
        options.partitioned_schedule = !options.core_weights->empty();
      }
      const char* selected_kernel =
          std::getenv("TRITON_JIT_CPU_DYNAMIC_KERNEL");
      if (selected_kernel == nullptr ||
          (name != selected_kernel && std::string_view(selected_kernel) != "*")) {
        return options;
      }

      options.dynamic_schedule = true;
      if (const char* chunk = std::getenv("TRITON_JIT_CPU_DYNAMIC_CHUNK")) {
        char* end = nullptr;
        const long parsed = std::strtol(chunk, &end, 10);
        if (end == chunk || *end != '\0' || parsed <= 0 ||
            parsed > static_cast<long>(INT32_MAX)) {
          throw std::runtime_error(
              "TRITON_JIT_CPU_DYNAMIC_CHUNK must be an integer in [1, INT32_MAX]");
        }
        options.dynamic_chunk = static_cast<int>(parsed);
      }
      return options;
    };

    const std::string key = signature + "#" + std::to_string(num_args);
    std::lock_guard<std::mutex> lock(layout_cache_mutex_);
    auto found = layout_cache_.find(key);
    if (found != layout_cache_.end()) {
      return make_options(found->second);
    }

    auto layout = make_layout(signature, num_args);
    layout_cache_.emplace(key, layout);
    return make_options(std::move(layout));
  }

  static void launch_kernel(StreamType /*stream*/,
                            KernelHandle kernel,
                            unsigned int grid_x,
                            unsigned int grid_y,
                            unsigned int grid_z,
                            unsigned int /*block_x*/,
                            unsigned int /*block_y*/,
                            unsigned int /*block_z*/,
                            void** args,
                            const LaunchOptions& opts) {
    if (!kernel.function || !opts.layout) {
      throw std::runtime_error("CPU kernel or call layout is not initialized");
    }

    CallLayout& layout = *opts.layout;
    auto launch_program = [&](uint32_t x, uint32_t y, uint32_t z) {
          if (layout.fast_path == FastPath::three_pointers) {
            using Kernel =
                void (*)(void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::four_pointers) {
            using Kernel = void (*)(void*,
                                    void*,
                                    void*,
                                    void*,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     *static_cast<void**>(args[3]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::five_pointers) {
            using Kernel = void (*)(void*,
                                    void*,
                                    void*,
                                    void*,
                                    void*,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     *static_cast<void**>(args[3]),
                     *static_cast<void**>(args[4]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::six_pointers) {
            using Kernel = void (*)(void*,
                                    void*,
                                    void*,
                                    void*,
                                    void*,
                                    void*,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     *static_cast<void**>(args[3]),
                     *static_cast<void**>(args[4]),
                     *static_cast<void**>(args[5]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::two_pointers_i32_i32) {
            using Kernel = void (*)(void*,
                                    void*,
                                    int32_t,
                                    int32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<int32_t*>(args[2]),
                     *static_cast<int32_t*>(args[3]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::three_pointers_i32_i32) {
            using Kernel = void (*)(void*,
                                    void*,
                                    void*,
                                    int32_t,
                                    int32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     *static_cast<int32_t*>(args[3]),
                     *static_cast<int32_t*>(args[4]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }
          if (layout.fast_path == FastPath::four_pointers_i32_f32_i32_i32) {
            using Kernel = void (*)(void*,
                                    void*,
                                    void*,
                                    void*,
                                    int32_t,
                                    float,
                                    int32_t,
                                    int32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t);
            auto function = reinterpret_cast<Kernel>(kernel.function);
            function(*static_cast<void**>(args[0]),
                     *static_cast<void**>(args[1]),
                     *static_cast<void**>(args[2]),
                     *static_cast<void**>(args[3]),
                     *static_cast<int32_t*>(args[4]),
                     *static_cast<float*>(args[5]),
                     *static_cast<int32_t*>(args[6]),
                     *static_cast<int32_t*>(args[7]),
                     x,
                     y,
                     z,
                     grid_x,
                     grid_y,
                     grid_z);
            return;
          }

          std::array<uint32_t, 6> grid_args {x, y, z, grid_x, grid_y, grid_z};
          std::vector<void*> values;
          values.reserve(layout.runtime_argument_count + grid_args.size());
          for (size_t i = 0; i < layout.runtime_argument_count; ++i) {
            values.push_back(args[i]);
          }
          for (uint32_t& value : grid_args) {
            values.push_back(&value);
          }
          ffi_call(&layout.cif, FFI_FN(kernel.function), nullptr, values.data());
    };

    const uint64_t total_programs =
        static_cast<uint64_t>(grid_x) * grid_y * grid_z;
    if (total_programs == 0) {
      return;
    }
    if (total_programs == 1) {
      launch_program(0, 0, 0);
      return;
    }

#if defined(TRITON_JIT_CPU_OPENMP)
    const int max_threads = omp_get_max_threads();
    if (max_threads > 1) {
      if (opts.partitioned_schedule && opts.core_weights && grid_x == 1 &&
          grid_y == static_cast<unsigned int>(max_threads) && grid_z == 1 &&
          layout.runtime_argument_count == 7 && max_threads <= 31) {
        const int32_t range_begin = *static_cast<int32_t*>(args[5]);
        const int32_t range_end = *static_cast<int32_t*>(args[6]);
        if (range_begin >= 0 && range_end >= range_begin) {
          const uint32_t tile_count =
              static_cast<uint32_t>(range_end - range_begin);
          std::array<uint32_t, 31> weights {};
          std::array<uint32_t, 31> begins {};
          std::array<uint32_t, 31> ends {};
#pragma omp parallel num_threads(max_threads)
          {
            const int thread = omp_get_thread_num();
            const int cpu = current_cpu_index();
            if (cpu >= 0 &&
                static_cast<size_t>(cpu) < opts.core_weights->size()) {
              weights[thread] = opts.core_weights->at(cpu);
            }
#pragma omp barrier
#pragma omp single
            {
              uint64_t total_weight = 0;
              for (int index = 0; index < max_threads; ++index) {
                total_weight += weights[index];
              }
              if (total_weight != 0) {
                uint64_t prefix = 0;
                for (int index = 0; index < max_threads; ++index) {
                  begins[index] = static_cast<uint32_t>(
                      static_cast<uint64_t>(tile_count) * prefix /
                      total_weight);
                  prefix += weights[index];
                  ends[index] = index + 1 == max_threads
                      ? tile_count
                      : static_cast<uint32_t>(
                            static_cast<uint64_t>(tile_count) * prefix /
                            total_weight);
                }
              } else {
                for (int index = 0; index < max_threads; ++index) {
                  begins[index] = static_cast<uint32_t>(
                      static_cast<uint64_t>(tile_count) * index /
                      max_threads);
                  ends[index] = static_cast<uint32_t>(
                      static_cast<uint64_t>(tile_count) * (index + 1) /
                      max_threads);
                }
              }
            }
            const uint32_t encoded_y =
                static_cast<uint32_t>(thread) | (begins[thread] << 5);
            launch_program(0, encoded_y, ends[thread]);
          }
          return;
        }
      }
      if (opts.dynamic_schedule &&
          total_programs >= DYNAMIC_SCHEDULE_MIN_PROGRAMS) {
#pragma omp parallel for schedule(dynamic, opts.dynamic_chunk) num_threads(max_threads)
        for (uint64_t linear = 0; linear < total_programs; ++linear) {
          const uint32_t x = static_cast<uint32_t>(linear % grid_x);
          const uint64_t yz = linear / grid_x;
          const uint32_t y = static_cast<uint32_t>(yz % grid_y);
          const uint32_t z = static_cast<uint32_t>(yz / grid_y);
          launch_program(x, y, z);
        }
        return;
      }
#pragma omp parallel for schedule(static) num_threads(max_threads)
      for (uint64_t linear = 0; linear < total_programs; ++linear) {
        const uint32_t x = static_cast<uint32_t>(linear % grid_x);
        const uint64_t yz = linear / grid_x;
        const uint32_t y = static_cast<uint32_t>(yz % grid_y);
        const uint32_t z = static_cast<uint32_t>(yz / grid_y);
        launch_program(x, y, z);
      }
      return;
    }
#endif

    for (uint64_t linear = 0; linear < total_programs; ++linear) {
      const uint32_t x = static_cast<uint32_t>(linear % grid_x);
      const uint64_t yz = linear / grid_x;
      const uint32_t y = static_cast<uint32_t>(yz % grid_y);
      const uint32_t z = static_cast<uint32_t>(yz / grid_y);
      launch_program(x, y, z);
    }
  }

  static void ensure_context() {
  }

  static int get_device_index() {
    return 0;
  }

  static KernelHandle load_kernel(const std::string& dir, const std::string& kernel_name) {
    const std::string key = dir + "::" + kernel_name;
    std::lock_guard<std::mutex> lock(module_cache_mutex_);
    auto found = module_cache_.find(key);
    if (found != module_cache_.end()) {
      return {found->second.module, found->second.function};
    }

    const std::string path = dir + "/" + kernel_name + ".so";
    void* module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!module) {
      throw std::runtime_error("failed to load CPU kernel '" + path + "': " + dlerror());
    }

    dlerror();
    void* function = dlsym(module, kernel_name.c_str());
    if (const char* error = dlerror()) {
      dlclose(module);
      throw std::runtime_error("failed to find CPU kernel '" + kernel_name + "': " + error);
    }

    module_cache_.emplace(key, ModuleData {module, function});
    return {module, function};
  }

  static unsigned int get_shared_memory(const std::string& /*dir*/, const std::string& /*kernel_name*/) {
    return 0;
  }

 private:
  static int current_cpu_index() {
#if defined(__APPLE__)
    size_t cpu = SIZE_MAX;
    return pthread_cpu_number_np(&cpu) == 0 && cpu <= INT32_MAX
        ? static_cast<int>(cpu)
        : -1;
#elif defined(__linux__)
    unsigned int cpu = 0;
    return syscall(SYS_getcpu, &cpu, nullptr, nullptr) == 0 &&
               cpu <= static_cast<unsigned int>(INT32_MAX)
        ? static_cast<int>(cpu)
        : -1;
#else
    return -1;
#endif
  }

  static std::shared_ptr<const std::vector<uint32_t>>
  configured_core_weights() {
    static const auto weights = []() {
      auto values = std::make_shared<std::vector<uint32_t>>();
      const char* configured =
          std::getenv("TRITON_JIT_CPU_CORE_WEIGHTS");
      if (configured == nullptr || *configured == '\0') {
        return values;
      }
      std::string_view text(configured);
      size_t begin = 0;
      while (begin <= text.size()) {
        const size_t comma = text.find(',', begin);
        const size_t end = comma == std::string_view::npos
            ? text.size()
            : comma;
        const std::string token = trim(text.substr(begin, end - begin));
        char* parsed_end = nullptr;
        const long parsed = std::strtol(token.c_str(), &parsed_end, 10);
        if (token.empty() || parsed_end == token.c_str() ||
            *parsed_end != '\0' || parsed <= 0 ||
            parsed > static_cast<long>(UINT32_MAX)) {
          throw std::runtime_error(
              "TRITON_JIT_CPU_CORE_WEIGHTS must be a comma-separated "
              "list of positive integers");
        }
        values->push_back(static_cast<uint32_t>(parsed));
        if (comma == std::string_view::npos) {
          break;
        }
        begin = comma + 1;
      }
      return values;
    }();
    return weights;
  }

  static std::string trim(std::string_view value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
      ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
      --end;
    }
    return std::string(value.substr(begin, end - begin));
  }

  static std::vector<std::string> split_signature(std::string_view signature) {
    std::vector<std::string> tokens;
    size_t begin = 0;
    int nesting = 0;
    for (size_t i = 0; i <= signature.size(); ++i) {
      const bool at_end = i == signature.size();
      const char c = at_end ? ',' : signature[i];
      if (!at_end && (c == '[' || c == '(')) {
        ++nesting;
      } else if (!at_end && (c == ']' || c == ')')) {
        --nesting;
      } else if (c == ',' && nesting == 0) {
        tokens.push_back(trim(signature.substr(begin, i - begin)));
        begin = i + 1;
      }
    }
    return tokens;
  }

  static bool is_constexpr(std::string_view token) {
    if (token.empty() || token == "nullopt" || token == "true" ||
        token == "false" || token == "constexpr" ||
        token.starts_with("@jit:")) {
      return true;
    }
    const char first = token.front();
    return std::isdigit(static_cast<unsigned char>(first)) || first == '-' || first == '+';
  }

  static ffi_type* get_ffi_type(std::string token) {
    if (const size_t hint = token.find(':'); hint != std::string::npos) {
      token.resize(hint);
    }
    if (!token.empty() && token.front() == '*') {
      return &ffi_type_pointer;
    }
    if (token == "i1" || token == "i8") {
      return &ffi_type_sint8;
    }
    if (token == "u1" || token == "u8") {
      return &ffi_type_uint8;
    }
    if (token == "i16") {
      return &ffi_type_sint16;
    }
    if (token == "u16" || token == "fp16" || token == "bf16") {
      return &ffi_type_uint16;
    }
    if (token == "i32") {
      return &ffi_type_sint32;
    }
    if (token == "u32") {
      return &ffi_type_uint32;
    }
    if (token == "i64") {
      return &ffi_type_sint64;
    }
    if (token == "u64") {
      return &ffi_type_uint64;
    }
    if (token == "fp32" || token == "f32") {
      return &ffi_type_float;
    }
    if (token == "fp64") {
      return &ffi_type_double;
    }
    throw std::runtime_error("unsupported CPU kernel argument type: " + token);
  }

  static std::shared_ptr<CallLayout> make_layout(const std::string& signature, size_t num_args) {
    auto layout = std::make_shared<CallLayout>();
    bool all_pointers = true;
    for (std::string token : split_signature(signature)) {
      if (is_constexpr(token)) {
        continue;
      }
      if (token.size() >= 2 && token.front() == '(' && token.back() == ')') {
        std::string_view inner(token.data() + 1, token.size() - 2);
        for (std::string element : split_signature(inner)) {
          if (element.empty() || element.front() == '(' || element.back() == ')') {
            throw std::runtime_error("nested or empty CPU runtime tuple is not supported");
          }
          ffi_type* type = get_ffi_type(element);
          all_pointers &= type == &ffi_type_pointer;
          layout->argument_types.push_back(type);
        }
        continue;
      }
      ffi_type* type = get_ffi_type(token);
      all_pointers &= type == &ffi_type_pointer;
      layout->argument_types.push_back(type);
    }

    layout->runtime_argument_count = layout->argument_types.size();
    if (num_args != 0 && num_args != layout->runtime_argument_count) {
      throw std::runtime_error("CPU launch argument count does not match signature");
    }
    if (all_pointers && layout->runtime_argument_count == 3) {
      layout->fast_path = FastPath::three_pointers;
    } else if (all_pointers && layout->runtime_argument_count == 4) {
      layout->fast_path = FastPath::four_pointers;
    } else if (all_pointers && layout->runtime_argument_count == 5) {
      layout->fast_path = FastPath::five_pointers;
    } else if (all_pointers && layout->runtime_argument_count == 6) {
      layout->fast_path = FastPath::six_pointers;
    } else if (layout->runtime_argument_count == 4 && layout->argument_types[0] == &ffi_type_pointer &&
               layout->argument_types[1] == &ffi_type_pointer &&
               layout->argument_types[2] == &ffi_type_sint32 &&
               layout->argument_types[3] == &ffi_type_sint32) {
      layout->fast_path = FastPath::two_pointers_i32_i32;
    } else if (layout->runtime_argument_count == 5 && layout->argument_types[0] == &ffi_type_pointer &&
               layout->argument_types[1] == &ffi_type_pointer &&
               layout->argument_types[2] == &ffi_type_pointer &&
               layout->argument_types[3] == &ffi_type_sint32 &&
               layout->argument_types[4] == &ffi_type_sint32) {
      layout->fast_path = FastPath::three_pointers_i32_i32;
    } else if (layout->runtime_argument_count == 8 && layout->argument_types[0] == &ffi_type_pointer &&
               layout->argument_types[1] == &ffi_type_pointer &&
               layout->argument_types[2] == &ffi_type_pointer &&
               layout->argument_types[3] == &ffi_type_pointer &&
               layout->argument_types[4] == &ffi_type_sint32 &&
               layout->argument_types[5] == &ffi_type_float &&
               layout->argument_types[6] == &ffi_type_sint32 &&
               layout->argument_types[7] == &ffi_type_sint32) {
      layout->fast_path = FastPath::four_pointers_i32_f32_i32_i32;
    } else {
      layout->fast_path = FastPath::none;
    }

    for (int i = 0; i < 6; ++i) {
      layout->argument_types.push_back(&ffi_type_uint32);
    }
    ffi_status status = ffi_prep_cif(&layout->cif,
                                     FFI_DEFAULT_ABI,
                                     static_cast<unsigned int>(layout->argument_types.size()),
                                     &ffi_type_void,
                                     layout->argument_types.data());
    if (status != FFI_OK) {
      throw std::runtime_error("ffi_prep_cif failed for CPU kernel signature");
    }
    return layout;
  }
};

static_assert(BackendPolicy<CpuBackend>, "CpuBackend must satisfy BackendPolicy concept");

}  // namespace triton_jit
