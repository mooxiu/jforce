// Machine calibration for the sharding cost model (speeddaemon's
// docs/flow-tuning.md, "cost model 的方向", items 10-12).
//
// Runs small StableHLO modules through the PJRT plugin, with jforce's
// environment and compile options (src/runtime/pjrt-options.h), on every
// visible device (CUDA_VISIBLE_DEVICES), and prints one CSV line per module:
//   devices,kind,dtype,bytes,flops,reps,median_s,min_s
//
// Kinds, and what <size> is for each:
//   dot, dot-f32    replicated f64 or f32 matmul (n x n x n) on every device:
//                   peak flops; size n
//   stream          replicated add of two f64 vectors: memory bandwidth; size
//                   the bytes of one vector
//   all-gather      sharded vector -> replicated
//   all-reduce      reduce over the sharded dim, result replicated
//   reduce-scatter  same, result sharded
//   all-to-all      matrix sharded on dim 0 -> sharded on dim 1
//                   (collectives: size in bytes, see below)
//   mm:<lhs>:<rhs>:<out>  one f64 matmul with the given shardings, each r
//                   (replicated), 0 or 1 (split dim): one launch of a 3mm plan
//                   (speeddaemon's docs/calibrate/run-3mm.sh); size n
// The collectives are not written by hand: the module only carries Shardy
// shardings, and XLA inserts the collective, as it does for jforce's kernels.
// `bytes` is the size of the whole logical tensor that is communicated (see
// README.md). On one device the collectives are skipped.
//
// Usage: jforce-calibrate <config.json>
// The config lists what to measure, in order (see default.json):
//   [{"kind": <kind>, "sizes": [<size>, ...]}, ...]
// Environment: PJRT_PLUGIN_PATH, CUDA_VISIBLE_DEVICES, XLA_FLAGS.

#include "../../src/runtime/pjrt-options.h"
#include "../../third_party/headers/pjrt_c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

static const PJRT_Api *api = nullptr;

static void check(PJRT_Error *err, const char *what) {
  if (!err) {
    return;
  }
  PJRT_Error_Message_Args msg = {
      .struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = err};
  api->PJRT_Error_Message(&msg);
  std::cerr << what << ": " << std::string(msg.message, msg.message_size)
            << "\n";
  std::exit(EXIT_FAILURE);
}

static void await(PJRT_Event *event) {
  if (!event) {
    return;
  }
  PJRT_Event_Await_Args wait = {
      .struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = event};
  check(api->PJRT_Event_Await(&wait), "await");
  PJRT_Event_Destroy_Args destroy = {
      .struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = event};
  api->PJRT_Event_Destroy(&destroy);
}

static void destroyBuffer(PJRT_Buffer *buffer) {
  PJRT_Buffer_Destroy_Args args = {
      .struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE, .buffer = buffer};
  check(api->PJRT_Buffer_Destroy(&args), "destroy buffer");
}

// One argument: its shape on each device (the local shard).
struct Arg {
  std::vector<int64_t> localDims;
};

// One module to run.
struct Module {
  std::string kind;
  std::string dtype; // f64 or f32
  double bytes = 0;  // see the header comment
  double flops = 0;
  std::string text;
  std::vector<Arg> args;
};

static std::string tensorType(const std::vector<int64_t> &dims,
                              const std::string &dtype) {
  std::string s = "tensor<";
  for (int64_t d : dims) {
    s += std::to_string(d) + "x";
  }
  return s + dtype + ">";
}

static std::string sharding(const std::string &dims) {
  return "{sdy.sharding = #sdy.sharding<@mesh, [" + dims + "]>}";
}

static int64_t roundUp(int64_t x, int64_t m) {
  return std::max<int64_t>(m, (x + m - 1) / m * m);
}

static std::vector<std::string> split(const std::string &s, char sep = ',') {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    out.push_back(item);
  }
  return out;
}

// Sharding of an s x s matrix for an mm spec: r (replicated), 0 or 1 (the
// split dim).
static std::string matrixSharding(const std::string &p) {
  if (p == "r") {
    return "{}, {}";
  }
  if (p == "0") {
    return "{\"x\"}, {}";
  }
  if (p == "1") {
    return "{}, {\"x\"}";
  }
  std::cerr << "mm sharding must be r, 0 or 1, not " << p << "\n";
  std::exit(EXIT_FAILURE);
}

static std::vector<int64_t> matrixLocalDims(const std::string &p, int64_t s,
                                            int n) {
  if (p == "0") {
    return {s / n, s};
  }
  if (p == "1") {
    return {s, s / n};
  }
  return {s, s};
}

static Module makeModule(const std::string &kind, double targetBytes, int n) {
  Module m;
  m.kind = kind;
  m.dtype = "f64";
  std::ostringstream os;
  os << "module {\n  sdy.mesh @mesh = <[\"x\"=" << n << "]>\n";
  if (kind == "dot" || kind == "dot-f32") {
    // targetBytes is the matrix side here.
    m.dtype = kind == "dot" ? "f64" : "f32";
    int64_t s = static_cast<int64_t>(targetBytes);
    std::string t = tensorType({s, s}, m.dtype);
    std::string r = sharding("{}, {}");
    os << "  func.func @main(%a: " << t << " " << r << ", %b: " << t << " " << r
       << ") -> (" << t << " " << r << ") {\n"
       << "    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] "
          ": ("
       << t << ", " << t << ") -> " << t << "\n"
       << "    return %0 : " << t << "\n  }\n}\n";
    m.args = {{{s, s}}, {{s, s}}};
    m.flops = 2.0 * s * s * s;
    m.bytes = 3.0 * s * s * (m.dtype == "f64" ? 8 : 4);
  } else if (kind == "stream") {
    int64_t e = static_cast<int64_t>(targetBytes / 8);
    std::string t = tensorType({e}, "f64");
    std::string r = sharding("{}");
    os << "  func.func @main(%a: " << t << " " << r << ", %b: " << t << " " << r
       << ") -> (" << t << " " << r << ") {\n"
       << "    %0 = stablehlo.add %a, %b : " << t << "\n"
       << "    return %0 : " << t << "\n  }\n}\n";
    m.args = {{{e}}, {{e}}};
    m.bytes = 3.0 * e * 8; // two reads and one write
  } else if (kind == "all-gather") {
    int64_t e = roundUp(static_cast<int64_t>(targetBytes / 8), n);
    std::string t = tensorType({e}, "f64");
    os << "  func.func @main(%a: " << t << " " << sharding("{\"x\"}")
       << ") -> (" << t << " " << sharding("{}") << ") {\n"
       << "    %0 = sdy.sharding_constraint %a <@mesh, [{}]> : " << t << "\n"
       << "    return %0 : " << t << "\n  }\n}\n";
    m.args = {{{e / n}}};
    m.bytes = e * 8.0;
  } else if (kind == "all-reduce" || kind == "reduce-scatter") {
    // Every device holds one row; the rows are summed.
    bool scatter = kind == "reduce-scatter";
    int64_t e = static_cast<int64_t>(targetBytes / 8);
    if (scatter) {
      e = roundUp(e, n);
    }
    std::string in = tensorType({n, e}, "f64");
    std::string out = tensorType({e}, "f64");
    std::string outSharding = scatter ? "{\"x\"}" : "{}";
    os << "  func.func @main(%a: " << in << " " << sharding("{\"x\"}, {}")
       << ") -> (" << out << " " << sharding(outSharding) << ") {\n"
       << "    %c = stablehlo.constant dense<0.0> : tensor<f64>\n"
       << "    %0 = stablehlo.reduce(%a init: %c) applies stablehlo.add across "
          "dimensions = [0] : ("
       << in << ", tensor<f64>) -> " << out << "\n"
       << "    %1 = sdy.sharding_constraint %0 <@mesh, [" << outSharding
       << "]> : " << out << "\n"
       << "    return %1 : " << out << "\n  }\n}\n";
    m.args = {{{1, e}}};
    m.bytes = e * 8.0;
  } else if (kind == "all-to-all") {
    int64_t side = roundUp(static_cast<int64_t>(std::sqrt(targetBytes / 8)), n);
    std::string t = tensorType({side, side}, "f64");
    os << "  func.func @main(%a: " << t << " " << sharding("{\"x\"}, {}")
       << ") -> (" << t << " " << sharding("{}, {\"x\"}") << ") {\n"
       << "    %0 = sdy.sharding_constraint %a <@mesh, [{}, {\"x\"}]> : " << t
       << "\n    return %0 : " << t << "\n  }\n}\n";
    m.args = {{{side / n, side}}};
    m.bytes = side * side * 8.0;
  } else if (kind.rfind("mm:", 0) == 0) {
    // mm:<lhs>:<rhs>:<out>: one f64 matmul out = lhs . rhs with these
    // shardings, annotated as jforce annotates a kernel (sharding-tuner.cpp:
    // arguments and result carry sdy.sharding, the dot result gets a sharding
    // constraint). targetBytes is the matrix side.
    std::vector<std::string> spec = split(kind, ':');
    if (spec.size() != 4) {
      std::cerr << "expected mm:<lhs>:<rhs>:<out>, got " << kind << "\n";
      std::exit(EXIT_FAILURE);
    }
    int64_t s = roundUp(static_cast<int64_t>(targetBytes), n);
    std::string t = tensorType({s, s}, "f64");
    os << "  func.func @main(%a: " << t << " "
       << sharding(matrixSharding(spec[1])) << ", %b: " << t << " "
       << sharding(matrixSharding(spec[2])) << ") -> (" << t << " "
       << sharding(matrixSharding(spec[3])) << ") {\n"
       << "    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] "
          ": ("
       << t << ", " << t << ") -> " << t << "\n"
       << "    %1 = sdy.sharding_constraint %0 <@mesh, ["
       << matrixSharding(spec[3]) << "]> : " << t << "\n"
       << "    return %1 : " << t << "\n  }\n}\n";
    m.args = {{matrixLocalDims(spec[1], s, n)},
              {matrixLocalDims(spec[2], s, n)}};
    m.flops = 2.0 * s * s * s; // the whole matmul, not per device
    m.bytes = 3.0 * s * s * 8;
  } else {
    std::cerr << "unknown kind " << kind << "\n";
    std::exit(EXIT_FAILURE);
  }
  m.text = os.str();
  return m;
}

static bool isCollective(const std::string &kind) {
  return kind == "all-gather" || kind == "all-reduce" ||
         kind == "reduce-scatter" || kind == "all-to-all";
}

static void runCalibration(int n, const nlohmann::json config,
                            PJRT_Client *client, const std::string options,
                            std::vector<PJRT_Device *> devices,
                            std::string deviceTag) {
  // One execution, timed from the call until every device is done, as in
  // JitManager::executeOnMultiDevices.
  auto runOnce = [&](const Module m, PJRT_LoadedExecutable *exe,
                     const std::vector<PJRT_Buffer **> &argLists) {
    std::vector<PJRT_Buffer *> outs(n);
    std::vector<PJRT_Buffer **> outLists(n);
    for (int d = 0; d < n; d++) {
      outLists[d] = &outs[d];
    }
    std::vector<PJRT_Event *> events(n);
    PJRT_ExecuteOptions opts = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE};
    PJRT_LoadedExecutable_Execute_Args exec = {
        .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
        .executable = exe,
        .options = &opts,
        .argument_lists = argLists.data(),
        .num_devices = static_cast<size_t>(n),
        .num_args = m.args.size(),
        .output_lists = outLists.data(),
        .device_complete_events = events.data()};
    auto start = std::chrono::steady_clock::now();
    check(api->PJRT_LoadedExecutable_Execute(&exec), "execute");
    for (PJRT_Event *event : events) {
      await(event);
    }
    double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    for (PJRT_Buffer *out : outs) {
      destroyBuffer(out);
    }
    return t;
  };

  // One zeroed host buffer, large enough for every local argument.
  std::vector<char> host(1100LL << 20, 0);

  for (const nlohmann::json &entry : config) {
    const std::string kind = entry.at("kind").get<std::string>();
    // On one device XLA inserts no collective: there is nothing to measure.
    if (n == 1 && isCollective(kind)) {
      std::cerr << "skipping " << kind << " on one device\n";
      continue;
    }
    for (double size : entry.at("sizes").get<std::vector<double>>()) {
      Module m = makeModule(kind, size, n);

      PJRT_Program program = {.struct_size = PJRT_Program_STRUCT_SIZE,
                              .code = m.text.data(),
                              .code_size = m.text.size(),
                              .format = "mlir",
                              .format_size = 4};
      PJRT_Client_Compile_Args compile = {
          .struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
          .client = client,
          .program = &program,
          .compile_options = options.data(),
          .compile_options_size = options.size()};
      check(api->PJRT_Client_Compile(&compile), ("compile " + kind).c_str());
      PJRT_LoadedExecutable *exe = compile.executable;

      // Upload the local shard of every argument to every device.
      PJRT_Buffer_Type type =
          m.dtype == "f64" ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32;
      std::vector<std::vector<PJRT_Buffer *>> in(n);
      for (int d = 0; d < n; d++) {
        for (const Arg &arg : m.args) {
          PJRT_Client_BufferFromHostBuffer_Args up = {
              .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
              .client = client,
              .data = host.data(),
              .type = type,
              .dims = arg.localDims.data(),
              .num_dims = arg.localDims.size(),
              .host_buffer_semantics =
                  PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
              .device = devices[d]};
          check(api->PJRT_Client_BufferFromHostBuffer(&up), "upload");
          await(up.done_with_host_buffer);
          in[d].push_back(up.buffer);
        }
      }
      std::vector<PJRT_Buffer **> argLists(n);
      for (int d = 0; d < n; d++) {
        argLists[d] = in[d].data();
      }

      // Two warm-up runs. Then at least 3 timed runs, and until there are 10
      // runs and 1 s, but stop at 200 runs or 5 s.
      static_cast<void>(runOnce(m, exe, argLists));
      static_cast<void>(runOnce(m, exe, argLists));
      std::vector<double> times;
      double total = 0;
      while (times.size() < 3 || total < 5.0) {
        times.push_back(runOnce(m, exe, argLists));
        total += times.back();
      }
      std::vector<double> sorted = times;
      std::sort(sorted.begin(), sorted.end());
      double median = sorted[sorted.size() / 2];
      std::printf("%s,%s,%s,%.0f,%.0f,%zu,%.9f,%.9f\n", deviceTag.c_str(),
                  m.kind.c_str(), m.dtype.c_str(), m.bytes, m.flops,
                  times.size(), median, sorted.front());
      std::fflush(stdout);

      for (auto &bufs : in) {
        for (PJRT_Buffer *b : bufs) {
          destroyBuffer(b);
        }
      }
      PJRT_LoadedExecutable_Destroy_Args destroy = {
          .struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
          .executable = exe};
      check(api->PJRT_LoadedExecutable_Destroy(&destroy), "destroy executable");
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: jforce-calibrate <config.json>\n";
    return EXIT_FAILURE;
  }
  // Check the config before the plugin starts, so a mistake fails at once.
  std::ifstream configFile(argv[1]);
  const nlohmann::json config =
      nlohmann::json::parse(configFile, nullptr, /*allow_exceptions=*/false);
  if (!config.is_array()) {
    std::cerr << "cannot read a JSON array from " << argv[1] << "\n";
    return EXIT_FAILURE;
  }
  for (const nlohmann::json &entry : config) {
    if (!entry.contains("kind") || !entry.contains("sizes")) {
      std::cerr << "every entry needs kind and sizes: " << entry.dump() << "\n";
      return EXIT_FAILURE;
    }
  }

  // Load the plugin and create the client, as jforce does (jit-manager.cpp).
  setXlaEnvironment();
  const char *plugin = std::getenv("PJRT_PLUGIN_PATH");
  void *handle =
      plugin ? dlopen(plugin, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND) : nullptr;
  if (!handle) {
    std::cerr << "cannot load PJRT_PLUGIN_PATH: "
              << (plugin ? dlerror() : "unset") << "\n";
    return EXIT_FAILURE;
  }
  auto getApi =
      reinterpret_cast<const PJRT_Api *(*)()>(dlsym(handle, "GetPjrtApi"));
  api = getApi();
  PJRT_Plugin_Initialize_Args init = {
      .struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  check(api->PJRT_Plugin_Initialize(&init), "plugin initialize");
  PJRT_Client_Create_Args create = {.struct_size =
                                        PJRT_Client_Create_Args_STRUCT_SIZE};
  check(api->PJRT_Client_Create(&create), "client create");
  PJRT_Client *client = create.client;

  PJRT_Client_AddressableDevices_Args devArgs = {
      .struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
      .client = client};
  check(api->PJRT_Client_AddressableDevices(&devArgs), "devices");
  int n = static_cast<int>(devArgs.num_addressable_devices);
  std::vector<PJRT_Device *> devices(devArgs.addressable_devices,
                                     devArgs.addressable_devices + n);
  // Every module runs on all of them, partition i on devices[i].
  std::vector<int> deviceIds;
  for (PJRT_Device *device : devices) {
    PJRT_Device_GetDescription_Args descArgs = {
        .struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE,
        .device = device};
    check(api->PJRT_Device_GetDescription(&descArgs), "device description");
    PJRT_DeviceDescription_Id_Args idArgs = {
        .struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE,
        .device_description = descArgs.device_description};
    check(api->PJRT_DeviceDescription_Id(&idArgs), "device id");
    deviceIds.push_back(idArgs.id);
  }
  const std::string options = getCompileOptions(deviceIds).SerializeAsString();
  const char *visible = std::getenv("CUDA_VISIBLE_DEVICES");
  std::string deviceTag = visible ? visible : "all";
  std::replace(deviceTag.begin(), deviceTag.end(), ',', '+');

  runCalibration(n, config, client, options, devices, deviceTag);

  PJRT_Client_Destroy_Args destroyClient = {
      .struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE, .client = client};
  api->PJRT_Client_Destroy(&destroyClient);
  return 0;
}
