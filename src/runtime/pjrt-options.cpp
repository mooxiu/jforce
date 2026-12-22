#include "pjrt-options.h"

#include <cstdlib>
#include <string>

void setXlaEnvironment() {
  // Let NCCL access the memory of another GPU directly only over NVLink. With
  // two GPUs it may also choose PCIe, which hangs in the first collective on
  // machines with an IOMMU. A value set by the user takes precedence.
  setenv("NCCL_P2P_LEVEL", "NVL", /*overwrite=*/0);
  // Let XLA overlap communication with computation, both off by default in
  // the PJRT plugin:
  // - the latency hiding scheduler moves independent computation between the
  //   start and the end of a collective;
  // - windowed einsum splits a dot whose operand is all-gathered (or whose
  //   result is reduce-scattered) into steps, each multiplying one piece while
  //   the next one is sent.
  // The user's XLA_FLAGS come after these, so they take precedence.
  std::string xlaFlags = "--xla_gpu_enable_latency_hiding_scheduler=true "
                         "--xla_gpu_threshold_for_windowed_einsum_mib=0";
  if (const char *userFlags = std::getenv("XLA_FLAGS")) {
    xlaFlags = xlaFlags + " " + userFlags;
  }
  setenv("XLA_FLAGS", xlaFlags.c_str(), /*overwrite=*/1);
}

xla::CompileOptionsProto getCompileOptions(const std::vector<int> &deviceIds) {
  xla::CompileOptionsProto opts = {};
  opts.set_parameter_is_tupled_arguments(false);
  opts.set_compile_portable_executable(false);
  opts.set_profile_version(1);

  xla::ExecutableBuildOptionsProto *build_opts =
      opts.mutable_executable_build_options();
  build_opts->set_num_replicas(1);
  // build_opts->set_num_partitions(1);

  build_opts->set_num_partitions(deviceIds.size());
  // Partition i runs on deviceIds[i], which may be only some of the devices
  // of the client.
  xla::DeviceAssignmentProto *assignment =
      build_opts->mutable_device_assignment();
  assignment->set_replica_count(1);
  assignment->set_computation_count(deviceIds.size());
  for (int id : deviceIds) {
    assignment->add_computation_devices()->add_replica_device_ids(id);
  }
  build_opts->set_use_spmd_partitioning(true);
  build_opts->set_use_shardy_partitioner(true);
  build_opts->allow_spmd_sharding_propagation_to_output();
  build_opts->allow_spmd_sharding_propagation_to_parameters();

  build_opts->set_device_memory_size(40LL << 30); // 40 GB

  // Do not touch debug_options: a proto we create starts with every field
  // 0, and XLA uses it as is instead of its defaults. Set dump and CUDA
  // options through XLA_FLAGS (see scripts/utils.py).
  return opts;
}
