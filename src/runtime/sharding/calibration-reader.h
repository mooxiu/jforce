#ifndef CALIBRATION_READER_H
#define CALIBRATION_READER_H

#include <string>
#include <vector>

// How fast one collective over all devices is: time = latency + bytes /
// bandwidth. `bytes` is the size of the whole tensor, not of a shard: the
// result of an all-gather or all-reduce, the tensor an all-to-all reshards.
struct CollectiveSpeed {
  double latency;   // us
  double bandwidth; // bytes per us

  double getTime(double bytes) const { return latency + bytes / bandwidth; }
};

// How fast one set of devices is, measured once per machine (tools/calibrate).
// The tuner knows the hardware only through these numbers.
// Times are in us, so that the ILP's costs are not tiny numbers, which the
// solver would round away.
struct Calibration {
  // The devices of the set, numbered as in CUDA_VISIBLE_DEVICES.
  std::vector<int> devices;
  // Of one device, while every device of the set runs.
  double f64Flops;        // flops per us
  double f32Flops;        // flops per us
  double memoryBandwidth; // bytes per us
  // Over all devices of the set; unused for a single device.
  CollectiveSpeed allGather;
  CollectiveSpeed allReduce;
  CollectiveSpeed allToAll;
};

// Read every device set of a calibration.json, the sets with the fewest devices
// first. A set is named by its devices joined by '+', e.g. "0+1+2". Exits with
// a message if the file is not a calibration.
std::vector<Calibration> loadCalibrations(const std::string &path);

#endif
