#include "calibration-reader.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

// "0+1+2" -> {0, 1, 2}; empty if the name is not of that form.
static std::vector<int> parseDeviceSet(const std::string &name) {
  std::vector<int> devices;
  std::stringstream stream(name);
  for (std::string device; std::getline(stream, device, '+');) {
    if (device.empty() ||
        device.find_first_not_of("0123456789") != std::string::npos) {
      return {};
    }
    devices.push_back(std::stoi(device));
  }
  return devices;
}

std::vector<Calibration> loadCalibrations(const std::string &path) {
  // Without exceptions, nlohmann aborts without a message on a malformed file
  // or a missing key, so everything is checked before it is read.
  auto fail = [&](const std::string &message) {
    llvm::errs() << "Cannot read the calibration from " << path << ": "
                 << message << "\n";
    std::exit(EXIT_FAILURE);
  };
  // The object or number at key of parent, which `where` names in a message.
  auto getObject = [&](const nlohmann::json &parent, const std::string &key,
                       const std::string &where) -> const nlohmann::json & {
    auto it = parent.find(key);
    if (it == parent.end() || !it->is_object()) {
      fail(where + " has no object " + key);
    }
    return *it;
  };
  auto getNumber = [&](const nlohmann::json &parent, const std::string &key,
                       const std::string &where) {
    auto it = parent.find(key);
    if (it == parent.end() || !it->is_number()) {
      fail(where + " has no number " + key);
    }
    return it->get<double>();
  };

  std::ifstream in(path);
  if (!in) {
    fail("cannot open it");
  }
  nlohmann::json data =
      nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
  if (!data.is_object()) {
    fail("not a JSON object");
  }

  // The file is in seconds.
  constexpr double usPerSecond = 1e6;
  std::vector<Calibration> calibrations;
  for (const auto &[name, compute] :
       getObject(data, "compute", "the file").items()) {
    Calibration calibration = {};
    calibration.devices = parseDeviceSet(name);
    if (calibration.devices.empty()) {
      fail("\"" + name + "\" is not a device set like \"0+1\"");
    }
    const std::string ofSet = " of " + name;
    calibration.f64Flops =
        getNumber(compute, "f64_flops", "compute" + ofSet) / usPerSecond;
    calibration.f32Flops =
        getNumber(compute, "f32_flops", "compute" + ofSet) / usPerSecond;
    calibration.memoryBandwidth =
        getNumber(compute, "bandwidth", "compute" + ofSet) / usPerSecond;
    // A single device has no collectives.
    if (calibration.devices.size() > 1) {
      const nlohmann::json &collectives = getObject(
          getObject(data, "collectives", "the file"), name, "collectives");
      auto getSpeed = [&](const char *kind) {
        const nlohmann::json &speed =
            getObject(collectives, kind, "collectives" + ofSet);
        const std::string where = kind + ofSet;
        return CollectiveSpeed{getNumber(speed, "alpha_s", where) * usPerSecond,
                               getNumber(speed, "beta_bytes_per_s", where) /
                                   usPerSecond};
      };
      calibration.allGather = getSpeed("all-gather");
      calibration.allReduce = getSpeed("all-reduce");
      calibration.allToAll = getSpeed("all-to-all");
    }
    calibrations.push_back(std::move(calibration));
  }
  // Stable, so that sets with as many devices stay in name order, as nlohmann
  // keeps the keys.
  std::stable_sort(calibrations.begin(), calibrations.end(),
                   [](const Calibration &a, const Calibration &b) {
                     return a.devices.size() < b.devices.size();
                   });
  return calibrations;
}
