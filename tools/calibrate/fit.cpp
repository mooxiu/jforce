// Fits the cost-model coefficients from <dir>/raw.csv (written by run.py).
//
// - dot, dot-f32: flops per second of one device = flops / median time. Every
//   device of the set computes the whole matmul at the same time. Peak = the
//   largest over the sizes.
// - stream: memory bandwidth of one device = bytes / median time, bytes being
//   two reads and one write. Peak = the largest over the sizes.
// - collectives: time = alpha + bytes / beta, fitted by least squares on the
//   relative error, since the times span several orders of magnitude.
//
// Each round is fitted on its own, to see how much the numbers move, and all
// rounds together for the result.
//
// Usage: jforce-calibrate-fit <dir>
// Writes <dir>/calibration.json, which jforce reads (JFORCE_CALIBRATION), and
// <dir>/summary.md.

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// One measurement of raw.csv.
struct Row {
  int round;
  std::string devices;
  std::string kind;
  double bytes;
  double flops;
  double median; // s
};

static std::vector<Row> readRows(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    std::cerr << "cannot read " << path << "\n";
    std::exit(EXIT_FAILURE);
  }
  std::vector<Row> rows;
  int round = 0;
  std::string line;
  while (std::getline(in, line)) {
    // "# round <n> devices ..." starts a round.
    if (line.rfind("# round ", 0) == 0) {
      round = std::stoi(line.substr(8));
      continue;
    }
    if (line.empty() || line[0] == '#' || line.rfind("devices", 0) == 0) {
      continue;
    }
    // devices,kind,dtype,bytes,flops,reps,median_s,min_s
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) {
      fields.push_back(field);
    }
    if (fields.size() != 8) {
      std::cerr << "expected 8 fields: " << line << "\n";
      std::exit(EXIT_FAILURE);
    }
    rows.push_back({round, fields[0], fields[1], std::stod(fields[3]),
                    std::stod(fields[4]), std::stod(fields[6])});
  }
  return rows;
}

struct Fit {
  double alpha; // s
  double beta;  // bytes per s; NaN if the time does not grow with the bytes
  double worst; // the largest relative error
  std::vector<double> errors;
};

// We suppose the time for operations: r = alpha + b/beta
// using weighted linear least-squares to fit and minimize the error:
// alpha, beta minimizing sum(((alpha + b / beta - t) / t)^2) over the points
// (b, t): least squares on alpha + gamma * b with weight 1 / t^2.
static Fit fit(const std::vector<std::pair<double, double>> &points) {
  double sw = 0, swb = 0, swbb = 0, swt = 0, swbt = 0;
  for (auto [b, t] : points) {
    double w = 1.0 / (t * t);
    sw += w;
    swb += w * b;
    swbb += w * b * b;
    swt += w * t;
    swbt += w * b * t;
  }
  double det = sw * swbb - swb * swb;
  double alpha = (swt * swbb - swb * swbt) / det;
  double gamma = (sw * swbt - swb * swt) / det;
  Fit f{alpha, gamma > 0 ? 1.0 / gamma : NAN, 0, {}};
  for (auto [b, t] : points) {
    f.errors.push_back((alpha + gamma * b - t) / t);
    f.worst = std::max(f.worst, std::abs(f.errors.back()));
  }
  return f;
}

struct Rate {
  double median, lo, hi;
};

// Per round, the best rate over the sizes; then the median over rounds.
static Rate rate(const std::vector<Row> &rows) {
  std::map<int, double> best;
  for (const Row &r : rows) {
    double work = r.kind.rfind("dot", 0) == 0 ? r.flops : r.bytes;
    auto [it, inserted] = best.emplace(r.round, work / r.median);
    if (!inserted) {
      it->second = std::max(it->second, work / r.median);
    }
  }
  std::vector<double> v;
  for (const auto &[round, x] : best) {
    v.push_back(x);
  }
  std::sort(v.begin(), v.end());
  size_t m = v.size() / 2;
  double median = v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  return {median, v.front(), v.back()};
}

template <typename... T> static std::string format(const char *fmt, T... args) {
  std::string s(std::snprintf(nullptr, 0, fmt, args...), '\0');
  std::snprintf(s.data(), s.size() + 1, fmt, args...);
  return s;
}

static bool isCompute(const std::string &kind) {
  return kind == "dot" || kind == "dot-f32" || kind == "stream";
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: jforce-calibrate-fit <dir>\n";
    return EXIT_FAILURE;
  }
  const std::string dir = argv[1];
  const std::string path = dir + "/raw.csv";
  const std::vector<Row> rows = readRows(path);
  if (rows.empty()) {
    std::cerr << "no measurements in " << path << "\n";
    return EXIT_FAILURE;
  }

  // (devices, kind) -> its rows, in file order.
  std::map<std::pair<std::string, std::string>, std::vector<Row>> groups;
  int rounds = 0;
  for (const Row &r : rows) {
    groups[{r.devices, r.kind}].push_back(r);
    rounds = std::max(rounds, r.round);
  }
  // The device sets, the ones with the fewest devices first.
  std::vector<std::string> deviceSets;
  for (const auto &[key, group] : groups) {
    if (deviceSets.empty() || deviceSets.back() != key.first) {
      deviceSets.push_back(key.first);
    }
  }
  auto size = [](const std::string &d) {
    return std::count(d.begin(), d.end(), '+');
  };
  std::sort(deviceSets.begin(), deviceSets.end(),
            [&](const std::string &a, const std::string &b) {
              return std::make_pair(size(a), a) < std::make_pair(size(b), b);
            });

  nlohmann::ordered_json result = {
      {"compute", nlohmann::ordered_json::object()},
      {"collectives", nlohmann::ordered_json::object()}};
  std::string md = "# Calibration results\n\n";
  md += format("Data: `%s`, %d rounds.\n\n", path.c_str(), rounds);

  md += "## Compute (per device)\n\n"
        "| devices | f64 dot (TFLOPS) | f32 dot (TFLOPS) | memory bandwidth "
        "(GB/s) |\n"
        "|---|---|---|---|\n";
  const std::vector<std::tuple<std::string, std::string, double>> computeKinds =
      {{"dot", "f64_flops", 1e12},
       {"dot-f32", "f32_flops", 1e12},
       {"stream", "bandwidth", 1e9}};
  for (const std::string &dev : deviceSets) {
    nlohmann::ordered_json entry = nlohmann::ordered_json::object();
    md += "| " + dev + " |";
    for (const auto &[kind, key, unit] : computeKinds) {
      auto it = groups.find({dev, kind});
      if (it == groups.end()) {
        md += "  |";
        continue;
      }
      Rate r = rate(it->second);
      entry[key] = r.median;
      md += format(" %.1f (%.1f–%.1f) |", r.median / unit, r.lo / unit,
                   r.hi / unit);
    }
    result["compute"][dev] = entry;
    md += "\n";
  }
  md += "\nIn parentheses: the range over the rounds.\n\n";

  md += "## Collectives: time = α + bytes / β\n\n"
        "| devices | collective | α (µs) | β (GB/s) | max relative error | "
        "α per round (µs) | β per round (GB/s) |\n"
        "|---|---|---|---|---|---|---|\n";
  std::string residuals =
      "## Relative error of each point (fit / measured − 1)\n\n"
      "| devices | collective | bytes | measured per round (ms) | error per "
      "round |\n"
      "|---|---|---|---|---|\n";
  for (const std::string &dev : deviceSets) {
    for (const auto &[key, rs] : groups) {
      const std::string &kind = key.second;
      if (key.first != dev || isCompute(kind)) {
        continue;
      }
      std::vector<std::pair<double, double>> points;
      std::map<int, std::vector<std::pair<double, double>>> perRound;
      for (const Row &r : rs) {
        points.push_back({r.bytes, r.median});
        perRound[r.round].push_back({r.bytes, r.median});
      }
      Fit all = fit(points);
      result["collectives"][dev][kind] = {{"alpha_s", all.alpha},
                                          {"beta_bytes_per_s", all.beta},
                                          {"max_rel_error", all.worst}};
      double aLo = INFINITY, aHi = -INFINITY, bLo = INFINITY, bHi = -INFINITY;
      for (const auto &[round, roundPoints] : perRound) {
        Fit f = fit(roundPoints);
        aLo = std::min(aLo, f.alpha);
        aHi = std::max(aHi, f.alpha);
        bLo = std::min(bLo, f.beta);
        bHi = std::max(bHi, f.beta);
      }
      md +=
          format("| %s | %s | %.0f | %.2f | %.0f%% | %.0f–%.0f | %.2f–%.2f |\n",
                 dev.c_str(), kind.c_str(), all.alpha * 1e6, all.beta / 1e9,
                 all.worst * 100, aLo * 1e6, aHi * 1e6, bLo / 1e9, bHi / 1e9);

      // One table row per size, its rounds side by side.
      std::vector<double> sizes;
      for (const Row &r : rs) {
        if (std::find(sizes.begin(), sizes.end(), r.bytes) == sizes.end()) {
          sizes.push_back(r.bytes);
        }
      }
      for (double b : sizes) {
        std::string times, errors;
        for (size_t i = 0; i < rs.size(); i++) {
          if (rs[i].bytes != b) {
            continue;
          }
          std::string sep = times.empty() ? "" : " / ";
          times += sep + format("%.3f", rs[i].median * 1e3);
          errors += sep + format("%+.0f%%", all.errors[i] * 100);
        }
        residuals += format("| %s | %s | %.0f KiB | ", dev.c_str(),
                            kind.c_str(), b / 1024) +
                     times + " | " + errors + " |\n";
      }
    }
  }

  std::ofstream json(dir + "/calibration.json");
  json << result.dump(2) << "\n";
  std::ofstream summary(dir + "/summary.md");
  summary << md << "\n" << residuals;
  if (!json || !summary) {
    std::cerr << "cannot write the results to " << dir << "\n";
    return EXIT_FAILURE;
  }
  std::cout << md;
  return 0;
}
