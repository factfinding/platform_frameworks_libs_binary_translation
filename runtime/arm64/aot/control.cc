// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "control.h"

#include <charconv>
#include <cstdio>

namespace berberis::aot {
namespace {
constexpr std::string_view kPolicyHeader = "BERBERIS-AOT-POLICY-1";
constexpr size_t kMaxPackageName = 255;

std::vector<std::string_view> Split(std::string_view line) {
  std::vector<std::string_view> fields;
  while (!line.empty()) {
    const size_t start = line.find_first_not_of(' ');
    if (start == std::string_view::npos) break;
    line.remove_prefix(start);
    const size_t end = line.find(' ');
    fields.push_back(line.substr(0, end));
    line.remove_prefix(end == std::string_view::npos ? line.size() : end);
  }
  return fields;
}

bool Keyword(std::string_view word) {
  if (word.empty() || word.size() > 32) return false;
  for (char c : word)
    if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '-') return false;
  return true;
}
}  // namespace

bool ParseWorkers(std::string_view text, unsigned* workers) {
  unsigned value;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size() || value < 1 ||
      value > kMaxCompileWorkers)
    return false;
  *workers = value;
  return true;
}

bool ValidPackageName(std::string_view name) {
  if (name.empty() || name.size() > kMaxPackageName) return false;
  bool segment_start = true;
  unsigned segments = 1;
  for (char c : name) {
    if (c == '.') {
      if (segment_start) return false;
      segment_start = true;
      ++segments;
      continue;
    }
    const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    const bool digit = c >= '0' && c <= '9';
    if (!letter && !(digit && !segment_start)) return false;
    segment_start = false;
  }
  // Android requires at least two segments for an application package, but
  // "android" itself (the framework, shared UID 1000) has one.
  return !segment_start && (segments > 1 || name == "android");
}

std::string FormatAotPolicy(const AotPolicy& policy) {
  std::string text(kPolicyHeader);
  text += "\nmode ";
  text += policy.mode == AotMode::kAll ? "all" : "selected";
  text += policy.paused ? "\npaused yes\n" : "\npaused no\n";
  text += "workers " + std::to_string(policy.workers) + "\n";
  if (!policy.system) text += "system off\n";
  for (const auto& [package, on] : policy.apps)
    text += "app " + package + (on ? " on\n" : " off\n");
  return text;
}

bool ParseAotPolicy(const std::string& text, AotPolicy* policy) {
  AotPolicy result;
  std::string_view rest(text);
  bool header = false, system = false;
  while (!rest.empty()) {
    const size_t end = rest.find('\n');
    if (end == std::string_view::npos) return false;  // Complete lines only.
    const std::string_view line = rest.substr(0, end);
    rest.remove_prefix(end + 1);
    if (!header) {
      if (line != kPolicyHeader) return false;
      header = true;
      continue;
    }
    const auto fields = Split(line);
    if (fields.size() == 2 && fields[0] == "mode" &&
        (fields[1] == "all" || fields[1] == "selected"))
      result.mode = fields[1] == "all" ? AotMode::kAll : AotMode::kSelected;
    else if (fields.size() == 2 && fields[0] == "paused" &&
             (fields[1] == "yes" || fields[1] == "no"))
      result.paused = fields[1] == "yes";
    else if (fields.size() == 2 && fields[0] == "workers") {
      if (!ParseWorkers(fields[1], &result.workers)) return false;
    } else if (fields.size() == 2 && fields[0] == "system" && !system &&
               (fields[1] == "on" || fields[1] == "off")) {
      result.system = fields[1] == "on";
      system = true;
    } else if (fields.size() == 3 && fields[0] == "app" && ValidPackageName(fields[1]) &&
               (fields[2] == "on" || fields[2] == "off")) {
      if (!result.apps.emplace(std::string(fields[1]), fields[2] == "on").second) return false;
    } else {
      return false;
    }
  }
  if (!header) return false;
  *policy = std::move(result);
  return true;
}

std::map<uint32_t, std::vector<std::string>> ParsePackagesList(const std::string& text) {
  std::map<uint32_t, std::vector<std::string>> result;
  std::string_view rest(text);
  while (!rest.empty()) {
    const size_t end = rest.find('\n');
    const std::string_view line = rest.substr(0, end);
    rest.remove_prefix(end == std::string_view::npos ? rest.size() : end + 1);
    const auto fields = Split(line);
    uint32_t id;
    if (fields.size() < 2 || !ValidPackageName(fields[0])) continue;
    auto [ptr, error] = std::from_chars(fields[1].data(), fields[1].data() + fields[1].size(), id);
    if (error != std::errc() || ptr != fields[1].data() + fields[1].size()) continue;
    result[id % 100000].emplace_back(fields[0]);
  }
  return result;
}

AotDecision DecideCompile(const AotPolicy& policy, const std::vector<std::string>& packages) {
  bool compile = packages.empty() && policy.mode == AotMode::kAll;
  for (const auto& package : packages) {
    auto app = policy.apps.find(package);
    if (app != policy.apps.end() && app->second) return AotDecision::kPriority;
    if (app == policy.apps.end() && policy.mode == AotMode::kAll) compile = true;
  }
  return compile ? AotDecision::kQueue : AotDecision::kSkip;
}

const char* AppPolicyName(const AotPolicy& policy, const std::string& package) {
  auto app = policy.apps.find(package);
  return app == policy.apps.end() ? "default" : app->second ? "on" : "off";
}

bool ParseControlCommand(std::string_view text, ControlCommand* command) {
  if (text.size() > 1024) return false;
  if (!text.empty() && text.back() == '\n') text.remove_suffix(1);
  if (text.find('\n') != std::string_view::npos) return false;
  const auto fields = Split(text);
  if (fields.empty() || !Keyword(fields[0])) return false;
  ControlCommand result{std::string(fields[0]), {}};
  for (size_t i = 1; i < fields.size(); ++i) {
    if (!Keyword(fields[i]) && !ValidPackageName(fields[i])) return false;
    result.args.emplace_back(fields[i]);
  }
  *command = std::move(result);
  return true;
}

std::string JsonString(std::string_view text) {
  std::string result = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      result += '\\';
      result += char(c);
    } else if (c < 0x20 || c >= 0x7f) {
      // Escape every non-ASCII byte: the input need not be valid UTF-8.
      char escaped[8];
      snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      result += escaped;
    } else {
      result += char(c);
    }
  }
  return result + "\"";
}
}  // namespace berberis::aot
