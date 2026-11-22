// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_CONTROL_H_
#define BERBERIS_RUNTIME_ARM64_AOT_CONTROL_H_

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace berberis::aot {
// Compile policy of the system AOT broker, kept in <store>/policy. It survives
// library updates, so after a new build only the chosen applications rebuild.
//
// - kAll compiles every installed source except those of applications set off.
// - kSelected compiles only sources of applications set on.
// - paused starts no compiler (system or private) and stops the running ones;
//   their jobs are queued again on resume.
//
// A source shared by several packages (shared UIDs, several users) follows the
// most permissive of them. Applications set on are compiled first. Existing
// artifacts keep serving lookups either way; clearing removes them.
//
// - system (on by default) compiles the guest system libraries of the native
//   bridge (/system/lib64/arm64 and the guest linker), first and in either
//   mode: every ARM64 application loads them. Only "system off" is written,
//   so a library without this line still reads a default policy.
enum class AotMode { kAll, kSelected };
// Concurrent system compilers. Each compiles one source (an ELF or an APK
// slice), so an application's libraries can compile side by side. Compilers
// only use idle CPU, but they still share cores (SMT siblings), caches and
// memory bandwidth with applications, so the default stays at one.
inline constexpr unsigned kMaxCompileWorkers = 4;
struct AotPolicy {
  AotMode mode = AotMode::kAll;
  bool paused = false;
  unsigned workers = 1;
  bool system = true;
  std::map<std::string, bool> apps;  // true: on, false: off.
};
std::string FormatAotPolicy(const AotPolicy& policy);
// Rejects unknown lines, invalid package names and duplicates.
bool ParseAotPolicy(const std::string& text, AotPolicy* policy);

// Android package names: dot-separated Java identifiers.
bool ValidPackageName(std::string_view name);
// A decimal worker count in [1, kMaxCompileWorkers].
bool ParseWorkers(std::string_view text, unsigned* workers);

// /data/system/packages.list: "<package> <app id> ..." -> app id -> packages.
std::map<uint32_t, std::vector<std::string>> ParsePackagesList(const std::string& text);

enum class AotDecision { kSkip, kQueue, kPriority };
// Ignores `paused`: the caller decides whether to start jobs. An empty package
// list (an inventory race) follows the mode.
AotDecision DecideCompile(const AotPolicy& policy, const std::vector<std::string>& packages);
const char* AppPolicyName(const AotPolicy& policy, const std::string& package);

// One request line: a verb and space-separated arguments, each a package name
// or a lower-case keyword.
struct ControlCommand {
  std::string verb;
  std::vector<std::string> args;
};
bool ParseControlCommand(std::string_view text, ControlCommand* command);

// A JSON string literal for arbitrary bytes (paths are not guaranteed UTF-8).
std::string JsonString(std::string_view text);
}  // namespace berberis::aot
#endif
