// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_KERNEL_API_ARM64_PTRACE_EMULATION_H_
#define BERBERIS_KERNEL_API_ARM64_PTRACE_EMULATION_H_
namespace berberis {
long PtraceForGuestLoongArch64(long request, long pid, long addr, long data);
}
#endif
