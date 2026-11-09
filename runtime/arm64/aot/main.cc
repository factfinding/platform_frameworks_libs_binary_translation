// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
// Keep the compiler and runtime helper layout in the shared runtime image.
extern "C" int BerberisAotMain(int argc, char** argv);
int main(int argc, char** argv) {
  return BerberisAotMain(argc, argv);
}
