#
# Copyright (C) 2026 The Android Open Source Project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

include frameworks/libs/binary_translation/berberis_config.mk

PRODUCT_PACKAGES += $(BERBERIS_PRODUCT_PACKAGES_ARM64_TO_X86_64)

# The native LoongArch64 variant is disabled, so selecting librs_jni through
# handheld_system.mk does not install its independently named guest variant.
# ARM64 applications load this JNI library lazily through the native bridge.
PRODUCT_PACKAGES += librs_jni.native_bridge

# Override the disabled default from runtime_libart.mk.
PRODUCT_SYSTEM_PROPERTIES += \
    ro.dalvik.vm.native.bridge=libberberis_arm64.so \
    ro.dalvik.vm.isa.arm64=loongarch64 \
    ro.enable.native.bridge.exec=1 \
    ro.product.cpu.abilist=arm64-v8a,loongarch64,lp64d \
    ro.product.cpu.abilist32= \
    ro.product.cpu.abilist64=arm64-v8a,loongarch64,lp64d

PRODUCT_SOONG_NAMESPACES += frameworks/libs/native_bridge_support/android_api/libc

PRODUCT_ARTIFACT_PATH_REQUIREMENT_ALLOWED_LIST += \
    $(BERBERIS_DISTRIBUTION_ARTIFACTS_ARM64) \
    system/lib64/arm64/librs_jni.so

BUILD_BERBERIS := true
BUILD_BERBERIS_ARM64_TO_LOONGARCH64 := true

$(call soong_config_set,berberis,translation_arch,arm64_to_loongarch64)

# File-backed native-code translation: optional verity, automatic package lifecycle.
PRODUCT_PACKAGES += berberis_aot berberis_aot_worker BerberisAotManager \
    privapp-permissions-berberis-aot.xml
PRODUCT_SYSTEM_PROPERTIES += persist.berberis.aot_system=1 \
    persist.berberis.aot_fs_verity=auto
PRODUCT_ARTIFACT_PATH_REQUIREMENT_ALLOWED_LIST += \
    system/bin/berberis_aot \
    system/bin/berberis_aot_worker \
    system/etc/init/berberis_aot.rc \
    system/etc/permissions/privapp-permissions-berberis-aot.xml \
    system/priv-app/BerberisAotManager/BerberisAotManager.apk
