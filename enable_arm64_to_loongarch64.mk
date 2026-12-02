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

# The translation settings of the configuration validated on the LA64 test
# device (library 83cbb22d, 2026-12-01; DEVICE.md records when each switch was
# measured and made persistent there). Without them an installation runs the
# translator's defaults, which leave every optimization switch off. Host
# properties (waydroid.cfg [properties]) still take precedence.
PRODUCT_SYSTEM_PROPERTIES += \
    berberis.mode=lite-translate-or-interpret \
    berberis.unified_native=1 \
    berberis.integer_ir=1 \
    berberis.region_bundles=1 \
    berberis.fallback_monitor=0 \
    berberis.code_cache=1 \
    berberis.code_cache_disk_mb=0 \
    berberis.code_cache_install_ahead=1 \
    berberis.code_cache_memory_mb=64 \
    berberis.code_cache_prewarm=1 \
    berberis.background_gear_up=1 \
    berberis.aot_function_units=1 \
    berberis.aot_profile_units=1 \
    berberis.bitwise_fp_skip_fcsr=1 \
    berberis.call_return_frequency=1 \
    berberis.callee_saved_gprs=1 \
    berberis.chained_fp_mode=1 \
    berberis.compact_branches=1 \
    berberis.data_recovery=1 \
    berberis.dead_parameters=1 \
    berberis.deferred_fpsr_flags=1 \
    berberis.eager_fp_environment=1 \
    berberis.fp_memory_direct=1 \
    berberis.fp_result_insert=1 \
    berberis.fp_special_fallback=1 \
    berberis.fpcr_flag=1 \
    berberis.george_coalescing=1 \
    berberis.home_residency=1 \
    berberis.home_values=1 \
    berberis.host_libm=1 \
    berberis.host_mask_cache=1 \
    berberis.known_zero_upper=1 \
    berberis.lazy_flags=1 \
    berberis.lazy_fp_upper=1 \
    berberis.lazy_fpsr=1 \
    berberis.lbt_across_fp=1 \
    berberis.leaf_host_calls=1 \
    berberis.loop_frequency_allocation=1 \
    berberis.narrow_results=1 \
    berberis.native_fp=1 \
    berberis.native_fp_fixed=1 \
    berberis.native_fp_round=1 \
    berberis.native_fp_step=1 \
    berberis.native_fp_vconvert=1 \
    berberis.native_fz=1 \
    berberis.native_ties_away=1 \
    berberis.native_ucvtf64=1 \
    berberis.pc_relative_addresses=1 \
    berberis.region_optimization=1 \
    berberis.region_tails=1 \
    berberis.short_dispatch=1 \
    berberis.sink_pure_nodes=1 \
    berberis.spill_slot_coalescing=1 \
    berberis.trivial_parameters=1 \
    berberis.unread_destination=1

PRODUCT_ARTIFACT_PATH_REQUIREMENT_ALLOWED_LIST += \
    system/bin/berberis_aot \
    system/bin/berberis_aot_worker \
    system/etc/init/berberis_aot.rc \
    system/etc/permissions/privapp-permissions-berberis-aot.xml \
    system/priv-app/BerberisAotManager/BerberisAotManager.apk
