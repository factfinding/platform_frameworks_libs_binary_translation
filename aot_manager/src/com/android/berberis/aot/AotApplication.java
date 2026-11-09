/* Copyright (C) 2026 The Android Open Source Project
 * SPDX-License-Identifier: Apache-2.0 */
package com.android.berberis.aot;

import android.app.Application;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.Handler;
import android.os.Looper;
import android.os.UserHandle;
import com.android.internal.content.PackageMonitor;

/** System-process lifetime is independent of app UI and background broadcast limits. */
public final class AotApplication extends Application {
    private final PackageMonitor packages = new PackageMonitor(false) {
        @Override
        public void onSomePackagesChanged() {
            PackageReceiver.schedule(AotApplication.this);
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        // One coordinator owns the global inventory, including secondary users.
        if (UserHandle.myUserId() != UserHandle.USER_SYSTEM) return;
        // Android's PackageMonitor uses the PackageManager callback channel.
        // It does not depend on delivery through the general broadcast queue.
        packages.register(this, UserHandle.ALL, new Handler(Looper.getMainLooper()));
        IntentFilter users = new IntentFilter();
        users.addAction(Intent.ACTION_USER_ADDED);
        users.addAction(Intent.ACTION_USER_REMOVED);
        users.addAction(Intent.ACTION_USER_UNLOCKED);
        registerReceiverForAllUsers(new PackageReceiver(), users, null, null,
                Context.RECEIVER_EXPORTED);
        // Also reconcile after coordinator crashes/restarts, without waiting for boot.
        PackageReceiver.schedule(this);
    }
}
