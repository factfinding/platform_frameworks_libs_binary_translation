/* Copyright (C) 2026 The Android Open Source Project
 * SPDX-License-Identifier: Apache-2.0 */
package com.android.berberis.aot;

import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.content.BroadcastReceiver;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;

/** Broadcasts are only wakeups; the authoritative state is always PackageManager. */
public final class PackageReceiver extends BroadcastReceiver {
    static final int RECONCILE_JOB = 0x424154;
    static final int PERIODIC_JOB = 0x424155;

    @Override
    public void onReceive(Context context, Intent intent) {
        schedule(context);
    }

    static void schedule(Context context) {
        JobScheduler scheduler = context.getSystemService(JobScheduler.class);
        ComponentName component = new ComponentName(context, ReconcileJob.class);
        scheduler.schedule(new JobInfo.Builder(RECONCILE_JOB, component)
                .setMinimumLatency(1000).setOverrideDeadline(30000)
                .setBackoffCriteria(30000, JobInfo.BACKOFF_POLICY_EXPONENTIAL).build());
        if (scheduler.getPendingJob(PERIODIC_JOB) == null) {
            scheduler.schedule(new JobInfo.Builder(PERIODIC_JOB, component)
                    .setPeriodic(15 * 60 * 1000).setPersisted(true).build());
        }
    }
}
