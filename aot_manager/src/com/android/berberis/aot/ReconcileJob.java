/* Copyright (C) 2026 The Android Open Source Project
 * SPDX-License-Identifier: Apache-2.0 */
package com.android.berberis.aot;

import android.app.job.JobParameters;
import android.app.job.JobService;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.content.pm.UserInfo;
import android.net.LocalSocket;
import android.net.LocalSocketAddress;
import android.os.ParcelFileDescriptor;
import android.os.SystemProperties;
import android.os.UserManager;
import android.util.Log;
import java.io.File;
import java.io.FileDescriptor;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.TreeSet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Reconciles all users, shared UIDs, split APKs and extracted native libraries. */
public final class ReconcileJob extends JobService {
    private static final String TAG = "BerberisAotManager";
    // kSystemProtocol and sizeof(SystemRequest) in runtime/arm64/aot/system_service.h.
    // The broker also accepts the protocol 2 request (56 bytes) of older system images.
    private static final long PROTOCOL = 0x335359534f544142L;
    private static final int REQUEST_BYTES = 64;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    @Override
    public boolean onStartJob(JobParameters parameters) {
        executor.execute(() -> {
            boolean retry = false;
            try {
                if (SystemProperties.getBoolean("persist.berberis.aot_system", true)) reconcile();
            } catch (Exception error) {
                Log.w(TAG, "Package reconciliation deferred", error);
                retry = true;
            } finally {
                jobFinished(parameters, retry);
            }
        });
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters parameters) {
        // The single executor serializes any retry with an in-flight snapshot.
        return true;
    }

    @Override
    public void onDestroy() {
        executor.shutdown();
        super.onDestroy();
    }

    private static void add(TreeSet<String> rows, int uid, String path) throws IOException {
        if (path == null) return;
        File file = new File(path);
        if (!file.isFile() || Files.isSymbolicLink(file.toPath())) return;
        String canonical = file.getCanonicalPath();
        if (canonical.indexOf('\t') >= 0 || canonical.indexOf('\n') >= 0) {
            throw new IOException("Unexpected package path");
        }
        rows.add(uid + "\t" + canonical);
    }

    private static void libraries(TreeSet<String> rows, int uid, File directory, int depth)
            throws IOException {
        if (depth > 3 || Files.isSymbolicLink(directory.toPath())) return;
        File[] files = directory.listFiles();
        if (files == null) return;
        for (File file : files) {
            if (file.isDirectory()) libraries(rows, uid, file, depth + 1);
            else if (file.getName().endsWith(".so")) add(rows, uid, file.getPath());
        }
    }

    private void reconcile() throws IOException {
        TreeSet<String> rows = new TreeSet<>();
        PackageManager packages = getPackageManager();
        for (UserInfo user : getSystemService(UserManager.class).getUsers()) {
            for (PackageInfo info : packages.getInstalledPackagesAsUser(0, user.id)) {
                ApplicationInfo app = info.applicationInfo;
                if (app == null || (app.flags & ApplicationInfo.FLAG_INSTALLED) == 0) continue;
                add(rows, app.uid, app.sourceDir);
                if (app.splitSourceDirs != null) {
                    for (String split : app.splitSourceDirs) add(rows, app.uid, split);
                }
                if (app.nativeLibraryDir != null) {
                    libraries(rows, app.uid, new File(app.nativeLibraryDir), 0);
                }
                if (app.secondaryNativeLibraryDir != null) {
                    libraries(rows, app.uid, new File(app.secondaryNativeLibraryDir), 0);
                }
            }
        }
        String text = "BERBERIS-PACKAGES-1\n" + String.join("\n", rows) + "\n";
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        if (bytes.length > 8 * 1024 * 1024) throw new IOException("Package inventory exceeds protocol limit");
        File snapshot = File.createTempFile("aot-packages-", ".txt", getCacheDir());
        try {
            try (FileOutputStream output = new FileOutputStream(snapshot)) {
                output.write(bytes);
                output.getFD().sync();
            }
            try (ParcelFileDescriptor descriptor = ParcelFileDescriptor.open(snapshot,
                    ParcelFileDescriptor.MODE_READ_ONLY);
                    LocalSocket socket = new LocalSocket(LocalSocket.SOCKET_SEQPACKET)) {
                socket.connect(new LocalSocketAddress("berberis_aot", LocalSocketAddress.Namespace.RESERVED));
                int uid = socket.getPeerCredentials().getUid();
                if (uid != 1000 && uid != 0) throw new IOException("Unexpected compiler service owner");
                socket.setSoTimeout(30000);
                ByteBuffer request = ByteBuffer.allocate(REQUEST_BYTES).order(ByteOrder.LITTLE_ENDIAN);
                request.putLong(PROTOCOL).putLong(2);
                socket.setFileDescriptorsForSend(new FileDescriptor[]{descriptor.getFileDescriptor()});
                socket.getOutputStream().write(request.array());
                socket.setFileDescriptorsForSend(null);
                byte[] response = new byte[32];
                int count = socket.getInputStream().read(response);
                ByteBuffer reply = ByteBuffer.wrap(response).order(ByteOrder.LITTLE_ENDIAN);
                if (count != 32 || reply.getLong() != PROTOCOL || reply.getLong() != 4) {
                    throw new IOException("Compiler service rejected package inventory");
                }
            }
            Log.i(TAG, "Reconciled installed sources: " + rows.size());
        } finally {
            if (!snapshot.delete()) Log.w(TAG, "Could not remove inventory staging file");
        }
    }
}
