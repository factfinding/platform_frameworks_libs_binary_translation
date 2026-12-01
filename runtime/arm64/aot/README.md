# ARM64 → LoongArch64 mapped AOT

This is a file-backed AOT path alongside the existing Lite JIT and interpreter.
The LA64 product enables the system broker by default; a same-UID private adapter
is also available for development. It uses Berberis's own decoder, analyses, register allocation and
instruction lowering. It does not contain Apple code or depend on Rosetta.

## Components

- `GuestCodeView` separates guest virtual addresses from immutable input bytes.
  Every LA64 decode/analysis/emission pass uses this view when supplied. Existing
  JIT callers can continue reading live guest memory. Offline compilation requires
  an explicit target HWCAP and symbolic references and rejects profiling counters.
- `lite_codegen_options.h` is the single ordered option schema shared by the
  persistent JIT cache and AOT compatibility key. `runtime_image_identity.h`
  supplies the common runtime build-ID/helper-address provenance check.
- `compiler.cc` reads an ARM64 ELF snapshot, discovers roots from its entry,
  function symbols in the section headers, the dynamic segment (DT_INIT/DT_FINI,
  init/fini arrays including their RELATIVE relocation addends, and functions
  exported through DT_HASH/DT_GNU_HASH, for libraries without section headers)
  and explicit nonzero entry addresses, then follows direct successors.
  Each unit is independently callable and includes the complete analysis window.
  Unsupported roots stay with the JIT/interpreter. A supported prefix can still
  be emitted. No guest constructors or instructions run in the compiler.
- `format.cc` defines compatibility, checked I/O, identity and the LA64 binding
  load encoder. File/index/count offsets are 64 bit. Unit offsets are local to a
  code window. Code windows are appended as needed; there is no aggregate code
  size or speculative installation quota.
- `loader.cc` maps the index read-only. A first lookup maps the containing code
  window directly from the file as RX, with a separate private anonymous RW
  binding table. The kernel can reclaim clean code pages. Binding and recovery
  registration happen only for requested units. The anonymous JIT code pool is
  not charged or populated with copies of AOT machine code. With
  `berberis.data_recovery`, a recovery target with bit 0 set is the unit's
  shared recovery tail, whose table the signal handler reads; the loader checks
  its link and table header first (`optimizing_translator/recovery_table.h`).
- `runtime.cc` resolves file-backed executable PCs, validates the entire source
  dependency window and returns a code piece through the existing translation
  ownership/invalidation/publication protocol. Misses leave the JIT path intact.
- `service.cc` provides an independent same-UID Unix socket service and a manual
  compiler command. The client sends a descriptor and a profile, never output
  paths or process pointers. One forked worker builds at a time. Staging files
  become read-only and are atomically renamed only after complete generation and
  syncing. A store lock permits safe restart after a stale socket is left behind.

## App-owned extracted and downloaded libraries

The system runtime automatically classifies a file-backed executable source owned
by the current app UID as a private source. Discovery occurs on first translation
lookup, including Native Bridge APK extraction paths and downloaded ELF libraries;
there is no directory scan, path registration or app integration requirement.
Only regular read-only descriptors are accepted. Peer credentials, exact file
ownership and current installed UID membership are checked by the broker. Normal
app UIDs (including their Android user prefix) are supported; isolated/system UIDs
and anonymous or non-ELF mappings keep their existing fallback path.

`private_service.cc` maintains a separate asynchronous pipeline. A nobody worker
copies the file, hashes it, rereads the original and checks inode timestamps/size
for stability. The broker then closes every writable snapshot descriptor and
passes a read-only snapshot to the compiler. Original source identity and package
generation are checked again before publication. No guest code is executed.
A moving source or failed job leaves the consumer on JIT and is retried with
backoff; copying/hashing/compilation never run in the foreground consumer or the
broker request handler. Loader content and live analysis-window validation still
apply, including the existing guest mapping/invalidation protocol. Already
executing frames and immutable code mappings are not forcibly unmapped.

Private namespaces use the full UID plus a digest of its registered installed
source identities. Package replacement, removal and UID recycling invalidate the
old namespace. Artifacts are keyed by full-file SHA-256 and compiler/runtime
configuration within that namespace. A bounded metadata identity lookup points
to the content artifact: a new path/inode is first snapshotted in the background,
then identical content reuses the same artifact without recompilation. It may
therefore use JIT on its first execution at a new identity. Changed content gets
a new artifact; stale aliases cannot match its changed kernel file identity.
Private output is never shared with another UID or promoted to installed-APK trust.
APK extractions currently use this private pipeline, not cross-store deduplication.

The broker owns mode-0700 directories and mode-0400 published files. Consumers
receive only read-only artifact FDs. The source app can continue owning/writing its
cache files; it cannot edit the broker's snapshots or outputs. SELinux source rules
add descriptor use/read/getattr only, without app-data directory traversal/open.
Kernel denials remain authoritative and fall back to JIT; no security mode changes.
fs-verity uses the same auto/off publication policy as installed-package AOT.

There is one private worker, at most 64 queued descriptors (4 queued per UID), a
2-GiB per-worker writable-data memory limit (preserving Android CFI address
reservations) and the CPU budget and retry policy described under "Compile
budgets and retries". Snapshot creation preserves a 256-MiB free-disk reserve.
These are job/control resource protections, not a 64-MiB aggregate AOT code limit;
resource-limited sources continue through JIT. Long-term disk-pressure eviction
and adaptive merging of newly discovered entry roots remain separate work.

## Binding and invalidation contract

A recorded four-instruction `Li` is rewritten offline to:

```
pcalau12i rd, binding_page_delta
ld.d     rd, rd, binding_page_offset
nop
nop
```

The encoded displacement depends only on the code-window layout. The on-disk
machine code contains no app PCs, dispatch slot pointers or runtime ASLR addresses.
The loader fills bindings from symbolic guest offsets, dispatch slots/table, and
runtime-image-relative helper/data offsets. A nonmatching runtime build ID,
codegen profile or target HWCAP rejects the artifact. The worker must dynamically
link the same `libberberis_arm64.so` as its consumers; rebuilding that DSO invalidates
old artifacts, including after code layout changes.

The source digest is checked in bounded-size reads. Each requested unit additionally
requires matching backing-file identity, a read-only executable source mapping,
identical live/file/snapshot bytes, intact code checksum and a current invalidation
epoch. The full analysis window participates in invalidation, even when the emitted
region stops earlier. Guest remaps, source changes and configuration mismatches
fall back to JIT. Publication remains inside `TranslationCache`; a concurrent
invalidator can reject a prepared result.

A unit's passed byte check is kept while the invalidation epoch and the source
file's size and times hold. With `berberis.aot_rejection_cache=1` (default off)
a failed check is kept the same way: the other entries of a unit whose live code
differs from the file, because an app restores or patches it in memory, then
miss as `source bytes (known)` instead of copying and comparing the unit again
with the AOT mutex held.

Backing-file identity means the inode the mapping reports and the device too,
except on overlayfs (`source_identity.h`, `berberis.overlay_identity`, default
on; 0 compares devices exactly). Waydroid's `/system` and `/vendor` are overlays
of an erofs image under an ext4 upper layer: a mapping reports the overlay's own
device, while fstat of the path reports a pseudo device of the file's layer, and
every mount allocates both anew. Keys
(`FileKey`, `ProfileKey`) and persistent JIT identities therefore leave the
device out for files on overlayfs, and a unit still compares the bytes.

Normal fork inherits immutable code and private COW bindings. The existing libc
and raw guest-fork hooks also quiesce the AOT registry. The combined libc hooks
are registered when the runtime is loaded, before Zygote's first fork, even if
no guest translation or persistent-cache access has occurred. Lazy registration
alone would leave that first child with the parent's AOT PID and force JIT for
its entire lifetime. A fresh-exec/cold-fork regression covers this ordering.
A different-PID `CLONE_VM`
caller bypasses it. Mapped executable windows and recovery addresses are retained
for process lifetime, like current JIT code allocations. Deleting a disk artifact
must not unmap code used by active frames or signal recovery. Reclaiming virtual
mappings will require a separate quiescence protocol.

## Android system integration

The product includes `berberis_aot`, `berberis_aot_worker`, the platform-signed
privileged `BerberisAotManager`, and its permission allowlist. `berberis_aot.rc`
starts the broker at `post-fs-data`, under UID 1000 with only SETUID/SETGID.
Android init owns `/dev/socket/berberis_aot` and restarts a failed service.
The repository `/data/misc/berberis-aot` is mode 0700. Consumers receive read-only
artifact descriptors over authenticated SOCK_SEQPACKET/SCM_RIGHTS IPC; they never
traverse the repository. A lookup waits at most 20 ms for the broker response,
not for compilation, then continues with JIT on a miss or unavailable service.

The package manager component is a persistent system application with no UI. Its
owner-user process registers PackageManager `PackageMonitor` callbacks for all
users and runtime receivers for user events. Package changes use the platform
callback channel instead of depending on the general broadcast queue. It wakes on locked/normal boot, package add/replace/remove/change,
user changes and coordinator restart. It debounces work through JobScheduler and also
reconciles every 15 minutes. It queries PackageManager for all installed users,
split APKs and extracted libraries; broadcast extras are not trusted inventory.
A full snapshot of UID/path memberships is persisted atomically by the broker.
Shared UIDs and multiple users retain an artifact until its source loses its last
membership. Every request also checks the current installed pathname/inode, so a
replaced source is rejected even before its package event arrives. A restart
reloads the snapshot; stale source identities and orphan artifacts are collected.
Unlinking an old artifact does not unmap executable code in an existing process.

Sources can be standalone ARM64 ELFs or stored, 4 KiB-aligned ARM64 library slices
inside APKs. APK entries are compiled without extraction and identified by the
container inode plus offset/length. Digests cover the ELF slice. Compressed native
libraries use the package installer's extracted ELF paths. Source paths are
restricted to `/data/app`, `/system`, `/system_ext`, `/product`, `/vendor` and
`/apex`; adopted-storage paths currently fall back to JIT.

Compilation is serialized in a separate executable, dynamically linked to the
same runtime DSO as its consumers. The child drops to UID/GID 65534, clears
permitted/effective/inheritable/ambient capabilities, enables no-new-privileges,
disables dumpability/core files and applies its CPU budget (see below). It only
receives source/output fds. SELinux gives it no repository traversal/open or
execution permission. The broker validates current package identity again after
compilation, syncs, closes all writable descriptors, optionally enables verity,
changes the artifact to 0400, atomically publishes it and syncs the directory.
Compiler failure, disk exhaustion or a missing service leave execution on JIT.

Compiler and snapshot children only use otherwise idle CPU time. The broker
creates `berberis_aot` directly below the cgroup v2 root with `cpu.idle=1`, and
each child joins it before dropping its UID. After exec it switches to
`SCHED_IDLE`, nice 19 and the idle I/O class. A nice value alone does not help:
Android places every process in its own `apps/…/pid_N` or `system/…/pid_N` leaf,
and cgroup v2 normalizes weights at each level, so a niced compiler still holds a
full top-level share against applications (and a multi-threaded app spreads its
one share across its CPUs). Without a writable cgroup v2 root with the cpu
controller, children stay in the broker's group with `SCHED_IDLE`. SMT siblings
are still shared when logical CPUs are free; no scheduling policy prevents that.

### Compile budgets and retries

A compiler's `RLIMIT_CPU` bounds the work wasted on an input that cannot finish;
it does not protect applications, which the idle scheduling above already does.
A fixed 300-second budget made every large library (game `libil2cpp.so`,
Chromium's `libchrome.so`) fail at the same point, and both pipelines then
restarted it from scratch: the system broker on every 15-minute reconciliation,
ahead of sources that had never been tried, and the private broker 30 seconds
later, copying the snapshot again each time.

- **Budget** (`CompileCpuBudget`): at least 300 s, otherwise 6 CPU seconds per
  MiB of compiled bytes (the APK slice or the whole ELF; a 176.7 MiB
  `libil2cpp.so` measured 601 s and 518 MiB peak RSS), doubled after each
  failure of the same job, at most 4 h. The soft limit raises SIGXCPU, which is
  reported as `cpu-budget`; the hard limit 5 s later is a SIGKILL backstop.
- **Version 2** (`berberis.aot_function_units`) compiles whole functions with
  more expensive allocation, so its budget follows the executable segments of
  the range instead (`FunctionUnitCpuBudget`, 20 CPU seconds per MiB, at
  least 300 s, doubled after each failure, at most 4 h). A profile-selected
  range compiles only part of them and stays well within it.
- **System retries**: a failed job writes `<key>.fail` (`source id`, failure
  count, time, reason) beside its would-be artifact. Reconciliation skips it for
  1 h after the first failure, then 4 h, 16 h, ... up to a week, and queues due
  retries after all new jobs, fewest failures first. The key covers the source
  identity, compile profile and runtime build, so a replaced source or a new
  library starts afresh; garbage collection removes records of departed sources,
  and a successful publication removes the record. A replaced source is not
  counted as a failure.
- **No entry points**: a worker that finds no root producing a unit exits with
  status 3 (`no-entry-points`). Examples are a Flutter/Dart AOT snapshot
  (`libapp.so`, which exports only `_kDart*` data symbols) and stub libraries
  without exported functions. The result is deterministic for the key, so a job
  without an entry address never repeats it, while a consumer lookup, which
  carries the guest address it is translating, is queued at once as new work.
  A lookup job that also finds nothing is an ordinary failure with the usual
  delay.
- **Private retries**: in memory per job name; the wait grows from 30 s by a
  factor of four up to a day, and each retry gets the larger budget.
- Failures are logged to logcat because init discards the broker's stderr: the
  broker logs `berberis-aot: compile of PATH failed (reason, attempt N, CPU
  budget S s)`, and the worker logs its own error with the source, range and
  entry (`berberis-aot: worker failed on ...`).

The system store accepts only its current system-owned codegen/HWCAP profile;
process-local experimental profiles fall back to JIT or the private adapter. This
prevents consumers from generating arbitrary profile variants in a shared store.
Pending compilation metadata is bounded to 1024 jobs; excess demand uses JIT and
can be retried by demand or the next reconciliation. This is not an artifact
capacity limit, and the deduplication set contains only queued/active work.

### Profile-selected functions

Version 2 artifacts (`berberis.aot_function_units`) compile every function of a
range with at most 32 MiB of executable segments. A game library can be ten
times larger while an application executes a small part of it (Genshin's
`libyuanshen.so`: 318 MiB of code, 32.8 MiB in executed functions). With
`berberis.aot_profile_units=1` such a range is compiled only for the functions
its consumers executed:

- A consumer lookup that misses in a large installed range precedes a JIT
  translation there. The consumer collects these file offsets per range and
  sends them in batches (at 4096 offsets, or with the first miss 30 s after the
  previous batch; at most 8192 per message) with `Operation::kProfile`: the
  source descriptor and range in the request, the offsets in a second message.
  It reads no reply.
- The broker checks the peer and the source like a lookup, keeps the offsets
  that lie in the range's executable segments and merges them into
  `<profile key>.profile` (at most 2^20 offsets). The key names the file
  identity and range only, so profiles survive a new runtime library.
- A large range is not compiled before its profile has 1024 offsets. The worker
  receives the stored profile and compiles the functions (bounded by
  `.eh_frame_hdr`) that contain its offsets, without following their branch and
  call targets.
- The profile is compiled again once it has doubled since the last compile, or
  has grown and then rested for 10 minutes. The new artifact replaces the old
  one for processes started afterwards.
- `ctl clear` removes the package's profiles; `ctl rebuild` keeps them.
  `ctl status` reports `profile_offsets` and `profile_compiled` per package,
  and `profile_waiting`: large ranges with no artifact yet, waiting for enough
  profile (they count in `jobs` but are neither queued nor failed).

For private test brokers and their consumers, the environment (only) lowers
the limits: `BERBERIS_AOT_PROFILE_MIN_BYTES` (32 MiB), `_MIN_OFFSETS` (1024)
and `_BATCH` (4096).

### Guest system libraries

Every ARM64 application loads the native bridge's guest system libraries: the
ARM64 builds of libc, libm, libdl, liblog, libz, libc++ and the other
`/system/lib64/arm64/*.so` files, and the guest linker
`/system/bin/arm64/linker64` (the proxy libraries' stubs are among them too).
They belong to no package, so the package inventory never listed them, and
each application translated them again into its own JIT cache. The broker adds
them to every inventory itself (`kSystemSourceDirectory`; the linker is named
because system cannot list `/system/bin/arm64`, root:shell 0751). Their
artifacts live in the same store and serve any UID, since every application
can read the libraries; all processes map the same artifact pages. A new
system image changes their file identities and a new library their keys, so
both rebuild them. They follow the `system` policy below and compile first.

### Compile policy and control

A library update invalidates the whole system store, and compiling every installed
ARM64 source again takes hours and tens of GiB. `<store>/policy` (control.h)
narrows that work and survives library updates:

- `mode all` (the default without a policy file) compiles every source except
  those of applications set off; `mode selected` compiles only sources of
  applications set on. `paused yes` starts no system or private compiler.
- `app PACKAGE on|off` overrides one application; on also means first in the
  queue. A shared source (shared UIDs, several users) follows its most
  permissive package. Package names come from `/data/system/packages.list`.
- Off stops new compiles only; existing artifacts keep serving lookups until
  they are cleared. Consumer lookups follow the same policy.
- `system on|off` (on by default) covers the guest system libraries (below),
  in either mode and before everything else. Only `system off` is written, so
  a library that predates the line still reads a default policy.
- `workers N` (1–4, default 1) runs N system compilers at once. Each compiles
  one source (an ELF or an APK slice), so an application's libraries compile
  side by side. Compilers only use idle CPU but share SMT siblings, caches and
  memory bandwidth with applications. Lowering the count lets running
  compilers finish.
- Within one version 2 compile, `berberis.aot_compile_threads` (1–8, default
  4; read by each system worker) threads compile the function windows, so one
  large library no longer takes a single CPU's time. The windows are planned
  first (they depend only on the function table and static branch targets),
  then compiled in batches of 64 whose units are appended in window order.
  Every window of a batch starts from the shared FP helper plan of the batches
  before it, and their additions join it in window order, so the artifact is
  the same for any thread count. The threads inherit the worker's idle
  scheduling, and its `RLIMIT_CPU` budget counts them all. Private compiles
  stay single-threaded to bound memory.

`Operation::kControl` accepts one command line through a pipe from root, system
or shell and replies with a JSON document in a memfd. `berberis_aot ctl` is the
client:

```
berberis_aot ctl status                      # per package and global state
berberis_aot ctl mode all|selected
berberis_aot ctl pause|resume
berberis_aot ctl workers 1-4
berberis_aot ctl app PACKAGE on|off|default
berberis_aot ctl system on|off               # the guest system libraries
berberis_aot ctl clear PACKAGE [aot|jit|all] [stop]
berberis_aot ctl clear system                # their artifacts only
berberis_aot ctl rebuild PACKAGE|system      # clear, then compile first
```

Status lists, per package, its sources, compile jobs, published artifacts and
bytes, queued, failed and no-entry-point jobs with their reasons, and private
artifacts; the same for the guest system libraries under `system`, with its
policy; globally the store size, free space, queues and the running system
and private jobs with CPU time and budget (`system` marks a running guest
system library). The broker reads a compiler's CPU
time from its process CPU-time clock (all threads): Android mounts /proc with
`hidepid=invisible`, so outside the readproc group `/proc/PID/stat` of a child
running as nobody does not exist. Run as root, the client also reports
and clears the per-application JIT caches (`code_cache/berberis-la64`); it
refuses while the application runs unless `stop` force-stops it first.
`BERBERIS_AOT_SYSTEM_SOCKET` points the client at a private test broker.

Workers run as nobody and the broker (system, without CAP_KILL) cannot signal
them. Pause, clear, rebuild and a policy change cancel a running compiler by
closing the write end of a pipe whose read end the worker polls every 16 units
(`AotBuildOptions::cancel_fd`); a private snapshot copy finishes and is
discarded. A cancelled job is not a failure, and the queues are rebuilt when it
has exited.

`system/sepolicy/private/berberis_aot.te` defines separate broker/worker domains,
source access, the socket, read-only consumer mappings and fs-verity ioctl
allowlists. `coredomain.te` adds narrowly scoped `/vendor/app` source-reading
exceptions, like the existing ART compiler. Sensitive domains that cannot execute
data files, isolated applications and SDK sandboxes retain their existing
restrictions and use JIT. Build the platform policy with the product; merely
copying the executable onto an older enforcing image is insufficient.

### Automatic SELinux adaptation

SELinux always follows the system's existing mode. There is no translator
`selinux=off` override, and no call to setenforce, policy loading, domain
relabeling or filesystem remounting. Disabled and Permissive systems can use
both AOT and JIT with the same UID, source-validation and file-permission checks.
Enforcing systems additionally apply the installed platform policy. Failed AOT
access/mapping uses the existing JIT fallback, which must also be permitted by
the system policy. No denied file is copied into executable memory to bypass it.

`berberis_aot selinux-status` prints a read-only diagnostic snapshot. The broker,
worker and private compiler/service log their startup mode to logcat and stderr;
consumers log once per process to logcat, including after a supported fork.
`selinux=disabled|permissive|enforcing|unknown`, `scope=global`,
`policy=follow-system`, `mode_change=never` and `detect_errno` describe the
observation. Global Enforcing is not proof that an individual domain is enforcing.
Detection reads a verified selinuxfs enforce file at the Android standard or
legacy mount. A missing mount is only Disabled when readable `/proc/filesystems`
also confirms selinuxfs is absent. Hidden mounts, permission/I/O errors and
malformed values produce Unknown; they do not prevent translation or relax checks.
Consumer permissions are not expanded merely to obtain diagnostics.

EACCES/EPERM at system connection, source/private-artifact open, index mapping or
code-window mapping logs the operation and JIT fallback, at most once per
operation per process. These failures resample the current mode, preserve errno,
and are not falsely attributed to SELinux: DAC and noexec mounts can also deny
access. The diagnostic mode is never used to authorize an operation and is not
polled on every translated block. fs-verity auto/off remains independent.

`AotSelinuxTest.*` covers all four observations, hidden mounts, unavailable or
malformed interfaces, permission errors, mode changes, errno preservation and
bounded logging without changing the test machine's security mode. The test
module is already included in `runtime/arm64/TEST_MAPPING`.

### Optional fs-verity

`persist.berberis.aot_fs_verity` defaults to `auto`; set it to `off` to skip
verity for new publications. `BERBERIS_AOT_FS_VERITY` overrides the property for
private tests. The setting is reread for each publication, without restarting the
broker. Use `setprop persist.berberis.aot_fs_verity auto` to restore probing.

Auto tries the actual target inode, covering kernel, filesystem and superblock
support. Only EOPNOTSUPP, ENOTTY and ENOSYS select ordinary read-only publication.
Permission, integrity, space and invalid-argument errors fail that publication;
they are not interpreted as absence of support. The Merkle block size is set
explicitly to the smaller of the host page and filesystem block sizes. No kernel
configuration-file parser, filesystem conversion, partition formatting or
libfsverity command-line dependency is required.

A broker-owned metadata marker records whether an artifact was sealed. A sealed
artifact must still pass FS_IOC_MEASURE_VERITY on use, even after switching to
`off`; loss of its protected state cannot silently downgrade it. fs-verity
provides immutability and page-in integrity, not publisher authentication by
itself. Trust in the artifact producer comes from the UID/SELinux/descriptor
boundary and repository ownership. Without verity, source/configuration/index/
code validation and this access-control boundary remain in place, but there is
no kernel Merkle-tree checking of later disk reads. Late corruption of an already
mapped verity page can cause SIGBUS; this is not a transparent recovery guarantee.

The old 64 MiB JIT-cache installation setting does not constrain this repository
or its file-backed mappings. The 8 MiB package manifest bound limits control
metadata only. Disk space, address space, binding metadata and CPU resources are
still finite; there is no claim of unlimited resources. Old source/build entries
are collected, but disk-pressure LRU policy and virtual-mapping reclamation remain
future work.

## Build and private development

Build `libberberis_arm64`, `berberis_aot`, `berberis_aot_worker`,
`BerberisAotManager`, `selinux_policy`, and
`berberis_runtime_arm64_loongarch64_tests` with the LA64 product configuration.
The compiler tool is a separate binary dynamically linked to the runtime DSO.

Run the service under the **same UID** as the consuming process, using a private
mode-0700 directory. For a private candidate test, place the tool and candidate DSO
in a private test directory and set `LD_LIBRARY_PATH` to it for both processes.

```
berberis_aot serve /absolute/private/store
# Or generate synchronously before launching the application:
berberis_aot compile /absolute/input.so /absolute/private/store [ENTRY_VADDR ...]
```

`compile` defaults to the mapped hot tier with integer IR and forward links enabled.
`--flags=NUMBER` supplies the explicit option mask from `kLiteCodegenOptions`; the
service automatically receives the consumer's actual profile. Entry arguments are
ELF virtual addresses, not runtime ASLR addresses or file offsets.

Consumer configuration (read at process startup):

- `BERBERIS_AOT_DIR` / `berberis.aot_dir`: absolute private store path; if absent,
  use the system broker.
- `BERBERIS_AOT_SYSTEM` / `persist.berberis.aot_system`: default enabled; `0`
  disables system lookups and package reconciliation. It does not stop an already
  active compiler job.
- `BERBERIS_AOT_SYSTEM_SOCKET`: process-only socket override for isolated tests.
- `BERBERIS_AOT_DIAGNOSTICS=1` / `berberis.aot_diagnostics=1`: bounded hit diagnostics.
  Every 10 s two log lines summarize the lookups: hits, waits for the AOT mutex
  and misses by reason; then how long lookups held the mutex by outcome (a miss
  reason or `hit`, in µs) and the whole-unit source checks done (count, KiB).
- `BERBERIS_AOT_REJECTION_CACHE=1` / `berberis.aot_rejection_cache=1`: keep failed
  unit byte checks (above). Default off.
- Existing `BERBERIS_MODE=lite-translate-or-interpret` and tier options still apply.
- `BERBERIS_CODE_CACHE=0` can isolate AOT from the old persistent JIT cache in tests.
  Existing installations and properties are not changed automatically.

The application does not wait for a service compilation. It continues through JIT;
subsequent missing entries or later processes can consume the completed artifact.
A missing/busy/crashed service cannot make otherwise supported code unexecutable.
Remove a private AOT directory setting and set `BERBERIS_AOT_SYSTEM=0` before
launching a consumer to bypass both AOT adapters.

## Validation and current boundaries

`MappedAotTest.*` checks offline input, guest/host relocation, stale/corrupt inputs,
analysis-window invalidation, actual deferred-state fault recovery and fresh exec.
Set `BERBERIS_AOT_STRESS=1` for the >64 MiB generated-code test. It generates real
machine code in multiple windows and executes the last window without mapping all
preceding windows. `AotCrossExecTest.Child` is entered by its parent fixture; its
standalone skip is intentional. Keep the full existing runtime suite and separate
persistent-cache cross-exec test in regression validation.

`AotVerityTest.*` covers policy parsing, precise unsupported-error classification
and actual ioctl behavior. To require positive kernel enforcement, set
`BERBERIS_AOT_TEST_DIRECTORY` to an isolated verity-capable test filesystem and
`BERBERIS_AOT_TEST_REQUIRE_VERITY=1`. `AotTransportTest.*` checks truncation rejection
and close-on-exec received descriptors. APK slice execution and unlinking live
artifacts are included in `MappedAotTest.*`.

Version 1 deliberately uses independently callable regions, not bundle-wide state
sharing. Anonymous or continuously modified guest code, unresolved indirect targets and
unrecognized instructions continue through JIT. The private same-UID adapter is
not a security boundary against that UID. The system broker is trusted to validate
and publish compiler output; SELinux constrains the unprivileged compiler, but
this is not a proof that the compiler and loader are free of bugs. Whole-app
performance, enforcing-policy runtime validation and long-running resource
behavior must be measured separately from the correctness tests.
