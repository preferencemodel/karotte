# Runtimes

The runtime is what runs the environment's image.
It's either a VM with its own kernel, or a container that shares the host's kernel.
Pick one with `--runtime` on `karotte run` and `karotte build`:

| Runtime                       | What it is                                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| `apple-container`             | A VM per run through Apple's [`container`](https://github.com/apple/container).                          |
| `firecracker`                 | A [Firecracker](https://firecracker-microvm.github.io/) microVM per run. The image is built with docker. |
| `modal`                       | A [Modal](https://modal.com/) VM sandbox per run, in the cloud. The image is built on Modal.             |
| `boxd`                        | A [boxd](https://boxd.sh/) VM per run, in the cloud. The image is built with docker on boxd.             |
| `docker`, `podman`, `nerdctl` | A container on the host kernel, under the engine's default OCI runtime (usually runc).                   |
| `docker:gvisor`               | A docker container under [gVisor](https://gvisor.dev/), which runs its own kernel in user space.         |

## The default

If you don't pass `--runtime`, Karotte uses your platform's VM, so the student gets its own kernel:

| Platform                                                                                                              | Default                                      |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| macOS 26+ on Apple silicon                                                                                            | `apple-container` (Apple `container` 1.4.1+) |
| Linux x86_64 or aarch64 with `/dev/kvm`                                                                               | `firecracker`                                |
| Hardware a plugin marks `passthrough`, an Intel Mac or one before macOS 26, Linux without `/dev/kvm`, other platforms | `docker`                                     |

`karotte run` logs which runtime it picked.
If your machine can run the VM but it isn't set up yet, Karotte stops before the run and tells you what's missing and how to fix it.
Pass `--runtime modal` to run in a VM on [Modal](https://modal.com/) (see [its setup](#modal)).
Pass `--runtime boxd` to run in a VM on [boxd](https://boxd.sh/) (see [its setup](#boxd)).
Pass `--runtime docker` (or `podman`) if you want to run in a container instead of a VM.

Tasks that need devices passed through, such as a GPU, run under docker.
A [plugin](../extending/plugins.md) marks that hardware `passthrough` in `karotte.hardware_limits` and adds the device flags through `karotte.container_run_args`.

## Setup

### Apple Container

Install Apple's [`container`](https://github.com/apple/container/releases) (1.4.1 or later) and start its service:

```sh
container system start
```

Don't put the environment under `/tmp`, `/private/tmp` or any other path that goes through a symlink, such as `/var`.
Apple's builder copies the directories in it as empty directories, so Karotte refuses to build from there.

Images that only have an amd64 variant run under Rosetta.

`--mount` paths aren't shared live.
They're copied into the VM when the run starts, and read-write ones are copied back when it ends.

### Firecracker

You need:

- read and write access to `/dev/kvm`
- docker with [buildx](https://github.com/docker/buildx#installing) to build the image
- `pasta` (package `passt`), `ip` and `iptables` for the guest's network
- `mkfs.ext4` and `debugfs` (package `e2fsprogs`) to build the guest's drives

To get access to `/dev/kvm`, add yourself to the `kvm` group and log in again:

```sh
sudo usermod -aG kvm $USER
```

On the first run, Karotte downloads Firecracker and a guest kernel from a [Kata Containers](https://katacontainers.io/) release into `~/.cache/karotte/firecracker` (under `$XDG_CACHE_HOME` if it's set).
Each Karotte release fixes which versions it downloads and their SHA-256 checksums, and stops with an error if a download doesn't match.

pasta gives the guest a network without needing root.
On Ubuntu 24.04, AppArmor stops pasta from creating the user namespace it needs.
To lift that restriction until the next reboot, run:

```sh
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
```

Or set `KAROTTE_FIRECRACKER_JAILER=1` and run `karotte run` with sudo.
Karotte then starts the VM through Firecracker's jailer, which doesn't need that change.

The guest can't reach a model proxy running on the same machine, only one running somewhere else.
Use `--runtime docker` if your proxy runs locally.

The VM can't share a writable directory with the host, so `firecracker` only accepts read-only mounts (`--mount source:target:ro`).

### Modal

Add the Modal client to the environment and log in:

```sh
uv add 'karotte[modal]'
modal token new
```

Karotte uses your Modal profile's environment, or the one `MODAL_ENVIRONMENT` names.

`karotte build --runtime modal` builds the image on Modal from the `Containerfile`, and Modal caches its layers.
Modal's builder requires a few changes to the `Containerfile` before the build:

- dnf installs packages without file capabilities, which Modal's builder can't set.
- A `COPY` of a folder that holds only files the `.dockerignore` leaves out (such as a `.gitkeep`) still creates the folder, empty.

Modal ignores `USER` instructions and `RUN --mount=type=secret`, and Karotte doesn't take `--build-secret` for Modal yet.

Each run gets its own sandbox under Modal's VM runtime, in a Modal app named `karotte`.
Karotte terminates the sandbox when the run ends, including on Ctrl-C.
If Karotte itself dies, the sandbox shuts down 5 minutes after the run inside it ends, and after 24 hours at most.

The run reads its config from a file in the sandbox, so the API key isn't on any command line.
The terminal UI reaches the run's websocket through a Modal connect token, so nobody without the token can read the run's events.
When the run ends, Karotte copies `/out` back next to the transcript, keeping only regular files and directories.

`--mount` paths aren't shared live.
They're copied into the sandbox when the run starts, and read-write ones are copied back when it ends, keeping only regular files and directories.
A read-write mount that can't be copied back fails the run.

Model calls go out from the sandbox, so a model proxy has to be on a public address.
Karotte refuses a proxy on localhost or a private address.

Modal doesn't filter the network around the sandbox the way `firecracker` does on the host, so only the student firewall inside the sandbox applies.

The `modal` runtime doesn't support `--plugin-path`, `--dev`, `--keep-containers` or `--prepare-only` yet.
It can't run hardware a plugin marks `passthrough`, such as a GPU, because Modal's VM runtime has no GPUs.

### boxd

Add the boxd client to the environment and set a boxd API key:

```sh
uv add 'karotte[boxd]'
export BOXD_API_KEY=...
```

You can create a key with `boxd auth keys create karotte` or in the [boxd console](https://app.boxd.sh/).
`BOXD_ORG` picks the organization the machines go in, and `BOXD_REGION` picks the region (`fra` or `nyc`).

`karotte build --runtime boxd` builds the image with docker in a boxd machine, saves that machine as a snapshot and deletes the machine.
There is one snapshot per environment folder on your computer, named `karotte-` and a hash.
The next build starts from that snapshot, so docker's layer cache carries over.
If nothing in the build context changed since the last build, Karotte skips the build, and if the image didn't change, it doesn't save the snapshot again.
Each build uploads the build context, so leave folders the image doesn't need, such as `out/`, out with the `.dockerignore`.
Docker in the machine applies the `.dockerignore`. Karotte also leaves those files out of the upload, unless the `.dockerignore` has an exception (`!`), a `[`, a `\` or a `**` followed by anything but `/`: then it uploads everything.
The build context is deleted from the machine before the snapshot is saved.
Delete the snapshot with `boxd snapshots rm` when you no longer need the environment.

Each run gets its own machine, started from the snapshot and sized for the task (see [VM size](#vm-size)).
The machine is isolated: it isn't on your boxd organization's private network.
Inside the machine, the run's container is privileged, so Karotte sets up the student's cgroups, quota filesystem and firewall as it does in any VM.
The machine mounts the quota filesystem for the container; if it can't, the run doesn't start.
Root in the container controls the machine, so the machine is the boundary, not the container.
Karotte deletes the machine when the run ends, including on Ctrl-C.
Karotte follows the run over one connection to the machine. If that connection is lost, for example while your computer sleeps, the run stops and Karotte deletes the machine.
If Karotte itself dies, the run stops, but the machine stays until the next `karotte run` with the same run ID prefix deletes it.
boxd deletes it 24 hours after it was created at most, so keep runs shorter than that.

The run reads its config from a file in the container, so the API key isn't on any command line.
The config and `/out` belong to root in the container, so the student can't read or change them.
The terminal UI reaches the run's websocket through an exec stream into the machine, so nobody without access to your boxd organization can read the run's events.
When the run ends, Karotte copies `/out` back next to the transcript, keeping only regular files and directories, and nothing that would land outside that folder.

Like `firecracker` on the host, the machine filters the container's traffic: nothing in it can reach link-local addresses, private address ranges or the machine itself.
Karotte checks that the filter is still in place right before the run starts.
Unlike on `firecracker`, root in the container could remove the filter, because the container is privileged; the student can't.
The container uses public nameservers (1.1.1.1 and 8.8.8.8), since the filter blocks private ones, and so does the build.
Model calls go out from the machine, so a model proxy has to be on a public address.
Karotte refuses a proxy on localhost or a private address.

The `boxd` runtime doesn't support `--mount`, `--plugin-path`, `--dev`, `--keep-containers`, `--prepare-only` or `--build-secret` yet.
It can't run hardware a plugin marks `passthrough`, such as a GPU.

### docker, podman, nerdctl

docker needs [buildx](https://github.com/docker/buildx#installing) to build the image.
On Ubuntu, install `docker.io` and `docker-buildx`; Docker's own packages from [its apt repository](https://docs.docker.com/engine/install/ubuntu/) include buildx already.
Then add yourself to the `docker` group (`sudo usermod -aG docker $USER`) and log in again.

podman builds on its own.
On macOS, start its VM first with `podman machine init` and `podman machine start`.

nerdctl needs [BuildKit](https://github.com/moby/buildkit): `buildctl` on your `PATH` and `buildkitd` running.
nerdctl's ["full" release](https://github.com/containerd/nerdctl/releases) bundles both.
Karotte checks for `buildctl` but not for `buildkitd`.

On a machine with `/dev/kvm`, the default runtime is `firecracker`, so pass `--runtime` to use one of these.

### Several nodes

A task whose hardware takes [several nodes](../tasks/tasks-and-steps.md#several-nodes) runs under docker (the default for it) or podman; the other runtimes refuse it.
Karotte starts one container per node on a network of the run's own, and stops the others when node 0 ends.

Another launcher starts the same thing by running `karotte run` on node 0 and `karotte node` on every other node, each in the same image with the same two variables:

| Variable             | Value                                                                                                                       |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `KAROTTE_NODE_PEERS` | Comma-separated names of the nodes, node 0 first, that every node can resolve.                                              |
| `KAROTTE_NODE_KEY`   | An OpenSSH private key made for the run (`ssh-keygen -t ed25519`). Root on every node trusts it; the student never sees it. |

Each node sets its hostname to `node-<i>` where the sandbox lets root do that; a launcher can also start it with that hostname.
Node 0 waits up to 10 minutes for the others, and exits with code 75 if one doesn't answer, so the launcher can start the run again.
The launcher stops the other nodes when node 0 ends.
`karotte tasks list --json` gives each task's `nodes`.

### docker:gvisor

Install [gVisor](https://gvisor.dev/docs/user_guide/install/) and register `runsc` as a docker runtime in `/etc/docker/daemon.json` with these `runtimeArgs`:

```
-net-raw
--systrap-disable-syscall-patching
-overlay2=none
-file-access=shared
-network=sandbox
--net-disconnect-ok
```

Karotte checks this before each run.
If something is missing, it prints the exact `daemon.json` to write.
Then reload docker with `sudo systemctl reload docker`.

## VM size

A VM gets the CPUs, memory and disk that the `karotte.hardware_limits` plugin assigns to the task's hardware.
Without such a plugin, the sandbox gets 2 CPUs and 4 GiB of memory.

The student's memory limit is the sandbox's memory minus 1 GiB, which is kept for the harness.
The VM itself gets 1 GiB more than the sandbox's memory, for the guest kernel and page cache.
So without a plugin, the student has a 3 GiB limit inside a 5 GiB VM.
`apple-container` won't start a VM that's larger than your machine's RAM.
On `modal`, the sandbox's root filesystem is 512 GiB.
On `boxd`, the VM is the smallest boxd machine that holds it: 1 vCPU and 4 GiB, 2 and 8, 4 and 16, or 8 and 32.
Without a plugin, that's 2 vCPUs and 8 GiB.

The student's disk budget is 80% of the host's free disk space (on `boxd`, the machine's), capped at the plugin's disk budget if it sets one.
With `karotte run -n N`, that budget is split evenly between the N runs, except on `boxd`, where each run has a machine of its own.
Separate `karotte run` commands started at the same time don't know about each other, so each one counts all of the free space.
See [Student resources](student-resources.md) for how these limits are enforced.

## What each runtime gives the student

|                                                      | `apple-container`, `firecracker`, `modal`, `boxd`                          | `docker`/`podman`/`nerdctl` (runc)                                                  | `docker:gvisor`                                                                     |
| ---------------------------------------------------- | -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Memory limit                                         | Enforced by the kernel (cgroup)                                            | None by default. Watchdog if a plugin or `KAROTTE_SANDBOX_MEMORY_BYTES` sets a size | None by default. Watchdog if a plugin or `KAROTTE_SANDBOX_MEMORY_BYTES` sets a size |
| Process limit                                        | Enforced by the kernel (cgroup)                                            | Watchdog                                                                            | Watchdog                                                                            |
| Disk space and file count                            | Enforced by a quota filesystem                                             | Watchdog                                                                            | Watchdog                                                                            |
| Network                                              | Firewall, tested at startup. `firecracker` and `boxd` also filter below it | Firewall, tested at startup                                                         | Separate network namespace per session                                              |
| Processes that escape by forking a child and exiting | Separate PID namespace per session                                         | Found and killed by repeated sweeps                                                 | Separate PID namespace per session                                                  |

"Watchdog" means nothing stops the student from going over the limit, but Karotte notices and kills all of the student's processes.

The `docker`/`podman`/`nerdctl` column is what you get in the usual case.
Karotte tries a writable cgroup first, so if the container has one, the kernel enforces the memory and process limits as it does in a VM.

On `firecracker`, the host-side filter blocks the whole guest, root included, from reaching link-local addresses, private address ranges and the host itself.
The model proxy is the only exception.
This holds even with `KAROTTE_STUDENT_NETWORK=internal`.
On `boxd`, the machine blocks the same addresses for everything in the container, with no exception, though root in the container could lift that.

To see what your sandbox actually enforces, run `karotte check confinement` as root inside it.
It exits with 1 if the student gets less protection than it should:

```sh
karotte check confinement
karotte check confinement --json
```

It tests limits and firewall rules on an unused uid, mounts and unmounts a small file quota, and starts one student session under the default limits.
It undoes each of these afterwards, with one exception: it can leave the harness in the `karotte_harness` cgroup, which every run does at start anyway.
The report lists anything left behind.
`--hardware` picks which hardware's default memory limit to apply.

## Environment variables

Variables a launcher or task can set inside the sandbox:

| Variable                       | Effect                                                                                                                                                                                                                                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `KAROTTE_SANDBOX`              | `runc`, `gvisor` or `vm`. Tells Karotte what kind of sandbox it's in, and takes precedence over detection. Without it, Karotte can only tell gVisor from runc, so a VM must set it. Karotte's own launchers set it.                                                                              |
| `KAROTTE_STUDENT_NETWORK`      | Unset or `strict`: the student can reach localhost, the sandbox's own addresses and the model proxy. `internal`: it can also reach link-local and private ranges, except on `firecracker` and `boxd`, where the host blocks them. Any other value counts as `strict`. Forwarded from your shell. |
| `KAROTTE_DISK_BUDGET_BYTES`    | Cap on the student's disk quota. Set by whoever knows the host's free space; VM launchers set it.                                                                                                                                                                                                |
| `KAROTTE_SANDBOX_MEMORY_BYTES` | The sandbox's total memory, when no plugin says. The student gets this minus 1 GiB, so a value of 1 GiB or less is ignored. VM launchers set it.                                                                                                                                                 |
| `KAROTTE_VM_LAUNCHER`          | Set by Karotte's VM runtimes. `karotte check confinement` always fails if the VM has less memory than the sandbox's. With this variable set, it also fails if the VM lacks the extra 1 GiB for the guest kernel; without it, that only warns.                                                    |

Variables for the host:

| Variable                               | Effect                                                                                                                                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `KAROTTE_FIRECRACKER_NETWORK`          | `pasta` (the default), or `none` for a VM with no network. Unset without pasta installed, the run stops instead of falling back to `none`. |
| `KAROTTE_FIRECRACKER_JAILER`           | `1` starts the VM through Firecracker's jailer. Needs root.                                                                                |
| `KAROTTE_FIRECRACKER_DNS`              | Comma-separated nameservers for the guest, instead of the host's.                                                                          |
| `KAROTTE_FIRECRACKER_WATCHDOG_SECONDS` | How long the guest may go without answering before Karotte kills its VM. Default 120; `0` turns it off.                                    |

`KAROTTE_STUDENT_NETWORK`, `KAROTTE_INFERENCE_SERVICE_TIER` and `LOGURU_LEVEL` are forwarded from your shell into the sandbox.
