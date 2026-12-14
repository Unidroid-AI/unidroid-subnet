# Validator disk space

A validator needs a lot of disk: model weights, pinned checkouts, benchmark assets, job directories, and Docker
images for the sandbox, evaluator and egress proxy. Three separate locations hold them, and each can fill a
different filesystem. Setting `UNIDROID_WORK_DIR` alone is not enough.

| What | Where it lives | How to move it |
|---|---|---|
| Jobs, weights, cache, outbox | `UNIDROID_WORK_DIR` (default `/var/lib/unidroid-validator`) | Set `UNIDROID_WORK_DIR` in `.env` |
| Docker data (containers, volumes, build cache, logs) | Docker root, `data-root` in `/etc/docker/daemon.json` | Set `data-root` |
| Image layers with the containerd image store | containerd root, `/var/lib/containerd` | Set `root` in `/etc/containerd/config.toml`, or bind mount |

The last row is the one that is easy to miss. With the containerd image store (the default on recent Docker),
`docker info` can show `Docker Root Dir: /mnt/disk/docker` while image layers still go to `/var/lib/containerd` on
the root filesystem. Confirm with `docker info -f '{{ .DriverStatus }}'`: `io.containerd.snapshotter.v1` means
layers are in the containerd root.

## Symptoms

- The validator logs `only N GB free in the work directory; 150 GB are required`, jobs are deferred, and the
  validator retries every 10 minutes. This is the work directory check (`runtime.min_free_gb`, default 150).
- `no space left on device` from `docker pull`, `docker build`, or a sandbox container failing to start. This is
  Docker or containerd, which the validator's own check does not look at.
- `df -h` shows `/` near 100% while the data disk has hundreds of GB free.

## Diagnose

```bash
df -h / /mnt/disk                                   # replace /mnt/disk with your data disk
docker info | grep "Docker Root Dir"
docker info -f '{{ .DriverStatus }}'
sudo du -xh / --max-depth=3 2>/dev/null | sort -h | tail -25
```

`du -x` stays on one filesystem, so the output shows only what fills `/`. `docker system prune` does not help if the
space is in the containerd root: it only removes unused objects, and your images are in use.

## Setup (do this before the first run)

1. Work directory on the large disk, in `.env`:
   ```
   UNIDROID_WORK_DIR=/mnt/disk/unidroid-validator
   ```
   `mkdir -p` it first. Compose mounts it at the same path in the container.
2. Docker data root, in `/etc/docker/daemon.json`:
   ```json
   {"data-root": "/mnt/disk/docker", "log-driver": "json-file", "log-opts": {"max-size": "100m", "max-file": "3"}}
   ```
3. containerd root: follow "Move the containerd root" below, or do it on a new machine before pulling images.
4. Keep `/` under about 80%. Set `UNIDROID_RUNTIME_MIN_FREE_GB` to at least the largest weights plus headroom
   (`max_weights_gb` defaults to 100, `min_free_gb` to 150). The threshold must fit your disk: free space is the disk size minus Docker, the
   caches and the OS, so a 250 GB disk with about 50 GB in use can never satisfy a 200 GB minimum.

## Move the containerd root

Use this when images already exist and `/var/lib/containerd` is large. Stop the validator first and make sure no job
is running. The validator removes a running job's containers on SIGTERM.

```bash
cd <validator repo>
docker compose stop validator
sudo systemctl stop docker docker.socket containerd

sudo mkdir -p /mnt/disk/containerd
sudo rsync -aHAX --info=progress2 /var/lib/containerd/ /mnt/disk/containerd/
sudo du -sh /var/lib/containerd /mnt/disk/containerd    # sizes should match
```

Set the root. Edit with `sudo`: `nano` without it fails with `Permission denied` and the change is lost.

```bash
sudo sed -i 's|^#\?root = .*|root = "/mnt/disk/containerd"|' /etc/containerd/config.toml
grep -n '^root' /etc/containerd/config.toml             # exactly: root = "/mnt/disk/containerd"
```

If the file does not exist, create it with `containerd config default | sudo tee /etc/containerd/config.toml`.

Then keep the old data until the new setup is verified:

```bash
sudo mv /var/lib/containerd /var/lib/containerd.old
sudo systemctl start containerd
sleep 3
sudo containerd config dump | grep -n '^root'           # must be /mnt/disk/containerd
sudo systemctl start docker
docker images                                           # your images must be listed
docker compose up -d validator
docker compose run --rm validator check
```

Delete `/var/lib/containerd.old` only after `docker images` is correct, `check` passes and one job has completed.

### Mistakes seen in practice

- **Starting containerd before the config is saved, or moving `/var/lib/containerd` while it runs.** containerd
  creates a new empty root, `docker images` is empty, and builds fail with
  `open /var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/metadata.db: no such file or directory`. The
  images are not lost. Stop all three services, make sure the config says the new root, remove the empty
  `/var/lib/containerd`, and start containerd, then docker.
- **Editing the config without `sudo`.** The save fails, so the change never takes effect.
- **Restarting only docker.** `containerd` must be restarted to read its config.

### If the config root is not honored (bind mount)

If builds still fail on a `/var/lib/containerd/...` path after the steps above, make the path itself point to the
large disk. This works for any program that uses it.

```bash
sudo systemctl stop docker docker.socket containerd
sudo rm -rf /var/lib/containerd
sudo mkdir /var/lib/containerd
sudo mount --bind /mnt/disk/containerd /var/lib/containerd
echo '/mnt/disk/containerd /var/lib/containerd none bind 0 0' | sudo tee -a /etc/fstab
sudo systemctl start containerd docker
docker images
```

### Roll back

```bash
sudo systemctl stop docker docker.socket containerd
sudo rm -rf /var/lib/containerd
sudo mv /var/lib/containerd.old /var/lib/containerd
sudo sed -i 's|^root = .*|#root = "/var/lib/containerd"|' /etc/containerd/config.toml
sudo systemctl start containerd docker
docker images
```

This only works while `/var/lib/containerd.old` still exists.

## Routine maintenance

- Weekly, from cron: `docker system prune -f --filter "until=168h"`. It removes stopped containers, unused
  networks, dangling images and old build cache. Do not run `docker image prune -a` unless you can re-pull the sandbox,
  evaluator and egress-proxy images.
- Clear stale files on `/`: `sudo apt clean`, old files in `/tmp`, and caches under `~/.cache`.
- Alert before it fails. The validator's check covers only the work directory, so also watch the other filesystems:
  ```bash
  # cron, every 15 minutes
  df --output=pcent,target / /mnt/disk | awk 'NR>1 && $1+0 > 85 {print "disk high: " $0}'
  ```
- After a Docker or OS upgrade, rerun the diagnose commands. An upgrade can reset `daemon.json` or the containerd
  config.
