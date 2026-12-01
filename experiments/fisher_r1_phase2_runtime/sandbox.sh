#!/bin/sh
# Invoked only inside an explicit mount/network/PID namespace by RTool.
# No fallback to the Phase I all-task-visible process is permitted.
set -eu
root=$1
task=$2
mount --make-rprivate /
mount -t tmpfs -o mode=755,nosuid,nodev tmpfs "$root"
mkdir -p "$root/task" "$root/tmp" "$root/dev" "$root/etc"
for path in /usr /bin /lib /lib64; do
    if [ -e "$path" ]; then
        mkdir -p "$root$path"
        mount --bind "$path" "$root$path"
        mount -o remount,bind,ro,nosuid,nodev "$root$path"
    fi
done
# Only R/loader configuration. No passwd, credentials, resolver or host home.
for path in /etc/R /etc/ld.so.cache; do
    if [ -d "$path" ]; then mkdir -p "$root$path"; else touch "$root$path"; fi
    mount --bind "$path" "$root$path"
    mount -o remount,bind,ro,nosuid,nodev "$root$path"
done
mount --bind "$task" "$root/task"
mount -o remount,bind,ro,nosuid,nodev,noexec "$root/task"
mount -t tmpfs -o mode=1777,nosuid,nodev,noexec tmpfs "$root/tmp"
for device in null zero urandom; do
    touch "$root/dev/$device"
    mount --bind "/dev/$device" "$root/dev/$device"
done
# No /proc, /sys, /kaggle, host /tmp, sockets, source, keys or other task mounts.
# R can execute code, but cannot reach the host namespace or regain privileges.
exec chroot --userspec=65534:65534 --groups=65534 "$root" \
    /usr/bin/setpriv --no-new-privs /usr/bin/env -i \
    PATH=/usr/bin:/bin HOME=/tmp TMPDIR=/tmp R_LIBS_USER=/nonexistent \
    R_LIBS_SITE=/nonexistent R_ENVIRON_USER=/nonexistent R_PROFILE_USER=/nonexistent \
    /usr/bin/R --vanilla --quiet --slave
