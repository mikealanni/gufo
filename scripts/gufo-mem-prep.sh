#!/usr/bin/env bash
# Drop the page cache before gufo loads a model (run as root; see docs/SERVER.md or the
# install lines below). It changes no sysctl, no transparent-hugepage setting and no swap.
#
#   sudo install -m 755 scripts/gufo-mem-prep.sh /usr/local/sbin/gufo-mem-prep
#   echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/gufo-mem-prep" | sudo tee /etc/sudoers.d/gufo-mem
set -u
[ "$(id -u)" = 0 ] || { echo "gufo-mem-prep: run as root" >&2; exit 1; }

sync
echo 3 > /proc/sys/vm/drop_caches

free_mb=$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
echo "gufo-mem-prep: page cache dropped, free ${free_mb} MB, available ${avail} MB"
