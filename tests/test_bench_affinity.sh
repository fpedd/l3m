#!/bin/sh
set -eu

# A single allowed CPU also covers hosts where only an SMT sibling is available.
cpu=$(awk '/^Cpus_allowed_list:/ {n = split($2, ids, /[,-]/); print ids[n]}' /proc/self/status)
exchange=$(taskset -c "$cpu" ./build/exchange --iters 1000)
echo "$exchange" | grep -Fq "1 cores (cpus $cpu),"

residency=$(taskset -c "$cpu" ./build/residency --mib 1 --seconds 0)
echo "$residency" | awk '$1 == "1" && $2 == "1.0" {found = 1} END {exit !found}'
