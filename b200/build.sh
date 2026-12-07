#!/bin/bash
# configure + build libtorch for B200 (sm_100a, CUDA 13.4). CPUs 98-111,210-223, nice 10.
L=$HOME/logs/lbtorch_b200; mkdir -p $L; cd $HOME/lbtorch-b200
J=${J:-32}
taskset -c 98-111,210-223 nice -n 10 ./configure.sh > $L/configure.log 2>&1; rc=$?; echo "configure rc=$rc $(date +%T)" > $L/status
[ $rc -eq 0 ] || exit $rc
taskset -c 98-111,210-223 nice -n 10 ninja -C build -j $J > $L/build.log 2>&1; rc=$?; echo "build rc=$rc $(date +%T)" >> $L/status
