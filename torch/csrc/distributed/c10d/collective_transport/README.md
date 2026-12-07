# collective_transport

Transport-agnostic, N-rank collective transport layer (`torch::collectives`),
per `FSDP-DESIGN.md`'s Phase 0 ("transport layer first"). Standalone
infrastructure: nothing here is wired into FSDP, autograd, or anything else
in this change. Build and test it on its own via `CMakeLists.txt` in this
directory (see that file's header comment for the exact invocation).

## What's here

- `topology.h` / `topology.cpp` -- live, bounded P2P probe
  (`probe_peer_pair`). Not a static `nvidia-smi`/`cudaDeviceCanAccessPeer`
  query alone: it actually attempts a P2P-enabled transfer and bounds the
  wait by wall clock, because IP66's own incident history shows the static
  query can report P2P as usable while the real transfer hangs.
- `transport.h` -- the transport-agnostic interface
  (`torch::collectives::CollectiveTransport`: `all_gather`,
  `reduce_scatter`, `abort`) and the selection entry point
  (`make_transport`).
- `nccl_fast_transport.h` / `.cpp` -- fast path, a thin wrapper around stock
  `ProcessGroupNCCL`.
- `host_staged_transport.h` / `.cpp` -- fallback path, a from-scratch,
  N-rank, multi-dtype, pinned-host-memory-staged implementation of
  all-gather/reduce-scatter, adopting the *mechanism and safety philosophy*
  (not the code) of `liquid-brain-native`'s `direct_collectives`.
- `transport_factory.cpp` -- `make_transport()`'s implementation: probes
  topology for every rank pair, reaches a group-wide consensus via the
  `Store`, and constructs whichever transport is selected.
- `test/` -- multi-process correctness, bounded-timeout/abort, and the
  IP66 hang-reproduction regression tests. See each file's header comment
  and `test/run_multiproc.sh`.

## What this explicitly does not do

Per `FSDP-DESIGN.md` Sec 4, this is Phase 0 only:

- No FSDP orchestration, hook registration, bucketing, or sharding/view-
  reconstruction logic -- that is a separate, later task (Phase 1-3).
- No multi-node topology model -- `make_transport`'s topology probe assumes
  every rank's device is visible on a single node (matches IP66 and
  matches FSDP's per-node sharding groups; see `transport.h`'s doc
  comment).
- No uneven/non-equal shard sizes (`host_staged_transport.cpp` asserts
  equal-sized shards; FSDP's actual last-shard-uneven-size handling is left
  for the orchestration-layer work).
- `all_reduce` / `broadcast` are not implemented in this phase: only
  `all_gather` and `reduce_scatter`, the two operations FSDP actually needs
  per `FSDP-DESIGN.md` Sec 2.
- The host-staged fallback's `all_gather`/`reduce_scatter` calls are
  synchronous (block until their own call completes). The staging memory
  is double-buffered so a future async API could pipeline call N+1's
  staging against call N's drain, but exposing that overlap at the
  collective-API level is explicitly FSDP orchestration's job, not this
  layer's, per `FSDP-DESIGN.md` Sec 3.1.
