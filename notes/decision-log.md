# rtm → AMD gfx1100: decision log

Every decision taken in this port, numbered in order: who took it, what was decided, and why
or on what source. D01–D11 keep the numbers the core recorded in `notes/choices.jsonl`; from
D12 on, the numbers continue in time order. Times are UTC.

"Decided by" is either:
- **kkolchin4**: the person, either recorded by a core command they ran (`evidence/autonomous_decisions.jsonl`, scope sources in `scope.yaml`) or given in chat.
- **agent**: a choice delegated at autonomy level *full* and taken by the agent.

Sources:
- `notes/choices.jsonl` and `notes/decisions.md`: D01–D11
- `scope.yaml`: the person's scope answers and their sources
- `evidence/autonomous_decisions.jsonl`: re-freezes, reference changes and GPU approvals
- `evidence/tries/L2/*.json`, `evidence/forecasts/L2.json`, `evidence/milestones/*.json`: the L2 attempts, forecast and milestones
- git history of this repository

---

## Part 1: L1, the correct port

### Onboarding and scope

| ID | When | Decided by | Decision | Why / source |
|---|---|---|---|---|
| D12 | 12-19 10:53 | kkolchin4 | Autonomy level **full** (answer "a") | Chat; `autonomy.mode` |
| D13 | 12-19 | kkolchin4 | Library: Rtoax/2D3D-TI-FD-RTM-cuda, pinned at `8ff789c`. Target: **gfx1100**, the AMD GPU on this machine | Opening message; the pin was confirmed by "yes" to the batch |
| D14 | 12-19 | kkolchin4 | LLM spend unlimited; no deadline; GPU credits and rental budget 0; git remote `konkolchin/RTM-claude-pipeline` | Chat: "1. unlimited. 2. none. 3. 0 4. https://github.com/konkolchin/RTM-claude-pipeline" |
| D15 | 12-19 | kkolchin4 | The agent may commit and push, only to `git.remote` | Chat: "yes, push to git.remote" |
| D16 | 12-19 | kkolchin4 | The remaining defaults were accepted as one batch, including: GPL-3.0 licence kept; no upstream PR; local verification; the host is shared, with no sudo; the gate budgets; and "done" means verdict 0 reproduced on an Instinct card | "yes" to the batch of proposals and defaults |

### Port design (agent, level full)

| ID | When | Decided by | Decision | Why / source |
|---|---|---|---|---|
| D01 | 12-19 10:54 | agent | The workload is **all six programs** on reduced synthetic models | Six self-contained programs; porting one leaves the rest unusable on AMD |
| D02 | 12-19 10:54 | agent | Correctness is judged by an **independent CPU reference** | No NVIDIA card here; no analytical solution for TTI/VTI RTM with PML |
| D03 | 12-19 10:54 | agent | Initial tolerances: relative L2 ≤ 1e-4, max abs ≤ 1e-3 × max\|ref\|, no NaN/Inf | FP32 stencils; tight enough to catch indexing and wave-size bugs. D24 later loosened them for the RTM images |
| D04 | 12-19 10:54 | agent | Test data: deterministic synthetic layered models | Upstream ships no model files |
| D05 | 12-19 10:54 | agent | Target card: gfx1100, the RX 7900 XTX on this host | The person named the local GPU; it is the only card with a core profile |
| D06 | 12-19 11:13 | agent | The CPU reference is the pinned upstream `.cu` run on the CPU through a CUDA-on-CPU shim | No shared memory, syncs or atomics, so serial execution is exact; no transcription errors |
| D07 | 12-19 11:13 | agent | Workloads reduced through the shot count only (env `RTM_NS`/`RTM_NSX`); grids and steps as upstream | Full size is 340–625 shots, which would take days on the CPU |
| D08 | 12-19 11:13 | agent | Metrics per output file: count, non-finite count, L2 norm, and relative L2 and max error on a frozen strided sample. ADCIGs are judged on their angle stack | Keeps `refs/` small; angle bins flip on 1-ulp differences |
| D09 | 12-19 11:13 | agent | `test_runner`: each of the 7 program cases is one test (exit 0, no GPU error, every output present, finite) | Upstream has no test suite |
| D10 | 12-19 11:13 | agent | Build: `hipcc -x hip --offload-arch=gfx1100 -O3` per `.cu`, from the build adapter; the upstream Makefile is untouched | The Makefile is in the test surface |
| D11 | 12-19 15:20 | agent | The CPU reference pads allocations with 1 MiB of slack, because upstream has out-of-bounds tail accesses (found by ASan) | Keeps judged outputs defined without editing upstream logic |

### Port and freezes

| ID | When | Decided by | Decision | Why / source |
|---|---|---|---|---|
| D17 | 12-19 | agent | Patch series: `0001` hipify, plus a space before `ANSI_RESET` that clang requires; `0002` the `RTM_NS`/`RTM_NSX` env overrides; `0003` fixes for the out-of-bounds writes (illumination and migration guards, `adcigs_smiled` scratch size) | `patches/rtm/` |
| D18 | 12-19 | kkolchin4 | Start porting now; the anchor, tolerances and inventory are approved | Chat: "start porting now" |
| D19 | 12-19 | kkolchin4 | Build user binaries: vti2d kind=1 ns=1 and kind=2 ns=5 | Chat; in `work/user-bins/` |
| D20 | 12-19 18:02 | kkolchin4 | GPU announcement `ann-d24b875a7948`: **wait** for the card to be free | `core.loop.gpu_announce answer` |
| D21 | 12-19 | agent | Replace `selftest/weakening.patch`, which weakened nothing, with a fake `check:` target | The selftest's weakening case went green, so it proved nothing |
| D22 | 12-19 20:17 | kkolchin4 | **Re-freeze 2** for the new weakening patch (reason "habit") | `approve-refreeze` |
| D23 | 12-19 20:24 | kkolchin4 | GPU announcement `ann-829e387411f5`: wait | `gpu_announce answer` |
| D24 | 12-19 21:07 | kkolchin4 | Tolerance **3e-2 for the RTM images only** (2D migration images and every angle gather), for L2, relerr and maxerr: 21 metrics in `refs/expected.json` | Chat: "Set tolerance to 3e-2 for all", then chose "RTM images only" and option 1. The CPU reference rebuilt with other flags deviates more than the GPU does: the problem is ill-conditioned, not a port bug |
| D25 | 12-19 21:07 | kkolchin4 | `decide-reference` run from a trusted core clone at `/tmp/aec-core-kk`; **re-freeze 3** (reason "My decision"). The `maxim` ACL on `/home/amd` stays ("don't remove maxim") | `change_reference` + `refreeze_reference` |
| D26 | 12-19 21:08 | kkolchin4 | GPU announcement `ann-a0d54c2daf8f`: wait | `gpu_announce answer` |
| D27 | 12-19 21:13 | kkolchin4 | **Re-freeze 4** (reason "42"): the reference adapter records the device mask by UUID | Fixes the provenance `device_mismatch` |
| D28 | 12-19 21:14 | kkolchin4 | GPU announcement `ann-c1342b95ed8a`: wait | `gpu_announce answer` |
| D29 | 12-19 21:20 | kkolchin4 | GPU series: 5 passes, 60 min | `gpu_series approve` |
| D30 | 12-19 21:26 | kkolchin4 | **Re-freeze 5** (reason "kawa"): the build adapter maps target to arch without PyYAML | Fixes the `delivery_isolated` build (`ModuleNotFoundError: yaml`) |
| D31 | 12-19 21:27 | kkolchin4 | GPU series: 5 passes, 60 min, with peer `0000:10:00.0` (iGPU) | `gpu_series approve` |
| D32 | 12-19 | kkolchin4 | Wait for the other session's GPU loop ("3"); message that session to pause ("ok") | Chat |
| D33 | 12-19 | kkolchin4 | **Stop for the night** ("3") | Chat |
| D34 | 12-20 | kkolchin4 | Delete the stale `evidence/reference__gfx1100.json` so the reference reruns (provenance was void with `foreign_vram`) | Chat: "yes" |
| D35 | 12-20 07:11 | kkolchin4 | GPU series: 5 passes, 60 min | `gpu_series approve` |
| D36 | 12-20 | kkolchin4 | Delete the reference evidence again (provenance was void with `card_busy_before`) | Chat: "ok" |
| D37 | 12-20 09:05 | kkolchin4 | GPU series: 5 passes, 60 min (the previous one had expired) | `gpu_series approve` |
| D38 | 12-20 | agent | Verdict **pass** on gfx1100 (exit 5: a working claim on a development card) | `core.verdict`; all gates green, provenance certified |
| D39 | 12-20 | agent | The reference adapter skips its own per-case `rocprofv3` trace when run under the core's profiler (nested traces broke the L1 profile) | Commit a9bea1f |
| D40 | 12-20 09:37 | kkolchin4 | **Re-freeze 6** for D39 (reason "profile: no nested trace") | `approve-refreeze` |
| D41 | 12-20 09:38 | kkolchin4 | GPU series: 5 passes, 240 min | `gpu_series approve` |
| D42 | 12-20 | kkolchin4 | Commit everything, nothing staged: the source tree as three commits, and all evidence | Chat: "commit all the changes"; commit 36fefdb |
| D43 | 12-20 | kkolchin4 | Push to `origin/main` | Chat: "1. yes" |
| D44 | 12-20 | kkolchin4 | Add the **bench gate** to the ladder so L1 can close (option A) | Chat: "A and continue with L2" |
| D45 | 12-20 10:43 | kkolchin4 | **Re-freeze 7** for the bench gate and the L2 scope (reason "bench gate and L2 scope") | `approve-refreeze` |
| D46 | 12-20 10:44 | kkolchin4 | GPU series: 20 passes, 240 min, gates include `bench` | `gpu_series approve` |
| D47 | 12-20 | agent | Do not stop the foreign `/tmp/konk_bench.py` (pid 3763940); wait for it and ask its owner. The other session confirmed it wasn't theirs | Never signal processes we did not start |
| D48 | 12-20 | agent | A permanent committed copy of the port at `/home/amd/enablement/rtm-hip`, because the core rebuilds `work/trees/rtm` | Chat: "where is the tree?" |
| D49 | 12-20 | kkolchin4 | Asked to skip L1; the core refuses ("L1 is never not attempted"), so L1 closes first | Chat: "skip L1, proceed to L2" |
| D50 | 12-20 20:35 | kkolchin4 | GPU series: 20 passes, **24 h** | `gpu_series approve` |
| D51 | 12-20 | agent | Bench voids from `card_busy_before` are traced to the monitor on DP-3 of the 7900 XTX: leave the desktop idle during runs | sysfs: card1 = 0000:03:00.0, DP-3 connected |
| D52 | 12-20 21:52 | agent | **Milestone L1 closed** on gfx1100, tag `level/L1` (commit c005f6c), pushed. Wall time 50.7 s (kernels 32.7 s, CPU-side 17.2 s) | `core.milestone close --level L1` |

---

## Part 2: L2, tuning without changing the logic

| ID | When | Decided by | Decision | Why / source |
|---|---|---|---|---|
| D53 | 12-20 | kkolchin4 | Scope `optimization.level` = **L2** | Chat: "A and continue with L2" |
| D54 | 12-20 | kkolchin4 | `optimization.attempt` = **always** | Chose "always (Recommended)" |
| D55 | 12-20 | kkolchin4 | L2 budget: **4 hours, 10 attempts** | Chose "4 hours, 10 attempts" |
| D56 | 12-20 21:5x | agent | Forecast registered: Amdahl upper bound ×2.92, point guess ×1.96, threshold ×1.05 | Formulas: 3D `update_stress` 20 arrays, `update_vel` 8 arrays per cell (`notes/forecasts/L2.md`) |
| D57 | 12-20 | kkolchin4 | Try **32×8 blocks** for the 3D `update_vel`/`update_stress` | Chat: "try 32x8 blocks" |
| D58 | 12-20 | agent | Move the 3.6 GB ASan output from `work/asan` to `/home/amd/enablement/rtm-diag/asan` (moved, not deleted) | The build gate's scan of `work/` exceeded its 8 GB bound |
| D59 | 12-20 | agent | Try 1 (32×8): accuracy green, timing **void** (another holder on the card); counted as an attempt. Rerun as try 2 | `evidence/tries/L2/1.json` |
| D60 | 12-20 | agent | Try 2 (32×8): **−0.79%** (51.55 s vs 51.15 s); not kept | `tries/L2/2.json` |
| D61 | 12-20 | kkolchin4 | Try **32×16** next ("1") | Chat |
| D62 | 12-20 | agent | Try 3 (32×16): **−2.43%** (52.35 s vs 51.11 s); not kept | `tries/L2/3.json` |
| D63 | 12-21 | kkolchin4 | Try **16×8** next ("yes") | Chat |
| D64 | 12-21 | agent | L2 profile made (`evidence/profiles/L2-1.json`), as the core required after three dropped tries | `core.profile run --level L2` |
| D65 | 12-21 | agent | Try 4 (16×8): **+0.91%** (51.24 s vs 51.70 s), below the 2% threshold; not kept | `tries/L2/4.json` |
| D66 | 12-21 | kkolchin4 | Try **`-ffast-math`** next ("1") | Chat |
| D67 | 12-21 | agent | Try 5 (`-ffast-math`, all kernels, via `patches/runtime.yaml`): accuracy green, **+0.12%**; not kept. The kernels are memory-bound | `tries/L2/5.json` |
| D68 | 12-21 | kkolchin4 | **Close L2** with its measured result, 0% kept; 5 of 10 attempts unused | Chat: "Close L2" |
| D69 | 12-21 14:59 | agent | **Milestone L2 closed** on gfx1100: ×1.001 against L1 (no change), tag `level/L2` (commit e4e4141). Cost: 5 tries, 67.5 try minutes | `core.milestone close --level L2`; `evidence/milestones/L2.json` |

### L2 attempts at a glance

| Try | Change | Accuracy | Median gain | Kept |
|---|---|---|---|---|
| 1 | 32×8 blocks, 3D kernels | green | void (foreign holder) | no |
| 2 | 32×8 blocks, 3D kernels | green | −0.79% | no |
| 3 | 32×16 blocks, 3D kernels | green | −2.43% | no |
| 4 | 16×8 blocks, 3D kernels | green | +0.91% | no (< 2%) |
| 5 | `-ffast-math`, all kernels | green | +0.12% | no |

---

## Open points for the handoff

- **No Instinct verification.** Every verdict comes from gfx1100, a development card, so each is a working claim. The scope's "done" needs verdict 0 reproduced on an Instinct card.
- **`core.follow_core check` can't reach** github.dxc.com without credentials, so the work continued on the current core pin.
- **The core counted 27 recorded actions from the person**, against a budget of about 12 for level full on a shared host. Most were re-freezes and GPU run windows.
- **The monitor is on the RX 7900 XTX** (DP-3), so desktop activity can void timing runs.
