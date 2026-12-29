# Fork optimizations (brosequist/llama-cpp-turboquant-amd-and-multigpu-optimized)

This fork is [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) (llama.cpp with TurboQuant KV-cache
types), plus fixes and performance work for one specific setup: **two RDNA4 GPUs with different architectures in one
process**, serving through llama-swap in a k3s cluster.

| | |
|---|---|
| GPUs | RX 9070 XT (navi48, gfx1201, 16 GB), plus RX 9060 XT (navi44, gfx1200, 16 GB, half the memory bandwidth) |
| Host | Ryzen 9 7900X, Ubuntu with the in-tree amdgpu driver (kernel 7.0) |
| Main model | Qwen3.8-27B IQ4_XS (`qwen35` arch: hybrid GDN + attention, MTP head). 262K context, turbo4 KV, layer split across both GPUs (`--device ROCm1,ROCm0 --tensor-split 1,1.4`, so the output layer and MTP head sit on navi48) |
| Second dual-GPU model | North-Mini-Code-1.0 UD-Q4_K_XL (`cohere2moe`). 262K context, q8_0 KV, `--device ROCm1,ROCm0 --tensor-split 1,1.4` |

## Overall: before vs after

Qwen3.8-27B with the production flags. **Before** is `rocm-1186790` / `rocm-8dc12a0`, deployed 2026-10-24 before
this work, without MTP. **After** is `exp/router-mmvf` (deployed 2026-10-27 as `app-ce88c8c`: `deploy/rocm101-stack` + the MoE and decode kernel work below) plus the navi48 clock watcher and `--device ROCm1,ROCm0 --tensor-split 1,1.4` (the rog desktop moved to the iGPU on 2026-10-26, freeing navi48),
measured back to back under the same GPU conditions (see the note on navi48 clocks below).

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Decode, code prompt (t/s) | ~21 (no speculation) | **57.0** | **~2.7×** |
| Decode, prose prompt (t/s) | ~21 | **43.8** | ~2.1× |
| Decode, 9.3K-token summarisation (t/s) | ~21 | **45.0** | ~2.1× |
| Prefill, 4096-token prompt (`llama-bench pp4096`, t/s) | 808 | **1711** (`-b 4096 -ub 256`, measured at `--tensor-split 1.3,1`) | ~2.1× |
| Prefill, 9.3K-token prompt through llama-server with MTP (t/s) | 754 | **~1390** (~1450 at `1.3,1`) | ~1.8× |
| Prefill @ 64K context depth (t/s) | 223 | 492 | 2.2× |
| Prefill @ 224K context depth (t/s) | 152 | 383 | 2.5× |
| KL divergence vs f16 KV (turbo4) | 0.0080 | 0.0065 | lower is better |
| VRAM peak, navi44 / navi48 (GB) | 14.3 / 10.8 | 10.2 / 16.0 | navi48 now fills on purpose; it no longer drives the desktop |

North-Mini-Code decode with the q8_0 KV cache (long-context rows: `llama-bench tg64`; edit/fresh rows: llama-server, temp 0).

| Workload | Before (t/s) | After (t/s) | Change |
|---|---:|---:|---:|
| Decode @ 32K context | 31.9 | 46.5 | +46% |
| Decode @ 64K context | 23.8 | 43.3 | +82% |
| Rewrite a 200-line file with a small change | 57.1 | 139.9 (157.6 live) | **~2.5×** |
| Write new code from scratch | 58.4 | 58.0 | unchanged |
| Write new code from scratch, single-token MoE routing (deployed 2026-10-26) | 58.2 | **73.3** | **+26%** |
| Write new code from scratch, + fused MoE sum and `--device ROCm1,ROCm0` (deployed 2026-10-26) | 58.2 | **80.9** | **+39%** |
| Write new code from scratch, + merged QKV GGUF and the decode kernel cuts (deployed 2026-10-27) | 58.2 | **88.2** | **+52%** |
| Write new code from scratch, + the RDNA4 router GEMV fix (deployed 2026-10-27) | 58.2 | **89.4** | **+54%** |
| Rewrite a file, first 1200 tokens, single-token MoE routing (deployed) | 163.7 | **180.8** | +10% |

The last two rows are a separate same-session A/B (1200-token completions, `--spec-type ngram-simple`); see the Decode table.

Before is the previous production build (`rocm-db6212f`, ROCm 7.2.1), after is the deployed build, back to back. Most of
the gain is [#30803](https://github.com/ggml-org/llama.cpp/pull/30803): on ROCm 10.1 alone it measured 41.5 → 52.6 @32K,
36.3 → 48.7 @64K and 25.5 → 42.8 @128K. North was also unable to run dual-GPU at all before the mixed-arch fixes in the
next section.

> **navi48 clocks skew measurements.** navi48 also drives the desktop. While a desktop session was active it held
> about 1.3 GB more VRAM and kept the GPU out of its deep idle states, and the same binaries ran 5–12% faster
> (9.3K prefill 1379 vs 1312 t/s, code decode 51.9 vs 46.6). Comparisons in this document come from runs taken
> back-to-back under one condition; an earlier ROCm 10.1 result (+5.6% prefill, +11–20% decode) did not hold up
> under that rule and is corrected below.

> **Methodology.** Decode numbers are temperature 0, 700-token completions through llama-server's
> `/v1/chat/completions`, using three prompts: a 9.3K-token wikitext summary, a Python coding task and a 300-word
> prose answer. Prefill numbers are `llama-bench -p 4096 -n 0 -r 3`, or the llama-server `timings` for the 9.3K
> prompt. Where a cell says "~", the baseline came from an earlier harness on the same hardware. Each step below was
> measured A/B in a single session.

## Deviations from TheTom's branch

The baseline is [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant), branch
`feature/turboquant-kv-cache`. This repository was renamed from `llama-cpp-turboquant` on 2026-11-24 so that it is not
mistaken for a fork that tracks that branch. As of that date it differs from the baseline in these ways:

| Area | Deviation |
|---|---|
| Base | Rebased onto TheTom head `f7c3638e8` (2026-11-22) on 2026-11-24; nothing of TheTom's is missing as of that date |
| Mainline llama.cpp | 73 commits cherry-picked from ggml-org/llama.cpp that TheTom's last mainline sync (2026-08-06) does not have, and 3 more ported by hand. The first 21: flash-attention fixes and the RDNA4 head-dim-256 MMA path, MMQ fixes, the batch-1 correctness and security fixes, RMS_NORM + SCALE fusion, the MoE weighted reduction. Added 2026-11-24 from mainline up to `dbaf582af`: MoE NaN and empty-tile fixes, CUDA graph eviction, sticky NaN in recurrent state, on-device state copy sizes, 64-bit `mul_mat_q` offsets, fixes and tuning for NVIDIA (Maxwell, Pascal, Volta, SM103) and other AMD generations (RDNA1, RDNA3.5, RDNA4_M, VEGA20, CDNA3), and the server security fixes [#32098](https://github.com/ggml-org/llama.cpp/pull/32098), [#32113](https://github.com/ggml-org/llama.cpp/pull/32113) and [#32115](https://github.com/ggml-org/llama.cpp/pull/32115). The rest of mainline since 2026-08-06 is **not** here: most of it changes code this tree does not have, and a full merge conflicts in about 180 files |
| Ports of mainline PRs | Hand ports, adapted to this tree: [#29953](https://github.com/ggml-org/llama.cpp/pull/29953) (MMQ padding), [#22587](https://github.com/ggml-org/llama.cpp/pull/22587) (row-per-warp GDN kernel), [#30803](https://github.com/ggml-org/llama.cpp/pull/30803) (vec flash attention on RDNA4), part of [#26705](https://github.com/ggml-org/llama.cpp/pull/26705), and [#31037](https://github.com/ggml-org/llama.cpp/pull/31037) (trimmed MTP draft head), which mainline has not merged |
| Multi-GPU | Mixed-architecture HIP routing of float GEMMs through ggml's mmf/mmvf kernels instead of rocBLAS; one TurboQuant InnerQ scale per KV device, applied in the graph. Merged by TheTom as [#420](https://github.com/TheTom/llama-cpp-turboquant/pull/420), except the scale in the graph, which is offered as [#437](https://github.com/TheTom/llama-cpp-turboquant/pull/437) |
| RDNA4 kernels and fusions | MoE MMVQ routing for single tokens, fused MoE expert sum, gate/up + GLU fusion for 2-4 tokens, rope + SET_ROWS into a q8_0 KV cache, q/k RMS_NORM + MUL + ROPE (ggml-org #26767/#32500), batched CPY, narrow CONCAT, residual ADD folded into RMS_NORM, mmvf block sizes. Each has an off switch (see "Environment knobs added by this fork"). They are tuned and tested on gfx1201 + gfx1200 only |
| MTP | Only the last `h_nextn` row is kept for prompt batches; optional trimmed and requantized draft head |
| Server | `response_format: json_object` constrains output with the JSON grammar (the base left it unconstrained, so models could wrap JSON in markdown fences) |
| Models | Qwen4-35B-A3B (`qwen4exp`, ggml-org #33626 plus mainline's QSA/k-pool performance work) and Inkling 2 / Inkling 2 Mini (`inkling2`, `inkling2_loop`, text + vision, ggml-org #32217 and follow-ups), neither in TheTom's branch. `inkling2_loop` splits `-sm layer` over its physical layers (mainline assigns all weights to the first device). The DSpark drafter for Inkling 2 (`--spec-type draft-dspark`) is a hand port of ggml-org #32218; see "Branches" |
| Build | `.devops/rocm.Dockerfile` uses ROCm 10.1.0 (TheTom: 7.2.1); the production image is built with `ROCM_DOCKER_ARCH='gfx1200;gfx1201'` only |
| Tooling | Converter and Python dependencies moved to transformers 5; web UI dependency updates (see "Dependency updates") |
| CI | GitHub Actions are disabled here. The branch is tested on gfx1201 + gfx1200 (ROCm 10.1) only. The NVIDIA CUDA build (12.8.1) compiles, but this tree has not been run on an NVIDIA card (only the #420 branch has, on an RTX 5060), and Metal and Vulkan are not built; TheTom's CI and test gates do not run on it |

Known limits, raised in the review of #420, that apply to this branch as well:

- The mixed-arch routing covers float `src0` only. The TQ4_1S cuBLAS prefill, the quantized types MMQ declines and the
  `MUL_MAT_ID` cuBLAS fallback can still reach rocBLAS on a mixed-arch box.
- An MTP draft cache that shares layers with the target reads the target's InnerQ scale. With `TURBO_INNERQ` unset the
  scale is all ones, so output is unchanged.
- With partial offload (`-ngl` below the layer count) a single-GPU run holds two InnerQ scale copies, one on CPU and one
  on the GPU. `TURBO_INNERQ` does not help there: on the #420 branch turbo4 at `-ngl 20` had PPL 34.2 with it off and 37.4
  with it on.
- With `TURBO_INNERQ` set, a state saved with one InnerQ scale restores into a cache that uses another only when that
  cache holds no other cells. Otherwise the restore fails with an error and the caller has to reprocess the prompt.
  A state saved with an active scale is not readable by older builds (they report a layer count mismatch).
  Server context checkpoints with `TURBO_INNERQ` set are not tested.
- Server behaviour inherited from the mainline security fixes: http(s) media URLs (`image_url` and similar) that resolve to
  a private or local address are refused unless `--media-allow-private-urls` is given, and `--tools`, MCP servers or the
  MCP proxy on a non-loopback address without an API key need `--allow-unauthenticated-tools`.
- The vendored cpp-httplib is older than mainline's, so the SSRF fix pins the checked address with
  `set_hostname_addr_map`. The 8.9 GB `mul_mat_q` offset test case of mainline #32374 is left out of `test-backend-ops`.

## Optimizations, in the order they landed

### Correctness: making the mixed-architecture dual-GPU split work

| Change | Problem | Result |
|---|---|---|
| **Chunked mmf for float GEMMs on mixed archs** (ours, `ggml-cuda.cu`) | rocBLAS/Tensile's code-object cache isn't keyed by GPU arch. With gfx1200 and gfx1201 in one process, a gfx1200 kernel got launched on the gfx1201 → `no kernel image` abort on large prefill | 14B and larger models run split across both GPUs. Single-GPU and same-arch setups are untouched |
| **Chunked mmvf for the F32 MoE router** (ours) | The same bug on cohere2moe's F32 `ffn_gate_inp`, which has no RDNA4 MMA, so mmf declines it | North-Mini-Code runs dual-GPU at 262K. Before, it returned 502s on large prompts |
| ggml-org **[#29953](https://github.com/ggml-org/llama.cpp/pull/29953)** port: MMQ src1 padding | Out-of-bounds reads for 1–7-column batches | Correctness only; no performance change |
| **`GGML_PREC_F32` kept in the mixed-arch routing** (ours, 2026-12-16) | F16/BF16 GEMMs that ask for F32 precision went to mmf, which ignores the request | They go to mmvf. `test-backend-ops` MUL_MAT `prec=f32` on gfx1201 and gfx1200: 0/4 before, 4/4 after; all float MUL_MAT 632/632 |
| **64-bit channel offsets in mmvf** (ours, 2026-12-16) | 32-bit products could overflow on large tensors | Correctness only |
| **InnerQ scale applied in the graph** (ours, 2026-12-16) | With `TURBO_INNERQ` set, the forward scale was active only on the device that finished calibration and the inverse on all of them, or on none in `GGML_BACKEND_DL` builds | Both directions read the same per-device tensor, and each KV cache starts to use it when it is empty. See the table below. Off by default, and then output is unchanged |
| **InnerQ scale for sliding window caches and saved states** (ours, 2026-12-18, found by TheTom's review) | With `TURBO_INNERQ` set, Gemma 3 scaled the KV write but not the read (the sliding window context did not pass the scale on), and a state saved with one scale decoded wrongly in a cache with another | `test-llama-archs` InnerQ check on CPU for LLAMA and GEMMA3, 34/34 (a uniform scale cancels, mismatched states are adopted by an empty cache or rejected; since 2026-12-21 a rejected state leaves the scale alone and an emptied cache returns to the calibrated scale, both from TheTom's review of #437). Since 2026-12-24 the server treats a context checkpoint the context rejects as a miss and processes the prompt again (it aborted before); server test `test_ctx_checkpoints.py`, and Gemma 3 12B on 2 cards with a checkpoint of another InnerQ scale: 418 tokens processed again, same reply. Also since 2026-12-24 two scales within 1e-5 relative are the same scale (two servers with the same settings calibrate scales 1.6e-07 apart, and a slot file of an earlier server was rejected next to an active slot): restore across two servers on 2 cards works, files of another strength are still rejected; the server test passes on the 2 AMD cards with `TURBO_INNERQ=200 GGML_CUDA_DISABLE_GRAPHS=1` (with graph capture on, tinygemma3 aborted in warmup: the calibration check read the device while a graph was captured; fixed 2026-12-28, the check now runs before a capture or replay, and the server test passes with graph capture on; since the same day the check also waits for the compute stream before it reads the count and the sums, from TheTom's review of #443: `test-turbo-innerq-cuda-graph` 20/20 on each card, and Gemma 3 12B now finalizes at 224 tokens instead of 256, so an InnerQ state of an older build is rejected). Gemma 3 12B, 2 cards, 8 chunks, on: turbo4 PPL 10.37 (10.48 before, 10.52 off), turbo6 10.48 (10.62 before, 10.43 off); these gaps are inside the +/- 0.5 error, so the CPU check is the evidence |

InnerQ fix, Qwen3-1.7B Q8_0, perplexity on 16 chunks of 1024 tokens (lower is better), `TURBO_INNERQ=1000`:

| KV | Cards | InnerQ off | On, before | On, after |
|---|---|---:|---:|---:|
| turbo6 | 2 | 14.62 | 37.00 | 14.45 |
| turbo4 | 2 | 36.35 | 55.19 | 15.68 |
| turbo4 | 1 | 36.30 | 31.73 | 16.26 |

When calibration ends inside an 8192-token prompt, turbo6 now equals InnerQ off (19.17; 27.65 before). q8_0 and f16 KV are
unchanged (14.38 and 14.45).

ROCm 10.1 fixes the underlying rocBLAS bug (ROCm/rocm-libraries#4781). We keep our workaround anyway because it is
faster (pp4096 1606 vs 1544 t/s without it). `GGML_CUDA_NO_MIXED_ARCH_WORKAROUND=1` turns it off.

### Prefill and long context

| Step | Measured on | Before | After |
|---|---|---:|---:|
| **TheTom bump + 7 mainline cherry-picks**, chiefly **[#28102](https://github.com/ggml-org/llama.cpp/pull/28102)** (MMA flash attention for head dim 256 on RDNA4; qwen3.8 is D=256) | prefill @64K / @224K | 223 / 152 | 492 / 383 |
| **Per-device TurboQuant InnerQ scale** (ours). The shared scale tensor pulled all of navi44's attention WHT ops onto navi48: 39 graph splits instead of 3, and no pipeline overlap | pp (no MTP) / 9.3K with MTP | 808 / 754 | 1240 / 963 |
| **`--tensor-split 1.2,1`** (was 0.88,1). navi48 has twice the bandwidth | 9.3K prefill | 964 | 995 |
| **Single-launch mixed-arch mmvf** (ours). The F32 GDN alpha/beta GEMM went from ~98K eight-column launches per 4K prompt to one launch | pp4096 | 1372 | 1450 |
| **Row-per-warp GATED_DELTA_NET kernel**, a port of [#22587](https://github.com/ggml-org/llama.cpp/pull/22587) onto TheTom's keep_rs/checkpoint contract (ours). It is also closer to a CPU-reference GDN: KLD 0.0046 vs 0.0071 | pp4096 / 9.3K with MTP | 1450 / 1064 | 1491 / 1083 |
| **`-b 8192`** (was 1024). MTP reads `h_nextn` back after every batch, which drains the layer-split pipeline; navi48 then idles and down-clocks to ~1.6 GHz | 9.3K with MTP | 1084 | 1306 |
| **MTP: keep only the last `h_nextn` row for prompt batches** (ours). Every row was being copied into a buffer that is only read for verify batches | 9.3K with MTP | 1291 | 1309 |
| **ROCm 7.2.1 → 10.1.0** base image (TheRock build) + batch-1 cherry-picks, same conditions | 9.3K with MTP | 1307 | 1303–1321 (flat) |

### Decode

| Step | Prompt: summary / code / prose | Before (t/s) | After (t/s) |
|---|---|---:|---:|
| **MTP self-speculation** (`--spec-type draft-mtp`, NextN head from the main GGUF) | code / prose | 21.5 / ~21 | 41.5 / 32.4 |
| **`--tensor-split 1.2,1`** | summary / code / prose | 29.98 / 40.76 / 33.37 | 32.63 / 41.01 / 34.63 |
| ggml-org **[#31037](https://github.com/ggml-org/llama.cpp/pull/31037)** port: trimmed MTP draft head (`LLAMA_MTP_DRAFT_VOCAB=65536`). The draft only proposes ids below 65536 and the target still verifies, so output is unaffected | summary / code / prose | 32.63 / 41.01 / 34.63 | 34.72 / 45.56 / 37.13 |
| **ROCm 7.2.1 → 10.1.0** + batch 1, same conditions | summary / code / prose | 33.1 / 48.1 / 35.1 | 35.0 / 46.6 / 37.1 |
| **[#30803](https://github.com/ggml-org/llama.cpp/pull/30803) port**: RDNA4 block-per-lane q8_0/q4_0 K plus GQA head batching in the vec FA kernel. North only; see the table above | North @64K | 23.8 | 43.3 |
| **navi48 DPM `high` only while serving** (host service, not fork code). The split leaves navi48 idle between bursts and its DPM drops to ~1.6 GHz; a watcher polls both GPUs' busy % every 250 ms, sets `high` on load and `auto` 30 s after. Idle power stays ~15 W instead of 38 W | summary / code / prose; 9.3K prefill | 35.2 / 46.6 / 37.1; 1350 | 39.1 / 51.5 / 41.0; 1394 |
| **`--spec-type ngram-simple` on North-Mini-Code**: draft-free n-gram speculation. North has no MTP head and the only EAGLE3 draft doesn't load in this fork | North: code edit / fresh code | 57.1 / 58.4 | 139.9 / 58.0 |
| **Single-token MUL_MAT_ID through the MoE MMVQ kernel on RDNA4** (ours, `exp/moe-n1`, deployed 2026-10-26). A rocprofv3 profile of North's fresh-code decode showed the expert matmuls taking ~45% of GPU time at ~100 GB/s: the generic `mul_mat_vec_q` runs 8 warps per output row on RDNA4, so North's short expert rows (Q5_K down K = 768, Q4_K gate/up K = 2048) leave most lanes idle. One-token calls now use the fork's dedicated `mul_mat_vec_q_moe` kernel (one warp per 2 rows per expert slot), which already served 2–8 tokens, including its fused SwiGLU gate/up form. Microbenchmark on navi48: Q5_K down 146 → 86 µs, Q4_K gate/up 86 → 65 µs (navi44 flat). `GGML_CUDA_MMVQ_MOE_N1=0` restores the old routing. Only MoE models are affected; Qwen3.8 is dense | North: code edit (first 1200 tokens) / fresh code | 163.7 / 58.2 | 180.8 / 73.3 |
| **Fused decode MoE expert sum** (ours on top of [#25952](https://github.com/ggml-org/llama.cpp/pull/25952), `exp/moe-sum`, deployed 2026-10-26). For one token the graph sums the weighted expert outputs as mul → cont(permute) → sum_rows, and on navi44 sum_rows alone cost 10–12 µs per layer. A new matcher recognises that 4-node form and runs it through #25952's weighted-reduction kernel. `GGML_CUDA_MOE_WEIGHTED_REDUCTION=0` disables both forms. Summation order changes, so output text can differ slightly | North `llama-bench tg128`, empty / 16K context | 74.7 / 68.5 | 79.4 / 71.6 |
| **`--device ROCm1,ROCm0` for North** (launch flag). North ties its output layer to the token embedding (570 MB), and llama.cpp puts it on the last device. With the default order that is navi44, where it costs 1.8 ms per token. Reversing the order moves it to navi48; the split ratio follows the device list. VRAM peak 13.9 GB navi44 / 14.4 GB navi48. At the time it was rejected for Qwen3.8 (it filled navi48 or cost 17% prefill); see the 2026-10-27 row below | North `llama-bench tg128`, empty / 16K context; llama-server fresh code | 79.4 / 71.6; 73.3 | 83.3 / 74.0; **80.9** |
| **`--tensor-split 1.3,1`** for Qwen3.8 (was 1.2,1), re-tuned after the GDN kernel, `-b 8192`, the clock watcher and the new build. 1.1 / 1.4: 1334 / 1482 prefill, but 1.4 lost short-prompt prefill (254 → 188); `-ub` 384 / 512 were slower than 256. North stayed at `1,1` then: 1.4,1 gained ~3% on fresh code but left navi48 ~0.4 GB free while it drove the desktop (superseded below) | summary / code / prose; 9.3K prefill | 38.9 / 51.5 / 41.0; 1371 | 39.3 / 52.1 / 41.5; 1451 |
| **Branchless Q4_K/Q5_K scale unpack in mmvq** (vecdotq part of [#26705](https://github.com/ggml-org/llama.cpp/pull/26705), `exp/qwen-q5k`, deployed 2026-10-26 as `app-7f2bd32`). A rocprofv3 profile of Qwen3.8 decode showed the weight matmuls already at 91–96% of bandwidth except Q5_K at the 4-column MTP verify width: 48% on navi48, 62% on navi44, because the scale unpack branched on `j` and re-ran for every column. The compiler now hoists it | Qwen3.8 + MTP: summary / code / prose | 39.3 / 52.1 / 41.5 | 41.9 / 54.6 / 42.1 |
| **q8_1 quantize cache shared across weight types** (ours, `exp/qwen-q5k`). The cache was keyed on the weight type, which the q8_1 layout doesn't depend on, so Qwen3.8's Q5_K + IQ4_XS projections on one input each re-quantized it (~80 launches per token). Outputs token-identical | Qwen3.8 + MTP: summary / code / prose | 41.9 / 54.6 / 42.1 | 42.1 / 54.8 / 42.3 |
| **Gate/up + GLU fused for 2–4-token batches on RDNA4, and row-broadcast operands in the elementwise chain** (ours, `exp/qwen-q5k`). MTP verify batches ran gate, up and GLU as three kernels, and GDN's ADD → SOFTPLUS → MUL as three. `GGML_CUDA_MMVQ_FUSE_NCOLS=0` disables the first. Outputs token-identical | Qwen3.8 + MTP: summary / code / prose | 42.1 / 54.8 / 42.3 | 42.2 / 54.9 / 42.4 |
| **Three small decode fusions** (ours, `exp/small-fusions`, deployed 2026-10-26 as `app-6224105`). The MTP verify step launches ~2,400 kernels at ~2.5 µs of HIP dispatch gap each, so removing launches pays directly. (1) Narrow dim-0 CONCAT (ne0 ≤ 32, e.g. the GDN conv-state window) gets a one-thread-per-element kernel instead of the generic one. (2) Runs of consecutive same-layout f32 CPYs (state snapshots) go out as one launch (`GGML_CUDA_BATCHED_CPY=0` disables). (3) The residual ADD folds into the following RMS_NORM + MUL (`GGML_CUDA_ADD_RMS_NORM=0` disables). Outputs token-identical; North unchanged (81.5) | Qwen3.8 + MTP: summary / code / prose | 42.2 / 54.9 / 42.3 | 43.2 / 56.3 / 43.5 |

| **Merged Q/K/V weights for North** (model file, not fork code, deployed 2026-10-27). The GGUF ships `attn_q`, `attn_k` and `attn_v` as separate tensors, so every layer ran three matmuls on the same input. An offline rewrite stacks them into one `attn_qkv` tensor per layer (rows Q\|K\|V, bytes copied unchanged), which the `cohere2moe` loader already accepts. `GGML_CUDA_GRAPH_OPT=1` asserts with the merged file, so leave it off | North `llama-bench tg128`, empty context | 82.8 | 85.2 |
| **North decode kernel cuts** (ours, `exp/rope-q8-setrows`, deployed 2026-10-27 as `app-e7b5abb`). A rocprofv3 trace of North decode showed the GPUs 66% busy, with 28% lost to launch gaps, so this removes launches. (1) K's rope writes straight into the q8_0 KV cache: the existing ROPE + VIEW + SET_ROWS fusion only handled f16/f32 caches, and never fired on North because its iswa graph put the V view between them (now K is expanded last). `GGML_CUDA_ROPE_Q8_FUSE=0` disables. (2) The q8_1 quantize cache holds two entries and also serves MUL_MAT_ID, so the MoE gate/up reuse the quantization of `attn_norm` made for QKV (North's attention and MoE run in parallel off the same norm). (3) Both residual ADDs fold into the MoE weighted reduction; when its output aliases recycled expert memory, a single-block staged variant runs instead (`GGML_CUDA_MOE_WR_ADDS=0` disables). The rope fusion rounds differently in the last bit; against an f16 KV cache it is as close as before (KLD 0.0081 vs 0.0084). Qwen3.8 output token-identical, decode +0.5% | North llama-server fresh code; 9K-context decode | 85.2; 79.1 | 88.2; 81.7 |
| **RDNA4 mmvf block size for North's MoE router** (ours, `exp/router-mmvf`, deployed 2026-10-27 as `app-ce88c8c`). North's f32 router (`ffn_gate_inp`, 128 × 2048) cost 13.2 µs per layer on navi44 against 2.0 µs on navi48. A rocprofv3 kernel trace showed it is not bandwidth: RDNA4 has a 3–5× slow mode for some row-count × block-size combinations of `mul_mat_vec_f` (around 32K threads in flight on navi44, worst at power-of-two row lengths). On RDNA4, GEMVs with 65–128 rows now launch 128-thread blocks (3.1 µs on navi44; `GGML_CUDA_MMVF_SMALL_BS=0` disables). The lower bound matters: Qwen3.8's 48-row `ssm_alpha`/`ssm_beta` tensors slowed 8% under a ≤128 rule. The f32 loop is also unrolled (`GGML_CUDA_MMVF_UNROLL=0` disables), and North's logit scale of exactly 1.0 is skipped. KLD vs f16 0.0078 (was 0.0081); Qwen3.8 output byte-identical | North llama-server fresh code; 9K-context decode | 88.2; 81.8 | 89.4; 82.9 |
| **Output layer on navi48 for Qwen3.8; more North layers on navi48** (launch flags, 2026-10-27). Once the rog desktop moved to the iGPU, navi48 had the headroom: Qwen3.8 now runs `--device ROCm1,ROCm0 --tensor-split 1,1.4`, which puts its 1 GB Q6_K output layer and the MTP draft head on the faster card (VRAM peak 10.2 GB navi44 / 16.0 GB navi48; pinning only `output.weight` with `-ot` instead halved prefill). North moved from `1,1` to `1,1.4`: fresh code 80.2 → 82.2, prefill +2% | Qwen3.8 + MTP: summary / code / prose; 9.3K prefill | 43.0 / 55.9 / 43.1; 1464 | 45.0 / 57.0 / 43.8; 1389 |

### Mainline cherry-picks (batch 1: correctness and security)

[#28198](https://github.com/ggml-org/llama.cpp/pull/28198) (concurrent streams per split on multi-GPU), [#28475](https://github.com/ggml-org/llama.cpp/pull/28475) (races in mmid/mmf), [#28068](https://github.com/ggml-org/llama.cpp/pull/28068) (GDN q/k l2-norm matches FLA:
`rsqrt(sum+eps)`), [#28149](https://github.com/ggml-org/llama.cpp/pull/28149) (allocation-failure checks), [#29384](https://github.com/ggml-org/llama.cpp/pull/29384) (gguf integer overflow), [#29856](https://github.com/ggml-org/llama.cpp/pull/29856) (recurrent-state reserve
covers every split), [#30135](https://github.com/ggml-org/llama.cpp/pull/30135) (`ggml_acc` OOB write), [#26771](https://github.com/ggml-org/llama.cpp/pull/26771) (stale CUDA graphs after pool flush), [#30836](https://github.com/ggml-org/llama.cpp/pull/30836) (mmf warp
size), [#30969](https://github.com/ggml-org/llama.cpp/pull/30969) (`ggml_time_us` overflow), [#30885](https://github.com/ggml-org/llama.cpp/pull/30885) (gfx12 bf16 WMMA operand type), [#29755](https://github.com/ggml-org/llama.cpp/pull/29755) (grammar recursion limit).
[#29393](https://github.com/ggml-org/llama.cpp/pull/29393) (RMS_NORM+SCALE fusion) is included so that [#28068](https://github.com/ggml-org/llama.cpp/pull/28068)'s extra scale op doesn't add a kernel launch. The batch is
performance-neutral: pp4096 1606 → 1611, and decode is within run-to-run noise.

## Tried and rejected

| Experiment | Result |
|---|---|
| ggml-org **[#28702](https://github.com/ggml-org/llama.cpp/pull/28702)** (fused gate/up + GLU MMQ) | Slower on RDNA4 at every batch size: pp4096 1518 → 1471–1489 at `-ub 256`, −1% at 512 and 1024. Branch `exp/mmq-glu-fusion-28702` |
| `-ub` 128 / 512 / 1024 (256 is production) | pp4096 859 / 1442 / 1327 vs 1496 |
| `--spec-chain 3` | Decode on the summary prompt 33.1 → 29.3 |
| `--spec-draft-n-max` 4 or 5 | Worse than the default of 3 |
| `draft-mtp-adaptive` | 38.0 / 30.4 vs 41.5 / 32.4 |
| Quantised draft KV (`-ctkd/-ctvd q8_0`) | No speedup; +0.5 GB (the draft KV already inherits turbo4) |
| Separate, larger n_ubatch for the MTP draft context | No gain, because the MTP head decode is compute-bound; +0.7–1.9 GB |
| Disabling HIP graphs | About −1% |
| `power_dpm_force_performance_level=high` on navi48 permanently | +11% MTP decode, but 38 W idle instead of 8 W around the clock. Replaced by the busy-triggered watcher above |
| Other n-gram modes on North (code edit / fresh) | ngram-mod 109 / 58, ngram-map-k4v 91 / 58, ngram-map-k 80 / 58, ngram-cache 90 / 52 (slower on fresh) vs ngram-simple 140 / 58 |
| ggml-org **[#30804](https://github.com/ggml-org/llama.cpp/pull/30804)** + **[#31053](https://github.com/ggml-org/llama.cpp/pull/31053)** (chunked CUDA graphs), batch 2a | No change at any chunk size (0 / 256 / 512 / 1024): 9.3K prefill 1366–1367 vs 1371, decode within 0.4%. Graph launch overhead is not a bottleneck here. Branch `exp/cp-batch2a` |
| ggml-org **[#29353](https://github.com/ggml-org/llama.cpp/pull/29353)** (chunked tensor-core GDN), batch 2b | Ported with RDNA4 WMMA tiles; correct (GDN 52/52, PPL 6.7491 → 6.7452) but not faster at Qwen3.8's shape (16 K / 48 V heads): navi48 5% slower at 256 tokens and 23–31% slower at 1–4K; navi44 7% faster at 256. GDN is ~10% of prefill. Mainline enables it only on RDNA3.5 at ≥ 2048 tokens. Branch `exp/cp-batch2b` |
| ggml-org **[#30087](https://github.com/ggml-org/llama.cpp/pull/30087)** (4 GDN columns per warp), batch 2b | Not needed: it changes the legacy column kernel, and this fork defaults to the row-per-warp port, which already processes 4 columns per warp |
| ggml-org **[#25952](https://github.com/ggml-org/llama.cpp/pull/25952)** (fused MoE weighted expert reduction), batch 3 | North fresh decode 58.2 → 58.6 (+0.6%, noise): on its own it only matches the multi-token form. Changes summation order, so outputs diverge. Its kernel is reused by the deployed fused decode MoE sum above. Branch `exp/cp-batch3` |
| Batch 3 PRs that don't apply to North | [#29184](https://github.com/ggml-org/llama.cpp/pull/29184) (shared experts) and [#29181](https://github.com/ggml-org/llama.cpp/pull/29181) (grouped top-k): North has neither. [#27978](https://github.com/ggml-org/llama.cpp/pull/27978): only adds n_expert_used = 10; North's 8 already has the fast path. [#30517](https://github.com/ggml-org/llama.cpp/pull/30517): low-bit MMVQ, needs earlier mainline MMVQ refactors and only touches Q6_K among North's types. [#27621](https://github.com/ggml-org/llama.cpp/pull/27621) (multi-token MoE fusion) is deferred: mainline refactored the MoE MMVQ kernel first, and multi-token batches already use the faster kernel |
| RDNA4 small-K MMVQ (rows per block = warps per block for short rows) | Q4_K gate/up 129 → 87 µs on navi48 alone, but no end-to-end gain on top of the single-token MoE routing (73.3 vs 73.3 t/s) |
| `HIP_FORCE_DEV_KERNARG=1` (Qwen3.8 decode) | No change (52.14 vs 52.16 code) |
| `--backend-sampling` (Qwen3.8) | Doesn't engage: this ROCm build lacks TOP_K / ARGSORT for a 248K-token vocabulary, so sampling falls back to the CPU; −5% prefill on a 9.3K prompt |
| ggml-org **[#25940](https://github.com/ggml-org/llama.cpp/pull/25940)** (RDNA4 Q6_K/Q2_K MMQ fixes + MMQ/hipBLAS crossovers) on `app-7f2bd32` | North prefill pp512 / 2048 / 8192: 2472 / 3550 / 3733 → 2493 / 3573 / 3758 (+0.6–0.8%); Qwen3.8 pp4096 1711 → 1713. Tests pass (162/162). With it, bypassing the mixed-arch routing (`GGML_CUDA_NO_MIXED_ARCH_WORKAROUND=1`) is +2% on North prefill but −5.6% on Qwen3.8. Branch `exp/mmq-25940` |
| navi44 at DPM `high` while serving | navi44 already runs at ~3.0 GHz (of 3.19) and is nearly always busy during decode; little to gain |
| COMPUTE power profile (`pp_power_profile_mode=5`, both cards, instead of the navi48 watcher) | Qwen3.8 MTP decode −11% (42.2 / 54.9 / 42.3 → 37.7 / 49.2 / 38.0) and 9.3K prefill −5%; North +2–4% (navi48 boosts to 3.3 GHz under it, but its median clock while busy drops from 2.46 to 1.68 GHz) |
| DRY sampler as a loop guard for North (`--dry-multiplier 0.8`) | Two of 37 long North reasoning runs repeated a checklist block 28–33×. DRY didn't stop the repeating seed, and one fresh-code check failed that passed without it |
| `--backend-sampling` for North | Doesn't engage either: no TOP_K / ARGSORT on this ROCm build, and llama-server turns it off under speculation (`ngram-simple`) |
| EAGLE3 draft for North (community GGUF) | Doesn't load: TheTom's EAGLE3 loader predates mainline's (`extract_layers` key, full d2t matrix). Real-world acceptance of that draft is ~1.28 anyway |

## Upstream contributions

- **[TheTom/llama-cpp-turboquant#410](https://github.com/TheTom/llama-cpp-turboquant/pull/410)** (opened 2026-10-28):
  24 of the items above, rebased onto TheTom's head `643956891` (branch `pr/rdna4-decode-fusions-v2`). Against that
  head: North `tg128` 59.5 -> 84.1 t/s (+41%), Qwen3.8 `pp4096` 2.1x, full `test-backend-ops` on both cards. The first
  review asked for three changes, prepared as three follow-up commits:
  - the chunked mmf/mmvf fallback is limited to HIP builds. On CUDA it also fired for mixed NVIDIA archs (e.g. a 3090
    next to a 4090), where cuBLAS has no cross-arch problem and the 16-column slicing would cost prefill;
  - the q8_0 rope + SET_ROWS fusion requires `n_dims % 64 == 0`. With partial rotary (`n_dims` = 32, 96, ...) a 32-wide
    CUDA warp split between the rotated and pass-through branches, which reach the scale shuffle from different call
    sites under a full mask;
  - `LLAMA_MTP_PROF` is dropped from the PR (instrumentation only).

  None of the three changes behaviour on this setup: the build is HIP, North's rope covers all 128 head dims, and the
  profiling knob is off by default.
- **#410 was split into three PRs** at TheTom's request. The first,
  **[TheTom/llama-cpp-turboquant#420](https://github.com/TheTom/llama-cpp-turboquant/pull/420)** (multi-GPU: mixed-arch
  routing and per-device InnerQ scale), was reviewed on 2026-11-22; the review items were addressed and the branch rebased
  onto `f7c3638e8` on 2026-11-24 (pp4096 767 -> 1563 t/s against that head). A second review was answered on 2026-12-15
  with three commits (F32 precision, 64-bit mmvf offsets, InnerQ in the graph), which are cherry-picked here. TheTom
  merged #420 on 2026-12-19 without the InnerQ-in-graph commit; that commit, with fixes for two review findings
  (Gemma 3 sliding window caches, saved states), is
  **[#437](https://github.com/TheTom/llama-cpp-turboquant/pull/437)** and is also cherry-picked here. The MoE/mmv
  kernels and the GDN fusions follow as later PRs. The PR branches live in
  [brosequist/llama-cpp-turboquant-pr](https://github.com/brosequist/llama-cpp-turboquant-pr).
- **ggml-org/llama.cpp**: the single-token MoE MMVQ routing (`GGML_CUDA_MMVQ_MOE_N1`) ports to mainline as a one-line
  dispatch change in `mmvq.cu`, since mainline's MoE kernel already handles every fused form. On mainline: Gemma 4
  26B-A4B `tg128` +13.7% (RX 9070 XT) / +13.8% (RX 9060 XT), North +15.9% (+12.0% at 16K context); prompt processing
  unchanged.

## Dependency updates

2026-11-03: cleared the Dependabot alerts on this branch, from 129 open (5 critical, 63 high) to 3 low. This is ahead of
upstream, which still pins transformers 4.57.6. The live server is unaffected: it runs with `--no-webui`, and the fork's
C++ is not something Dependabot scans. Dependabot only scans this default branch, so `deploy/*` and `exp/*` get no alerts.

| Area | Versions |
|---|---|
| Converters | transformers 5.22.1, torch 2.14.1, torchvision 0.29.1; `pyproject.toml` now needs Python 3.11 |
| Other Python tools | GitPython 3.2, pytest 9.0.3, Snapdragon certifi 2026.10.19, idna 3.15, urllib3 2.8.0 |
| `tools/ui` | Storybook 10.6.5, DOMPurify 3.4.17, Vite 7.3.7, Vitest 4.1.12, Mermaid 11.17.2, MCP SDK 1.32.2 |
| `tools/ui` overrides | sharp 0.35.5, KaTeX 0.18.2, minimatch 11.0.4, glob 14.0.3, postcss-selector-parser 6.1.5 under `@tailwindcss/typography` |

**transformers 5 needs aliases.** It changes the pre-tokenizer check hash for several tokenizers, so five aliases sit just
before `if res is None` in `conversion/base.py`, outside the generated table. Without them `deepseek-llm` and
`deepseek-coder` fail to convert. The DeepSeek tokenizers only lose a BOS from the check text; `gpt-4o`, `jina-v1-en` and
`a.x-4.0` are encoded differently by `AutoTokenizer` but match when loaded straight from `tokenizer.json`.

Vocab-only conversion of 84 public tokenizers, compared across 4.57.6 and 5.22.1: 75 convert on 5.x, up from 71 (North
Mini Code, both LFM2.5 models and talkie need 5.x). A tiny Qwen2 model with weights is byte-identical. What differs:

- DeepSeek-V3 and JoyAI-LLM-Flash are labelled `joyai-llm`, DeepSeek-R1-Distill `qwen2`. Same pre-tokenizer behaviour in
  `src/llama-vocab.cpp`.
- Hunyuan-4B's EOS is 120026, not 120020: the converter's `eod_token_id` override now takes effect.
- Solar Open gains expert-group settings of 1. Youtu changes key order only. Trinity's tokenizer-only repo loses defaults.

Not tested: 14 gated or missing tokenizers (Llama, Gemma, Command R, ...), `gpt-4o` and `A.X-4.0` end to end (hash level
only), full-size models, vision and LoRA conversion. The first real conversion is the real test.

**minimatch and glob must move together.** Forcing minimatch 11 alone makes glob 11 match nothing, so the build still
passes but the service worker's precache drops from 10 entries to 2. glob 14 is built on minimatch 11. ESLint and
workbox-build declare older ranges, so both overrides are unsupported combinations; `tests/unit/pwa.spec.ts` catches the
failure, and `has PWA icons` and `has favicon.ico` in that file already failed before these changes.

**Still open:** `@sveltejs/kit` (2 low; needs SvelteKit 3, Vite 8 and TypeScript 6) and `deepmerge` (1 low; no fixed
version).

**At the next upstream sync:** keep the higher versions and the aliases, resolve `tools/ui/package-lock.json` to the
higher versions, and drop any override upstream's packages make unnecessary. Before another transformers bump, compare
tokenizer hashes across all public repos in `convert_hf_to_gguf_update.py`, not a sample: 9 of the first 10 matched.

## Environment knobs added by this fork

Every behaviour change below can be turned off at run time, which is how each one was A/B'd.

| Variable | Default | Effect |
|---|---|---|
| `GGML_CUDA_MMVQ_MOE_N1=0` | on | Single-token `MUL_MAT_ID` goes back to the generic mmvq kernel (RDNA4 only) |
| `GGML_CUDA_MOE_WEIGHTED_REDUCTION=0` | on | Disables the fused MoE weighted expert sum (#25952 and the decode-form matcher) |
| `GGML_CUDA_MMVQ_FUSE_NCOLS=0` | on | Gate/up + GLU fusion stays single-token only (RDNA4 only) |
| `GGML_CUDA_BATCHED_CPY=0` | on | Consecutive same-layout f32 CPYs run as separate launches again |
| `GGML_CUDA_ADD_RMS_NORM=0` | on | Residual ADD runs as its own kernel before RMS_NORM + MUL |
| `GGML_CUDA_ROPE_Q8_FUSE=0` | on | K rope runs separately from the q8_0 KV-cache write |
| `GGML_CUDA_RMS_NORM_ROPE=0` | on | q/k RMS_NORM + MUL and ROPE (+ an f32/f16 KV-cache write) run as separate kernels again (ggml-org #26767/#32500 port). A rope_norm K that writes a q8_0 cache always keeps the rope + q8_0 SET_ROWS fusion instead |
| `GGML_CUDA_MOE_WR_ADDS=0` | on | Residual ADDs stay out of the MoE weighted reduction |
| `GGML_CUDA_MMVF_SMALL_BS=0` | on | 65–128-row mmvf GEMVs keep the default block size (RDNA4 only) |
| `GGML_CUDA_MMVF_UNROLL=0` | on | The f32 GEMV inner loop is not unrolled |
| `GGML_CUDA_NO_MIXED_ARCH_WORKAROUND=1` | off | Skips the chunked mmf/mmvf routing for mixed-arch GEMMs and uses rocBLAS (needs ROCm ≥ 7.12; slower here) |
| `GGML_CUDA_GDN_ROWS=1` | off | Uses the row-per-warp GATED_DELTA_NET port instead of the default column kernel (4 state columns per warp, ggml-org #30087) |
| `LLAMA_MTP_DRAFT_VOCAB=<rows>` | off | Keeps only the first rows of the MTP draft's output head (#31037 port); production uses 65536 |
| `LLAMA_MTP_PROF=1` | off | Logs per-batch target decode vs MTP `process()` / draft time (adds syncs). Not in the TheTom PR |
| `LLAMA_QSA_KPOOL=0` | on | qwen4exp QSA goes back to pooling every indexer key on each ubatch instead of the persistent pooled keys (k-pool port of ggml-org #29751 and follow-ups) |
| `LLAMA_GRAPH_TIMING=1` | off | Logs host time per ubatch phase (graph build, sched alloc, set inputs, reuse sync, compute submit) when the context is freed |
| `LLAMA_PREFILL_RESERVE=0` | on | Prefill graphs no longer reserve their shape at full-context sizes; with two GPUs the scheduler then reallocates and syncs both on most prefill ubatches at long context |

TheTom's own knobs (`GGML_CUDA_Q8CACHE`, `GGML_CUDA_FUSE_CHAIN`, `TURBO_*`, …) are listed in AGENTS.md.

## Branches

**`bump/thetom-1021-mainline` (the default branch) holds the last fork code that ran in production** (`app-643776b`), plus the
2026-12-16 fixes from the review of #420, which were tested on both cards but not deployed. Since 2026-12-07 production runs
mainline llama.cpp with the patches in
[brosequist/llama-cpp-rdna4-multigpu](https://github.com/brosequist/llama-cpp-rdna4-multigpu), without TurboQuant. Until then,
after each deploy, the deployed branch was merged into this one (first done 2026-10-26 for `exp/qwen-q5k` / `app-7f2bd32`). Before that it carried only these docs on
top of the 2026-10-24 code.


`deploy/rocm101-stack` = `exp/gdn-rows-per-warp` → `exp/mtp-no-batch-sync` → `exp/rocm-10.1` → `exp/cp-batch1` →
[#30803](https://github.com/ggml-org/llama.cpp/pull/30803) (`exp/fattn-vec-rdna4-30803`). Earlier steps are on `exp/turbo-innerq-per-device`, `exp/mmvf-single-launch`,
`deploy/qwen38-mtp-tune`, `fix/mmq-oob-29953`, `fix/multigpu-mixed-arch-mmf-gemm` and
`fix/cohere2moe-mixedarch-router-mmvf`.

`exp/moe-n1` = `deploy/rocm101-stack` + the single-token MoE routing. `exp/moe-sum` = `exp/moe-n1` + #25952 + the decode-form matcher (deployed 2026-10-26). `exp/qwen-q5k` = `exp/moe-sum` + the branchless Q4_K/Q5_K unpack, the cross-type q8 cache and the two multi-token fusions (deployed 2026-10-26 as `app-7f2bd32`). `exp/small-fusions` = `exp/qwen-q5k` + narrow CONCAT, batched CPY and ADD → RMS_NORM → MUL (deployed 2026-10-26 as `app-6224105`). `exp/rope-q8-setrows` = `exp/small-fusions` + the q8_0 rope fusion, two-entry quantize cache and residual-add folding (deployed 2026-10-27 as `app-e7b5abb`). `exp/router-mmvf` = `exp/rope-q8-setrows` + the RDNA4 mmvf block size, unrolled f32 loads and the unit logit-scale skip (deployed 2026-10-27 as `app-ce88c8c`). Rejected experiments: `exp/cp-batch2a`, `exp/cp-batch2b`, `exp/cp-batch3`, `exp/mmq-glu-fusion-28702`.

`deploy/json-object` = the production tree of 2026-11-24 (`bump/thetom-1122`) + `response_format: json_object` constrained by the JSON grammar (deployed 2026-12-05 as `app-a84d698`; replaced 2026-12-06 by `app-dcb5bec`, which carries the same fix).

**Qwen4 (deployed 2026-12-06 as `app-dcb5bec` from `exp/qwen4-rmsrope`).** `exp/qwen4` = `deploy/json-object`'s base + Qwen4-35B-A3B support (ggml-org #33626 on the fork's qwen4exp, merged tensors #31028) + the json_object fix + a port of mainline's qwen4exp performance work: MoE MMQ tile width (#28552), GDN column kernel with 4 columns per warp, now the default (#30087; `GGML_CUDA_GDN_ROWS=1` selects the row kernel), hc ops and the hc_post chain fusion (#28901, #30602), rms_norm+mul (#28896), `ggml_top_k_mask` (#30640) with block-level QSA selection, a fix for a graph reallocation and full sync every ubatch under pipeline parallelism (the reserve graph had no indexer context), scheduler fixes (#26040, #29634), the qwen3-coder parser fix (#30557) and separate graph arenas for batches with and without outputs (#28549). `exp/qwen4-kpool` = `exp/qwen4` + mainline's persistent QSA k-pool (pooled indexer keys kept in the cache, only new pools re-pooled; sparse flash attention over the selection; `LLAMA_QSA_KPOOL=0` restores the old path) and the 4-head lightning-indexer kernels (#29825, #29901). Qwen4 IQ4_XS on the two cards, q8_0 KV (turbo KV keeps the old QSA path): pp2048 1253 → 1696 t/s, tg128 37.8 → 44.4, pp512 at 8K depth 701 → 1368, decode at 8K 30.9 → 38.9 (mainline: 2766 / 44.5 / 2083 / 41.9); KLD vs mainline at 16K 0.0146. `exp/qwen4-kpool` also fixes two bugs in the fork's qwen4exp PLE n-gram history (present since the original port): after rejected MTP drafts the history was left short, so the next tokens hashed EOS instead of their real predecessors (draft rollback NMSE 8e-3 -> 5e-15), and the second sequence of a multi-sequence ubatch read the wrong history offset (only with more than one server slot). `test-llama-archs` now checks draft rollback and multi-sequence batches for every recurrent or hybrid arch. With both fixes, 51 replayed n8n requests agree with mainline Qwen4 100% (Gmail), 95% (Calendar) and 100% (cluster agent); replay wall time 428 s (mainline 307 s, fork before the port 585 s).

**Qwen4 follow-up branches (2026-12-05/06), each on top of the previous:**
- `exp/qwen4-rmsnorm` = `exp/qwen4-kpool` + the float4 rms_norm of ggml-org [#29720](https://github.com/ggml-org/llama.cpp/pull/29720) (rms_norm kernel time now equal to mainline). Qwen4 pp2048 1694 -> 1732 t/s, pp512 at 8K 1384 -> 1420, qwen3.8 pp2048 1582 -> 1604.
- `exp/qwen4-moelin` = + ggml-org [#31047](https://github.com/ggml-org/llama.cpp/pull/31047) (linear MoE data layout for MMQ/MMF; hand-merged, MoE tile choice now on every architecture as upstream) + fewer per-ubatch strided copies in the qwen4exp graph + `LLAMA_GRAPH_TIMING`. Qwen4 pp2048 1744 -> 1827; numerics unchanged.
- `exp/qwen4-rmsrope` = + the RMS_NORM + MUL + ROPE/MROPE/IMROPE fusion of ggml-org [#26767](https://github.com/ggml-org/llama.cpp/pull/26767) and [#32500](https://github.com/ggml-org/llama.cpp/pull/32500) (`GGML_CUDA_RMS_NORM_ROPE=0` disables it; it fires on qwen35 and qwen4exp and matches mainline's kernel counts, speed unchanged) + k-pool counts padded to power-of-two buckets + the long-context prefill fixes below + mainline's CUDA/HIP top-k for rows wider than 1024 (ggml-org [#27466](https://github.com/ggml-org/llama.cpp/pull/27466), [#28713](https://github.com/ggml-org/llama.cpp/pull/28713), [#31084](https://github.com/ggml-org/llama.cpp/pull/31084); without CUB the fork's HIP TOP_K stopped at 1024 columns, so the k-pool top-k ran on the CPU once per layer). Deployed 2026-12-06 as `app-dcb5bec` for every model; superseded the same day by `exp/inkling2` (`app-b8a484b`), which is this branch plus the Inkling port (release checks: full `test-backend-ops` on both cards with only the known `*_cr` flakes, qwen3.8 and north unchanged in decode and faster in long prefill: north 8K prompt 2116 -> 4418 t/s).
- `exp/qwen4-fewrow` (off `exp/qwen4-moelin`, reference only, not adopted): the HIP WMMA few-row MMQ of [#32224](https://github.com/ggml-org/llama.cpp/pull/32224) plus an IQ4_XS decoder (`GGML_CUDA_MMQ_FEW`). Correct, but on RDNA4 it is slower than the fork's existing kernels for IQ4_XS (2 tokens 55 -> 117 us) and MTP decode was mixed. #31533/#32065 are NVIDIA-only.
- `diag/qwen4-alloc`: diagnostics, never merged (`GGML_SCHED_DEBUG_REALLOC=-1` logs every scheduler reallocation with its reason and sync cost; `GGML_CUDA_LOG_CPY2D=1`).

**Inkling 2 (deployed 2026-12-06 as `app-b8a484b` from `exp/inkling2`).** `exp/inkling2` = `exp/qwen4-rmsrope` + a port of mainline's Inkling 2 support: the eight core PRs ([#32217](https://github.com/ggml-org/llama.cpp/pull/32217) text + vision, #32294, #32381 chat parser, #32430, #32429 attention mask, #32657, [#32694](https://github.com/ggml-org/llama.cpp/pull/32694) Inkling 2 Mini / `inkling2_loop`, #32704), the later model fixes (#32799, #32740 compact attention bias on `FLASH_ATTN_EXT`, #32940, #32855, #32948, #33016, #33053, #33055, #33186), the minimum of SiTU / attention-res keys it needs, jinja `tojson(sort_keys=true)` (#32366) and a hand port of the CUDA/HIP flash attention with the indexed bias ([#33063](https://github.com/ggml-org/llama.cpp/pull/33063)). Fork-specific parts:
- the inkling2v vision encoder is ported onto this tree's clip.cpp (mainline moved mtmd to a new model framework), and the chat parser lives in `common/chat.cpp`;
- `-sm layer` with `inkling2_loop` splits the devices over the physical layers, and every loop slot (a repeat pass that shares a physical layer's weights) gets that layer's device, so the weights and that pass's KV/conv state sit together. Mainline splits over all 48 slots, which puts all 24 physical layers (every weight) on the first device: 22.6 GB on one card for the Q6_K;
- the bias table is cut to `min(extent, n_kv) + 1` bins and the sink is subtracted in place (half the long-context compute buffer);
- the indexed bias runs in the vec (decode) and tile (prefill) kernels for head sizes 64/128 and for every KV type the vec kernel has. Turbo K/V at prefill has no indexed-bias kernel and falls back to the dense per-head mask;
- with thinking off (`enable_thinking: false`) and no effort given, the template gets `reasoning_effort="none"` (mainline does this through `reasoning_effort_levels`).

Inkling 2 Mini, unsloth UD-Q4_K_XL, q8_0 KV, two cards (`--device ROCm1,ROCm0 -sm layer -ts 1/1`): KLD vs mainline (bartowski Q6_K) at 16K 0.0031, 97.8% same top token; pp2048 614 t/s at `-ub 256` (527 at `-ub 128`), decode 30.5 t/s (mainline Q6_K with a 1/3 split: 863 / 27.4). Context 262144 fits with `-ub 128` (VRAM peak 14.2 / 12.1 GB after a 110K prompt; 392 t/s prefill on that prompt, 20 t/s decode); the bias table grows with context x ubatch, so 262K at `-ub 256` does not. The native 1M context does not fit two 16 GB cards (its KV alone is ~13 GB). Not ported: the token-level parser/grammar rework (#32833) and the CUDA fusions after #33063. Release checks for `app-b8a484b`: full `test-backend-ops` on both cards (one known `*_cr` flake), Qwen3.8, North and Qwen4 unchanged in speed, output and KLD.

**Inkling 2 DSpark drafter (deployed 2026-12-07 as `app-643776b` from `exp/inkling2-dspark`, merged here 2026-12-16).** A hand port of ggml-org [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) onto this tree's DFlash code. Image rows are mirrored into the draft when the target has no M-RoPE; without that, every image request failed. `test-llama-archs` checks that greedy DSpark decoding gives the same tokens as plain decoding for `inkling2` and `inkling2_loop`. Use it with `-md <drafter> --spec-type draft-dspark --spec-draft-n-max 3`.

Checks on the merged tree (2026-12-16, gfx1201 + gfx1200, ROCm 10.1): `test-llama-archs` in a static build on each card 343 OK, 0 failed, 231 skipped; the TurboQuant ops, SET_ROWS and ROPE in `test-backend-ops` on both cards; Inkling 2 Mini with its drafter answers a math, a code and an image request (code: 141 of 219 drafted tokens accepted). The full `test-backend-ops` suite was not repeated.

Where Qwen4 stands on `exp/qwen4-rmsrope` (2026-12-06): at parity with mainline. GPU kernel time was already within ~2% of mainline; the remaining gap was host-side. At 8K depth the scheduler reallocated and synchronized both GPUs on almost every prefill ubatch (70 reallocations, ~4 s), and the k-pool top-k ran on the CPU. Four fixes, all needed:
- the MoE expert sum takes the single-token path for zero rows too (a 0-row output gather changed the graph by 13 nodes);
- `LLAMA_PREFILL_RESERVE` (default on) reserves the prefill shape once at full-context sizes, because the worst-case reserve is the all-outputs shape and a real prefill otherwise re-plans from its small sizes and outgrows them every ubatch;
- qwen4exp no longer adds a conditional copy for 0-row column views (another 2-node flip in the last layer);
- the top-k port above.

Reallocations at 8K depth 70 -> 2, no CPU splits. Qwen4 IQ4_XS, q8_0 KV, two cards, `-ub 256` (before -> after, mainline): pp2048 1828 -> 2785 t/s (2766), tg128 45.0 (44.5), pp512 at 8K 1477 -> 2122 (2083), decode at 8K 37.7 -> 42.9 (41.9), pp512 at 16K 1297 -> 1940; `-ub 1024` pp2048 2939. KLD vs mainline at 16K 0.0144; 51 replayed n8n requests in 322 s (mainline 307 s), no errors. qwen3.8 is unchanged and at parity with mainline with the same q8_0 KV (pp2048 1611 vs 1608).
