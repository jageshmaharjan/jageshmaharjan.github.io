---
title: "Self-hosting Gemma 3 12B on One L40S"
display_title: 'Self-hosting <span class="dp">Gemma 3 12B</span> on one L40S'
kicker: "Gemma 3 12B · vLLM · Amazon SageMaker · NVIDIA L40S"
lede: "A quantized Gemma 3 12B reads shopping receipts: OCR text in, strict schema-shaped JSON out, through a chain of six structured-output prompts. It started as a notebook in September 2026 and grew to about 100,000 requests an hour on NVIDIA L40S GPUs."
date: 2026-11-30
layout: artifact
axes:
  - {c: tp, tag: "1.9×", text: "requests/s from n-gram speculative decoding"}
  - {c: pp, tag: "p99", text: "52 s → about 21 s in production"}
  - {c: dp, tag: "100k", text: "requests an hour at peak"}
  - {c: mp, tag: "864 GB/s", text: "the memory bus that bounds decode"}
tags: [LLM Serving, vLLM, SageMaker, Gemma, PagedAttention, Speculative Decoding, GPU]
cover: "/images/gemma-receipts/cover.jpg"
cover_alt: "Self-hosting Gemma 3 12B on NVIDIA L40S: receipt OCR in, strict JSON out, with INT8 W8A8, batch 32, prefix caching and n-gram speculative decoding"
header:
  image: "/images/gemma-receipts/cover.jpg"
  teaser: "/images/gemma-receipts/cover.jpg"
excerpt: "Serving a quantized Gemma 3 12B on L40S GPUs: the production incidents, what happens on the GPU for one request, and trying Blackwell"
---

This post has three parts:

1. **Under the hood:** what actually happens on the GPU for one request, from the tokenizer to the last JSON token. This explains why the fixes in Part 2 work.
2. **The production story:** every problem we hit, in the order we hit it, and what fixed it. The charts are Datadog graphs of the real metrics.
3. **Next-generation GPUs:** what we learned trying to move to NVIDIA Blackwell.

> All chart times are **UTC**. Endpoint and resource names are omitted.


## The short version

| When (2026) | Problem | Fix |
|---|---|---|
| Sep | `transformers` serving was slow and ran out of GPU memory | INT8 W8A8 quantization, text tower only, served with vLLM in the SageMaker LMI container |
| Early Oct | Structured output failed inside the engine (`424`) | Pinned the container by digest; versioned model packages |
| 30 Oct | 100% of a burst failed with `KeyError` inside the rolling batch | Upgraded the LMI image (vLLM 0.31) |
| 5 Nov | One streamed request looped forever and took the endpoint down for ~2 hours | Fixed the output formatter; rejected `stream: true` |
| 5–11 Nov | Structured decoding wrote whitespace until `max_tokens` | Engine-level `disable_any_whitespace`; gateway streaming bug fixed by a LiteLLM upgrade |
| 10 & 19 Nov | One over-length prompt broke the engine for every caller | `prompt_too_long` guard before the batch, `max_model_len` 22,528, watchdog |
| 20–22 Nov | Real traffic arrived; requests timed out at SageMaker's 60 s limit | Batch 8 → 32, autoscaling (capped by a 2-GPU quota) |
| 27 Nov | Prefix-aware routing overloaded one instance | Least-outstanding-requests routing |
| Late Nov | Calendar-minute rate limits made traffic bursty; containers were killed | Size by concurrency, not requests per minute |
| 1 Dec | The first endpoint was out of GPU quota | Added a second endpoint with its own quota |
| 1 Dec | Autoscaling target of 5 was far too low | Target 32 in-flight requests per GPU |
| 2 Dec | Throughput and the p99 tail were still the limit | n-gram speculative decoding: ~1.9× req/s, p99 roughly halved, same accuracy |
| 2 Dec → | Paying for GPUs through the quiet night | Scheduled delete and recreate of the second endpoint |
| 8–11 Dec | Trying Blackwell GPUs | INT8 doesn't run on Blackwell; built an FP8 model; capacity was the blocker |

![Hourly requests, 15 Nov – 4 Dec](/images/gemma-receipts/05_traffic.png)
*Requests per hour, all endpoints combined. From 26 to 30 Nov the curve has a flat top at about 40k/hour: that is the most two GPUs could take. After the second endpoint joined on 1 Dec, the total went past 100k/hour.*


## Part 1 — Under the hood: one request, one token, one GPU

What happens to a receipt-extraction call on one `ml.g6e.xlarge`: through the CPU tokenizer, the L40S's 48 GB of memory, vLLM's paged attention, and continuous batching. The measurements in this part were taken in November at batch 8 and no speculation; "Today" notes give the current numbers.

### 1. What you've actually rented

| Instance `ml.g6e.xlarge` | |
|---|---|
| vCPU | 4 |
| System RAM | 32 GB |
| GPU | 1× NVIDIA L40S |
| Interconnect | PCIe 4.0 ×16 |

| GPU: NVIDIA L40S (Ada Lovelace, SM89) | |
|---|---|
| Device memory | **48 GB GDDR6 ECC** (not HBM) |
| Memory bandwidth | **864 GB/s** |
| Tensor cores | 4th-gen, FP8/INT8 capable |
| BF16 dense | 181 TFLOPS |
| FP8 / INT8 dense | 362 TFLOPS / 362 TOPS |
| L2 cache | 96 MB |

**Not HBM.** The L40S stores its 48 GB in GDDR6. HBM is on Hopper (H100, H200), A100 and the Blackwell data-centre parts. GDDR6 trades peak bandwidth (864 GB/s vs an H100's 3.35 TB/s) for cost. That bandwidth number bounds our decode speed.

| Model: Gemma 3 12B IT · INT8 | |
|---|---|
| Quantization | W8A8 INT8 (llm-compressor) |
| Resident weights | ~12 GB on GPU |
| Layers / hidden size | 48 / 3,840 |
| Attention heads | 16 Q / 8 KV (GQA 2:1), head dim 256 |
| Attention pattern | Hybrid: 1,024-token sliding window + periodic global layers |
| Vocab | 262,144 tokens (SentencePiece) |
| Our context limit | 22,528 tokens (8,192 originally) |

| Serving: vLLM 0.31 in SageMaker LMI | |
|---|---|
| Attention | FlashInfer, paged KV, 16-token blocks |
| Prefix caching | On, block-level hash (~75% of prompt tokens hit in production) |
| KV cache dtype | fp8_e5m2 |
| Batch | 32 concurrent sequences (8 originally) |
| Structured output | xgrammar |
| Speculative decoding | n-gram prompt lookup, 4 tokens/step |

### 2. Where the 48 gigabytes go

When vLLM starts it:
1. **loads the INT8 weights** into GPU memory;
2. **reserves a safety margin** for the CUDA runtime and activations;
3. **allocates all remaining headroom as a fixed pool of KV-cache blocks.**

`gpu_memory_utilization=0.9` sets the split.

![L40S memory layout](/images/gemma-receipts/fig1_memory_layout.svg)
*Fig. 1 — L40S memory at steady state. The weights are static. The KV pool is one slab allocated at start-up, then handed out block by block as requests come and go. `nvidia-smi` and CloudWatch both read a steady ~83% regardless of load; the real dynamic signal is the KV-cache usage line in the vLLM engine log.*

vLLM splits the pool into **blocks of 16 tokens**. Each request holds a block table (a short list of block IDs), and attention reads K/V through that table, like an OS reading memory pages.

```
per-token KV, FP16 cache, no sliding window (upper bound):
  2 × head_dim × num_kv_heads × num_layers × bytes
= 2 × 256 × 8 × 48 × 2 = 393,216 bytes ≈ 384 KB / token
```

**Today:** KV is stored in **fp8_e5m2** (1 byte per value), and 40 of the 48 layers keep only the last 1,024 tokens. So the real pool is far larger than this upper bound suggests: the engine reports **379,297 KV tokens**, about 16.8 full-length (22,528-token) requests at once, or ~50 typical 6–8k-token ones. That's what lets batch 32 and a 22.5k context fit together.

### 3. From HTTP to first token

![Request lifecycle](/images/gemma-receipts/fig2_request_lifecycle.svg)
*Fig. 2 — Timing for a single request (~1,200 input, ~400 output tokens), seen in isolation. The ~40 ms of CPU work up front looks like GPU idle time only when a request lands on an empty endpoint. Under load the GPU is busy with other sequences the whole time. Decode dominates per-request latency by ~50×.*

- **Network:** the gateway signs the request and calls `InvokeEndpoint` (synchronous); SageMaker adds a few ms of routing.
- **CPU:** a Python worker in the DJL container runs our `model.py`. It parses the request, applies the chat template, tokenizes, and turns the JSON schema into vLLM's structured-output parameters. That takes under 1 ms on most paths, 5–20 ms when the template is cold.
- **GPU:** the request joins the vLLM scheduler queue and is batched with the other in-flight sequences on the next engine step. Prefill writes its K/V into paged blocks; decode then produces one token per step until end-of-sequence or `max_tokens`.

### 4. Tokenization: strictly on CPU

The chat template turns the messages into a prompt string, and SentencePiece maps it to integer IDs in Python on the CPU, a few milliseconds for ~1,200 tokens. Only when the scheduler builds the next batch are those IDs copied to the GPU, a few kilobytes over PCIe. The embedding table is part of the weights already on the GPU.

**Why not on the GPU?** SentencePiece is a branch-heavy walk over UTF-8 bytes with greedy merges, and already microseconds per token on a CPU. There's no vectorizable hot loop to move.

### 5. Prefill: one big forward pass

Prefill is the **compute-heavy** stage: every uncached prompt token goes through all 48 layers in one batched pass.

```
approximate compute per prefill:
  2 × params × prompt_tokens = 2 × 12e9 × 1,200 = 28.8 TFLOPs
  at 362 TOPS INT8 dense → ~80 ms theoretical floor
```

Measured on our chain pack, time-to-first-token p50 was **0.17–0.44 s** for 2–5k-token prompts, and only **~10% of wall-clock time is before the first token**. Gemma 3's sliding-window layers keep attention cost bounded for long prompts. Prefill leaves behind the **K/V of every prompt token at every layer**, laid into the request's block table, where it stays for the whole decode.

### 6. Decode: one token at a time, memory-bound

```
per-step compute per sequence: 2 × 12e9 = 24 GFLOPs → ~66 µs at 362 TOPS
memory-bound floor per step:   12 GB / 864 GB/s       → ~14 ms
→ one sequence alone ≈ 70 tokens/s; a batch shares the same weight read
```

Every decode step re-reads the full 12 GB of weights across the memory bus. **Compute isn't the limit; bandwidth is.** Batching multiple sequences into each step shares that one weight read across them.

| Per-sequence decode (Nov, batch 8) | Value |
|---|---|
| Time per decoded token | ~28 ms |
| Decode rate, chain pack | 37–44 tok/s per request |
| Time to first token | 0.17–0.44 s p50 |
| Aggregate decode throughput | ~282 tok/s |
| Prefix cache hit rate | very high on repeated prompts |

**Today, batch 32 + speculative decoding:** 443 → **842 output tok/s**, 1.98 → **3.76 req/s** per GPU at 32 concurrent, p99 34 → **17.5 s**. With the same weights and the same bus, each weight read now produces more useful tokens.

**Bandwidth, not memory.** Even with the KV pool nearly empty, each token needs a full sweep of 12 GB from GDDR6. An H100 moves the same 12 GB at ~3.35 TB/s, about 4× faster. The L40S is the cost-per-token choice; the H100 is the latency-per-token choice.

### 7. PagedAttention: a block table per request

![PagedAttention block table](/images/gemma-receipts/fig3_paged_attention.svg)
*Fig. 3 — One sequence's block table (top) and a slice of the physical pool (bottom). Blocks are allocated out of order; shared prefix blocks appear in several requests' tables but sit in one place in memory.*

Attention reads each 16-token block densely, while the sequence as a whole can be scattered across the pool. Any free block fits any request, so fragmentation stops being a problem, and continuous batching on one GPU becomes practical.

### 8. Prefix cache: most of each prompt is free

When a request's first N tokens match a request the engine has already seen, vLLM reuses those KV blocks instead of recomputing them. The match uses a hash of each 16-token block. Every request in a step carries the same long instructions, so only the receipt-specific tail needs real prefill. In production **~75% of prompt tokens** come from the cache.

The real win is **capacity, not latency:** shared blocks are stored once, so many more concurrent sequences fit in the pool.

### 9. Guided JSON: a grammar running beside decode

Each step:
1. **GPU:** the model computes logits.
2. **CPU:** xgrammar's grammar state machine says which tokens are legal next.
3. **GPU:** illegal tokens are masked before sampling.
4. **CPU:** the sampled token advances the grammar state.

The cost is typically under 1 ms per token. The compiled grammar is cached per schema.

**The whitespace trap, explained.** The default grammar allows any run of whitespace between JSON tokens. After the model closes the `items` array with `]`, two continuations are legal: `}` or whitespace, and whitespace leads back to the same state. Occasionally the sampler took the whitespace branch and never left. The per-request switch doesn't help here, for two reasons:
- chat-shaped requests never pass through the handler branch that could set it;
- vLLM 0.31's xgrammar backend reads `any_whitespace` only from the engine config, and its grammar cache key is just *(type, schema)*.

Setting it in `structured_outputs_config` at the engine level fixed it. After `]`, the only legal token is now `}`.

### 10. One engine step: chunks, KV, and the bus

**Client side.** Steps inside one receipt run in order (later steps need earlier outputs). Receipts with many items are split into smaller requests.

**Engine side.** Long prompts are cut into chunks (≤2,048 tokens per step) and **interleaved** with other sequences' decode steps. That's why time-to-first-token has a small p50 but occasional multi-second outliers.

```
KV written per token (fp8, 1 byte/value), per layer: 2 × 8 × 256 × 1 B = 4 KB
3,500-token prompt: 8 global layers × 4 KB × 3,500 + 40 sliding layers × 4 KB × 1,024
                  ≈ 115 MB + 168 MB ≈ 0.3 GB per request
```

![One decode step](/images/gemma-receipts/fig4_one_decode_step.svg)
*Fig. 4 — One decode step with four sequences in flight. The copper arrow is the cost: all 12 GB of weights stream through the SMs once per step, shared by every sequence. The teal arrow is each sequence's own K/V. The SMs finish ~0.3 ms of arithmetic and then wait on the bus.*

```
per decode step, batch of 4:
  compute:  4 × 24 GFLOP ≈ 0.3 ms
  weights:  12 GB at 864 GB/s ≈ 14 ms   (shared by the batch)
  KV reads: 4 × ~0.3 GB      ≈ 1.4 ms  (per sequence, grows with context)
→ bus time ≈ 50× compute time; measured step ≈ 23–28 ms
```

Three consequences:
- A request decodes at about the same speed whether its prompt is 2k or 5k tokens.
- Aggregate throughput grows with batch width.
- The step with the longest output dominates each receipt's chain.

### 11. Continuous batching: many requests share one weight read

![Continuous batching](/images/gemma-receipts/fig5_continuous_batching.svg)
*Fig. 5 — Iteration-level batching. Prefill interleaves with ongoing decodes; when a request finishes, its slot is reused on the very next engine step.*

vLLM doesn't wait for a whole batch to finish. On every step, finished sequences leave and new ones join, and one weight read serves whoever is in the batch at that moment.

**Today:** at batch 32, the batch is full only ~25% of the time in production. The gateway releases each minute's allowance in a burst:
- seconds 0–10: running sequences average ~10;
- seconds 10–40: ~29;
- seconds 50–60: ~3.

The idle tail of each minute, not the batch width, now leaves the GPU underused.

### 12. Two requests, one pool: the cache hit visualized

![Two requests timeline](/images/gemma-receipts/fig6_two_requests_timeline.svg)
*Fig. 6 — Two requests arriving together. R₂'s prefill is an order of magnitude shorter than R₁'s, because 74 of its 75 prompt blocks are prefix-cache hits on blocks R₁ just wrote. From ~175 ms both decode together: one weight read per step produces two tokens.*

![KV pool snapshots](/images/gemma-receipts/fig7_kv_pool_prefix_hit.svg)
*Fig. 7 — The KV pool at three moments (each cell ≈ 5 real blocks). After R₂ arrives, R₁'s prompt blocks are in both block tables; R₂ adds one new block for its receipt tail. Nothing is copied.*

### 13. Where the throughput comes from

```
service rate = decode tokens/s ÷ average output tokens
Nov (batch 8):   282 / 200 ≈ 1.4 req/s per GPU
Today (batch 32 + speculative decoding): ≈ 3.8 req/s per GPU on the benchmark mix
```

Prefill cost per request is small thanks to the prefix cache, so the gating resource is the memory bus. The levers that remain:

| Lever | Effect | Status |
|---|---|---|
| Batch 8 → 32 | ×2.5–3 tok/s | live |
| fp8 KV cache | 379k-token pool | live |
| Speculative decoding (n-gram) | ×1.9 req/s | live |
| Horizontal autoscaling | linear in GPUs | live |
| Smoother arrivals (no per-minute bursts) | fills the idle tail of each minute | open |
| Faster GPU (H100, Blackwell) | ×2–3.5 per GPU (estimated) | see Part 3 |


## Part 2 — The production story

### 1. Getting a 12B model to serve at all (Sep – Oct)

**Starting point.** Gemma 3 12B instruct, loaded with `transformers` in a notebook on a T4 (16 GB). It ran out of memory, and when it did fit, generation was slow.

**What we changed:**

- **Dropped the vision tower.** We only read OCR text. Removing SigLIP and keeping `Gemma3ForCausalLM` saved memory and made the model simpler to quantize.
- **Quantized to INT8 W8A8** with `llm-compressor`: weights per-channel and static, activations per-token and dynamic, and `lm_head` left in full precision. The weights come to about 12.8 GB.
- **Switched from `transformers` to vLLM.** The `transformers` handler un-quantized the weights in memory, so we paid for INT8 and still ran at bf16 cost. vLLM has real INT8 matmul kernels for `compressed-tensors`.
- **Served it in the SageMaker LMI (DJL) container** with our own `model.py` handler. The handler accepts OpenAI-style chat requests, applies the chat template, enforces a JSON schema through vLLM structured outputs (xgrammar), and strips code fences.
- **Hardware:** `ml.g6e.xlarge`, one NVIDIA L40S with 48 GB.

**First lesson: pin everything.** In early October the endpoint started failing with `424` without any change on our side. SageMaker had replaced the instance during maintenance, and the container came up with a different library snapshot that had a serialization bug for structured-output parameters. Since then, the image is pinned by **digest**, and every build is a versioned package in the SageMaker Model Registry.

### 2. 30 Oct: a burst, then 100% failures

The first real burst of test traffic came through our LiteLLM gateway. Every request failed.

![30 Oct incident](/images/gemma-receipts/01_oct30_keyerror.png)
*Blue: requests. Orange: 4xx errors. From 08:08 UTC every request failed (105 of 105 in the window), even a one-word "say hi".*

**Root cause.** A race in the older LMI/vLLM rolling-batch code: vLLM returned output under a request ID that the LMI layer had already dropped, which raised `KeyError` inside the batch loop. Prefix caching, guided decoding and five or more concurrent requests together made it likely.

**Fix.** Upgraded the container to LMI with vLLM 0.31. No model or config change was needed. Replaying the burst at 48 req/min with concurrency 5 gave 48/48 successes.

**Side lesson.** The gateway retried each failure and then fell back to an alias of the same endpoint, so 6 failed requests became 48 invocations. A fallback that points back at the same backend makes things worse.

### 3. 5 Nov: one streamed request, two hours down

**What happened.** A caller sent a request with `stream: true`, and the same container log line repeated 51,088 times. On the finished-token path, our output formatter never moved the stream cursor forward. DJL called it again and again, the engine thread starved, the worker died, and the orphaned engine process kept the GPU memory. SageMaker kept reporting the endpoint as `InService`, but it was down for about 2 hours.

**Fix:**

- A one-line formatter fix.
- Rejecting `stream: true` with a typed error. Callers need the complete JSON anyway, so streaming gives them nothing.
- A watchdog that restarts the worker on engine errors.

**Lesson.** None of our earlier load tests streamed. **Test with the request shapes callers actually send.**

### 4. 5–11 Nov: the whitespace trap

**Symptom.** A small share of calls ran until `max_tokens` and came back truncated: valid JSON up to a point, followed by thousands of spaces.

**Cause.** Strict JSON-schema decoding can trap the model. If the grammar doesn't allow the token the model wants (say `}` while a required key is still missing), whitespace is still allowed, so the model keeps writing whitespace. At ~40 tokens/s, 3,000 tokens takes longer than SageMaker's 60-second limit.

**What didn't work:** tightening the schemas one at a time (`additionalProperties: false`, `maxLength`, required keys, temperature 0). Each patch closed one loophole and revealed the next.

**What worked:** `disable_any_whitespace` set **at the engine level**:

```
option.structured_outputs_config={"backend":"xgrammar","disable_any_whitespace":true}
```

The per-request flag is silently ignored in this vLLM version (Part 1, §9 explains why). After the change, our 20-receipt, 6-step test pack was clean: 135/135.

**A second bug the same week.** Streamed responses through the gateway were cut off early while still reporting a clean `stop`. That was a LiteLLM bug: SageMaker stream chunks were being split in the middle of a record. Upgrading the gateway fixed it.

### 5. One bad prompt breaks the engine for everyone (10 & 19 Nov)

**What happened.** A prompt longer than `max_model_len` was rejected by vLLM. The rejection also took down the other request being admitted in the same step, and after that the engine returned `424` to every request. Health checks still passed, because they only check that the server process is running.

![19 Nov over-length wedge](/images/gemma-receipts/03_nov19_overlength_wedge.png)
*Orange: 4xx. An 11,975-token prompt arrived at 05:33 UTC against an 8,192-token limit. About 50 minutes of failures followed, until a restart at 06:22 UTC.*

**Fix:**

- `model.py` counts prompt tokens and rejects over-length prompts with a clear `prompt_too_long` error **before they reach the rolling batch**.
- `max_model_len` raised to **22,528**. Our prompts average about 3.6k tokens; the long tail is about 12k.
- Every request now logs its effective sampling parameters and prompt token count.
- A watchdog restarts the worker on engine errors, never on timeouts, and starts once per process.

### 6. 20–22 Nov: real traffic, and the 60-second wall

**What happened.** All receipt prompts moved onto the endpoint, about 4–6 req/s. A single GPU at batch 8 couldn't keep up. Requests waited in the queue, and SageMaker's **60-second limit** for real-time invocations cut them off.

![Timeouts, 20–21 Nov](/images/gemma-receipts/04_nov20_batch8_queue.png)
*Red: requests that hit the 60 s limit, per hour. They start at about 08:00 UTC on 20 Nov at batch 8. The next day, on batch 32, traffic was higher still.*

**What we changed and learned:**

- **`max_rolling_batch_size` 8 → 32.** Decode is limited by memory bandwidth, so a bigger batch gives far more throughput per GPU for little extra latency per token (Part 1, §6).
- **Autoscaling on in-flight requests** (`ConcurrentRequestsPerModel`). The account quota was **2** `g6e.xlarge`, so autoscaling couldn't go above 2. It also meant a blue/green deploy had to scale down to 1 first so the new fleet fits.
- **Streaming and async inference don't help here.** A queued request has no first token yet, so streaming has nothing to send.
- **A gateway retry multiplies a timeout.** Each timed-out call is retried, adding load to an endpoint that is already full.

![Daily timeouts](/images/gemma-receipts/09_timeouts_daily.png)
*Timeouts per day, including gateway retries. A peak around 21–23 Nov, a second rise around 27–30 Nov (§7), and close to zero from 2 Dec (§10).*

### 7. 27 Nov: cache-aware routing backfired

**The idea.** Every request in a chain step shares a long instruction prefix, and vLLM's prefix cache already served about 75% of prompt tokens. SageMaker's `PREFIX_AWARE` routing sends requests with the same prefix to the same instance, which should raise the hit rate further.

**What happened.** We set `PrefixLength` to 4096 bytes, which falls inside the shared instructions. So each **prompt type** went to one instance. One type has `max_tokens=5000` and produces long outputs, and all of it landed on the same instance.

![Prefix-aware routing day](/images/gemma-receipts/06_prefix_aware_errors.png)
*Red: 60 s timeouts. Green: max in-flight requests. From about 01:30 UTC on 27 Nov one instance ran at ~34 s average latency with 640 timeouts in an hour, while the other ran at ~13 s with 1. The spike around 03:00 UTC is the daytime switch back.*

**Fix.** `LEAST_OUTSTANDING_REQUESTS` routing. Both instances got even load, and the cache hit rate stayed at ~75%, because every instance quickly caches every prompt type.

**Lessons:**

- When request cost varies a lot by prompt type, prefix affinity becomes affinity by prompt type.
- **Don't deploy during the day with a quota of 2.** The switch left one instance carrying all traffic for ~28 minutes, with up to 360 timeouts a minute and two container restarts. Since then: deploy at night, and scale back to 2 right after the switch.

### 8. The gateway's rate limit made traffic bursty

LiteLLM's `rpm` limit counts per **calendar minute**. When load is at the limit, held-back requests all go out together at second 0 of the next minute, so the GPU gets bursts instead of a steady stream.

Under those bursts, SageMaker's `/ping` health check timed out on a full container, and SageMaker killed and restarted it. In the logs this showed up as restarts on a 5-minute grid.

**What we took from it:**

- Size capacity by **concurrency** (in-flight requests per GPU).
- Treat `rpm` as a rough traffic split between backends, not as a capacity limit.

**Planning figure:** one GPU finishes ~3.8 req/s at 32 in flight under steady load. With bursts, budget ~110–150 requests a minute per GPU.

### 9. A second endpoint, and choosing the autoscaling target

The first endpoint's quota was 2 GPUs, so we added **a second endpoint with its own quota** (up to 10). It has the same model files (checksum-identical), the same routing and its own autoscaling. In the gateway, both endpoints are first-choice backends, and Bedrock is the overflow and fallback.

Our first autoscaling target was **5** in-flight requests per instance. With a batch of 32 that is far too low: it scaled out while the GPU sat mostly idle. We also tried 64, but anything above the batch size just queues.

We settled on **32 per instance**, equal to the batch size:

- **scale out** when in-flight requests stay above 32 for 30 s;
- **scale in** when they stay below 28.8 for 15 minutes.

![In-flight requests](/images/gemma-receipts/12_concurrency.png)
*Max in-flight requests on one endpoint over a weekday. Above 32, the endpoint scales out.*

### 10. Speculative decoding: the biggest single gain

**Why.** At batch 32 the GPU was busy almost all day, and the latency tail was still near the 60 s limit. To serve more requests per GPU, each decode step had to produce more than one token.

**What.** vLLM **n-gram speculative decoding**. Extraction output copies a lot from its input (store names, item text, numbers), so the next few tokens can be guessed by finding them in the prompt, with no draft model. The guesses are proposed on the CPU, and the GPU checks 4 of them per step. One line in `serving.properties`:

```
option.speculative_config={"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}
```

**Benchmark** (temporary endpoints, 120 requests per run, concurrency 32):

| | Baseline | n-gram speculative decoding |
|---|---|---|
| Requests/s | 1.98 – 2.21 | 3.76 – 3.83 |
| Output tokens/s | 443 | 842 |
| p99 latency | 34 – 38 s | 17.5 – 18.6 s |
| Accuracy (5 passes, ~2,230 checks each) | 94.94% | 94.99% (no measurable change) |

In production the engine accepted **2.5–3.6 tokens per step**. The rollout ran at night with zero errors.

![GPU utilisation](/images/gemma-receipts/07_gpu.png)
*GPU utilisation of one endpoint. It was at ~100% for all of 1 Dec. From the evening of 1 Dec the second endpoint took a share of the traffic, and speculative decoding went live at about 19:00 UTC. Since then the GPU runs at ~40–80% at the same traffic.*

![CPU utilisation](/images/gemma-receipts/08_cpu.png)
*CPU, where 100% is one vCPU. The n-gram proposer runs on the CPU, so CPU use doubles from the rollout, from ~60% to ~120%. The work moved from the GPU to otherwise idle CPU.*

![Max model latency](/images/gemma-receipts/10_latency_max.png)
*Max model latency in seconds. Until 1 Dec it sits at the 60 s limit; afterwards it peaks at 20–45 s.*

**Production latency, before and after** (all requests, one day each):

| | p50 | p90 | p99 | p99.9 |
|---|---|---|---|---|
| Before | 6.3 s | 29.5 s | 52.3 s | 64.9 s |
| After | 5.5 s | 12.4 s | ~21 s | ~26 s |

Timeouts in the morning peak went from 292 to 1.

### 11. Turning the second endpoint off at night

A real-time SageMaker endpoint can't scale to 0 instances, and at night one endpoint can take all of the traffic.

**What we built:** two scheduled Airflow jobs that run every day, including weekends.
- **15:00 UTC:** remove the autoscaling registration, then delete the second endpoint. The endpoint config and the model are kept.
- **20:00 UTC:** deploy the same model package again. It's in service ~15 minutes later, before the morning ramp.

![Night shutdown](/images/gemma-receipts/11_night_shutdown.png)
*Requests per 10 minutes on the second endpoint: zero from 15:00 UTC, back from ~20:15 UTC.*

**Side effect to fix.** While the endpoint is deleted, the gateway still tries it first, gets an error, and falls back to Bedrock. A short gateway cooldown for that backend sends the traffic to the other endpoint instead.

### 12. Why GPUs can look idle at full scale

Autoscaling follows the **maximum** in-flight requests per GPU over 10-second windows, not GPU utilization. It scales in only after **15 unbroken minutes below 28.8**.

The gateway's start-of-minute bursts briefly cross 28.8 every few minutes; the longest quiet stretch we measured was 290 s. So the scale-in clock keeps resetting, and the fleet stays at its maximum while averaging ~13 in flight per GPU.

Two fixes:

- **Raise the target** (e.g. to 45). The fleet then settles where the real load needs it.
- **Smooth the gateway's traffic,** so each minute's allowance doesn't arrive in one burst.

### 13. Is self-hosting worth it?

At our volume, Bedrock's per-token price was **lower** than keeping enough always-on GPUs for the peak before speculative decoding. Self-hosting comes out ahead only if **requests per GPU-hour** go up: speculative decoding (~1.9×), prefix caching (~75% of prompt tokens never recomputed), and not running GPUs at night. That's why most of this work is throughput work, not model work.


## Part 3 — Trying Blackwell GPUs

We tested whether NVIDIA's newer GPUs could serve more requests per dollar:

- **H100** (`ml.p5.4xlarge`, 80 GB HBM3);
- **RTX PRO 6000-class Blackwell** (`ml.g7e.2xlarge`, 96 GB);
- **smaller Blackwell** (`ml.g7.2xlarge`, 32 GB).

**1. INT8 doesn't run on Blackwell (SM120) in vLLM 0.31.** On the first g7 instance, the engine crashed at load:

> `Int8 not supported on SM120. Use FP8 quantization instead`

vLLM's CUTLASS INT8 kernels cover Ada (SM89) and Hopper (SM90), but not SM120. The fix is a model with **FP8** weights. That's the same `llm-compressor` workflow with the `FP8_DYNAMIC` scheme, and it needs no calibration data. Our FP8 build is 12 GB and identical to the INT8 model apart from precision. FP8 also runs on the L40S and the H100.

**2. Capacity was the real blocker.** `ml.g7e.2xlarge` got an instance once in about eleven tries across two regions, with `InsufficientInstanceCapacity` after ~31 minutes each time. `ml.g7.2xlarge` started in ~6 minutes. AWS Support confirmed our setup was correct: on-demand capacity is tracked per instance type and comes and goes.

**3. Instance Pools.** SageMaker can take an **ordered list of up to five instance types** for one endpoint variant, with an optional per-type model, and falls back automatically when the first type has no capacity. That suits our daily recreate: for example `g6e.xlarge → g6e.2xlarge`, and later a Blackwell type running the FP8 model.

**4. Price per request, not price per hour** (list prices, us-east-1):

| | GPU | $/hour | Throughput vs one L40S (estimate) | Break-even |
|---|---|---|---|---|
| `ml.g6e.xlarge` | L40S 48 GB | $2.61 | 1× | — |
| `ml.p5.4xlarge` | H100 80 GB | $7.91 | ~2.5–3.5× | 3.0× |
| `ml.g7e.2xlarge` | Blackwell 96 GB | $4.20 | ~1.8–2.2× (unmeasured) | 1.6× |

The g7e is the only option that might beat the L40S on cost per request, and it needs the FP8 model and reliable capacity first.


## What we would tell ourselves in September

1. **Pin the container by digest,** and register every build as a versioned package.
2. **Load-test the request shapes callers really send:** streaming, over-length prompts, the slowest prompt type, and bursts.
3. **`InService` can still fail every request.** Alert on error rate, not endpoint status.
4. **Check inputs before they reach the batch.** One bad request must never break the engine for everyone else.
5. **Constrained decoding has its own failure modes.** Disable free whitespace at the engine level.
6. **Decode is bound by memory bandwidth.** Bigger batches and speculative decoding make each weight read produce more tokens.
7. **Size by concurrency, not requests per minute,** and set the autoscaling target near the batch size.
8. **Prefix-aware routing pins prompt types to instances,** and request cost varies a lot by type.
9. **Know your quota before a blue/green deploy,** and deploy at night.
10. **Try n-gram speculative decoding first for extraction workloads.** It's one line, needs no draft model, and nearly doubled our throughput.
11. **Gateway retries and fallbacks multiply load during an incident.** Check where every fallback points.
12. **New GPU generations can need a different quantization format.** Check kernel support (INT8 vs FP8) before planning a migration.
