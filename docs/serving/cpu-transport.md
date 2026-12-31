# Milestone 6 · Reusing KV across CPU workers

**The receiving worker reproduced all eight greedy tokens at both prefix
lengths.** The maximum absolute difference in the eight full vocabulary
logit vectors was zero for both cases. This establishes that the local
transport preserved usable state for these inputs. It leaves open whether
an early hint improves latency under real serving load.

[Run it locally](runbook.md#14-validate-kv-on-cpu) or see the
[LMCache and Dynamo experiment](shared-hardware.md).

## What the two workers do

1. A source process loads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
   and computes KV for a public solar energy text. We repeat the same
   token sequence and slice it at 128 or 512 tokens. No private suffix
   enters shared storage.
2. The source makes each of the 28 layers' keys and values contiguous,
   serializes them with safetensors, adds a versioned checksum and
   writes the file to local storage with `fsync`. The source exits.
3. A fresh process loads the same weights. It independently derives the
   authorized fixture identity and appends an 11-token question. It
   runs a full forward pass and two alternatives that restore a fresh
   [Transformers cache](https://huggingface.co/docs/transformers/v4.57.3/en/cache_explanation)
   and process only that suffix. Positions start at the restored length.
4. Every paired trial checks the first token and its whole logit vector.
   A separate eight-step greedy comparison checks the full vocabulary
   at every step. Exact token IDs and finite logits are required. The
   preselected FP32 tolerances (`atol=0.001`, `rtol=0.0001`) allow for
   changes in floating-point reduction order with different sequence
   shapes. Any failed comparison stops the run before publishing a report.

The [envelope](../../src/kvcue/validation/transport.py) binds the model,
revision, FP32 dtype, scope, complete prefix IDs, dimensions and payload
to a checksum. The [receiver](../../src/kvcue/validation/cpu.py) checks all
tensor names, shapes and dtypes. A mismatched scope, truncated frame
or changed payload fails closed. This trusted local test has no external
clients or authentication. A checksum alone cannot authorize a user.
The files are removed when the workers finish.

## First local measurements

On 2026-12-30 we used macOS arm64, four CPU threads, Python 3.13.0,
PyTorch 2.9.1, Transformers 4.57.3, safetensors 0.7.0, FP32 and scaled
dot product attention. The pinned Qwen revision is
`c1899de289a04d12100db370d81485cdf75e47ca`. Each length uses one
warm-up per path, then six trials with rotating order. All times below
are wall-clock milliseconds. Parentheses give the observed range around
the median. No tail percentiles are estimated from six samples.

| Prefix | Full prefill TTFT | Restore on demand TTFT | Already prepared TTFT | Advance work |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 343.44 (331–370) | 245.69 (235–268) | 201.59 (193–208) | 39.10 (38–41) |
| 512 | 1,323.91 (1,281–1,657) | 1,220.59 (655–1,317) | 589.52 (478–969) | 204.35 (141–349) |

TTFT ends at first greedy token selection. The full prefill starts with
no KV. On demand starts before reading the file. Prepared starts after
reading, verifying and restoring it. Each prepared trial also measures
time from the start of the read to the first token. The medians including
that work were **240.59 ms** and **787.02 ms**. Tokenization, model load
and source publication are outside the receiving worker's TTFT.

| Prefix | Raw KV | Source prefill | Encode + checksum | Write + sync | Demand read | Verify + restore | Suffix inference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 28 MiB | 310.62 | 36.16 | 39.82 | 4.25 | 34.23 | 208.14 |
| 512 | 112 MiB | 1,568.44 | 264.10 | 187.42 | 55.40 | 383.84 | 746.25 |

Each component is a separate median. The raw KV footprint is 224 KiB
per token from two FP32 tensors × 28 layers × 8 KV heads × 128 values.
Encoded frames also include tensor metadata and a 48-byte envelope.

## What a 100 ms hint could cover

For 128 tokens all six prepared reads finished in less than 41 ms.
For 512 tokens even the fastest took 141 ms. With this workload and
a source that had already published KV, 100 ms of lead would have
covered restoration in all six short cases and none of the long ones.
That is a comparison against elapsed preparation time. No client hint
was sent during this test.

Use the measured advance work within each prepared trial to estimate
how much time a successful hint could hide. Subtracting separate TTFT
medians mixes in substantial inference and read variability, especially
at 512 tokens. The filesystem cache was warm, the processes ran
sequentially and no network or GPU was involved. These numbers do
not calibrate BLIS, predict GPU speedup or measure queue relief.
