# Verify vLLM cache reuse

Before enabling smart mode, check that a follow-up reuses the prepared
prefix on the same worker and that a second tenant gets zero cached tokens.
The [CLI health check](cli.md#check) only checks worker reachability.

Run the examples from the root of a [repository checkout](installation.md#install-from-a-checkout)
with KVCue installed. Both scripts create their own Python controller.
They run independently of `kvcue serve` and `kvcue.toml`.

## Prepare one staging worker

Use an isolated, idle vLLM replica. The probe sends **three real completion
requests** on a successful run. On a host with vLLM installed, start the
worker with prefix caching, token usage details and 16-token blocks.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 \
  --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
```

Wait for startup. In the shell where you will run the
[probe](https://github.com/mnguetsa/kvcue/blob/main/examples/verify_vllm.py),
check the environment variables below. The defaults match the command above.

| Variable | Default | When to set it |
| --- | --- | --- |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | Supply a direct worker origin for a different endpoint. Use HTTPS outside loopback. |
| `VLLM_MODEL` | `Qwen/Qwen3-0.6B` | Match the served model name. The model must accept token IDs up to 1511. |
| `VLLM_API_KEY` | Unset | Inject the worker credential if required. |

## Run the probe

```sh
python examples/verify_vllm.py
```

The script lowers the smart admission thresholds to 512 tokens for this
test. It checks worker health and load, then prepares a synthetic prefix
for tenant `alpha`. The next two requests use that prefix with a different
suffix. The script checks `usage.prompt_tokens_details.cached_tokens`,
first with the same tenant salt and then with tenant `beta`’s salt.

```text
PASS — Same tenant reused 512 tokens. Other tenant reused 0.
```

A failure exits with status `1`. If the second tenant reuses any tokens,
pause rollout and check that the worker honors `cache_salt`. For missing
usage details or partial hits, see [troubleshooting](troubleshooting.md).

After a pass, repeat the check through your [gateway](recipes.md) with
synthetic conversations. Verify worker affinity, tokenization and salt
handling in the actual request path. Measure latency separately using the
[benchmarking guide](benchmarking.md).

## Optional CPU check

The [CPU example](https://github.com/mnguetsa/kvcue/blob/main/examples/cpu_cache.py)
uses a tiny, randomly initialized Qwen3 model. Install the tested dependencies
in a separate virtual environment from vLLM. Once installed, the check needs
no network, model download or GPU.

```sh
python -m pip install . 'torch==2.9.1' 'transformers==4.57.3'
python examples/cpu_cache.py
```

```text
Same tenant reused 32 tokens. Other tenant reused 0.
Logits agree within tolerance. The next token matches.
```

This compares a cached forward pass with full recomputation using a local
test backend. Use the staging probe above to check vLLM itself.
