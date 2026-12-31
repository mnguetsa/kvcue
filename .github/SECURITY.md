# Security policy

## Report a vulnerability

[Report a vulnerability privately on GitHub](https://github.com/mnguetsa/kvcue/security/advisories/new).
Use this channel for suspected authentication bypasses, cross-tenant cache
reuse, exposure of conversation data or other security issues. Keep details
and proposed fixes out of public issues and pull requests while the report
is under review.

Please include the following details when available.

- Affected KVCue versions (`kvcue --version`) or commit IDs, including
  release candidates and builds from `main`.
- Whether you use the Python SDK or HTTP service, the admission mode,
  and relevant Python and vLLM versions.
- The expected behavior, observed impact and steps to reproduce in an
  isolated test environment using synthetic inputs.

Remove credentials, tenant identifiers, token IDs from real conversations,
cache salts, handles and private worker addresses from examples and logs.
For non-sensitive bugs and setup questions, use
[GitHub Issues](https://github.com/mnguetsa/kvcue/issues).

## Protect a deployment

- Keep KVCue and the vLLM worker on a private network. Use TLS outside
  loopback. Keep the unauthenticated health and readiness endpoints private.
- Authenticate users at the gateway and check conversation ownership before
  forwarding activity. Store handles, salts and credentials on the server.
- Give each tenant a distinct application token. Use separate credentials
  for worker access and monitoring.
- Keep vLLM KV event sockets in a private local directory. Events can
  expose prompt token IDs and tenant salts. Never log or share raw frames.
- [Verify cache isolation](https://mnguetsa.github.io/kvcue/verification/)
  on a staging worker before enabling smart mode. If a different tenant
  reuses the test prefix, pause the rollout and investigate privately.

See the [deployment guide](https://mnguetsa.github.io/kvcue/deployment/)
for network, credential and rollback details.
