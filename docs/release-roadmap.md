# From research to a public KVCue release

The current repository is a research workspace. The next two milestones
begin **after the serving results have been reproduced, reviewed and
accepted as official**. A completed script or a successful CPU test alone
does not satisfy that condition. These are plans. No public package,
production deployment or repository cleanup has taken place.

## Finish milestone 7 · Evidence for the release decision

- Run the [serving comparison](serving.md) on approved GPUs. Preserve the
  pinned versions, schedules, per-request observations, resource limits,
  errors, host metadata and cold-start procedure.
- Demonstrate authorized cross-client reuse and verify the private
  negative controls. Confirm that the busy worker really queued work
  and that the alternate worker retrieved compatible state.
- Inspect failed and unhinted requests, scheduling delays, cache evidence,
  wasted work, memory and bandwidth. Reproduce the result on fresh runs.
  State uncertainty and separate measured benefits from modeled ones.
- Record a reviewed decision for each feature. If hints help only in a
  narrow regime, document that scope and preserve a safe disabled mode.
  A negative result is an acceptable research outcome.

## Milestone 8 · Installable software and production operation

Use the [LMCache repository](https://github.com/LMCache/LMCache),
[installation guide](https://docs.lmcache.ai/getting_started/installation.html)
and [quickstart](https://docs.lmcache.ai/getting_started/quickstart.html)
as references for how a new user discovers, installs and runs the software.
KVCue owns the hint protocol and admission policy. Connectors handle
storage and routing. The release scope depends on the evidence above.

| Work | Acceptance check |
| --- | --- |
| Supported API and CLI | A versioned contract covers hint submission, ownership, cancellation, expiry, health, configuration and ordinary inference when hints fail. |
| Packaging | Build and test a wheel and source distribution in clean environments. Keep benchmark, compiler and GPU dependencies optional. Publish a supported Python, OS, engine and connector compatibility table. |
| Installation and quickstart | A new user follows one path from an empty environment to a running example, verifies a real cache hit, then disables hints and verifies correct inference. Give expected output, resource requirements and cleanup commands. |
| Deployment | Provide a maintained container, health and readiness probes, resource bounds, graceful draining, configuration validation and a tested upgrade and rollback procedure. |
| Privacy and reliability | Authenticate clients, authorize prefix handles and shared scopes, protect internal services, redact logs and bound quotas. Exercise retries, overload, expiry, backend outages, stale identity and corruption. |
| Operations and release | Document metrics, alerts, failure recovery and capacity planning. Test the supported matrix in CI. Review licenses and dependencies, version artifacts and test the release candidate on a staging deployment. |

**Exit condition.** An operator can install, deploy, observe, upgrade,
roll back and remove a reviewed release candidate using the published
instructions. Availability and isolation tests pass under load. A fresh
installation requires no research checkout or simulator.

## Milestone 9 · Prepare the official repository

Perform this separately before publishing the first production release.

1. Inventory tracked and generated files by purpose. Decide which
   research artifacts belong in a versioned archive, which should remain
   as supported examples or regression fixtures, and which are redundant.
2. Preserve reproducibility at a reviewed research revision with an
   index of methods, final reports and checksums for approved artifacts.
   Keep large raw runs, weights, credentials, private discussions and
   user-specific paths out of public releases. Verify the archive can
   reproduce a representative result before removing working materials.
3. Move the public entry point to installation, quickstart, supported
   APIs, deployment, troubleshooting, security, contribution and release
   notes. Retire interim milestone notes, duplicate diagrams, obsolete
   launchers, unused tools and research-only make targets from the
   release tree. Keep a short link to the approved research archive.
4. Check every removal against imports, CI, package contents, examples,
   links and licenses. Review the diff before merging. Treat any
   history rewrite or public archival upload as a separate decision.
5. Verify the final tree with a clean clone, wheel install, container
   smoke test and quickstart. Inspect the built artifacts for accidental
   research data and run the privacy and release checklists again.

**Exit condition.** A first-time operator can use the official repository
without navigating experiment history. The scientific record remains
recoverable independently, and no archived dependency is needed at runtime.
