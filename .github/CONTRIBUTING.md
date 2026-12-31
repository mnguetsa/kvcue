# Contributing to KVCue

Use [GitHub Issues](https://github.com/mnguetsa/kvcue/issues) for bugs,
questions and proposals. For a bug, include the KVCue version, a minimal
synthetic example and the expected and observed behavior. Report suspected
vulnerabilities [privately](SECURITY.md).

## Set up a checkout

Install Python 3.11 or newer, Git, Make and [uv](https://docs.astral.sh/uv/).
[Fork KVCue](https://github.com/mnguetsa/kvcue/fork), then replace
`YOUR_USERNAME` with your GitHub username.

```sh
git clone https://github.com/YOUR_USERNAME/kvcue.git
cd kvcue
git switch -c improve-hint-handling
make demo
make check
make smoke
```

The first run downloads dependencies. The demo and checks work without a
GPU. `make check` runs Ruff and pytest. `make smoke` exercises the installed
HTTP service against a local test worker.

## Prepare a pull request

- Add a regression test for behavior changes. For admission changes, test
  both a hint that qualifies and one that should be skipped.
- Run the checks again after editing. Run `make docs` for guide or README
  changes and `make build` for packaging changes.
- Keep credentials, private worker addresses, real conversations, raw traces
  and generated artifacts out of commits, issues and pull requests.
- For performance claims, compare the same requests under the same load.
  Separate simulated results from hardware measurements and include the
  [benchmark settings](https://mnguetsa.github.io/kvcue/benchmarking/).

Push your branch to your fork and open a pull request against
`mnguetsa/kvcue:main` for the repository owner's review. Summarize the
change, link related issues and list the checks you ran.

See the [development guide](https://mnguetsa.github.io/kvcue/development/)
for the code layout and local documentation preview. KVCue uses the
[Apache License 2.0](../LICENSE).
