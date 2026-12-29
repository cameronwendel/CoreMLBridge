# Contributing to CoreMLBridge

Contributions from Mac users and developers are welcome. The main purpose
of the project is to expand correctly executable Core ML coverage and make
Apple Silicon inference efficient and dependable.

## Getting started

Follow the [README](README.md) to set up the development environment and run
`./scripts/test.sh`. Use local fixtures for routine tests. Check the
[roadmap](ROADMAP.md) before starting a major architecture change.

## Reporting a model or performance problem

Include the Mac chip and memory, macOS version, app commit or release, Python
and Core ML Tools versions, model ID and exact revision, input shapes, task,
requested compute policy, and error or reproduction steps. Identify whether
the outcome is full conversion, partial conversion, fallback, or blocked.
For performance claims, include warmup count, sample count, median and
tail latency, comparison policy, and power/thermal conditions if available.
Indicate whether ANE activity was verified or only planned.

Use synthetic or redistributable example inputs. Redact credentials, signed
download URLs, personal paths and private model identifiers from logs.
Do not attach model weights, private inputs or raw traces to public issues.

## Pull requests

- Add tests for new operators, architecture paths and recovery behavior.
- Preserve original weights and require independent parity before promoting
  new conversions, precision changes or fallback paths.
- Record failures as well as successes; do not equate a requested compute
  policy or compute plan with hardware execution.
- Keep dependency and license changes explicit. Avoid introducing automatic
  execution of downloaded code.
- Include the exact test commands run and any known limitations.

The project uses the [MIT license](LICENSE) for its own code. Model checkpoints,
datasets, and their licenses are separate. Contributors should have the
right to submit the code and any accompanying assets.
