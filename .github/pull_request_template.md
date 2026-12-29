## Summary

<!-- What changes, and why? Link issues. Note the exact base revision if behavior depends on it. -->

## Type of change

- [ ] Bug fix
- [ ] New architecture / operator / task path
- [ ] Conversion or validation change
- [ ] Runtime / fallback change
- [ ] App UX / model library change
- [ ] Distribution, CI, docs, or licensing change

## Test report (required)

- Exact commands run (copy-pasteable, from the repository root):
- Counts and exit codes (tests run / passed / skipped, and why any were skipped):
- Anything not run, and why (for example, Swift verification pending a serialized Hermes window):

## Evidence classification

Report these independently; do not merge them into one claim:

- Conversion outcome: full / partial / hybrid / alternative-only / blocked (reason):
- Validation outcome (tolerance, max error or task metric), if applicable:
- Execution actually used (Core ML policy or fallback engine), if applicable:
- Hardware level claimed per component: Available / Compatible / Requested / Planned / Verified / Beneficial, or unverified/blocked:
- Observed vs predicted/target: label every number as measured, predicted, or a target. Fallback success is not Core ML conversion coverage.

## Environment (required for any hardware or performance claim)

- Mac chip and memory:
- macOS version:
- Exact commit / release:
- Python, Core ML Tools, Transformers versions:
- For timing claims: warmup count, sample count, median/tail, comparison policy, power/thermal if available:

## Dependencies and licenses

- [ ] No new dependencies, or docs/THIRD-PARTY-LICENSES.md updated with the license status
- [ ] No automatic execution of downloaded code introduced (`trust_remote_code=False` preserved)
- [ ] Original checkpoints are never modified; candidates are separate artifacts

## Safety check for the diff

- [ ] No model weights, traces, private inputs, credentials, signed URLs, or personal paths in the diff
- [ ] No signing/notarization/publishing/release artifacts unless owner-authorized and stated above
- [ ] Blocked and unsupported cases remain visible with diagnostics (failures recorded, not dropped)

## Known limitations / follow-up

<!-- Anything this PR deliberately does not fix, with the owning agent/file if known. -->
