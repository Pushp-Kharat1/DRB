# Hardware / platform qualification template

The benchmark programs describe the installed artifact and execution environment; they cannot certify physical hosts or unsupported instruction paths. Collect independent qualification on each supported physical target. Do not change ISA flags, force unsupported instructions, or interpret emulation as physical qualification.

Record:
- source revision, exact wheel and native extension SHA-256, Rust and Python versions, lockfile/build flags, platform, machine, OS/kernel, CPU model and feature flags;
- physical cores/threads, sockets and topology attested by operator, available core affinity, RAM, cgroup/VM quotas and competing workload; thread count requested and independently observed where available;
- scalar, AVX2, AVX-512 path availability only on actual compatible physical targets; execution/dispatch evidence comes from instrumented supported paths, not a feature-flag inference;
- run ordinary authorized correctness, persistence, repeated fit and prediction checks with exact output comparison for claims of prediction invariance, and document any intentionally numerical/behavioral change separately;
- execute the same immutable benchmark configuration and artifact repeats, paired/counterbalanced order, isolated fresh-process peak RSS; record PMU permissions and actual measured counters if available, no inferred substitutes;
- report OS/architecture/Python coverage and unsupported cases separately. Production qualification requires appropriate independent review; a smoke test or successful compilation is not sufficient.

Use hardware.py to collect descriptive metadata only. Device ownership/physical status must be independently established. No cross-host performance claim from shared VM results; no untested ISA claims. Publish hardware results only after reproducibility and review.
