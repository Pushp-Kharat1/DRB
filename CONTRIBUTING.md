# Contributing to DRB (formerly PKBoost)

Thank you for your interest in contributing to DRB. This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment. Be kind, constructive, and professional in all interactions.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/DRB.git
   cd DRB
   ```
3. **Add the upstream remote**:
   ```bash
   git remote add upstream https://github.com/Pushp-Kharat1/DRB.git
   ```

## How to Contribute

### Types of Contributions Welcome

- **Bug fixes** - Found a bug? We'd love a fix!
- **Performance improvements** - Make DRB faster
- **New features** - Extend functionality (discuss first in an issue)
- **Documentation** - Improve docs, examples, or tutorials
- **Tests** - Increase test coverage
- **Benchmarks** - Add new benchmark datasets or scenarios

### Before You Start

For significant changes, please **open an issue first** to discuss:
- What problem you're solving
- Your proposed approach
- Any breaking changes

This helps avoid duplicate work and ensures alignment with project goals.

### AI-assisted contributions

If you use AI assistance, follow [AGENTS.md](AGENTS.md) as a mandatory verification layer throughout implementation, testing, and pre-submission review. You remain responsible for every change. Disclose material AI assistance, provide verification evidence and describe known limitations and unverified assumptions in the pull request. Complete the applicable checklist and explain any items that are not applicable or remain unverified.

## Development Setup

### Prerequisites

- **Rust 1.85.0** (supported floor for the locked Linux x86_64 build; test both this version and current stable; install via [rustup](https://rustup.rs/))
- **CPython 3.12.16** (tested on Linux x86_64, NumPy 2.3.5 and scikit-learn 1.8.0; other advertised interpreters require independent qualification)
- **8GB+ RAM** recommended for large dataset benchmarks

### Building

```bash
# Debug build
cargo build --locked

# Release build (for benchmarks)
cargo build --release --locked

# Run an explicitly reviewed ordinary-domain test case
cargo test --locked --lib <approved-test-filter> -- --exact

# Build documentation
cargo doc --locked --no-deps --open
```

### Running benchmarks and verification

Use the repository's benchmark and approved ordinary-domain regression procedures. Record source commit, lock, compiler, actual artifact, seed, workload, threads, CPU affinity where available, repeated measurements and quality outputs. Do not compare a development build with an installed release as though they were the same artifact. Preserve negative results, and distinguish shared-machine local measurements from physical platform qualification. Do not run deliberately excluded historical cases without explicit maintainer approval.

### Python bindings

Build in a fresh CPython 3.12 environment; see the [Python guide](docs/PYTHON_BINDINGS.md) for a locked wheel build and installation. Test the wheel that will be reviewed, not a different development import.

## Coding Standards

### Rust Style

- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- Use `cargo fmt` before committing
- Run `cargo clippy` and address warnings
- Write descriptive commit messages

### Code Quality

```bash
# Format code
cargo fmt

# Check for common mistakes
cargo clippy

# Check formatting and compile without changing the lock
cargo fmt --check
cargo check --locked --all-targets
# Run the approved test list for the affected surface separately.
```

### Documentation

- Add doc comments (`///`) to all public items
- Include examples in doc comments where helpful
- Update README.md if adding major features

### Testing

- Add tests for new functionality
- Run applicable existing tests; preserve exclusions and their approval requirements
- Include both unit tests and integration tests where appropriate

## Pull Request Process

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Your Changes

- Write clean, documented code
- Add tests for new functionality
- Update documentation as needed

### 3. Commit Your Changes

```bash
git add .
git commit -m "feat: add new feature description"
```

Use conventional commit messages:
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation only
- `perf:` - Performance improvement
- `refactor:` - Code refactoring
- `test:` - Adding tests
- `chore:` - Maintenance tasks

### 4. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Then open a Pull Request on GitHub with:
- Clear title describing the change
- Description of what and why; list intentional learning changes separately from exact computational changes
- Reference to related issues (if any)
- Reproduction commands and comparable benchmark evidence for performance changes; preserve prediction/reference parity and explain any divergence

### 5. Review Process

- Maintainers will review your PR
- Address any requested changes
- A maintainer explicitly decides whether integration or release is authorized; approval of a PR is not deployment permission.

## Reporting Issues

### Bug Reports

Include:
- DRB/PKBoost version (`cargo pkgid pkboost`)
- Rust version (`rustc --version`)
- Operating system
- Minimal reproduction code
- Expected vs actual behavior
- Error messages/stack traces

### Feature Requests

Include:
- Problem you're trying to solve
- Proposed solution
- Use cases
- Alternatives considered

## Questions?

- Open an issue for questions
- Email: kharatpushp16@outlook.com

## License

By contributing to DRB, you agree that your contributions may be
licensed under the terms of:

- GNU General Public License v3.0 or later (GPL-3.0-or-later), OR
- Apache License, Version 2.0

This allows DRB to remain dual-licensed.


---

Thank you for contributing to DRB.
