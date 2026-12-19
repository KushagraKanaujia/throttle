# Contributing to Throttle

Thanks for helping. The most useful things you can send:

- **A model switch that broke something.** [Open an issue](https://github.com/KushagraKanaujia/throttle/issues/new/choose) with a made-up version of the request, the tool you expected and the tool you got.
- **A starter review for your kind of agent.** Copy a file in [examples/pilots](examples/pilots/README.md) and keep every request invented.
- **A repo that `throttle scan` reads wrong.** Include the smallest file that shows it.

For a larger change, open an issue first so we can agree on the approach before you write it. Never put real customer text, keys or private IDs in an issue or a pull request.

## Development Setup

### Prerequisites
- Python 3.11 or higher (tested on 3.11, 3.12, 3.13, 3.14)
- pip

### Quick Start

```bash
# Clone the repository
git clone https://github.com/KushagraKanaujia/throttle.git
cd throttle

# Create and activate a virtual environment
python3 -m venv .venv
. .venv/bin/activate

# Install in development mode
pip install -e .

# Install optional embeddings support (for `throttle workloads --embed`)
pip install -e .[embeddings]

# Verify installation
throttle --version
```

### Using Locked Dependencies (CI-grade)

For reproducible builds matching CI:

```bash
pip install --require-hashes \
  -r ci/requirements-build.lock \
  -r ci/requirements-runtime.lock

pip install --no-build-isolation --no-deps --editable .
pip check
```

## Running Tests

The test suite is offline-only and blocks non-loopback DNS/socket use to ensure tests don't make external network calls.

### Run All Tests

```bash
# Using unittest (simple, no extra dependencies)
PYTHONPATH=src python -m unittest discover -s tests -v

# Using pytest (matches CI behavior, requires pytest)
python -m pytest tests/ -v

# Using the CI test runner
python ci/run_tests.py --start-directory tests
```

### Run Specific Tests

```bash
# Run a single test file
python -m pytest tests/test_check.py -v

# Run a specific test
python -m pytest tests/test_cli.py::ParserAndPlanTests::test_parser_subcommands_match_expected -v

# Stop on first failure
python -m pytest tests/ -x
```

### Integration Tests

Some tests require a live backend (Ollama):

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve &

# Pull required models
ollama pull llama3.2:1b

# Run integration tests
python -m pytest tests/test_proxy_integration.py tests/test_proxy.py -v
```

All tests should pass before submitting a pull request. The suite covers:
- All CLI modes (plan, smoke, benchmark, golden, compare, check, autotune, gate, proxy)
- URL/proxy safety validation
- Response validation and streaming termination
- Cost separation and billing models
- Confidence interval and boundary logic
- Manifest tampering detection
- Saved run comparisons
- Six-run golden protocol validation
- Proxy pass-through behavior and in-flight request dedup (unit tests)
- Proxy integration tests against live Ollama backend (skipped if Ollama unavailable)

## Building

```bash
# Build wheel and source distribution
pip install build
python -m build

# Output will be in dist/
```

## Cutting a Release

The README and the getting-started docs pin installs and the GitHub Action to
a full commit SHA. On every release:

1. Move `[Unreleased]` in `CHANGELOG.md` under the new version and date.
2. Commit, then bump the pinned SHA to that release commit everywhere it
   appears: `README.md` (install line and `throttle-pr@` action line),
   `src/throttle/console/docs/getting-started/installation.md`,
   `src/throttle/console/docs/getting-started/quickstart.md`, and
   `PINNED_SHA` in `tests/test_style_and_panels.py`. Update the version
   comment next to each pin too.
3. Run the full test suite before tagging.

Until the pin moves, people who install from the README get the older code,
so wording added since the last release may not match what they run yet.

## Code Quality

### Syntax Check

```bash
# Compile all Python files to check for syntax errors
python -m compileall -q -f src tests ci
```

### Code Style

Throttle prioritizes:
- **Correctness over cleverness**: Clear, auditable code
- **Explicit over implicit**: No hidden behavior or silent fallbacks
- **Safety by default**: Fail closed on invalid inputs
- **Evidence-based claims**: All performance numbers must be validated and traceable

There is no automated linter configuration (no ruff, black, mypy, etc.). Follow the existing code style in the file you're modifying.

## Pull Request Process

1. **Fork the repository** and create a feature branch from `main`
2. **Make your changes** with clear, focused commits
3. **Run the test suite** and ensure all tests pass:
   ```bash
   python -m pytest tests/ -v
   # or
   python ci/run_tests.py --start-directory tests
   ```
4. **Check syntax**:
   ```bash
   python -m compileall -q -f src tests ci
   ```
5. **Update documentation** if you're adding features or changing behavior
6. **Submit a pull request** with a clear description of:
   - What problem you're solving
   - How your changes address it
   - Any new test coverage you've added

## What to Contribute

Throttle welcomes contributions in several areas:

- **Bug fixes**: Incorrect behavior, edge cases, or safety issues
- **Test coverage**: Additional test cases for existing functionality
- **Documentation**: Clarifications, examples, or corrections
- **Performance improvements**: With validated benchmark evidence
- **New backends**: Support for additional inference engines
- **Protocol improvements**: Enhancements to the golden protocol or validation

## What NOT to Contribute (Without Discussion)

Please open an issue first before working on:

- Major architectural changes
- New CLI modes or subcommands
- Changes to the golden protocol validation logic
- Automatic configuration or "magic" behavior
- Breaking changes to saved report schema

## Reporting Issues

When reporting bugs, please include:

- Throttle version (`throttle --version`)
- Python version
- Operating system
- Minimal reproduction steps
- Expected vs actual behavior
- Sanitized command output (remove credentials/URLs)

## Project Structure

```
throttle/
├── src/throttle/          # Main package source
│   ├── cli.py            # CLI entry point and command definitions
│   ├── check.py          # throttle check: $/M tokens with CIs and verdicts
│   ├── benchmark.py      # plan / smoke / benchmark measurement engine
│   ├── compare.py        # Saved-report comparison and statistical analysis
│   ├── autotune.py       # throttle autotune (local, free)
│   ├── proxy.py          # Pass-through proxy server
│   ├── own/              # Own-your-intelligence loop commands
│   └── ...
├── tests/                # Test suite (unittest-based, run with pytest)
├── ci/                   # CI scripts and locked dependencies
└── pyproject.toml       # Package metadata and configuration
```

## License

Throttle is a commercial product with public code. See [LICENSE](LICENSE).

When you send a contribution, you keep the copyright in it. You also give Kushagra Kanaujia, and any company that takes over Throttle, permission to use, change, share, sell and relicense it as part of Throttle, permanently and without payment. Only send work you have the right to give under those terms.

You can change and run the code to prepare a contribution, for as long as that takes.
