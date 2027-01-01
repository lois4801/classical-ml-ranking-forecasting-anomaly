"""Allow ``python -m ml_suite`` to invoke the benchmark CLI."""

from ml_suite.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
