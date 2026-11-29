#!/usr/bin/env python
"""Convenience wrapper; accepts the same options as `inkling-experiment run smoke`."""

import sys

from inkling_interp.cli import main

if __name__ == "__main__":
    main(["run", "smoke", *sys.argv[1:]])
