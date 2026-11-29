#!/usr/bin/env python
import sys

from inkling_interp.cli import main

if __name__ == "__main__":
    main(["launch", "patches", *sys.argv[1:]])
