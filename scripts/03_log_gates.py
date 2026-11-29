#!/usr/bin/env python
import sys

from inkling_interp.cli import main

if __name__ == "__main__":
    main(["launch", "gates", *sys.argv[1:]])
