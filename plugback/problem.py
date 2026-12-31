"""python -m plugback.problem: one JSON problem in the form of docs/SPEC.md on standard input or as the argument, one JSON line back (see --help)"""
import sys

from .solve import main

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
