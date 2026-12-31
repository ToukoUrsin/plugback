"""python -m plugback "y' = y, y(0) = 1": the same as the command plugback"""
import sys

from .command import main

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
