import sys

if __name__ == "__main__":
    sys.path.insert(0, "src")
    from chimera.cli import main

    raise SystemExit(main())
