import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        from .batch import main as batch_main
        sys.exit(batch_main(sys.argv[2:]))
    from .server import main
    main()
