"""Where the application without Python begins.

With no arguments it opens the window; with arguments it is the same as the llmcompoz command. --run-pip is how it
installs PyTorch into its own folder: it carries pip and runs it on itself. --self-test opens every page and leaves.
"""
import os
import sys


def main() -> int:
    log = os.environ.pop("LLMCOMPOZ_LOG", "")
    if log:
        sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
    elif sys.stdout is None:                              # Windows gives a program with a window no place to write to
        sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    args = sys.argv[1:]
    if args[:1] == ["--run-pip"]:
        from pip._internal.cli.main import main as pip

        return pip(args[1:])
    if args == ["--self-test"]:
        import smoke

        return smoke.run()
    from llmcompoz.cli import main as cli

    return cli(args) or 0


if __name__ == "__main__":
    sys.exit(main())
