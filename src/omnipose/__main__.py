from __future__ import annotations

import sys

# Both entry points are imported only once the arguments pick one: the command
# line runner pulls in torch, the models and the I/O stack (about 20 s cold from
# a network drive), none of which the GUI launcher needs (its server process
# loads what it uses).

GUI_FLAGS = {
    "--server",
    "--host",
    "--port",
    "--ssl-cert",
    "--ssl-key",
    "--https-dev",
    "--desktop-host",
    "--desktop-port",
    "--desktop-reload",
    "--no-desktop-reload",
    "--snapshot",
    "--snapshot-timeout",
    "--eval-js",
}

CLI_FLAGS = {"--dir", "--train", "--train_size", "--add_model"}


def _wants_gui(argv: list[str]) -> bool:
    if not argv:
        return True
    if any(flag in argv for flag in GUI_FLAGS):
        return True
    if any(flag in argv for flag in CLI_FLAGS):
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if _wants_gui(args):
        try:
            from .gui import main as gui_main
        except ImportError as exc:  # pragma: no cover
            raise ImportError("GUI dependencies are not installed.") from exc
        gui_main(args)
    else:
        from .cli.runner import main as cli_main
        cli_main(args)


if __name__ == "__main__":
    main()
