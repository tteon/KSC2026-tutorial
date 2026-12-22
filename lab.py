"""GraphCoT lab. Start with python lab.py replay (no third-party dependencies)."""

import argparse
from pathlib import Path
from protocol import jobs, MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("replay", help="rebuild frozen measurements offline")
    ref.add_argument("--parquet", action="store_true")
    ref.add_argument("--out", type=Path, default=Path("out"))
    commands.add_parser("plan", help="list recorded cells and workload sizes")
    for name in ["graph", "run"]:
        p = commands.add_parser(name)
        p.add_argument(
            "--campaign", choices=("original", "revision"), default="original"
        )
        p.add_argument("--out", type=Path, required=True, help="new directory only")
        p.add_argument(
            "--docker",
            action="store_true",
            help="launch ephemeral Docker Neo4j instead of native",
        )
        if name == "graph":
            p.add_argument("--all-degrees", action="store_true")
        else:
            p.set_defaults(all_degrees=False)
            p.add_argument(
                "--engine",
                choices=["scripted", "chat", "reference"],
                default="scripted",
            )
            p.add_argument("--model", default=MODEL)
            p.add_argument(
                "--endpoint",
                default="http://127.0.0.1:8010",
                help="server root, without /v1",
            )
            p.add_argument(
                "--exclusive",
                action="store_true",
                help="confirm exclusive use and server-wide prefix cache reset",
            )
            p.add_argument(
                "--dcgm",
                action="store_true",
                help="sample local GPUs 0/1/2 with DCGM 1002",
            )
            p.add_argument("--parquet", action="store_true")
            selection = p.add_mutually_exclusive_group()
            selection.add_argument(
                "--full",
                action="store_true",
                help="all conditions of a campaign, reference only",
            )
            selection.add_argument("--cell", default="D-1000-C-1-sync-pinned-base")
    args = parser.parse_args()
    if args.command == "plan":
        for j in jobs():
            if j["rep"] == 0:
                print(
                    "revision" if j["phase"] in "VF" else "original",
                    j["cell"],
                    "warm + 3 rounds x",
                    j["concurrency"],
                )
    elif args.command == "replay":
        from replay import replay

        replay(args.out, args.parquet)
    else:
        from live import run

        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
