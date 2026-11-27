"""Command-line entry point: ``python -m mUAV_TA.viz {record,snapshot,animate}``."""
import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mUAV_TA.viz")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="run one episode with the TAES harness and save its trace")
    r.add_argument("--case", default="WPS_attn")
    r.add_argument("--method", default="Team-Hungarian")
    r.add_argument("--replan", default="S20+E+D")
    r.add_argument("--idle", default="patrol")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("snapshot", help="render side-by-side views of one instant")
    s.add_argument("trace")
    s.add_argument("--t", type=int, required=True)
    s.add_argument("--views", default="global,team")
    s.add_argument("--out", required=True)
    s.add_argument("--width", type=float, default=7.16, help="inches (IEEE double column)")
    a = sub.add_parser("animate", help="render the episode as MP4 or GIF")
    a.add_argument("trace")
    a.add_argument("--views", default="global,team")
    a.add_argument("--out", required=True)
    a.add_argument("--fps", type=int, default=8)
    args = p.parse_args(argv)

    from .recorder import load_trace, record
    from .render import animate, snapshot_figure
    if args.cmd == "record":
        row, trace = record(args.case, args.method, args.replan, args.idle, args.seed)
        trace["outcomes"] = {str(k): v for k, v in trace["outcomes"].items()}
        with open(args.out, "w") as f:
            json.dump(trace, f, separators=(",", ":"))
        print(f"{args.out}: {len(trace['frames'])} frames, on-time {row['n_on_time']}"
              f"/{row['n_windowed_tasks']}")
    elif args.cmd == "snapshot":
        snapshot_figure(load_trace(args.trace), args.t, args.views.split(","), args.out,
                        width_in=args.width)
        print(args.out)
    else:
        print(animate(load_trace(args.trace), args.out, args.views.split(","), fps=args.fps))


if __name__ == "__main__":
    main()
