"""Command line: `prospectiq report <pdf>`, `prospectiq ask <pdf> "question"`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prospectiq.agents import business
from prospectiq.config import get_settings
from prospectiq.pipeline import context_for, run_report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="prospectiq", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="generate a due-diligence report (auto review)")
    rep.add_argument("pdf", type=Path)
    rep.add_argument("--out", type=Path, default=None, help="write Markdown here")
    ask = sub.add_parser("ask", help="ask a follow-up question")
    ask.add_argument("pdf", type=Path)
    ask.add_argument("question")
    args = ap.parse_args(argv)

    doc_id = args.pdf.stem
    if args.cmd == "report":
        state = run_report(args.pdf, doc_id)["state"]
        out = args.out or get_settings().data_dir.parent / "reports" / f"{doc_id}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(state.report_md or "")
        print(state.report_md)
        print(f"\nSaved to {out}")
    else:
        answer = business.answer(context_for(args.pdf, doc_id), args.question)
        print(json.dumps(answer.model_dump(), indent=2))


if __name__ == "__main__":
    main()
