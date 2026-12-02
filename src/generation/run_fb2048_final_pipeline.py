"""Prepare/generate/review/release SDXL-FB2048. Never starts detector training."""
import argparse
from pathlib import Path

from fb2048_release import sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=sources.DEFAULT_CONFIG)
    p.add_argument('--stage',choices=['plan','preflight','all','generate-sources','segment','source-status','compose','finalize','derive-light'],required=True)
    p.add_argument('--gpu',type=int,default=0)
    args=p.parse_args()
    if args.stage in ['compose','finalize','derive-light']:
        from fb2048_release import compose
        compose.run(args)
    else:sources.run(args)


if __name__=='__main__':main()
