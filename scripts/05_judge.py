"""Run the pointwise judge over cached views (one process per GPU).

  CUDA_VISIBLE_DEVICES=k python3 scripts/05_judge.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
      --variant yesno --subset prompt_dev --shard k --nshards N
"""
import argparse

from cars import data, judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--variant", default="yesno", choices=["yesno", "graded", "fn"])
    ap.add_argument("--views", default="skim,read")
    ap.add_argument("--subset", default="dev", choices=["dev", "prompt_dev", "test"])
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--level", default="file", choices=["file", "fn"])
    args = ap.parse_args()
    data.require_stage1(args.subset)
    inst = data.load_instances("test" if args.subset == "test" else "dev")
    if args.subset == "prompt_dev":
        inst = inst[inst["prompt_dev"]]
    if args.level == "fn":
        judge.run_fn(args.model, inst["instance_id"].tolist(), args.shard, args.nshards)
        return
    judge.run(args.model, args.variant, inst["instance_id"].tolist(), tuple(args.views.split(",")),
              args.top_k, args.shard, args.nshards)


if __name__ == "__main__":
    main()
