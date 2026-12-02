"""GPT judge through the OpenAI API (see cars/judge_api.py).

  python3 scripts/05b_judge_api.py probe                                   # which models return log-probabilities
  python3 scripts/05b_judge_api.py forecast --model gpt-4.1-mini --subset dev --kinds skim,fn
  python3 scripts/05b_judge_api.py run      --model gpt-4.1-mini --subset prompt_dev --kinds skim,fn --top 30 --stage pilot --stage-cap 3
  python3 scripts/05b_judge_api.py assemble --model gpt-4.1-mini --subset dev --kinds skim,fn
  python3 scripts/05b_judge_api.py report   --models gpt-4.1-mini,gpt-4o-mini --subset prompt_dev --top 30
"""
import argparse
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd

from cars import data, fnlevel, judge, judge_api, views


def instances(subset: str) -> pd.DataFrame:
    if subset == "test":
        data.require_stage1("test")
        return data.load_instances("test")
    inst = data.load_instances("dev")
    return inst[inst["prompt_dev"]].reset_index(drop=True) if subset == "prompt_dev" else inst


def probe(models):
    from openai import OpenAI

    judge_api.load_key()
    client = OpenAI(max_retries=2, timeout=60)
    try:
        names = sorted(m.id for m in client.models.list())
        print("models visible to this key:", len(names))
        print("  " + ", ".join(n for n in names if any(k in n for k in ("gpt-4", "gpt-5", "gpt-6", "o3", "o4")))[:1500])
    except Exception as e:
        print("models.list failed:", type(e).__name__, str(e)[:200])
    iid = instances("prompt_dev")["instance_id"].iloc[0]
    q = judge_api.requests_for(iid, "skim", top=1)[0]
    msgs = [{"role": "system", "content": views.SYSTEM}, {"role": "user", "content": q["user"]}]
    for model in models:
        print(f"\n== {model}")
        try:
            raw = client.chat.completions.with_raw_response.create(messages=msgs, **judge_api._params(model))
            r = raw.parse()
            lp = r.choices[0].logprobs
            top = [[t.token, round(t.logprob, 3)] for t in lp.content[0].top_logprobs] if lp and lp.content else []
            print("  served by:", r.model, "| answer:", repr(r.choices[0].message.content), "| usage:", r.usage.prompt_tokens, "+", r.usage.completion_tokens,
                  "| local forecast:", judge_api.count_tokens([q["user"]])[0])
            print("  log-probabilities returned:", bool(top), "| top:", top[:8])
            if top:
                print("  yes / no / censored:", tuple(round(x, 3) for x in judge_api.extract(top)))
            print("  limits:", {k: v for k, v in raw.headers.items() if k.startswith("x-ratelimit-limit") or k.startswith("x-ratelimit-remaining")})
            judge_api._ledger(stage="probe", model=model, instance_id=iid, kind="skim", requests=1, prompt_tokens=r.usage.prompt_tokens,
                              completion_tokens=r.usage.completion_tokens, forecast_tokens=0,
                              usd=judge_api.usd(model, r.usage.prompt_tokens, r.usage.completion_tokens))
        except Exception as e:
            print("  FAILED:", type(e).__name__, str(e)[:400])
    print(f"\nspent so far: ${judge_api.spent_usd():.4f}")


def _auc(score, gold):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(gold, score) if 0 < gold.sum() < len(gold) else np.nan


def report(models, subset, top):
    """Within-issue AUC and score statistics of each API judge against Qwen-7B on the same candidates."""
    inst = instances(subset)
    gold_fn = data.load_gold_functions()
    rows = []
    for r in inst.itertuples():
        for kind in ("skim", "fn"):
            if kind == "skim":
                ref = judge.load_judgments("qwen7b", "yesno", r.instance_id)
                ref = ref[ref["view"] == "skim"].set_index("file_idx")["score"]
                gold = set(r.gold)
            else:
                ref = judge.load_fn_judgments("qwen7b", r.instance_id).set_index("key")["score"]
                gold = set(gold_fn[r.instance_id])
            for model in models:
                d = judge_api.scored(model, kind, r.instance_id, top)
                if not len(d):
                    continue
                y = np.array([(p in gold) if kind == "skim" else (i in gold) for i, p in zip(d["id"], d["path"])])
                s = (d["lp_yes"] - d["lp_no"]).to_numpy()
                rows.append(dict(model=model, kind=kind, instance_id=r.instance_id, n=len(d), gold=int(y.sum()), auc=_auc(s, y),
                                 auc_qwen7b=_auc(ref.reindex(d["id"]).to_numpy(), y), top1=float(y[np.argmax(s)]),
                                 top1_qwen7b=float(y[np.argmax(ref.reindex(d["id"]).to_numpy())]),
                                 mass=float((np.exp(d["lp_yes"]) + np.exp(d["lp_no"])).mean()), censored=float((d["censored"] > 0).mean()),
                                 score_sd=float(s.std()), share_yes=float((s > 0).mean()), tokens=float(d["n_tokens"].mean())))
    df = pd.DataFrame(rows)
    if not len(df):
        print("no judgments found")
        return
    g = df.groupby(["kind", "model"])
    out = g[["auc", "auc_qwen7b", "top1", "top1_qwen7b", "mass", "censored", "score_sd", "share_yes", "tokens"]].mean()
    out.insert(0, "issues", g.size())
    out.insert(1, "with_gold", g["gold"].apply(lambda x: int((x > 0).sum())))
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())
    print(f"\nspent so far: ${judge_api.spent_usd():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "forecast", "run", "assemble", "report"])
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--models", default="gpt-4.1-mini,gpt-4o-mini,gpt-6-luna")
    ap.add_argument("--subset", default="dev", choices=["dev", "prompt_dev", "test"])
    ap.add_argument("--kinds", default="skim,fn")
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--stage", default="")
    ap.add_argument("--stage-cap", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--rpm", type=float, default=400)
    ap.add_argument("--tpm", type=float, default=150_000)
    args = ap.parse_args()
    kinds = args.kinds.split(",")
    if args.mode == "probe":
        return probe(args.models.split(","))
    if args.mode == "report":
        return report(args.models.split(","), args.subset, args.top)
    ids = instances(args.subset)["instance_id"].tolist()
    if args.mode == "forecast":
        f = judge_api.forecast(args.model, ids, kinds, args.top)
        print(f"{args.model} / {args.subset} / {kinds} / top {args.top}: {f['requests']} requests, {f['prompt_tokens'] / 1e6:.2f}M tokens, "
              f"${f['usd']:.2f} to spend; spent so far ${judge_api.spent_usd():.2f} of ${judge_api.CAP_USD}")
    elif args.mode == "run":
        if not args.stage or args.stage_cap <= 0:
            raise SystemExit("--stage and --stage-cap are required")
        judge_api.run(args.model, ids, kinds, args.stage, args.stage_cap, args.top, args.concurrency, args.rpm, args.tpm)
        print(f"done; stage {args.stage} ${judge_api.spent_usd(args.stage):.2f}, total ${judge_api.spent_usd():.2f}")
    else:
        r = judge_api.assemble(args.model, ids, kinds)
        print(f"{r['tag']}: {r['complete']} issues complete, {len(r['incomplete'])} incomplete {r['incomplete'][:5]}")


if __name__ == "__main__":
    main()
