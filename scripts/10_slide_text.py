"""Compose the text of the results slide from results/summary_*.json, so that
every number on the slide is read from a result file.

  python3 scripts/10_slide_text.py   ->  results/slide4.json
"""
import json

from cars import data

RES = data.ROOT / "results"


def load(stem):
    return json.loads((RES / f"summary_{stem}.json").read_text())


def ci(d):
    return f"{d['diff'] * 100:+.1f} [{d['lo'] * 100:+.1f}, {d['hi'] * 100:+.1f}]"


def main():
    fw, fs = load("file_qwen7b_lexical"), load("file_qwen7b_full")
    nw, ns = load("fn_qwen7b_lexical"), load("fn_qwen7b_full")
    B = dict(bold=True)
    d_f, d_n = fw["paired_auc_vs_cars"]["rank_read"], nw["paired_auc_vs_cars"]["rank_read"]
    s_f, s_n = fs["paired_auc_vs_cars"]["rank_read"], ns["paired_auc_vs_cars"]["rank_read"]
    t_f, t_n = fw["tokens_to_match_rank"]["64000"], nw["tokens_to_match_rank"]["64000"]
    r_f = 64000 / t_f["cars"] if t_f["cars"] else None
    r_n = 64000 / t_n["cars"] if t_n["cars"] else None
    a_f, a_n = fw["cars_actions"], nw["cars_actions"]
    dense_f, dense_n = fw["dense_zero_token"]["mrr"] * 100, nw["dense_zero_token"]["mrr"] * 100
    gain_sf = (fs["final_64k"]["cars"] - fs["prior_zero_token"]["mrr"]) * 100
    gain_sn = (ns["final_64k"]["cars"] - ns["prior_zero_token"]["mrr"]) * 100
    end_n = (nw["final_64k"]["cars"] - nw["final_64k"]["rank_read"]) * 100
    setup = [
        ("Data  ", B), f"Loc-Bench [2], {fw['issues']} development issues, {fw['repos']} repositories, 5-fold cross-validation "
        f"by repository (247 test issues sealed); ~{fw['pool_mean']:.0f} candidate files or ~{nw['pool_mean']:.0f} functions per issue.   ",
        ("Judge  ", B), f"Qwen2.5-Coder-7B, zero-shot Yes/No (file outline ~{round(a_f['mean_outline_cost'], -1):.0f} tokens, "
        f"file read ~{round(a_f['mean_read_cost'], -1):.0f}, function read ~{round(a_n['mean_read_cost'], -1):.0f}).   ",
        ("Priors  ", B), "weak = BM25 + issue mentions; strong = weak + fine-tuned SweRankEmbed [1].",
    ]
    fewer = lambda r: f"{r:.0f}x" if r else "n/a"
    c_f, c_n = fw["paired_auc_vs_cars"]["cascade"], nw["paired_auc_vs_cars"]["cascade"]
    rel_f = fw["paired_auc_vs_cars"].get("cars_no_rel")
    fin_f, fin_n = fw["final_64k"]["cars"] * 100, nw["final_64k"]["cars"] * 100
    grid = [
        ("p4_1_anytime_file.png", "Outline-first policies lead at every budget"),
        ("p4_2_anytime_fn.png", f"Functions: same pattern, {end_n:+.1f} points at 64k tokens"),
        ("p4_3_paired.png", f"Anytime MRR: files {ci(d_f)}, functions {ci(d_n)}"),
        ("p4_4_tokens.png", f"Rank-order's final quality with {fewer(r_f)} and {fewer(r_n)} fewer tokens"),
        ("p4_5_ablation.png", "Relative evidence and outlines carry the gain"),
        ("p4_6_headroom.png", "Reading adds most from a weak prior, with any judge size"),
    ]
    takeaway = [
        ("Finding  ", B), f"cheap, broad evidence first matches rank-order's final quality with {fewer(r_f)} (files) and "
        f"{fewer(r_n)} (functions) fewer judge tokens; from the weak prior, 64k tokens reach {fin_f:.1f} / {fin_n:.1f} MRR.   ",
        ("Limits  ", B), f"the fine-tuned dense retriever alone scores {dense_f:.1f} / {dense_n:.1f} with no judge tokens, and on "
        f"top of it the judge adds {gain_sf:+.1f} / {gain_sn:+.1f}; a fixed outline-first schedule is within "
        f"{max(abs(c_f['diff']), abs(c_n['diff'])) * 100:.1f} points of CARS.",
    ]
    out = dict(setup=setup, grid=grid, takeaway=takeaway)
    (RES / "slide4.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
