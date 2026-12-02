"""Reads the result files for the slides and the README tables, so that both show the same numbers.

`Numbers(dev_root, test_root)`: summaries, stopping results and reranker tables of the development pool and, once
it has been scored, of the test split. Formatting helpers return strings in MRR points.
"""
import json
from pathlib import Path


class Numbers:
    """Reads the result files. `test` is None until the test split has been scored."""

    def __init__(self, dev_root: Path, test_root: Path = None):
        self.dev, self.test_root = dev_root / "results", (test_root / "results" if test_root else None)
        self.fig_dev, self.fig_test = dev_root / "figures", (test_root / "figures" if test_root else None)
        self.has_test = bool(self.test_root and (self.test_root / "summary_fn_qwen7b_lexical_test.json").exists())

    def _load(self, name, split):
        base = self.dev if split == "dev" else self.test_root
        p = base / name if base else None
        return json.loads(p.read_text()) if p is not None and p.exists() else None

    def summary(self, stem, split="dev", cached=False, recent=False):
        name = f"summary_{stem}{'_cached' if cached else ''}{'_test' if split == 'test' else ''}{'_recent' if recent else ''}.json"
        return self._load(name, split)

    def stopping(self, stem, split="dev", policy="cars"):
        return self._load(f"stopping_{stem}{'_test' if split == 'test' else ''}_{policy}.json", split)

    def listwise(self, split="dev"):
        return self._load(f"listwise_{split}.json", split)

    def fig(self, name, split="dev"):
        """Path of a chart; test charts carry the suffix _test (charts that show both splits have no suffix)."""
        if split == "test":
            return self.fig_test / f"{name}_test.png"
        return (self.fig_test if self.has_test and (self.fig_test / f"{name}.png").exists() and name.startswith("final_contrasts")
                else self.fig_dev) / f"{name}.png"

    @property
    def splits(self):
        return ("dev", "test") if self.has_test else ("dev",)


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}"


def pm(x, digits=1):
    return f"{x * 100:+.{digits}f}".replace("-", "−")


def ci(d):
    """'+4.9 [+2.1, +7.9]' from dict(diff, lo, hi) of fractions."""
    return f"{pm(d['diff'])} [{pm(d['lo'])}, {pm(d['hi'])}]"


def tok(n):
    return f"{n / 1000:.1f}k".replace(".0k", "k")
