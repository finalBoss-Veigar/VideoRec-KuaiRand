# 从公开结果复算 VideoRec 的模型选择

可以先用几分钟回答一个接手问题：只看验证期的点赞 LogLoss，会选出哪个模型？选好以后再读它和 LR 的测试成绩。下面的核对只用仓库自带的文件与 Python 标准库。2026-12-01 已在 Windows 的公开仓库检出目录执行。

先看[预先保存的选择记录](evidence/stage_20261117_resume/selection.json)和[十种设置的分割指标表](evidence/stage_20261117_resume/all_metrics.csv)。从项目根目录打开 Python，执行下面的整段代码。它先检查十种设置的验证集数字，再从 [1,000 次用户级配对重采样](evidence/uncertainty_20261119/bootstrap_draws.csv)恢复区间两端，并与[保存的分析结果](evidence/uncertainty_20261119/summary.json)核对。

```python
import csv, json
from math import isclose
from pathlib import Path
from statistics import quantiles

evidence = Path("docs/evidence")
stage = evidence / "stage_20261117_resume"
boot = evidence / "uncertainty_20261119"
def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

table = [r for r in rows(stage / "all_metrics.csv") if r["target"] == "is_like"]
valid = {r["experiment"]: float(r["logloss"]) for r in table if r["split"] == "valid"}
selected = min(valid, key=valid.get)
selection = json.loads((stage / "selection.json").read_bytes())
assert len(valid) == 10 and selected == selection["selected_model"]
assert all(isclose(valid[k], v, abs_tol=1e-12) for k, v in selection["mean_validation_logloss"].items())
test = {r["experiment"]: r for r in table if r["split"] == "test"}
draws = rows(boot / "bootstrap_draws.csv")
summary = json.loads((boot / "summary.json").read_bytes())
assert summary["selected_model"] == selected and len(draws) == summary["valid_resamples"] == 1000
print(f"selected={selected}, validation LogLoss={valid[selected]:.6f}")
for key, column in (("auc", "auc"), ("logloss", "logloss"), ("ap", "AP")):
    baseline, candidate = (float(test[m][column]) for m in ("lr", selected))
    delta = candidate - baseline
    cuts = quantiles([float(r[key + "_difference"]) for r in draws], n=40, method="inclusive")
    lo, hi = cuts[0], cuts[-1]
    expected = summary["metrics"][key]
    for x, y in zip((baseline, candidate, delta, lo, hi),
                    (expected["baseline"], expected["candidate"], expected["difference"], *expected["ci95"])):
        assert isclose(x, y, abs_tol=1e-10), (key, x, y)
    print(f"{key:7} {baseline:.6f} -> {candidate:.6f}  delta={delta:+.6f}  95% [{lo:.6f}, {hi:.6f}]")
```

| 测试期点赞指标 | LR | 选中的小容量 Shared-Bottom | 候选减 LR 的 95% 区间 |
|---|---:|---:|---:|
| AUC | 0.620100 | 0.664556 | [0.005575, 0.079841] |
| LogLoss | 0.088893 | 0.088558 | [−0.002246, 0.001531] |
| AP | 0.068544 | 0.065612 | [−0.024055, 0.013243] |

验证集最低点赞 LogLoss 为 0.079908，对应 `shared_small`。固定测试期有 6,765 次曝光、124 个点赞。AUC 衡量正例在负例前面的能力，AP 更关注排在前列的正例，LogLoss 还会惩罚过于自信的错误概率。在这批曝光上可以说 AUC 上升，另外两项的区间都跨过零。这里重读的是 3 个训练种子的聚合值，区间以固定模型预测为条件，线上点赞变化仍需独立实验。

如要从数据开始亲自复现，回到[首页的 LR 训练命令](../README.md)，然后对照[特征与时间划分](../rec_lab/data.py)和[用户级重采样实现](../rec_lab/uncertainty.py)阅读。
