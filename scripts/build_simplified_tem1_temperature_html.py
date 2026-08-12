"""Build a concise Chinese HTML summary for the TEM1 temperature dry-lab results."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    OUTPUT_ROOT,
    DATA_ROOT,
    MODEL_ROOT,
    HF_HUB_ROOT,
    FOLDSEEK_BIN,
    PLM_ROOT,
    INTEGRATED_DATA_ROOT,
    SAPROT_MODEL_DIR,
    ESMC600_SNAPSHOT,
    ESMC6B_SNAPSHOT,
    ESMC6B_SAE_SNAPSHOT,
    DPLM_STRUCTURES_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))


import html
from pathlib import Path

import pandas as pd


ROOT = Path(REPO_ROOT)
OUT_DIR = ROOT / "output/conditioned_training/manuscript_methods"
FIG_DIR = OUT_DIR / "figures/TEM1_temperature"
METRICS = FIG_DIR / "TEM1_temperature_selected_top2_metrics.csv"
OUTPUT = OUT_DIR / "TEM1_temperature_methods_results_summary_zh.html"

MODEL_LABELS = {
    "SaProt-650M": "SaProt-650M",
    "ESMC-600M": "ESMC-600M",
}


def fmt(value: object) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.3f}"


def metric_table(frame: pd.DataFrame) -> str:
    rows = frame[
        frame.split.eq("test")
        & frame.subset.isin(["all", "active"])
    ].copy()
    rows["subset_zh"] = rows.subset.map({"all": "全部变体", "active": "仅活性变体"})
    rows = rows.sort_values(["temperature_C", "model", "subset_zh"])
    table_rows = []
    for row in rows.itertuples(index=False):
        model = MODEL_LABELS.get(row.model, row.model)
        table_rows.append(
            "<tr>"
            f"<td>{row.temperature_C:.0f} °C</td>"
            f"<td>{html.escape(model)}</td>"
            f"<td>{int(row.train_size):,}</td>"
            f"<td>{html.escape(row.subset_zh)}</td>"
            f"<td>{fmt(row.spearman)}</td>"
            f"<td>{fmt(row.pearson)}</td>"
            f"<td>{fmt(row.r2)}</td>"
            f"<td>{fmt(row.rmse)}</td>"
            f"<td>{fmt(row.mae)}</td>"
            "</tr>"
        )
    header = (
        "<tr><th>温度</th><th>模型</th><th>训练规模</th><th>子集</th>"
        "<th>Spearman</th><th>Pearson</th><th>R²</th><th>RMSE</th><th>MAE</th></tr>"
    )
    return (
        '<div class="table-wrap"><table><thead>'
        + header
        + "</thead><tbody>"
        + "".join(table_rows)
        + "</tbody></table></div>"
    )


def best_summary(data: pd.DataFrame) -> str:
    test = data[data.split.eq("test")].copy()
    summaries = []
    for target in ("log10Vmax_median", "log10Km_median", "log10Cata"):
        block = test[test.target.eq(target)]
        all_rows = block[block.subset.eq("all")].sort_values("spearman", ascending=False)
        active_rows = block[block.subset.eq("active")].sort_values("spearman", ascending=False)
        a = all_rows.iloc[0]
        act = active_rows.iloc[0]
        summaries.append(
            "<li><strong>"
            + html.escape(target)
            + "</strong>：测试集全部变体最高 Spearman "
            + fmt(a.spearman)
            + f"（{a.temperature_C:.0f} °C，{MODEL_LABELS.get(a.model, a.model)}，{int(a.train_size):,} 训练）；"
            + "仅活性变体最高 Spearman "
            + fmt(act.spearman)
            + f"（{act.temperature_C:.0f} °C，{MODEL_LABELS.get(act.model, act.model)}，{int(act.train_size):,} 训练）。</li>"
        )
    return "<ul>" + "".join(summaries) + "</ul>"


def figure_html() -> str:
    figures = [
        ("test association metrics heatmap", "TEM1_temperature_test_association_metrics_heatmap.png"),
        ("test error metrics heatmap", "TEM1_temperature_test_error_metrics_heatmap.png"),
        ("test observed vs predicted: log10Km_median", "TEM1_temperature_log10Km_median_test_observed_vs_predicted.png"),
        ("test observed vs predicted: log10Vmax_median", "TEM1_temperature_log10Vmax_median_test_observed_vs_predicted.png"),
        ("test observed vs predicted: log10Cata", "TEM1_temperature_log10Cata_test_observed_vs_predicted.png"),
    ]
    return "".join(
        f'<figure><img src="figures/TEM1_temperature/{name}" alt="{html.escape(label)}">'
        f"<figcaption>{html.escape(label)}</figcaption></figure>"
        for label, name in figures
    )


def main() -> None:
    data = pd.read_csv(METRICS)
    css = """
    body{font-family:Arial,'Noto Sans CJK SC',sans-serif;max-width:1180px;margin:0 auto;padding:26px 30px 70px;color:#202124;line-height:1.7;background:#fff}
    h1{font-size:27px;margin:0 0 6px}h2{font-size:20px;border-left:5px solid #0072B2;padding-left:10px;margin-top:38px}h3{font-size:15px;margin-top:22px;color:#333}
    .meta{color:#5f6368;font-size:13px}.notice{background:#fffaf0;border:1px solid #E69F00;padding:10px 14px;font-size:13px;margin:14px 0}.table-wrap{overflow-x:auto;margin:10px 0}
    table{border-collapse:collapse;width:100%;font-size:11px;background:#fff}th,td{border-bottom:1px solid #dadce0;padding:6px 8px;text-align:left;white-space:nowrap}th{background:#f1f3f4}
    figure{margin:20px 0}img{max-width:100%;height:auto;border:1px solid #dadce0;background:#fff}figcaption{font-size:11px;color:#5f6368;margin-top:4px}
    a{color:#00639A}code{font-size:12px;background:#f6f8fa;padding:1px 4px}.card{background:#f8fafc;border:1px solid #e5e8ec;padding:12px 16px;margin:12px 0}
    @media(max-width:760px){body{padding:16px 12px}.table-wrap{font-size:10px}}
    """
    content = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TEM1 温度依赖催化参数预测：方法与结果摘要</title><style>{css}</style></head><body>
<h1>TEM1 温度依赖催化参数预测：方法与结果摘要</h1>
<p class="meta">本页仅保留最终使用的方法和结果；完整细节见 <a href="methods.md">methods.md</a> 与 <a href="TEM1_temperature_drylab_methods_bilingual.md">TEM1_temperature_drylab_methods_bilingual.md</a>。</p>
<div class="notice">本页为文章写作摘要，不重新解释为独立预测性能声明。散点图仍应结合样本量、Spearman、RMSE 和 MAE 阅读。</div>
<h2>方法摘要</h2>
<div class="card">
<p><strong>数据与任务：</strong>以 TEM1 野生型序列和 AlphaFold 3 预测结构为共同参照，保留 20 种标准氨基酸替换，剔除提前终止、注释冲突或与野生型不一致的记录。分别预测 20、25、30、35、40、42 °C 下的 <code>log10Vmax_median</code>、<code>log10Km_median</code> 和 <code>log10Cata</code>。</p>
<p><strong>数据划分：</strong>每个任务使用固定且互斥的训练/验证/测试集，规模为 8,000 / 4,861 / 4,861，训练集中活性与失活变体约为 80:20。20–35 °C 任务扩展到 16,000 条训练变体；40 和 42 °C 因满足固定留出集与失活比例约束的额外样本不足，最终保留 8,000 条训练规模。</p>
<p><strong>模型：</strong>最终任务组合使用 <code>SaProt-650M</code> 与 <code>ESMC-600M</code>。SaProt 使用 AA+3Di 联合输入，ESMC 使用重建后的完整氨基酸序列；两个模型的预训练参数均冻结，最后层非特殊残基隐状态经平均池化后输入岭回归。</p>
<p><strong>评估：</strong>在固定验证集和测试集上计算 Spearman、Pearson、R²、RMSE 和 MAE，并同时报告全部变体与仅活性变体子集；测试集只用于最终泛化报告。</p>
<p><strong>筛选：</strong>先进行 286 位点 × 19 个替换的全单点饱和扫描，再按高 Vmax、低 Km 等目标组合多点变体，由最终双模型对完整序列重新评分并施加方向一致性、适用域与突变阶数可靠性过滤。</p>
</div>
<h2>结果摘要</h2>
{best_summary(data)}
<h3>log10Vmax_median</h3>
{metric_table(data[data.target.eq("log10Vmax_median")])}
<h3>log10Km_median</h3>
{metric_table(data[data.target.eq("log10Km_median")])}
<h3>log10Cata</h3>
{metric_table(data[data.target.eq("log10Cata")])}
<h2>图</h2>
{figure_html()}
<h2>完整结果与数据</h2>
<p>以下路径可在本机直接打开：</p>
<ul>
<li>测试集与验证集全部指标 CSV：<code>figures/TEM1_temperature/TEM1_temperature_selected_top2_metrics.csv</code></li>
<li>逐变体预测：<code>figures/TEM1_temperature/TEM1_temperature_selected_top2_predictions.csv.gz</code></li>
<li>图形索引：<code>figures/TEM1_temperature/TEM1_temperature_publication_figure_index.csv</code></li>
<li>完整中英方法：<code>TEM1_temperature_drylab_methods_bilingual.md</code></li>
</ul>
</body></html>"""
    OUTPUT.write_text(content, encoding="utf-8")
    print(str(OUTPUT))


if __name__ == "__main__":
    main()
