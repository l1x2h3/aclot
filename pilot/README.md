# CAHOT 可行性试点（`target.md` §12 的小实验 + 求解器验证）

2026-11-30。目的：在投入 12 周之前，用真实数据回答 `target.md` 第 10 节的 5 项检查清单。
全部数字可由下面的命令重算；没有任何训练，NLI 模型全程冻结。

## 结论

| 检查清单（target.md §10） | 结论 | 依据 |
| --- | --- | --- |
| 1. 数学求解正确 | 通过 | 240 个随机实例与 Clarabel 交叉验证：无预算时与闭式解一致（间隙 7.6e-14）；带预算时 max\|ΔΓ\|=3.1e-6。12-09 起求解器返回按预算截切后的原始可行方案，停止条件是它的目标值与对偶值之差 ≤ tol·max(1,\|D\|)（证书）：纯扫描的证书 ≤ 2.6e-9，带二阶步（`newton=True`，论文 2 的推论 1）≤ 1.3e-9，精度不变 |
| 2. 组合机制有效 | 有效，但不是新发现 | 多句证据集显著优于单句（见下表），与 WiCE 原论文 chunk-level ≫ sentence-level 的结论相同 |
| 3. OT 全局耦合有价值 | **不成立** | 15 种（单元 × 固定预算）组合 × 56 组 (τ, ε)：dev F1 提升 ≥0.003 的配置数为 **0/56** |
| 4. 鲁棒性（归一化熵 vs 普通熵） | 无差别 | F1 差 ≤0.011 且方向不定 |
| 5. 效率可接受 | 通过 | 35.5 万次 NLI 打分两张 4090 共 84 秒；求解器可忽略 |

主表（WiCE 子声明级，test 958 条，二分类 SUPPORTED vs 其余，F1 与准确率的阈值都在 dev 上调）：

| 候选证据 | 集合大小 | 取 max | CAHOT 无预算 | CAHOT + 预算 1.0 |
| --- | --- | --- | --- | --- |
| 金标在池内 | 单句 | F1 0.728 / Acc 0.710 | 0.734 / 0.646 | – |
| 金标在池内 | ≤2 句 | 0.824 / 0.821 | 0.827 / 0.799 | 0.820 / 0.790 |
| 金标在池内 | ≤3 句 | 0.856 / 0.830 | 0.837 / 0.806 | – |
| 金标在池内 | ≤4 句 | 0.855 / 0.836 | 0.857 / 0.836 | 0.851 / 0.830 |
| BM25 top-8 | 单句 | 0.716 / 0.695 | 0.729 / 0.631 | – |
| BM25 top-8 | ≤2 句 | 0.806 / 0.778 | 0.805 / 0.784 | – |
| BM25 top-8 | ≤3 句 | 0.817 / 0.807 | 0.812 / 0.804 | – |
| BM25 top-8 | ≤4 句 | 0.824 / 0.807 | 0.826 / 0.807 | 0.824 / 0.801 |

WiCE 原论文同一口径的参考值（子声明 F1 / Acc）：现成 T5-3B chunk-level 83.4 / 79.6，微调后 87.3 / 85.0，GPT-4（金标证据）91.1 / 92.0，人 94.4 / 94.4。

几个说明机制的事实（均在 test 上，金标在池内）：

- **证据不是竞争性资源。** 同一父声明的子声明两两成对，1119 对里 836 对（74.7%）共用至少一句金标证据。预算约束的前提在这个数据上不成立。
- **"组合"的收益主要来自上下文。** 把标注的最小金标证据集原样喂给 NLI，supported 子声明里 P_entail ≥ 0.5 的只有 48%（金标 1 句）、43%（2 句）、39%（≥3 句）；而取 ≤4 句子集的 max 后是 87% / 77% / 83%。最优子集有 73% 是金标集的超集。
- **max 的假阳性随集合变大。** not_supported 子声明里 P_entail ≥ 0.5 的比例：单句 4.2% → ≤2 句 9.1% → ≤3 句 12.8% → ≤4 句 14.7%。
- **传输层等于 max。** 无预算时 CAHOT 就是软最小值聚合，与取 max 的 F1 差 +0.002（配对 bootstrap 95% 区间 [−0.005, +0.009])。
- **读取标注的预算也救不回来。** oracle 预算（用金标决定每句能服务几个子声明，等于泄露标签）平均 +0.002～0.004 F1，56 组配置里最好是 +0.014。

## 口径

- 数据：WiCE 子声明划分，dev 949 / test 958（标签：supported 528、partially_supported 165、not_supported 265，test）。
- 评分器：`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`（fp16，零样本）。标签顺序 ent=0 / neu=1 / con=2。
- 候选：BM25 top-8（能完整覆盖最小金标集的 supported 子声明占 79.0%）；"金标在池内"把最小金标集放进池里再补 BM25。对池内所有 ≤4 句的子集打分，共 355,503 次 NLI。
- 代价 C = −log P_entail；参考权重 q 在每个声明的候选上均匀。
- 选参：τ ∈ {0.5…6}（7 个）、ε ∈ {0.02…1.5}（8 个）、预算 ∈ {1, 1.25, 1.5, 2, 3}，都按 dev F1 选，原样用到 test。
- 声明组：同一父声明的子声明（707 个父声明，平均 2.7 个子声明）共享证据。
- 阈值：所有方法共用固定网格 [0.005, 0.995]。不用分位数网格，因为软最小值分数大量饱和在 1，`s ≥ 1.0` 会成为 dev 最优规则，判决就取决于 1e-15 量级的舍入。

## 复现

```bash
PY=/mnt/sda/lixh/venvs/acl_ot/bin/python          # /usr/bin/python3.10 --system-site-packages + sentencepiece cvxpy rank_bm25 nltk
cd "/home/lixh/code/ACL OT/pilot"

python3 download_assets.py all                    # WiCE + NLI 模型 -> /mnt/sda/lixh/ACL_OT/{data,models}，逐文件哈希校验
CUDA_VISIBLE_DEVICES=0 $PY nli_scores.py --shard 0 --nshards 2   # 每张卡约 85 秒（别用 3 号卡）
CUDA_VISIBLE_DEVICES=1 $PY nli_scores.py --shard 1 --nshards 2
$PY nli_scores.py --merge --nshards 2             # -> build/nli_scores.npz/.json
# 转向实验另需训练集的缓存（../pivot/README.md）：
#   CUDA_VISIBLE_DEVICES=0 $PY nli_scores.py --splits train --shard 0 --nshards 2 （分片 1 同理）
#   $PY nli_scores.py --splits train --merge --nshards 2      # -> build/nli_scores.train.npz/.json

CUDA_VISIBLE_DEVICES="" $PY test_solver.py        # 求解器 vs Clarabel（纯扫描 + 二阶步），约 2 分钟 -> build/test_solver.json
CUDA_VISIBLE_DEVICES="" $PY run_pilot.py          # 主实验，40 进程约 9 分钟 -> build/pilot_results.json, pilot_grid.npz
CUDA_VISIBLE_DEVICES="" $PY analyse_grid.py       # 对整个网格穷举比较带预算 vs 无预算 -> build/grid_sweep.json
```

`run_pilot.py --reuse-grid` 复用已存的网格，只重做评估（约 2 分钟）。

## 文件

| 文件 | 内容 |
| --- | --- |
| `download_assets.py` | 下载 WiCE（GitHub raw，git blob sha1 校验）和 NLI 模型（hf-mirror，LFS sha256 校验） |
| `solver.py` | CAHOT 原问题、对偶坐标上升求解器（`solve_cahot`；`newton=True` 时每轮末尾加 `newton_step` 的二阶步）、`price_bound`、§6 无预算闭式解、cvxpy 参考解 |
| `context_control.py` | 第二篇 review 1（12-10）的受控上下文实验：固定每个测试子声明的证据集（有支持 = 标注的最小证据集；不支持 = BM25 第一句），往后面加句子——同一文章 BM25 排下一位的、同文章随机的、其他文章随机的（各 1/2/3 句，随机条件抽 5 次），NLI 设置同缓存（fp16、320 token）。结果在 `build/context_control.json`：有支持的子声明基线 P_ent 0.469，加 1 句检索句 +0.105 [+0.079, +0.135]、3 句 +0.148 [+0.115, +0.184]；同文章随机 +0.010 / +0.051，其他文章 −0.000 / +0.022；池内至多四句的最佳子集 0.781。不支持的子声明基线 0.020，检索句 +0.031，最佳子集 0.126 |
| `test_solver.py` | 随机实例交叉验证（纯扫描与二阶步各一遍：精度、证书、返回方案的可行性、迭代数）、闭式解、定理二上界、§2.1 的 Alice/Bob 例子 |
| `nli_scores.py` | 候选池构造、子集枚举、NLI 打分缓存 |
| `run_pilot.py` | 主实验：取 max / 无预算 / 带预算，Q1 组成分析，配对 bootstrap |
| `analyse_grid.py` | 网格穷举：每个 (τ, ε) 上比较带预算与无预算 |
| `build/` | 可再生产物：NLI 缓存、网格分数、结果 JSON、日志 |

## 已知局限

- 只有一个数据集、一个零样本 NLI 模型、子声明级；声明组只用"同一父声明的子声明"这一种自然的成组方式。
- SciFact、HoVer 没跑。两者都是单条 claim 的数据集，没有天然的声明组，`target.md` 自己也指出这一点。
- ε ≤ 0.05 时分数小到 1e-40 量级：求解器不是 log-domain 实现，网格必须用 float64 存，这个区间的结论不可靠。
- 纯坐标上升收敛有慢尾：随机实例最多 9,375 次迭代；Data2txt 上 173,544 个 (网格点, record) 里 18,127 个撞到 4,000 次上限。12-09 加的二阶步（`solve_cahot(..., newton=True)`：约化对偶的曲率方向走牛顿步、平方向沿梯度的投影按方向导数求根做线搜索，只在对偶值不下降时接受）去掉了尾巴：随机实例中位 2 次、最多 20 次；Data2txt 全部拿到证书（中位 2 次、99 分位 5 次、最多 110 次）。代价是每步多 O(Kn+n³)，并且没有速率证明（收敛性由推论 1 保证）。
- 伪代码第 4 步"检查原始可行性与对偶间隙"有坑：按字面更新（价格可升可降）时，第 2 步的 Γ 在重算 v 之前会违反声明覆盖约束，间隙会变成负数导致提前停止。`solver.py` 的做法是价格扫描后再做一次 v 块更新，再检验。 现在的实现按预算截切方案后再算间隙，所以间隙总是原始可行点与对偶值之差。
- `target.md` 里未核对的引用：TACL 2026 的 QASemConsistency。ACL 2027 的 ARR 截稿日期（第三方页面显示 2027-01-04）未在官网核实。
