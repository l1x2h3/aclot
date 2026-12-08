# 第三轮：把粒度降到 token（2026-12-01；12-02 修正标签后全部重跑，同日补理论并改主模型；12-03 评估传输 token 损失，负结果）

用户让我自己选方向并试。前两轮（`../pilot/`、`../pivot/`）排除了传输层、聚合层、校准层和候选池结构，剩下两条有数据支撑的线索：训练信号，以及残余错误的分布。微调后剩下的 171 个错误里近一半是 partially_supported 子声明被判成“支持”。所以这一轮选**声明粒度**：不再只判断“整条声明是否被支持”，而是预测每个 token 是否被证据支持，再聚合。

WiCE 的标注协议本来就是这样定义的（Kamoi 等，2023，附录 B）：没有 token 被高亮就是 SUPPORTED，全部被高亮就是 NOT-SUPPORTED，否则是 PARTIALLY-SUPPORTED。作者提供了 token 级标注（train / dev / test 各 374 / 124 / 105 条 partially_supported 子声明），但在论文里写明没有在这个任务上做实验。

## 12-02 更正：token 标签对齐错误

写论文做最后核对时，Table 1 的高亮统计（我算的 4.4 个/条、33%）和直接数原始标注文件得到的（3.7 个/条、28%，dev 的 25.1% 与原论文的 25.2% 一致）对不上，追查发现 `data.py` 的 `load_annotations()` 里，把 WiCE 高亮映射到我方分词的重叠判断写错了（`b >= e` 应为 `b <= s`）。后果是：一条子声明里只要有高亮词，它后面（除刚好对齐的那个词以外）的 token 都被标成不支持。

- **受影响范围**：分词完全一致、直接抄标签的 498 条不受影响；分词不同、按字符对齐的 105 条（train 64 / dev 20 / test 21）标签错误。token 头的训练标签和**所有 token 级评测的真值**（token 头、删除法、LLM、词汇基线）都受影响。声明级标签不受影响，所以 `../pilot/`、`../pivot/` 和 `claim-*` 模型的结果不变。
- **修复**：改正判断，并加了字符级断言——映射后的高亮字符集合必须与原始标注完全相同（唯一例外是一个只含不间断空格的高亮 token）。603 条全部通过。
- **重跑**：带 token 头的全部模型（含 large、消融）、3 个删除法基线、LLM 基线、评估和汇总。旧结果归档在 `build/_stale_alignbug/`（277 个文件）、`llm/_stale_3waybug/`；旧的权重目录（21 GB）已按用户指示删除。
- **教训**：当时只统计了“分词一致 / 对齐成功”的条数，没有抽查对齐后的标签。标签类数据管线要从原始文件独立数一遍，不能只用自己的管线自证。

## 12-02 理论部分与主模型的调整

用户要求投 ACL，并重点打磨方法的理论推导和证明。做法是先把方法写成一个隐变量模型的似然，推出几条可以检验的性质，再用实验对照。

**理论（论文 §4，证明在附录 A；公式由 `../paper/scripts/theory.py` 数值核对，不过则构建失败）**

1. token 支持度 $S_i$ 是隐变量，WiCE 三种粒度的标签都是 $(S_1,\dots,S_n)$ 的函数。在给定证据和子声明的条件下独立时，token 标注的似然是 $\prod_i p_i^{S_i}(1-p_i)^{1-S_i}$，所以 token 损失就是逐 token 的负对数似然。
2. **命题 1（界）**：不管 token 之间怎么相关，$\max(0,\sum_i p_i-n+1)\le\Pr(\text{全部被支持})\le\min_i p_i$，两端都可取到；乘积在两者之间，独立时取乘积。所以在最小值上做交叉熵，永远不会低估错标的代价。
3. **命题 2（最小值）**：单调、可结合、$a\oplus1=a$ 的聚合规则（加上交换律就是三角范数，Klement 等 2000）里，最小值是唯一满足 $a\oplus a=a$ 的。只有用最小值时，“子声明过阈值”才等价于“没有 token 被拒绝”，且声明级的判定与 token 怎么分组成子声明无关。
4. **命题 3（子声明级标签不能定位）**：对最小值和乘积，“不完全被支持”这个标签的损失只要有一个 token 支持度为 0 就取到最小，与是哪个 token 无关；对 soft-min（$\tau>0$）只有全部 token 支持度为 0 才取到最小。独立假设下 NOT-SUPPORTED 的似然 $\prod_i(1-p_i)$ 就是“全部 token 高亮”的 token 损失。soft-min 与最小值相差不超过 $\tau\log n$，但 $k$ 个 token 为 0、其余不小于 $b$ 时它不小于 $\tau\log\frac{n}{k+(n-k)e^{-b/\tau}}$；$\tau=0.1$ 时，一条平均长度 13.1 个 token 的标注子声明里只有 1 个 token 被标出来，损失仍有 0.29，把 3.7 个高亮 token 都标出来仍有 0.15；梯度按 $e^{-p_i/\tau}$ 分摊到所有 token。
5. **命题 4（删除法）**：对合取型评分器 $g(\min_i p_i)$，留一删除只有支持度最低的那个 token 得分非零；$n$ 个 token 里有 $h$ 个高亮时，这种得分的 AP 至多是 $1/h+(1-1/h)\,h/n$（test 上平均 57%）。

**照着理论做的实验（3 个种子，BM25 证据，test，第 1→5 轮）**

| 合并模型上的子声明级损失 | 子声明 F1 / Acc | token AP 第 1 轮 → 第 5 轮 | NOT 子声明里被标出的实词占比，第 1 → 第 5 轮 | 第 5 轮：支持子声明 / 标注子声明未高亮 token 被标出的占比 |
| --- | --- | --- | --- | --- |
| 无 | 86.0 / 84.2 | 81.4 → 84.3 | 18 → 48 | 3.8 / 5.9 |
| 乘积 | 85.9 / 83.9 | 75.9 → 81.4 | 27 → 58 | 4.6 / 7.9 |
| 硬最小值 | 86.1 / 84.0 | 82.0 → 80.9 | 53 → 64 | 5.8 / 8.5 |
| soft-min，τ = 0.01 | 86.0 / 83.9 | 82.6 → 80.5 | 54 → 66 | 6.1 / 9.2 |
| soft-min，τ = 0.1 | 86.2 / 84.5 | 83.3 → 76.6 | 61 → 72 | 7.2 / 15.2 |

- 子声明级验证与用哪种损失无关（F1 相差 0.3 以内）。
- token 定位与理论预测的次序一致：要求标出的 token 越多（无 < 乘积 < 硬最小 ≈ τ=0.01 < τ=0.1），支持 token 上被误标的越多，AP 越低。硬最小与 τ=0.01 几乎重合（τ→0 的极限），乘积起步慢（负例上的梯度带着其余 token 的支持度）。
- 理论只说到“目标函数要求什么”，没说伤害从哪来：带任何一种子声明级损失，NOT 子声明（token 无标注）里被标出的实词占比都随训练上升，并通过共享编码器溢出到别的子声明。所以**主模型改为只用 token 标签训练的合并模型**（token 头 + 三分类头）。

**因此改掉的两条旧结论**

1. “换大编码器提升验证、不提升定位”是错的。去掉子声明级损失后，large 合并模型 token AP 86.5（base 84.5）；带损失时才是 79.6。
2. 子声明级损失不是“完全没用”，而是一个取舍：large 模型上它让子声明 F1 87.0 → 87.7、token AP 86.5 → 79.6；base 上验证不变、AP −1.2。论文用不带损失的版本，并把这个取舍写明。

另一个新观察：token 头单独训练（不给 NOT 子声明的 token 标签）时定位从第 1 轮 84.6 掉到第 5 轮 78.4；同一编码器上的三分类损失让它从 81.4 升到 84.3。所以用合并模型而不是单独的 token 头。

## 结论（12-02 最终版，test，3 个种子均值，BM25 证据）

1. **partially_supported 子声明必须进训练信号。** 训练不含它们时模型放过了太多：加进去之后子声明二分类 F1 +2.3 [+1.0, +3.8]，准确率 +3.4。
2. **token 级支持对声明级判断有小收益。** 18 组“种子对种子”比较（token 头对三分类头）里 token 头的 F1 有 14 组更高，只有 2 组显著，最大 1.6。base 合并模型内部 token 头对三分类头 6 组全高；large 上只有 3/6。整句声明准确率 0.831 → 0.853（base），0.840 → 0.845（large）。
3. **token 定位是主要收益。** 实词 AP：base 合并模型 0.845，large 合并模型 0.865；最强的删除法归因 0.703（单次删除 0.632）；Qwen3-8B 零样本 0.503，低于词汇基线 0.524；12-06 加的 4-shot 是 0.742（见“12-06”一节），高于删除法归因，仍比 token 头低 10 点。下面的两张表还是 12-02 的版本，少样本的行以 `build/readme_tables.md` 为准。
4. **子声明级损失降低定位。** 见上。四种（乘积、硬最小、soft-min τ=0.01/0.1）都降低，越要求“多标”降得越多。
5. **换大编码器对验证和定位都有帮助**，验证上的优势不大（F1 87.0 对 86.9，三分类头）。
6. **NOT 子声明的 token 标签是一组取舍**（token 头单独）：全标为不支持 86.5 / 85.1、AP 71.0；不标 85.6 / 83.8、AP 84.2。
7. **没用的**：相邻 token 平滑（AP −2 到 −5）、原始声明级损失（AP 0.833 → 0.693）、token 损失权重取 3（无变化）、规则生成的反事实增强（噪声太大，没有训练）。

## 结果

全部在 WiCE test 上，轮次和阈值按 dev 选。下面三张表由 `../paper/scripts/make_tables.py` 生成（`build/readme_tables.md`），与论文同源。注意 token 头各行的“3-w”列是用 token 分数加两个阈值得到的三分类 macro-F1，不是三分类头的结果。

#### Subclaim level (test; F1 / Acc for SUPPORTED vs. rest; claim level: min over the subclaims)

| model | seeds | BM25: F1 | Acc | 3-w | claim F1 | claim Acc | Oracle: F1 | Acc | 3-w | claim F1 | claim Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claim-level binary head, without partially supported in training | 1 | 84.1 | 81.0 | 63.8 | 69.8 | 80.7 | 87.2 | 84.8 | 66.9 | 75.0 | 82.7 |
| claim-level binary head, with partially supported | 2 | 85.9 | 83.7 | 62.8 | 75.1 | 83.2 | 88.0 | 85.8 | 66.3 | 78.3 | 84.5 |
| claim-level 3-way head | 3 | 85.7 | 83.4 | 68.6 | 73.3 | 83.1 | 88.4 | 86.7 | 71.4 | 75.9 | 84.7 |
| LARGE claim-level 3-way head | 3 | 86.9 | 85.4 | 72.9 | 74.7 | 84.0 | 89.7 | 88.2 | 76.0 | 76.9 | 85.8 |
| token head, NOT tokens flagged | 3 | 86.5 | 85.1 | 66.0 | 71.2 | 85.8 | 88.7 | 87.3 | 68.9 | 79.0 | 87.2 |
| token head, NOT tokens flagged, seed 0 | 1 | 86.8 | 85.4 | 65.4 | 69.9 | 85.8 | 89.2 | 87.7 | 68.3 | 78.1 | 88.5 |
| token head, NOT tokens flagged, token-loss weight 3 | 1 | 86.0 | 84.0 | 66.5 | 73.7 | 85.8 | 88.2 | 86.2 | 70.1 | 77.8 | 84.4 |
| token head, NOT tokens unflagged | 3 | 85.6 | 83.8 | 64.0 | 76.1 | 84.9 | 87.6 | 86.1 | 66.9 | 78.3 | 85.9 |
| token head, NOT tokens unflagged, seed 0 | 1 | 85.5 | 83.4 | 63.3 | 75.6 | 84.4 | 87.5 | 85.4 | 66.0 | 78.1 | 84.6 |
| token head, NOT tokens unflagged, token-loss weight 3 | 1 | 85.7 | 83.4 | 64.3 | 75.1 | 85.5 | 88.2 | 86.5 | 65.1 | 78.0 | 85.5 |
| LARGE token head, NOT tokens unflagged | 3 | 87.3 | 86.2 | 67.9 | 74.3 | 84.1 | 89.6 | 88.6 | 70.7 | 77.1 | 86.5 |
| joint, 3-way head | 3 | 85.2 | 82.6 | 69.7 | 73.6 | 81.9 | 87.5 | 85.1 | 72.3 | 76.9 | 83.3 |
| joint, token head | 3 | 86.0 | 84.2 | 69.7 | 73.4 | 85.3 | 88.2 | 86.4 | 72.3 | 80.0 | 87.7 |
| joint + subclaim loss (soft-minimum, tau = 0.1), 3-way head | 3 | 85.4 | 83.0 | 69.1 | 71.6 | 83.2 | 87.9 | 85.6 | 71.1 | 76.6 | 86.2 |
| joint + subclaim loss (soft-minimum, tau = 0.1), token head | 3 | 86.2 | 84.5 | 65.3 | 71.4 | 85.4 | 88.2 | 86.5 | 69.5 | 78.1 | 86.2 |
| joint + subclaim loss (soft-minimum, tau = 0.01), token head | 3 | 86.0 | 83.9 | 65.5 | 70.9 | 85.2 | 88.3 | 86.6 | 68.2 | 79.0 | 85.8 |
| joint + subclaim loss (hard minimum), token head | 3 | 86.1 | 84.0 | 64.7 | 72.7 | 84.9 | 88.4 | 86.6 | 67.7 | 78.8 | 85.9 |
| joint + subclaim loss (product), token head | 3 | 85.9 | 83.9 | 61.4 | 74.6 | 84.5 | 88.2 | 86.3 | 64.3 | 78.3 | 86.0 |
| joint + subclaim loss + original-claim loss, token head | 2 | 86.1 | 84.2 | 66.7 | 74.1 | 84.6 | 88.6 | 86.8 | 69.4 | 77.3 | 85.5 |
| token head + original-claim loss | 2 | 85.5 | 83.3 | 65.6 | 73.5 | 85.1 | 88.1 | 86.3 | 69.3 | 77.1 | 85.6 |
| LARGE joint, 3-way head | 3 | 87.0 | 85.8 | 73.5 | 74.3 | 84.8 | 90.1 | 88.8 | 72.2 | 78.8 | 86.9 |
| LARGE joint, token head | 3 | 87.0 | 85.8 | 73.5 | 74.6 | 84.5 | 89.8 | 88.6 | 72.2 | 78.3 | 86.7 |
| LARGE joint + subclaim loss (soft-minimum, tau = 0.1), token head | 3 | 87.7 | 86.7 | 69.9 | 75.9 | 85.2 | 89.9 | 88.9 | 73.0 | 80.3 | 87.5 |
| Qwen3-8B, zero-shot | 1 | 79.6 | 75.9 | 53.0 | 56.9 | 71.8 | 81.4 | 76.2 | 54.9 | 61.5 | 75.1 |

#### Token level: non-supported token detection (test; AP over all tokens / content tokens; epoch chosen on dev AP)

| method | BM25: all | content | Oracle: all | content |
| --- | --- | --- | --- | --- |
| lexical overlap | 39.7 | 52.4 | 39.7 | 52.5 |
| deletion, zero-shot NLI, single | 44.7 | 54.4 | 45.0 | 54.8 |
| deletion, FT binary head, single | 52.1 | 63.2 | 52.9 | 64.4 |
| deletion, FT binary head, greedy | 57.9 | 70.3 | 57.6 | 70.0 |
| deletion, FT 3-way head, single | 50.3 | 60.6 | 50.3 | 61.2 |
| deletion, FT 3-way head, greedy | 53.1 | 67.0 | 52.5 | 66.4 |
| Qwen3-8B, highlight spans | 41.2 | 46.4 | 41.1 | 46.7 |
| Qwen3-8B, per-token yes/no | 41.3 | 50.3 | 42.3 | 52.0 |
| token head, NOT tokens all flagged (3 seeds) | 61.7 | 71.0 | 62.8 | 71.9 |
| token head, NOT tokens unflagged (3 seeds) | 78.3 | 84.2 | 79.4 | 85.2 |
| LARGE token head, NOT tokens unflagged (3 seeds) | 76.9 | 83.7 | 77.7 | 83.7 |
| joint, token head (3 seeds) | 79.7 | 84.5 | 80.5 | 85.4 |
| LARGE joint, token head (3 seeds) | 81.7 | 86.5 | 82.5 | 87.1 |
| joint + subclaim loss (soft-minimum, tau = 0.1), token head (3 seeds) | 76.5 | 83.3 | 78.1 | 84.7 |
| joint + subclaim loss (soft-minimum, tau = 0.01), token head (3 seeds) | 76.1 | 82.7 | 77.6 | 83.8 |
| joint + subclaim loss (hard minimum), token head (3 seeds) | 75.5 | 82.1 | 77.0 | 83.1 |
| joint + subclaim loss (product), token head (3 seeds) | 75.9 | 81.4 | 75.7 | 81.1 |
| LARGE joint + subclaim loss (soft-minimum, tau = 0.1), token head (3 seeds) | 70.8 | 79.6 | 74.7 | 82.4 |
| joint + subclaim loss + original-claim loss, token head (2 seeds) | 59.9 | 69.3 | 65.2 | 72.7 |
| token head + original-claim loss (2 seeds) | 60.3 | 69.6 | 63.7 | 72.0 |
| token head, NOT tokens all flagged, seed 0 (1 seeds) | 61.1 | 70.6 | 61.0 | 70.3 |
| token head, NOT tokens all flagged, token-loss weight 3 (1 seeds) | 61.1 | 70.5 | 64.0 | 73.0 |
| token head, NOT tokens unflagged, seed 0 (1 seeds) | 81.6 | 86.5 | 83.3 | 87.7 |
| token head, NOT tokens unflagged, token-loss weight 3 (1 seeds) | 82.1 | 86.7 | 83.4 | 87.6 |

#### Paired bootstrap on the test subclaims (2,000 resamples; per matched seed: dF1 [95% CI])

| comparison | BM25 evidence | Oracle evidence |
| --- | --- | --- |
| 3-way head  -  claim-level without partially supported | +2.3 [+1.0, +3.8] | +0.6 [-0.9, +2.2] |
| 3-way head  -  binary + partially | +0.2 [-1.1, +1.6]; -0.2 [-1.5, +0.9] | -0.4 [-1.7, +0.9]; +0.3 [-1.0, +1.4] |
| token head  -  3-way head | +0.4 [-0.9, +1.8]; +0.2 [-1.3, +1.8]; +1.6 [-0.0, +3.3] | +1.3 [+0.3, +2.6]; +0.0 [-1.5, +1.5]; -0.6 [-2.0, +0.7] |
| token head, NOT tokens unflagged  -  3-way head | -0.9 [-2.3, +0.5]; -0.0 [-1.5, +1.6]; +0.5 [-1.0, +2.2] | -0.3 [-1.7, +1.1]; -1.2 [-3.1, +0.7]; -1.1 [-2.5, +0.3] |
| joint token head  -  joint 3-way head | +0.7 [-0.4, +1.7]; +1.4 [-0.2, +3.2]; +0.3 [-0.9, +1.5] | +0.1 [-1.1, +1.3]; +1.5 [+0.2, +2.8]; +0.4 [-0.8, +1.6] |
| joint token head  -  joint token head + subclaim loss | +0.2 [-0.8, +1.2]; -0.6 [-2.0, +0.7]; -0.4 [-1.4, +0.5] | +0.5 [-0.8, +1.8]; -0.8 [-1.9, +0.3]; +0.2 [-0.8, +1.2] |
| LARGE joint token head  -  LARGE 3-way head | -0.1 [-1.5, +1.5]; +0.7 [-0.5, +2.0]; -0.4 [-1.9, +1.1] | -1.1 [-2.7, +0.5]; +0.4 [-0.8, +1.5]; +1.0 [-0.6, +2.6] |
| LARGE joint 3-way head  -  LARGE claim-level 3-way head | +0.5 [-0.8, +1.8]; +0.1 [-1.0, +1.1]; -0.2 [-1.4, +1.0] | -0.6 [-2.1, +0.8]; +0.3 [-0.8, +1.4]; +1.6 [+0.4, +2.8] |
| LARGE joint token head  -  base joint token head | +0.3 [-1.6, +2.2]; +1.4 [-0.7, +3.4]; +1.4 [-0.5, +3.4] | +0.8 [-1.0, +2.5]; +1.5 [-0.3, +3.3]; +2.5 [+0.5, +4.4] |
| LARGE joint token head  -  LARGE joint token head + subclaim loss | -0.4 [-1.9, +0.9]; +0.2 [-1.1, +1.5]; -1.8 [-3.0, -0.6] | -0.4 [-1.8, +0.9]; -0.5 [-1.6, +0.6]; +0.7 [-0.4, +1.7] |

逐轮数字（token AP、各组被标出的实词占比）和删除法的逐条诊断由 `diagnostics.py` 算出，写在 `build/dynamics.json`，论文附录 G 列全。

## 方法

- 输入：`[CLS] 证据 [SEP] 子声明 [SEP]`。训练证据：supported 和 partially 用金标在池内的 8 句，not_supported 用 BM25 top-8。评估两种：BM25 top-8（R）和金标在池内（O）。
- 声明级头：[CLS] 上接分类头，二分类或三分类。
- token 头：每个子词出一个 logit，同一 token 的子词取平均，表示“不被支持”；只用 token 标签训练（BCE），按批内带标签的子声明取平均。推理时子声明分数取“支持度最低的 3 个 token 的均值”（平滑的最小值：单个 token 最多让分数变 1/3）。
- 合并模型（论文主模型）：同一编码器上的 token 头 + 三分类头，token 头不用 NOT 子声明的 token 标签。
- 子声明级损失 `--lambda-min 1`（分析用，不在主模型里）：token 支持度经聚合（`--sub-agg softmin|hard|product`，soft-min 的温度 `--tau`）后接一个声明级 BCE，权重 `--lambda-min`。
- token 标签：supported 全 0；partially 用标注（374 条有，另 98 条一致性低被原作者过滤）；not_supported 全 1（“全标”，`--n-tokens all`）或不给 token 头（`--n-tokens none`）。
- 训练：bf16，AdamW，学习率 8e-6，批大小 8，5 轮；每个 6–7 分钟（base 合并），large 合并约 20 分钟。
- 删除法归因：非支持度 = s(去掉 token t 的声明) − s(声明)，s 是声明级模型的支持分数；贪心版每次删掉使支持度上升最多的 token，直到不再上升，删除顺序即排名。
- 传输 token 损失（`--token-loss ot|bce+ot`，附录 B，不在主模型里）：预测的非支持质量 q_i = σ(z_i) 与高亮 h_i 作为两个测度，各带一个拒绝桶（价格 `--ot-tau 0.5`）；质量按 token 间代价 `--ot-cost 01|pos|emb`（1、|i−j|/T、1−cos 编码器状态）搬到高亮上，或按 τ 丢弃。损失 = 这个传输问题（每条子声明一个线性规划，HiGHS）的最优代价 / token 数，梯度取对偶势。0/1 代价下就是 τ‖q−h‖₁（逐 token 的 L1），不需要求解。`--ot-balanced` 是图里的归一化形式（0/1 代价），没有高亮的子声明退回 BCE。函数是 `train.py` 的 `transport_losses`。
- LLM 基线：Qwen3-8B，非思考模式，贪心解码，不做任何训练；声明级读首 token 的 A/B/C 概率；token 级两种提示（列出不被支持的片段；逐个实词问 yes/no）。

## 论文

- 稿子：`../paper/main.pdf`（19 页 A4，review 模式）。正文正好 8 页（Conclusion 结束在第 8 页），Limitations 整个在第 9 页，参考文献 9–11 页，附录 A–K 在 11–19 页（A 证明、B 传输损失、C 超参、D 逐种子、E 配对检验、F 聚合器、G 其他损失、H 逐轮折线图、I 提示词、J 证据粒度、K case study）。目标：ACL 2027（ARR 2027 年 1 月轮）。
- 结构：§4 把方法写成隐变量模型（4.1 目标函数的推导，4.2 聚合：命题 1、2，4.3 子声明级损失能教什么：命题 3，4.4 模型）；删除法的命题 4 在附录 A.7；全部证明在附录 A。
- 图 1（总览）和图 3（传输形式）从 12-04 起是按用户幻灯片的布局重画的 TikZ 矢量图：`../paper/figures/fig_overview.tex`、`../paper/figures/fig_ot.tex`。原因：用户自己画的 PowerPoint 导出图（`../paper/figures/WiCE_Method_and_OT_Reference_Figures_Editable.pdf`，还在目录里，没删）排进 16 cm 后字号只有 3.8–4.7 pt（幻灯片字号 × 0.474，要 ≥ 7 pt 得在幻灯片上写 ≥ 15 pt），还有 “highligh” 拼写和示意数字；12-03 汇报里列了这些问题，用户说“按你说的改吧”。重画后最小 7 pt。图 1 的数字是真实的（base 合并模型种子 0、dev 选的轮次：In 0.14、1993 0.04、Missoni 1.00，s(x) = (0.04+0.14+0.97)/3 = 0.38 < θ = 0.79，三分类头 → 部分支持），由 `make_tables.py` 的 `figure_overview()` 写成宏（`FigTokRow`、`FigSubLeast`、`FigSubScore`、`FigTheta`、`FigThreeWay`），不是手写的。图 3 的文字跟着论文改了：写成 “highlights”，加了 0/1 代价下的闭式解和“看不到预测的总量”，去掉了 “not part of the current paper”。用户原 PDF 的第 1 页（详细总览）一直没有放进论文。
- 图里的字排进论文后的大小 = 幻灯片字号 × 0.474（16 cm / 960 pt）：正文标签 14–15 pt → 6.6–7.3 pt，例子句子 12 pt → 5.7 pt，图例 10 pt → 4.7 pt，token 行 8–9 pt → 3.8–4.4 pt。要让印出来的字号 ≥ 7 pt，幻灯片上至少 15 pt。
- 表格：论文主模型（不带子声明级损失的合并模型）所在行有灰底，每列最优值加粗；表 6 灰底是论文用的目标（无子声明级损失）。
- 附录 I 的提示词画成圆角卡片，每张卡片下面附模型对引言例子的实际回答；附录 K 是 8 个带底色的 case study（按规则选取，每条附证据句和统计；12-03 起合成一张跨栏图，左右各四条）；附录 B 是传输形式的 token 损失（表 7 + 逐轮图 `../paper/figures/transport.pdf`，负结果）；附录 H 把逐轮数据画成图（`../paper/figures/dynamics.pdf`），不再是表。图都由 `make_tables.py` 生成（Liberation Serif，两行标题）。
- 12-03 排版精修：段落标题改成行内粗体（`\para`，标题不再被拉开或在词中断行）；Section 引用统一成 §； widow/orphan 罚分；附录表 10（配对检验）改成四块并排的跨栏表，不再被推到两页之后；跨栏浮动体比例放宽到 0.92；只在浮动页上的图从页顶开始；三处过宽的表改窄（表 10、表 7、逐轮数据）；正文压掉了约 20 行，给传输损失那句话腾位置。12-04 图改成 TikZ 后附录的浮动体错位，于是在“Results per seed”之前加了 `\newpage`，并把配对检验表（跨栏）挪到逐种子表之前声明：表 9–13 按出现顺序编号，每张表都和自己的文字同页或紧随其后。构建结果：19 页，0 个 overfull，0 个未定义引用。
- 重建：`bash ../paper/build.sh`（先跑 `scripts/theory.py` 的公式核对，再从 `build/summary.json`、`evaluate.json`、`dynamics.json`、`attribution_*.json`、LLM 输出、`../pivot/build/withP_summary.json` 生成全部表格、图和正文数字，再编译）；`bash ../paper/build.sh refs` 另外重新解析参考文献（36 条，取自 ACL Anthology / arXiv / Crossref；arXiv 接口拒绝时脚本改读摘要页）。
- `make_tables.py` 里带断言：正文里“token 头在 base 合并模型里三个种子都领先”“大模型只领先 3/6”“四种损失降低定位且次序单调”“Oracle 下不带损失时整句准确率最高”“large 上损失换来回取舍”等说法，数据不成立时构建直接失败。
- 手写进正文、需要人工核对的数字：与 WiCE 原论文对比的 T5-3B / 人工数字（来自他们的 Table 7）、标注协议的描述、几个例子。
- `../paper/figures/` 里用户自己放的两张 PNG 是早期草稿，没有进论文。

## 传输示意图草稿（`../figs/`，不在论文里）

`../figs/make_figs.py synthetic | cahot | token` 各出一张 PDF 和 PNG：

| 文件 | 内容 |
| --- | --- |
| `fig_synthetic` | 合成数据：两个同心环各 110 个点（内蓝外橙）；目标样本里两环点数 1:3，X→Y 的熵正则 OT 计划要把内环一半的质量（总量的四分之一）搬到外环。(a) 点，(b) 传输后每个点的颜色（蓝→灰→橙表示它的质量去了外环的比例），(c) 每个点到其质量重心的箭头。 |
| `fig_cahot` | 最初方案（target.md §3.6）的传输计划 Γ。(a) §2.1 的 Alice/Bob 例子（手工设的蕴含概率，代价加 0.5·(|S|−1) 的大小惩罚，τ=2，ε=0.1）；(b) WiCE 的 test03613（Cambridge Blackfriars），BM25 证据、至多两句的证据组合、零样本 NLI 分数、dev 选的 τ=3、ε=0.3。箭头粗细正比于质量，∅ 指向子声明的虚线箭头是被拒绝的质量 u。 |
| `fig_token` | 论文的 token 模型：Missoni 例子里证据句的词和子声明的 token 作为向量画在同一个坐标系（最后一层隐状态做 PCA），箭头是 token 对证据词的交叉注意力（对所有头和层平均），数字是 token 头给出的“缺支持”概率。用的是为取权重重训的 base 合并模型种子 0（`joint_ntall_s0_nomin_save_ep5`，只留第 5 轮）。可见：`started` 看 `launched`、`own` 看 `own`、`label` 看 `label`，`1993` 看的是证据里的 `1997`。 |

注意：图里的“传输”是三种不同的东西——合成图是真正的 OT 计划，CAHOT 图是最初方案的 Γ，token 图的箭头是注意力而不是 OT；论文的模型里没有 OT 步骤（带传输损失的版本在附录 B 里评估过，没有提升）。

## 12-03 传输 token 损失（负结果）

用户 12-03 要把图里的 OT 形式做成论文里评估过的损失。实现在 `train.py` 的 `transport_losses`（见“方法”），检查脚本是 `check_transport.py`，运行脚本是 `run_transport_v2.sh`。全部是 test、3 个种子均值；AP 是实词 token 的 AP，按 dev AP 选轮次。

| token 损失（合并模型，BM25） | 子声明 F1 | Acc | AP，BM25 | AP，Oracle |
| --- | --- | --- | --- | --- |
| BCE（论文） | 86.0 | 84.2 | 84.5 | 85.4 |
| 只用传输，0/1 代价（= L1） | 83.9 | 81.5 | 69.2 | 69.8 |
| 只用传输，position | 84.1 | 81.7 | 67.3 | 68.8 |
| 只用传输，encoder-state | 84.2 | 81.9 | 67.3 | 68.8 |
| 归一化形式（图里的样子，0/1 代价） | 84.5 | 82.3 | 73.5 | 75.0 |
| BCE + 传输，0/1 代价 | 86.2 | 84.3 | 84.7 | 86.0 |
| BCE + 传输，position | 86.0 | 84.2 | 83.9 | 85.1 |
| BCE + 传输，encoder-state | 86.1 | 84.3 | 84.0 | 85.3 |
| large：BCE | 87.0 | 85.8 | 86.5 | 87.1 |
| large：BCE + 传输，position | 87.2 | 85.8 | 86.5 | 86.9 |
| large：BCE + 传输，0/1 代价 | 87.1 | 85.7 | 86.7 | 87.2 |

- **加在 BCE 上没有提升**：AP 83.9–84.7 对 84.5（BCE 自己三个种子是 83.6–84.9），子声明 F1 最多差 0.2。唯一稳定的小差异出现在 0/1 代价上，而它恰恰是没有 token 间几何的对照（就是 L1）：BM25 +0.2 [−1.4, +0.9]，3 个种子里 2 个区间不含 0；Oracle +0.6 [+0.1, +1.1]，3/3。position 和 encoder-state 都是 0/3。
- **large 上没有差别**：86.5–86.7 对 86.5。
- **单独用（代替 BCE）差得多**：AP 67–69（低 15–17 点），F1 低 1.7–2.0。训练五轮后所有预测质量都被压向 0：高亮 token 上的平均预测质量从第 1 轮的 0.019 降到第 5 轮的 0.008（BCE 是 0.50），在 0.5 阈值下一个实词 token 都不标，AP 从 69.8 掉到 65.8。
- **代价之间的差别很小**：单独用时 position、encoder-state 比 0/1 还低 2.0、1.9 点。“把质量搬到相邻或相似的 token 上算数”这件事没有带来收益。
- **图里的归一化形式**：73.5 AP（−11.0），高亮 token 一个都不标，和闭式解的预测一致（它看不到预测的总量）。

作废的两版都在 `build/_stale_ot_v1/`（里面的 README 写了原因）。第一版（熵正则 + Sinkhorn）有三处错、梯度还少一项，当时我报过“BCE + 传输 +2.7~3.6 AP”的正面结果，那是“把总质量拉向 1”的假象，不成立。第二版（精确线性规划的初版）在没有高亮的子声明上碰到 HiGHS 的“不可行”（质量约 1e-8 时默认容差 1e-7），所有用线性规划的运行在第二个 epoch 崩掉；现在没有高亮的子声明走闭式解，求解器容差设成 1e-9，极小质量有测试。

一个核对过的事实：position 和 encoder-state 训出的模型预测几乎相同（token 支持度相关 0.999），而它们与 0/1 模型的相关是 0.89–0.97。我单独验证过三种代价给出的梯度确实不同（position 与 encoder-state 的梯度相关 0.85–0.90，各自与 0/1 是 0.6–0.8），所以不是代价传错，而是两种“几何”代价学到的模型就是几乎一样。

## 12-06 按审稿意见（`../paper/review/review1.md`）补的实验

审稿意见里的两条数学更正（命题 1 的不等式方向、命题 2 需要双边单位元）都成立，证明已同步。其余意见做了四件事，全部是 test、3 个种子均值（LLM 除外）。

**1. 训练证据的对照（`run_pools.sh`，`train.py --train-pools bm25`）。** 原来的训练里，supported / partially 子声明用含金标句的 oracle 池，not supported 子声明用 BM25 池；审稿人担心模型学到“证据长得像 BM25 结果 → not supported”的捷径。把全部子声明都改用 BM25 池训练（名字后缀 `_bm25`，large 是 `_large_bm25`）：

| 合并模型 | 子声明 F1，BM25 | AP，BM25 | AP，Oracle |
| --- | --- | --- | --- |
| base：论文设置 | 86.0 | 84.5 | 85.4 |
| base：全部用 BM25 池 | 85.6 | 84.8 | 86.1 |
| large：论文设置 | 87.0 | 86.5 | 87.1 |
| large：全部用 BM25 池 | 87.1 | 84.0 | 84.6 |

子声明 F1 最多差 0.4 点，配对区间都含 0：没有捷径效应。token AP 上 base 持平（+0.3 / +0.7），large 低 2.5 点。论文保持原设置，附录 G 报告这个对照。

**2. LLM 基线加了少样本（`llm/llm_baseline.py --shots 4 --tag _fewshot`）。** 四个示例来自训练集，按固定规则选（6–12 个 token、尽量接近 9 个、oracle 证据不超过 650 字符）：一条 supported、两条 partially supported（高亮 1–2 个 / 3–4 个 token）、一条 not supported；per-token 问题对每条示例问 1–2 个实词。零样本 → 少样本：

| Qwen3-8B | 子声明 F1 | Acc | 声明级 F1 / Acc | token AP（实词，per-token 问法） | token AP（实词，列片段） |
| --- | --- | --- | --- | --- | --- |
| 零样本，BM25 | 79.6 | 75.9 | 56.9 / 71.8 | 50.3（低于词面基线 52.4） | 46.4 |
| 4-shot，BM25 | 82.3 | 80.6 | 64.5 / 79.6 | 74.2 | 48.9 |
| 零样本，Oracle | 81.4 | 76.2 | 61.5 / 75.1 | 52.0 | 46.7 |
| 4-shot，Oracle | 85.6 | 83.8 | 71.1 / 83.0 | 79.6 | 48.7 |

少样本的 LLM 在 token AP 上已经高于删除法归因（70.3），比论文的 token 头（84.5）低 10.2 点，配对 bootstrap 的区间是 [5.2, 15.1]（Oracle 上 85.4 对 79.6，差 5.7 [1.8, 9.9]）。论文的主表、摘要、引言、Limitations 都按少样本的数字改了；更大的模型（Qwen3-32B 约 65 GB，本机出口 2.4 MB/s 要 7 个多小时）没有下载，待用户定。

**3. bootstrap 置信区间与声明级检验（`summarize.py` → `summary.json` 的 `intervals`、`claim_tests`、`token_baseline_tests`）。** 主模型每个指标都给了 95% 区间：2000 次重抽样，子声明级按测试子声明抽、声明级按测试声明抽、token AP 按 105 条标注子声明抽，各种子用同一组抽样（区间描述的是测试集，不是种子波动）。区间很宽：合并模型的子声明 F1 半宽 2.1、声明级准确率 3.4、token AP 4.8 点。声明级配对检验（合并模型 token 头 − 声明级三分类头）：base 在 BM25 上 +2.2 [−0.1, +4.7]，Oracle 上 +3.0 [+1.0, +4.9]；large 是 +0.6 [−1.5, +2.5] 和 +0.9 [−0.8, +2.7]。只有 base + Oracle 的区间不含 0。论文 §5.3 和 Limitations 照此写（摘要里“whole claims 上更清楚”改成了“略高”）。

**4. 训练动态改在 dev 上算（`diagnostics.py` → `dynamics.json` 的 `dynamics_dev`）。** 两张动态图和正文引用的逐轮数字（子声明级损失那一节）都换成 dev（124 条标注子声明），test 的数字仍在 `dynamics.json` 的 `dynamics` 里。趋势与 test 一致：τ=0.1 的 AP 从第 1 轮的 73.3 掉到第 5 轮的 66.6，不带损失的是 72.5 → 74.0。删除法基线的评分器（二分类头 dev AP 0.653，三分类头 0.592–0.601）在 dev 上也站得住。

其他改动：论文按审稿人的修订稿（`main2.tex`，已并入 `main.tex`）重排，正文仍收在 8 页内（表 5 和表 6 合并成一张消融表挪到附录，图 2 留在正文）；`make_tables.py` 新增区间表、聚合器到声明级的表、证据池对照表、少样本示例表；`fetch_refs.py` 新增 9 条文献（NeurIPS 官方 BibTeX 和 COLM 场地也接进去了），全部 45 条重新解析；e-SNLI 实际发表在 NeurIPS 2018（不是 NAACL），FAVA 的正式题目是 *Fine-grained Hallucination Detection and Editing for Language Models*（COLM 2024）。

## 12-07 换主分数 + LLM 基线重跑

**1. 子声明分数换成最小值（用户 12-06 定；原结果保留作补充）。** `summarize.py --score min|low3`（默认 min，即理论推的最小值）；`build/summary.json` 是 min，`build/summary_low3.json` 是旧的“三个最不支持 token 的均值”，两个都进论文：min 是正文，low3 进附录 G（supplement 表）。变化：子声明级 token 头对三分类头从“14/18 胜”缩到“11/18 胜”（BM25 上 3 个种子全胜、Oracle 上 6 组里胜 2），声明级反而更干净——base 合并模型声明级准确率 +2.4 [+0.3, +4.6]（BM25）和 +2.5 [+0.5, +4.6]（Oracle），区间都不含 0；large 不显著。论文的叙事重心相应改成本地化（token AP）+ 声明级 + “粗粒度标签教不会定位”，子声明级如实写成“相当”。

**2. LLM 基线重跑（提示词修错 + 三个模型）。** 12-06 发现 `llm_baseline.py` 的“共享上下文”单独套了一遍对话模板（问题落在 assistant 头之后），4-shot 的示例轮也是拼的；旧输出（零样本 AP 50.3“低于词面基线”、4-shot 74.2）**作废**，存档在 `llm/_stale_promptformat/`（含说明）。现在的实现：上下文和问题同进 user 轮；`--dump` 只写提示词（`build/llm_prompts_*.json`），`vllm_run.py` 用 vLLM 跑（`--prefill "</think>\n\n"` 给 QwQ 这类没有非思考模式的推理模型；`--parts` 只跑一部分问题并更新文件；highlight 答案用 JSON 语法约束解码）；`run_large_llm_queue.sh` 一次跑完全部。三个模型（都在本机磁盘上）：Qwen3-8B（`/mnt/sda/lixh/ACL_OT/models/Qwen3-8B`）、Mixtral-8x7B-Instruct-AWQ（/mnt/sda，4bit）、QwQ-32B（/mnt/sda，62 GB bf16 → vLLM 在线 FP8，两卡，40 个注意力头不允许 3 卡 TP）。**分数已核**：`xcheck_vllm_probs.py` 对 40 条提示用 HF transformers 和 vLLM 各算一遍首 token 概率，最大差 0.12、平均 0.005、argmax 40/40 一致；大模型的 one-hot 分布（Qwen3-8B 4-shot 68%、两个大模型 ≈90% 的提示上概率集中在一个字母）是模型的性质，不是提取 bug；QwQ-32B 的 P(A) 只有两个取值，声明级分数接近二元决策。

新数字（test，实词 token AP，per-token 问法）：Qwen3-8B 零样本 61.0、4-shot **78.6**（Oracle 82.6）；Mixtral-8x7B 最好 52.7（4-shot 反而掉到 43.6）；QwQ-32B 39–41。token 头（min 分数，不受影响）84.5 / large 86.5：对最强 LLM 的配对差 BM25 +5.9 [+1.7, +10.3]、Oracle +2.8 [−1.0, +6.5]（区间含 0，Oracle 上 4-shot 8B 与 token 头打平）。删除法 70.3（+14.2 [+8.3, +20.0]）。声明级 LLM 差得多（F1 47–68 对 73–80）。

**3. 论文按 min + 新基线改完**（`../paper/main.pdf` 23 页，正文到 Conclusion 仍在第 8 页；0 超宽、0 未定义）：题目改单句 *Localising Unsupported Tokens in Real-World Claims*，摘要删短重写，叙事重排（本地化 → 粗粒度标签 → 声明级 → 前置条件），新增 AI 使用声明一节（作者负责），附录 G = 旧分数的 supplement 表、附录 K = 全部 LLM 基线的表。

## 12-07/08 第二数据集（RAGTruth，review2 第 8 条）

用户点头后做的。数据：`/mnt/sda/lixh/ACL_OT/data/ragtruth`（MIT；17,790 条回答，test 2,700；14,289 个词级幻觉 span 全部核对过字符偏移）。协议：幻觉 span 读作“这些 token 无支持”，评测 = 整个 test split 的 token 汇成一个排序，AP 按实词；零样本 = 论文模型原样跑（epoch 用论文的 dev-AP epoch），不训练不调参；域内 = 在 RAGTruth 训练集上用同样架构重训（fit 13,509 / dev 1,505 按 source 分组防泄漏，76 条超长丢弃），epoch 按 dev token AP（约 0.17–0.18）。

**零样本：全部失败**（随机 4.2）：token 头 base 8.3–9.0、large 7.9–8.9，删除法 4.3（=随机），词面 5.9，最强是 Qwen3-8B 4-shot per-token 提问 13.4（300 条子采样）。方向对（幻觉 token 的平均无支持分是其余的 ~2.5 倍）但排序不可用：域差在每一处（自由生成的回答 vs 抽取式子声明；检索段落/表格 vs 引用网页；384 输入装不下全部证据；subtle conflict 类标签）。

**域内：架构迁移成功，论文的核心排序在第二个数据集复现**。test 实词 AP：RAGTruth 训练的 joint 模型 **31.6 / 33.2 / 31.6**（三种子，dev token AP 0.17–0.18 选轮），删除法（同样在 RAGTruth 上训练的回答级头）**5.0**（=随机），LLM 4-shot 提问 13.4。“token 级监督教定位、声明级头教不会”的结论域内成立；零样本全败的对照也如实写进附录 L。论文附录 L 的表由 `make_ragtruth.py` 从 `build/ragtruth.json` + `build/ragtruth_indomain.json` 生成（宏在 `macros_ragtruth.tex`）。完成的事：
- `ragtruth_eval.py`（加载+对齐断言+clamping 370 subwords+joint/lexical/deletion 打分+汇总；`--indomain` 用域内 checkpoint；输出分 `ragtruth.json`/`ragtruth_indomain.json`）
- `ragtruth_train.py`（joint = token BCE + 回答级 BCE；claim = 只有回答级头；三种子；检查点 + `ragtruth_epochs.json`）
- `ragtruth_del_run.py`（删除法 runner）；`llm/ragtruth_llm.py`（LLM 子采样提示 + vLLM 打分 + --agg）
- 论文：附录 L（表 + 文本）、§5.4 指引句、Limitations 首段改写、§C 训练配方一句、`make_ragtruth.py`（表 + `macros_ragtruth.tex`）

教训重申（[[verify-code-after-writing]]）：`ragtruth_llm.py` 和 `ragtruth_train.py` 的初稿都是一次成型写坏的（`walrus :=`、`OneSched — placeholder` 之类），`ragtruth_eval.py` 的 main() 被补丁搅乱后整函数重写；这轮每个文件都靠“写完立刻 pyflakes + import/冒烟”才兜住。`ragtruth_del_run.py` 单独成文件是因为 setsid+heredoc 的 stdin 会被 `< /dev/null` 顶掉。

## 缺口与待定

- 只有 WiCE 一个数据集。
- LLM 基线是三个本机开源模型（Qwen3-8B、Mixtral-8x7B-AWQ、QwQ-32B-FP8），零样本和 4-shot；没有 API 模型（原论文的 GPT-4 在 100 条金标证据上是 0.911 / 0.920）。
- 和原论文的对比不对等（模型、检索器、子声明划分）。
- token 头相对声明级头的收益在声明级任务上很小（18 组里 14 胜，2 组显著），large 上不成立（3/6）。
- 主模型（不带子声明级损失）在 large 上子声明 F1 比带损失低 0.7；这是取舍，论文和 Limitations 里写明了。
- 传输损失只试了一个价格（论文里记作 ρ = 0.5）、一个权重（1）和三种代价，没有调参；在这个设置下没有提升（见上）。用户 12-03 同意保留为附录 B（负结果）。
- test 集在开发过程中被反复查看（包括坏标签版本的结果），全部结果应视为探索性。12-06 起动态图和逐轮数字用 dev；论文的子声明分数仍是“三个最不支持 token 的均值”，理论推的是最小值——两者在子声明级最多差 1.0 点，声明级 F1 差 2.4、准确率差 1.5（两个方向都有，附录 F 有对照表）。主结果要不要换成最小值，待用户定。
- ARR 的要求：每位作者都要有带 ORCID 的 OpenReview 档案；从 2026 年 10 月起只有带“服务贡献者”的投稿保证送审（每人最多 2 篇）；Responsible NLP 清单单独提交（截稿后 48 小时内）；AI 写作/编码辅助必须在清单里披露。
- 作者名单、AI 使用声明、是否公开代码：待用户定。ARR 页面上 ACL 2027 只写了“2027 年 1 月”，具体日期要再确认。

## 复现

代码在 GitHub 仓库 `git@github.com:l1x2h3/aclot.git`（12-04 推送，目前是私有仓库；根目录的 `.gitignore` 不收 `paper/`（在审）、`target.md`、`build/`、`*.npz`、`*.log`、`_stale*`）。为了能在别的机器上跑，12-04 把写死的路径改成了可配置的：数据与模型根目录取环境变量 `ACLOT_ROOT`（默认仍是 `/mnt/sda/lixh/ACL_OT`），`run_*.sh` 里解释器取 `$PY`、目录取脚本所在目录。默认值没变，本机的命令照旧能跑。

```bash
PY=/mnt/sda/lixh/venvs/acl_ot/bin/python
LARGE=/mnt/sda/lixh/ACL_OT/models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
cd "/home/lixh/code/ACL OT/token"

# 数据和模型（下到 /mnt/sda/lixh/ACL_OT/ 下，不进默认 HF 缓存）
python3 ../pilot/download_assets.py wice
python3 ../pilot/download_assets.py model --model=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli

# 自检：标签对齐（应输出 exact_tokenization 498, aligned_by_char 105, aligned_same_characters 105, failed 0）
CUDA_VISIBLE_DEVICES="" $PY -c "import sys; sys.path.insert(0, '.'); from data import load_annotations; print(load_annotations()[1])"

for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model claim-3way --seed $s
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model token --n-tokens all --seed $s
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model token --n-tokens none --seed $s
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed $s --tag _nomin --lambda-min 0     # 论文主模型（base）
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed $s                                # 对照：带 soft-min 损失
  CUDA_VISIBLE_DEVICES=1 $PY train.py --model joint --seed $s --base $LARGE --grad-ckpt
  CUDA_VISIBLE_DEVICES=1 $PY train.py --model token --n-tokens none --seed $s --base $LARGE --grad-ckpt
done
bash run_objectives.sh          # 主模型（large，不带损失）+ 子声明级损失的另外三种聚合（硬最小、乘积、τ=0.01），各 3 个种子；0、1、2 号卡并行，约 40 分钟
bash run_transport_v2.sh       # 传输 token 损失：base 7 种、large 2 种，各 3 个种子；0、1、2 号卡并行，约 1.5 小时（12-03 的全部结果）
bash run_pools.sh               # 对照：全部子声明用 BM25 池训练的合并模型，base 和 large，各 3 个种子；0、1、2 号卡并行，约 20 分钟（12-06）
CUDA_VISIBLE_DEVICES="" $PY check_transport.py    # 传输损失自检：对独立形式、有限差分、闭式解、极小质量，约 2 分钟
CUDA_VISIBLE_DEVICES=0 $PY train.py --model claim-nli --seed 0
CUDA_VISIBLE_DEVICES=0 $PY train.py --model claim-nli+P --seed 0 --save      # 删除法基线要权重
CUDA_VISIBLE_DEVICES=0 $PY train.py --model claim-nli+P --seed 1
CUDA_VISIBLE_DEVICES=0 $PY train.py --model claim-3way --seed 0 --save
for s in 0 1; do                                                            # 消融
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed $s --tag _cl --lambda-claim 1
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model token --seed $s --tag _cl --lambda-claim 1
done
for t in all none; do CUDA_VISIBLE_DEVICES=0 $PY train.py --model token --n-tokens $t --seed 0 --lambda-token 3 --tag _lam3; done

CUDA_VISIBLE_DEVICES=0 $PY attribution.py
CUDA_VISIBLE_DEVICES=0 $PY attribution.py --ckpt /mnt/sda/lixh/ACL_OT/models/tok/claim-nli+P_ntall_s0_ep2 --kind nli
CUDA_VISIBLE_DEVICES=0 $PY attribution.py --ckpt /mnt/sda/lixh/ACL_OT/models/tok/claim-3way_ntall_s0_ep4 --kind 3way
CUDA_VISIBLE_DEVICES=0 /mnt/sda/lixh/venvs/llm/bin/python llm/llm_baseline.py    # 零样本（transformers 路径），约 12 分钟
CUDA_VISIBLE_DEVICES=0 /mnt/sda/lixh/venvs/llm/bin/python llm/llm_baseline.py --shots 4 --batch 8 --tag _fewshot    # 4-shot
# 12-07 起论文用的路径：提示词用 transformers 环境写、模型用 vLLM 环境跑（三个模型、两种问法、两种证据，约 1 小时）
LLMPY=/mnt/sda/lixh/venvs/llm/bin/python VLLMPY=/mnt/sda/lixh/venv312/bin/python bash llm/run_large_llm_queue.sh

CUDA_VISIBLE_DEVICES="" $PY evaluate.py                                     # 逐模型逐轮次的全部指标（约 25 分钟）
CUDA_VISIBLE_DEVICES="" $PY summarize.py                                    # min 分数：种子均值 + 配对 bootstrap + 区间 + 声明级检验（约 4 分钟）
CUDA_VISIBLE_DEVICES="" $PY summarize.py --score low3                       # 旧分数（论文附录 G 的 supplement），写 summary_low3.json
CUDA_VISIBLE_DEVICES="" $PY diagnostics.py                                  # 训练动态（dev 和 test）、删除法诊断 → build/dynamics.json
cd ../paper && bash build.sh
```

别用 3 号卡。`--save` 的权重在 `/mnt/sda/lixh/ACL_OT/models/tok/`。训练要在全部跑完之后再运行 `evaluate.py` / `summarize.py`（它们会读到写了一半的缓存）。

## 文件

| 文件 | 内容 |
| --- | --- |
| `data.py` | 子声明、token 标签对齐（带字符级断言）、证据构造、未启用的反事实增强 |
| `train.py` | 五类模型的训练与逐轮打分缓存；`--sub-agg`、`--tau`、`--lambda-min` 控制子声明级损失；`--train-pools bm25` 换训练证据 |
| `run_objectives.sh` | 子声明级损失三种聚合变体 + large 不带损失的版本，三卡并行 |
| `run_transport_v2.sh` | 传输 token 损失的全部运行（base：`_ot01 _otpos _otemb _ot01b _ot01x _otposx _otembx`；large：`_otposx_large _ot01x_large`） |
| `run_pools.sh` | 对照：`--train-pools bm25`，全部子声明用 BM25 池训练（`_nomin_bm25`、`_nomin_large_bm25`），base 和 large 各 3 个种子 |
| `check_transport.py` | 传输损失的自检（从 `train.py` 里取出函数来测） |
| `evaluate.py` | 全部指标的逐轮次计算（二分类、三种推理聚合、原始声明级、token 级） |
| `summarize.py` | 种子均值、配对 bootstrap、按 dev AP 选轮次的 token 级表（模型名 → 文件前缀的对照表在这里）、主模型的 95% bootstrap 区间、声明级配对检验、token 头对训练无关基线的配对检验 |
| `diagnostics.py` | 逐轮 token AP 与各组被标出的实词占比（`dynamics_dev` 给论文用，`dynamics` 是 test）、删除法逐条诊断、推理聚合器的敏感度 |
| `attribution.py` | 删除法归因基线，输出 `build/attribution_<评分器>.json` 和逐 token 分数 `attribution_scores_*` |
| `llm/llm_baseline.py` | LLM 基线：零样本或 `--shots K`；`--dump` 只写提示词；`--prefill` 在生成提示后接一段文本 |
| `llm/vllm_run.py` | 用 vLLM 跑 dump 出来的提示（多卡 / AWQ / FP8）；`--quant fp8`、`--tp`、`--parts`、首 token 概率按候选集合精确算 |
| `llm/run_large_llm.sh` / `run_large_llm_queue.sh` | 单个 / 全部 LLM 基线的流水线（写提示 → vLLM → npz） |
| `llm/_stale_promptformat/` | 12-06 作废的输出：提示词格式有问题（上下文单独过了模板），数字被 12-07 重跑取代 |
| `build/` | 可再生产物：打分缓存、`summary.json`、`evaluate.json`、`dynamics.json`、`attribution_*.json`、`readme_tables.md`、日志 |
| `build/_stale_alignbug/` | 12-02 修正前的输出（标签对齐错误），已作废存档 |
| `build/_stale_signbug/` | 第一版 token 模型的输出：声明级损失里支持度的符号写反，已作废存档 |
| `build/_stale_ot_v1/` | 12-03 作废的传输损失输出（两版有缺陷的实现）、它们的运行脚本和原因说明 |
| `../paper/scripts/theory.py` | 论文 §4 引用的公式与数值：逐条数值核对，不通过则构建失败 |
