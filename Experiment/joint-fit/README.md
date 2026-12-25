# DS-210 正视光谱联合反演

[实验方案](plan.html) · [完整离线报告](results/index.html) · [实测查看器](../../config/光谱数据/色差仪光谱.html) · [样品层表](../../config/光谱数据/色差仪光谱.layers.json)

## V2：新增黑覆白和透明覆白

原始 CSV 新增 5 个 K 覆白（10–50 层）和 4 个 E 覆白（20–50 层），合计 41 个有效样品、1271 个读数。匹配完整 `name`，仍排除 13 个旧 9:1 歧义样品。新增试件先按 14 µm/层、白底 360 层、下方空气拟合。另做白底 540 层重拟合；制样目录中存在这种 J850 配方，但还不能据此确定实物所用打印机和白底。若是 J55 或不同白墨，需单独建模。

- V1 对照取自 `results/parameter_spread.csv` 和 `results/comparison.csv` 的已发布主解，与本次运行前 `config/Material` 的 CMYKW 参数一致。V1 未拟合透明材料，E 只给出无体消光的物理对照，不并入 V1 整体成绩。
- V2 使用 372 个独立光谱系数 + 一个共享 g。求解坐标为 `log1p(σa/0.0004)` 与 `log1p(σs′/0.003)`，其中 `σs′=(1−g)σs`。扰动 g 时保持 σs′ 不变，进入模拟器和输出表时还原 σs。σa、σs′ 的上限分别为 2、0.4/层。4 组 V1 解热启动，另设 E 初值；主解 E 从 σa=0.001、σs′=0.0003/层开始。沿用 α=2e−7 的二阶平滑项，24 轮，每条件路径数 8192 → 16384 → 32768。
- 固定 g、关闭平滑、E 不散射、冻结旧 CMYW 与 g 只调 K/E、另用 540 层白底均为单独重拟合。逐档留一每次从 V1 和指定的 E 初值开始，完全移除一个新增样品后拟合其余 40 个。不是新批次盲测。复算每点 8 × 65536 条路径；留一每点 524288 条。SVD 比较使用同一个 V2 主解及共用噪声阈值，仅改变样品行集合，不直接与 V1 图的数值相减。
- 本轮工作目录 `outputs/joint-fit-v2/`：`index.html` 是完整报告，`results.zip` 保存结果，`materials/` 是六材联合解，`locked_materials/` 是只改 K/E 的对照解。后者的 `black.csv` 可与 V1 的其他材料和设置搭配。E 覆白残差较大，不建议直接用于纯透明件。没有自动替换正式参数。

使用下文相同的环境，从项目根目录执行 `bash Experiment/joint-fit/run_update.sh outputs/joint-fit-v2-replay 0 1`。需要新的输出目录，单卡时最后两个参数均用 0。以下为 V1 原实验和归档报告。

**数据更新**：当前基础组用 `50层白下面空`、`50层白下面反` 两次纯白测量替换原 70 层白的两条记录。测量时间不同，未做校准修正。重新拟合读取新数据；历史报告及已发布材料表仍对应原样品。要复现替换前的数据集，可使用提交 `f6a3af0`。

白墨层数遵循早期 `simulateLayersLight/Principle2/White_jointOpt_color.csv` 的 `layer_count`。这是历史分析采用的层数，并非切片核验结果。后续追加的 42、45、58、64、70 五组空/反读数因单位不明或与历史数据重复，已从 CSV 移除。第二条 360 层白在 `view_only_samples` 中，仅供查看；拟合只读取 `samples`。

## V1 结果与材料表

本次采用原参数初始化的 `main` 主解。以下三组都在同一个正视平板模拟器上对照，RMSE 按 32 个样品的 992 个测点汇总，ΔE00 是光谱在 D65/2° 下的逐样品均值。

| 条件 | g | 反射率 RMSE（百分点） | ΔE00 |
|---|---:|---:|---:|
| 旧系数、固定 n=1.45 | 0.4 | 4.005 | 4.876 |
| 旧系数、Sellmeier（报告的“拟合前”） | 0.5 | 5.439 | 5.462 |
| 联合拟合、Sellmeier | 0.875577 | 1.607 | 1.540 |

![逐组正视光谱回查](results/overview.png)

[逐样品指标](results/metrics.csv) · [逐波段数据](results/spectra.csv) · [留出 8 个样品](results/holdout.csv) · [多初值范围](results/parameter_spread.csv) · [有效秩](results/rank.csv) · [补测清单](results/next_samples.csv)

主解已写入 [config/Material](../../config/Material/) 的 `blue/red/yellow/black/white.csv`（C/M/Y/K/W）。务必配套使用 [settings.json](../../config/Material/settings.json) 中的全局 g、逐波段 n 和 14 µm 标定层厚；只加载 CSV 不会改变渲染器内置的 g 和折射率。E 无样品，未生成透明材料表。K 只有一种厚度，绝对消光尺度仍不确定。

## 复现

从仓库根目录运行。使用项目的 `vox4-cuda` 可选依赖取得 CuPy（计算不使用 Vox4）。两张 CUDA 卡的示例；只有一张时将两个 GPU 序号都填 0。用新的输出目录，避免覆盖旧实验。

```bash
uv sync --locked --extra vox4-cuda
# 实验的 L-BFGS-B 优化器额外需要 SciPy，渲染器本身不依赖它。
uv pip install --python .venv/bin/python 'scipy==1.18.1'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN_FORWARD_CUDA_TESTS=1 .venv/bin/python -m unittest discover -s Experiment/joint-fit -v
here=Experiment/joint-fit
stage=outputs/joint-fit-stage-replay
out=outputs/joint-fit-final-replay
bash "$here/run_suite.sh" "$stage" 0 1
bash "$here/refine_suite.sh" "$stage" "$out" 1 0
.venv/bin/python "$here/design.py" "$out"
.venv/bin/python "$here/package.py" "$out"
```

本次输入版本为 `8816689`。[baseline/](baseline/) 保存该版本的五份原材料表，供优化初值和旧参数对照使用；`render_normal.csv` 为六个样品的历史 Render 正视光谱（0–1），只用于回归测试。复跑时不读取已更新的 `config/Material/` 作为初值。运行产物在 `$out`，归档报告和统计表在 [results/](results/)。实验控制组、留出样品名称、配方建议和报告中的数据计数针对本批次；更换测量批次后需核对，不能直接沿用计数。拟合按完整样品名读取 32 行原始实测，不做两点校准、负差截断、RGB 拟合或亮度匹配。

## 模型和复算

- `transport.py`、`slab.cu` 是专用平板逆向蒙特卡洛，不调用 Adding–Doubling 或通用三维场景。横向无限大，一至两组同折射率、相同 HG 相函数的材料。每层 14 µm；体积分数只在线性混合 σa、σs 时使用，再求 σt 和 albedo。透明 E 没有样品，不等同于空气。
- 用累计消光光学厚度作纵坐标。一个指数自由程可直接跨越层界，碰撞点按所在层的反照率加权。法线入射逆向路径包含直接表面反射、上下界面的折射及全内反射。统计的是命中均匀上方光源的响应，非半球出射积分。上下外部均为空气，透射率中折射率平方项在往返后抵消。
- 空底下方为暗环境。高反板为外置朗伯板，假设存在空气界面；板的逐波长反射率 ρ 取参考 CSV。树脂底面透射后，在空气中按余弦分布采样，返回权重 `ρ(1−F_air(μ))/(1−ρ F̄_air)`；分母解析求和间隙反复反射，`F̄_air` 只是单界面的余弦加权均值。无接触光耦合、荧光、有限口径、粗糙面或边缘损失。`test_transport.py` 验证透明板、强吸收、同材拆层、CRN 及 6 个历史正视 Render 样品。历史条件下与 Render 的逐样品光谱 RMSE 为 0.038–0.068 个百分点。
- 最多 32768 个传播事件，低权重俄罗斯轮盘。用主解及相同随机数对比 4096 事件，光谱 RMS 差约 0.060 个百分点、最大约 0.511 个百分点。独立复算时主解未观测到残存截止权重。

## 反演与不确定性

`fit.py`：变量为 5 × 31 × 2 个非负系数和一个全局 g。σ 限于 [0,2]/层，g 限于 [−0.9,0.9]。在 `log(1+σ/σ₀)` 坐标下拟合，σ₀ 分别为 0.0004、0.003。目标为反射率分数的等权 MSE 加 `2e−7 × sum(二阶差分²)`。使用有限差分、配对随机数、带限阻尼 Gauss–Newton，线性化子问题用 L-BFGS-B；不同轮次重新采样。按阶段每条件 16384、32768、65536 条路径。对 K 的原始 σs=0 易陷入的低敏感区域，32 轮后保持当前 σt、把 K 的 albedo 重置为 0.5，再联合更新全部自由参数 9 轮；固定 g 对照中 g 始终不更新。没有将黑色标定视为唯一解。

- `main` 为原参数初始化，不按结果事后选择。`low`、`high`、`flat` 分别用 0.4 倍、2.5 倍和各系数的跨波长中位数初始化。四组均从 g=0.5 开始，训练随机数不同；`g50` 等固定 g 重拟合，`unregularized` 不加平滑。`holdout` 只使用 24 行拟合，另 8 行完整留出；旧参数曾用过部分实测，故不是独立批次盲测。
- `evaluate.py`：复算每个读数使用 8 个独立种子、每个种子 131072 条路径。`comparison.csv` 总是对全体 32 行汇总，真正的 8 样品留出指标见 `holdout.csv`。`model_checks.csv` 的 `legacy` 是同一专用平板模拟器使用原参数、n=1.45、g=0.4；`before` 使用原参数、新色散和 g=0.5。`parameter_spread.csv` 是多起点范围而非置信区间。
- 固定主解的 g，对不含正则的数据 Jacobian 逐波段做 SVD，末两列是 E 的零列。用 8 次独立估计与其均值之差的谱范数 RMS × 2/√7 作数值参考阈值，非物理可辨识度的严格检验。阈值减半/原值/加倍时，中位有效秩分别为 8/7/6。`diagnostics.npz` 中 `raw`、`fine` 为两步长的 10 个材料列及 g 列，`jac` 为补零后的 12 个材料列。
- 每次运行只导出到 `$out/materials/`，不会自动覆盖 `config/Material/`。`report.py` 和 `uncertainty_plot.py` 产出回查图。`design.py` 的 137 个候选条件包含已有配方作为对照，每种解每波段采用 65536 条路径，评分不是置信区间。`package.py` 汇总独立 HTML 与 ZIP，`next_samples.csv` 是建议配方，不是已测样品。
