# 黄墨覆白：DS-210 实测与四种预测

**10、20、30、40、50 层中，Render 正视每一档的显示色都最接近实测。** 它略暗；URU 和 Render 半球积分相互吻合，但黄色偏淡；Vox4 的预览偏亮、偏暖。这里复用[上轮实验](README.md)的 1080 层白底，并单独复跑了黄墨拟合时的 360 层白底。

[逐档颜色、Lab 和色差](results/yellow.csv) · [实测与预测光谱](results/yellow_spectra.csv) · [360 层白底结果](results/yellow_360.csv) · [360 层白底光谱](results/yellow_spectra_360.csv)

![黄墨覆白：实测、URU、Render 正视、Render 积分和 Vox4 的显示色及色差](figures/yellow.png)

## 相对实测的平均 ΔE00

每栏按五档厚度等权平均。主对比用 1080 层白底，未调曝光、白平衡或材料参数。

| 预测 | 8 bit sRGB 显示色 | 光谱 D65/2° | 对仪器 Lab，D65/10° |
|---|---:|---:|---:|
| URU | 2.46 | 4.21 | 4.61 |
| Render 正视 | **1.41** | **1.55** | **1.73** |
| Render 积分 | 2.47 | 4.22 | 4.63 |
| Vox4 | 9.41 | — | — |

从 `~/Projects/simulateLayersLight/shoot/色差仪光谱.csv` 按名称精确读取 `10层黄在白上` 至 `50层黄在白上` 五行。只取 400–700 nm、步长 10 nm 的 31 个有效波段，百分数除以 100，不另做校准。区分三个比较方式：

- **显示色**：实测按 D65/CIE 1931 2° 重算 sRGB，与上轮四种输出一样裁剪、量化为 8 bit，再算 ΔE00。实测的五个蓝通道都被裁到 0，不能用色卡代替光谱评价。Vox4 采用 `v1_black_camera.png`，没有可直接对比的 31 波段反射率，只计这一栏。
- **光谱 D65/2°**：实测、URU、Render 正视和积分用相同的光谱积分转 XYZ、Lab，直接算 ΔE00，不经过 sRGB。Render 的辐亮度已逐波段除以入射 D65。
- **仪器 Lab**：原文件中的 `L,a,b` 与 **D65/CIE 1964 10°** 一致。用同一批原始光谱按 10 nm 等间距求和复算，相对这五行仪器 Lab 的平均 ΔE00 为 0.0034，最大 0.005。因此单列模型按 10° 计算、直接与导出 Lab 比较的结果，不把 10° Lab 当成 2° Lab。

## 差别主要在哪里？

![五档黄墨反射率与基于光谱的 ΔE00](figures/yellow_spectra.png)

- **410–470 nm**：五档共 35 个测量点的平均反射率为 **2.98%**；Render 正视为 3.66%，URU 为 8.64%，Render 积分为 8.65%。半球预测在蓝光区多反射了约 5.7 个百分点，使黄色饱和度偏低。URU 的平均 `b*` 比实测低 18.58。
- **510–700 nm**：URU 反而更贴近实测，平均反射率偏高 0.51 个百分点；Render 正视偏低 2.86 个百分点，平均 `L*` 比实测低 1.71。正视的综合色差更小，并不意味着所有波段都更准。
- 根据 `shoot/颜色说明.txt`，DS-210 为 **D/8 SCI**，即漫照明、8° 方向接收，包含镜面反射。积分球提供漫照明，不代表把所有出射方向都平均。正视比半球积分更接近这个接收方向，但不是精确的仪器模型。这里的 **8° 是仪器几何**，与上面 **2°/10° 标准观察者**不是同一个概念。

在当前光滑界面、空气/树脂折射率比对应 `n=1.45` 的模型下，半球平均直接 Fresnel 反射约为 **8.44%**，正视约 **3.37%**。410–470 nm 的 35 个实测点全部低于 8.44%，其中 28 个也低于 3.37%。仅靠增大体吸收不能消掉界面反射。`yellow.csv` 材料表在该区间已接近拟合边界 `σa=0.15/层、σs=0`。若继续拟合，宜先核对测量几何、界面模型及仪器响应，不能仅从这组结果判断 `g` 的准确性。

## 白底厚度与拟合数据

测量 CSV 的行名只标注黄层数，未标注白层数。`simulateLayersLight/Principle3/yellow/yellow_over_white_sigma_grid_rmse.npz` 记录的是这五个样本、**360 层白底**。其最佳拟合 CSV 中的光学参数与本项目 `config/Material/yellow.csv` 一致；按 360 层重新求出的逐波长 URU 拟合 RMSE 与拟合记录最大相差不到 2×10⁻⁸。**这五行参与过材料拟合，是拟合样本回查，不是独立验证。**

补算 360 层白底（5.04 mm）后，URU、Render 正视、Render 积分、Vox4 的平均显示 ΔE00 分别为 **2.51、1.64、2.50、8.83**。前三种的光谱 D65/2° 平均 ΔE00 为 **4.28、1.66、4.29**。正视仍然最接近，白底厚度不是本组短波偏差的主要原因。

## 复跑

从仓库根目录运行。第一条直接使用归档的 [colors.csv](results/colors.csv) 和 [spectra.csv](results/spectra.csv)，无需 GPU；可用 `--measurements` 指定原始仪器 CSV。后两条重跑 360 层白底并分析，渲染环境见[原实验](README.md#复跑)。

```bash
uv run --locked --extra vox4-cuda python Experiment/cmyk-layers/compare_yellow.py

uv run --locked --extra vox4-cuda python Experiment/cmyk-layers/run.py \
  --inks Y --white-layers 360 --output-dir outputs/yellow-360-replay
uv run --locked --extra vox4-cuda python Experiment/cmyk-layers/compare_yellow.py \
  --results outputs/yellow-360-replay --output-dir outputs/yellow-360-replay/yellow
```

默认图表输出到 `outputs/cmyk-layers/yellow/`。`yellow.csv` 中 `render`、`hemi` 分别指正视和半球积分；`de00_方法`、`spectral_de00_方法`、`de00_10deg_方法` 分别对应上表三栏，`rmse_方法` 是反射率按 0–1 表示的 31 波段均方根误差。
