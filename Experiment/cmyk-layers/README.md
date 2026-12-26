# 色板光谱和颜色对照

## DS-210 两点校准

[复测检验图](figures/calibration.png) · [逐波段系数](results/calibration_coefficients.csv) · [白板复测误差](results/calibration_validation.csv)

历史校准使用当时的 `色差仪光谱.csv` 中的「高反」「低反」与对应的两份硫酸钡板参考 CSV。当前 `config/光谱数据/` 不含这组校准读数及低反参考板文件，复跑时需通过 `--data-dir` 指定含完整原始校准数据的目录。按列名和波长匹配 400–700 nm 的 31 个波段。令 M 为实测、T 为参考，每个波长独立计算 `k = (T高 − T低)/(M高 − M低)`、`b = T低 − k M低`、`R = k M + b`。系数表里的 M、T、b 均为 0–1 比例值，不是百分数。

「标准朗伯体」不参与拟合，按同一高反板的另一次读数检验。平均反射率由 85.87% 变为 89.76%（参考 90.28%），光谱 RMSE 由 4.78 降至 0.99 个百分点，D65/2° ΔE00 由 1.14 降至 0.71。这只检验高反端的复测表现；拟合所用两块板本身与参考值重合，不能证明其他反射率也准确。

低反参考板约为 30%。黄墨有 10 个读数在 410–430 nm 线性外推后为负；100 层半蓝半白有 16 个波段低于低反读数。暂不将校准结果替代下文的原始实测。以下命令读取当前全部行，使用新的输出目录，避免覆盖旧结果：

```bash
.venv/bin/python Experiment/cmyk-layers/calibrate.py --output-dir outputs/ds210-two-point-replay
.venv/bin/python -m unittest discover -s Experiment/cmyk-layers -p 'test_calibrate.py'
```

- `calibrated.csv` 沿用原始 CSV 的 **百分数**。L、a、b 根据校准光谱按 D65/10° 重算，HEX 按 D65/2° 计算。超出 0–100% 的估值不裁剪，对应行的颜色留空。
- `extrapolation.csv` 列出所有在两点区间外的测量，`unphysical` 指校准值是否超出物理范围。`coefficients.csv`、`validation.csv`、`metrics.csv`、`validation.png` 分别保存系数及检验结果。追加样品后可重新运行；高反、低反及复测行须各有一条，其他批次的校准板读数需分开处理。

## 100层半蓝半白：实测与 Render 正视

[色卡与反射光谱图](figures/blue_white_100.png) · [逐波段 CSV](results/blue_white_100.csv) · [颜色与误差 JSON](results/blue_white_100.json)

![半蓝半白 100 层的实测和正视体渲染](figures/blue_white_100.png)

`config/光谱数据/色差仪光谱.csv` 中的 `100层 半蓝半白` 按体积分数各 50% 的均匀混合物建模。逐波段平均 `blue`、`white` 的 σa 与 σs 后再求 σt 和 albedo；不是分别叠 50 层，也不另加白底。色板为 50 × 50 × 1.40 mm，每层 14 µm。使用本次确认的 [top.json](top.json) 和 1:1 画幅，128 × 128、256 spp、深度 4096、`g=0.4`、`n=1.45`。正视图中心 64 × 64 的线性辐亮度均值逐波段除以光源 D65 得到反射率。未做亮度匹配。

实测与渲染峰值均在 460 nm，但渲染的 31 个波段全部偏低，平均低 5.81 个百分点，最大偏差在 560 nm（17.94% → 9.82%）。实测 `#0091C4`，正视 `#0080B9`。反射光谱按 D65/2° 转 Lab 的 ΔE00 为 7.07，显示色 ΔE00 为 6.49。两者的红通道都被 sRGB 裁剪至 0。另按 D65/10° 计算预测 Lab，直接对比仪器导出的 Lab，ΔE00 为 6.54。

后续单独比较实测与正视渲染时使用 `prepare_sample.py` 和 `compare_normal.py`，无需运行下面的历史多方法实验。前者准备均匀混合、无额外底层的体素，后者读取已渲染数据。两者按完整样品名读取当前 CSV，不依赖总行数和顺序。例如：

```bash
# 准备新样品时用尚不存在的输出目录。取景并确认机位与画幅后，才渲染到 $out/render/。
out=outputs/normal-blue-white-100-replay
.venv/bin/python Experiment/cmyk-layers/prepare_sample.py --sample '100层 半蓝半白' \
  --mix blue=1 white=1 --layers 100 --output-dir "$out"
# 已有本次正视结果时，只重算比较图、spectra.csv 和 metrics.json：
.venv/bin/python Experiment/cmyk-layers/compare_normal.py outputs/normal-blue-white-100
```

## 历史实验：CMYK 单墨覆白 10–50 层

**同一套 σ、g 和折射率下，Adding–Doubling 和体渲染的结果很接近，前提是比较相同的观察方向。** `two_layer_uru.py` 默认给出整个上半球的反射率，而正视相机只接收接近法线的光。两个数在黑墨上相差尤其明显。

[黄墨实测与四种输出](yellow.md) · [三方法色卡](figures/comparison.png) · [同角度对照](figures/normal.png) · [20 组颜色和色差](results/colors.csv) · [620 行反射光谱](results/spectra.csv) · [复跑](#复跑)

![每种单墨从上到下为 URU、Render 正视、Vox4 相机预览；从左到右为 10–50 层](figures/comparison.png)

- **C、M** 随层数增加持续变深，Vox4 的厚品红更偏亮红。**Y** 在 10 层时已接近饱和，Vox4 的黄色明显更亮、偏暖。
- **K** 的前 20–30 层变化最大。到 40、50 层时，URU 都是 `#525252`，Render 正视都是 `#343433`；Vox4 还在变暗，50 层为 `#1B1A1A`。
- 在 `n=1.45` 的光滑空气/树脂界面，法向 Fresnel 反射率为 `((n−1)/(n+1))² ≈ 3.37%`，半球余弦加权平均约为 `8.44%`。本项目 `black.csv` 只有吸收，没有散射。白底回光随黑层加厚而衰减后，主要剩界面反射，因此正视和半球积分趋向两个不同的灰度。

以下是上图 **8 bit sRGB 显示色**的平均 ΔE00，按每种墨色的 5 种厚度等权统计。这里只比较模型之间的显示色，不做曝光匹配。黄墨另有 [DS-210 实测对比](yellow.md)。

| 对比 | C | M | Y | K | 全部 20 组 |
|---|---:|---:|---:|---:|---:|
| URU / Render 正视 | 3.23 | 6.32 | 2.52 | 8.93 | 5.25 |
| URU / Vox4 | 3.77 | 6.60 | 9.38 | 14.12 | 8.47 |
| Render 正视 / Vox4 | 5.41 | 8.81 | 9.84 | 5.74 | 7.45 |

## 对齐观察方向后，σ 是否给出一致的颜色？

![半球积分和正视分别与 Adding–Doubling 比较，颜色取自上图及配对渲染，数字来自未量化的光谱](figures/normal.png)

`two_layer_uru.py` 的光谱 CSV 同时给出 `uru` 和 `ur1`，二者均包含界面反射。对应两组检验：

- **URU**：上半球均匀照明，收集整个上半球的反射光。用同一个 `Render/render_voxel.py` 再渲染 8 个倾角。以顶面中心近似横向无限、方位角对称的板，令 `μ = cos θ`，用 8 点 Gauss–Legendre 求积计算 `2 ∫₀¹ [Lₒ(μ)/Lᵢ] μ dμ`。各相机对准顶面中心，视场 1°，32 × 32 像素。权重、视角和各自的渲染保留在原始输出中。
- **UR1**：法向入射、上半球接收。根据光路互易性，在横向均匀的平板上，这也对应均匀漫照明下法向观察的 `Lₒ/Lᵢ`。用正视图中心 64 × 64 像素估计，先平均线性光谱和 XYZ，再编码颜色。

为排除色域裁剪和 8 bit 量化的影响，下表把 Render 辐亮度逐波段除以入射 D65，再对两套反射光谱用相同的 D65、CIE 1931 2° 积分至 XYZ、Lab。`colors.csv` 的 `spectral_de00_*` 是这种色差，`de00_*` 是显示色差。RMSE 为每组 31 个反射率之差的均方根，再对 20 组取平均。

| 对比 | 平均 ΔE00 | 最大 ΔE00 | 平均光谱 RMSE |
|---|---:|---:|---:|
| URU / Render 半球积分 | 0.063 | 0.223 | 0.000589 |
| UR1 / Render 正视 | 0.046 | 0.147 | 0.000549 |

这说明两种算法在本组平板上对同一材料参数的预测一致，不代表 `g=0.4` 是唯一解或已由独立样品验证。仍存在有限板边缘、有限视场、角度求积和蒙特卡洛采样的差异。

## 实验设置

- 每组是一块独立的 50 × 50 mm 实心板。`+Z` 顶层为纯 C/M/Y/K（对应 `blue/red/yellow/black`），10、20、30、40、50 层，厚度 0.14–0.70 mm。下方统一采用 `simulateLayersLight/CMYW2RGB/data/README.md` 中的 **1080 层纯白（15.12 mm）**，不是常数光学厚度或理想白反射面。XY 无纹理，采用 128 × 128 个相同的列、65.024 dpi，Z 保留每个 14 µm 打印层。两种体素渲染共用一个 NPZ，不反转 Z。
- Adding–Doubling 使用外部 `CMYW2RGB/two_layer_uru.py`（iadpython 0.5.3，32 点），与 [Render](../../Render/render_voxel.py) 读取本仓库同一套 [材料 CSV](../../config/Material)，包括 K。31 波段 400–700 nm，HG `g=0.4`，`n=1.45`，层间无空气隙。前者按 σa 和 σs 计算，后者按等价的 σt 和 albedo 计算。
- [场景](top.json)：用上方大矩形灯近似均匀 D65 上半球，辐亮度倍率 1，关闭环境光以免从背面照亮白层，关闭自动测光。实心 `box` 树脂边界，最大深度 4096 以减少厚白层的长路径截断，每波段 256 spp，seed 61000。正视相机在 `+Z`，视场 2°，128 × 128 像素。批次使用 Mitsuba 3.9.1、两张 RTX 4090。
- [Vox4](../../docs/vox4-rendering.md) 取 `v1_black_camera.png`。白墨层已经在体素里，黑背板表示白层下方不再额外反光。Vox4 使用独立的 Stable62 十波段双通量参数、相机标定和固定显示倍率 1.85656，不使用本项目的 σ 或 HG `g`，因此只比较输出颜色。

## 复跑

需要本项目的 CUDA 环境和 Noto Sans CJK 字体。默认从 `~/Projects/simulateLayersLight` 调用其 `.venv/bin/python` 与 `CMYW2RGB/two_layer_uru.py`；可通过 `--simulate-root` 指定其他位置。由本仓库根目录运行：

```bash
uv run --locked --extra vox4-cuda python Experiment/cmyk-layers/run.py \
  --white-layers 1080 --spp 256 --output-dir outputs/cmyk-layers-replay

# 只根据已有原始数据重新计算色差、绘图（无需再次渲染）
uv run --locked --extra vox4-cuda python Experiment/cmyk-layers/run.py \
  --output-dir outputs/cmyk-layers-replay --summarize-only
```

完整运行不覆盖已有目录。默认输出 `outputs/cmyk-layers/`；其中例如 `C10/` 包含 `voxels.npz`、`ad.csv`、`ad.json`、`render/`、`hemi/`、`vox4/` 和实际命令 `run.log`。本目录只保留脚本、场景、汇总 CSV 和无损色卡。
