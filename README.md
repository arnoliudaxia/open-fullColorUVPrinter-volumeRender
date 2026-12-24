# Open FullColor UV Printer · Volume Render

将材料索引体素渲染成全彩 UV 打印件的预览。渲染器读取 4 bit 材料索引和各材料的光谱数据，用 Mitsuba 逐波段计算光在体积中的传播，再将 31 个波段转换为 sRGB。

同一份体素也可用 [Vox4 Stable62](docs/vox4-rendering.md) 生成六视角黑白底正交预览，支持 CPU 和 CUDA。本仓库也提供 OBJ/GLB 表面渲染（颜色与轮廓参考）。本仓库不提供逆向材料优化、 J55 切片导出或 GCVF 打包。

## 工作流

```text
BMP 掩码 ZIP ─┐
              ├─→ 4 bit 材料索引 NPZ ─→ 网页选视角 ─→ 场景 JSON
PNG 颜色切片 ─┘

体素 NPZ + 场景 JSON + 材料映射与光谱 CSV ─→ 光谱体渲染 ─→ sRGB 预览

OBJ / GLB ─→ 表面渲染 ─→ RGB + 轮廓 mask
```

首次渲染新模型时，建议先用[网页取景器](#网页取景器)确认构图，再做光谱渲染。已有满意的场景 JSON 时，可跳过取景步骤。

## 快速开始

环境：Linux x86-64、[uv](https://docs.astral.sh/uv/)、支持 CUDA 的 NVIDIA GPU 和驱动。项目使用 Python 3.13，由 uv 管理。Mitsuba 渲染入口目前固定使用 CUDA；PNG 和 BMP 切片转换可在 CPU 上运行。

在仓库根目录执行：

```bash
uv sync

# 随仓 4 bit 体素样例 → outputs/voxel/rgb.png
uv run Render/render_voxel.py --width 128 --height 128 --spp 16

# 同一份 4 bit 体素 → 六个正交视角、黑白底 → outputs/vox4/contact_sheet.png
uv run --extra vox4-cuda python Render/vox4/render_voxel.py --device cuda

# 随仓 OBJ + 贴图样例 → outputs/mesh/rgb.png 和 mask.png
uv run Render/render_mesh.py --width 128 --height 128 --spp 16

# 回归测试（表面渲染测试需要 CUDA）
uv run python -m unittest discover -s tests -v
```

## 网页取景器

**1. 预览外形。** 以随仓体素为例，运行以下命令后自动打开 [本地取景器](http://127.0.0.1:8765/)。这一步不计算光谱。

```bash
uv run utility/view_voxel.py \
  --voxel-npz examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz \
  --scene-config examples/Part0OnWhiteNoBlack/part0_layout.json
```

**2. 选择机位。** 先选画幅，再用左键旋转、右键平移、滚轮缩放。点击「下载场景」，将下载的 JSON 放到仓库的 `outputs/camera.json`。按 Ctrl+C 停止服务。

**3. 用选定机位渲染。** 以下命令使用默认样例并从场景 JSON 读取画幅，按指定宽度自动计算高度。先用低采样检查效果，确认后再提高分辨率和采样数。

```bash
uv run Render/render_voxel.py --scene-config outputs/camera.json \
  --width 256 --spp 16 --output-dir outputs/preview

uv run Render/render_voxel.py --scene-config outputs/camera.json \
  --width 1024 --spp 256 --output-dir outputs/final
```

取景器复制或下载的 JSON 会保存 `camera.aspect_ratio`（如 `"16:9"`），不包含体素路径、材料映射、DPI 或层厚。旧场景未保存比例时，请同时指定 `--width` 和 `--height`。使用自己的模型时，取景和渲染要传入相同的数据与物理尺寸参数。详见[网页调整体素视角](docs/rendering.md#网页调整体素视角)。

Mitsuba 体素渲染**默认启用树脂与空气之间的介质 BSDF**，相当于 `--boundary-shape voxel --boundary-ior 1.5 --max-depth 96`。用 `--no-boundary` 关闭界面反射与折射；要复现旧默认值，再加 `--max-depth 12`。体素面检测的近似与限制见[树脂与空气界面](docs/rendering.md#树脂与空气界面)。

渲染沿用场景照明，默认使用相机后方的 D65 矩形灯，按视角自动测光。用 `--light environment` 选择环境光，或用 `--light area` 选择矩形灯。默认两者均从相机反向追踪；仅在 `--no-boundary` 下，矩形灯改用正向追踪。场景同时开启两种光源时必须二选一。比较材料时可用 `--no-auto-meter` 固定灯强。详见[体素光源选择](docs/rendering.md#体素光源选择)。

想在一次渲染中比较不同采样数，可加 `--spp 128 --spp-checkpoints 1 4 16 64`。中间结果只保存线性 RGB EXR，默认不启用。详见[渐进式 SPP 检查点](docs/rendering.md#渐进式-spp-检查点)。

## 使用自己的体素数据

- **材料映射**：渲染时要使用与生成 NPZ 时相同的映射。例如，白色在[默认映射](config/Material/material_index.json)中的索引为 `0`，在 [DIY 映射](config/Material/diy_material_index.json)中的索引为 `4`。渲染 DIY 转换器生成的 NPZ 时，请指定 `--material-map config/Material/diy_material_index.json`。
- **多视角预览**：给 `Render/render_voxel.py` 传入多个场景配置后，渲染器会按输入顺序将各视角的 RGB 图像拼成带标签的 `<输出目录>/contact_sheet.png`。详见[渲染命令](docs/rendering.md)。

## 目录与脚本

`[入口]` 可直接运行，`[模块]` 由其他脚本导入，`[测试]` 由 `unittest` 运行。目录树省略部分样例文件。

```text
.
├── Render/
│   ├── scene_layout.py                    [模块] 读取并校验体素场景 JSON，处理相机、体积变换和光源配置。
│   ├── metering.py                        [模块] 从前景亮度和高光计算光源增益。
│   ├── checkpoints.py                     [模块] 按增量累计 SPP 并合并各 GPU 的线性 RGB 检查点。
│   ├── render_voxel.py                    [入口] 默认用全部可见 GPU 渲染 31 个波段；支持手动选卡，按视角独立渲染，输出光谱和 sRGB 图像。
│   ├── vox4/render_voxel.py               [入口] 用 Stable62 十波段双通量模型生成打印预览。
│   ├── dielectric.py                      [模块] 追踪解析外壳和体素界面的介质反射与折射。
│   ├── voxel_boundary.py                  [模块] 从 Woodcock 采样端点检测空气与树脂之间的界面。
│   ├── _voxel_renderer.py                 [模块] 读取材料索引与光谱、构建 Mitsuba 场景、渲染并导出结果。
│   └── render_mesh.py                     [入口] 渲染 OBJ 纹理、顶点色或 GLB；默认直接输出底色，也可启用光照，并生成抗锯齿轮廓 mask。
├── utility/
│   ├── view_voxel.py                      [入口] 从体素 NPZ 生成离线网页取景器，导出场景 JSON。
│   ├── bmp_zip_to_render_voxel.py         [入口] 读取逐层 BMP 掩码 ZIP，忽略支撑，用共享 DIY 映射输出材料索引 NPZ 和元数据。
│   ├── pngs_to_render_voxel.py            [入口] 将材料色 PNG 切片映射并打包为 4 bit 材料索引 NPZ，同时输出颜色映射报告。
│   ├── contact_sheet.py                   [模块] 按输入顺序拼接多视角预览，保留图像宽高比并标注视角。
│   └── color.py                           [模块] 按 D65/CIE 将光谱辐射度转换为 XYZ，再转换为 sRGB。
├── config/
│   ├── Material/                          材料索引映射及各材料的光谱 CSV。
│   └── Scene/                             体素场景布局配置。
├── Data/                                  本地数据目录，不随仓库分发；DIY 三棱锥样例需自行准备。
├── Experiment/                            实验报告、汇总指标、配置和压缩对比图。
├── examples/
│   ├── ColorWheelSaturated/               默认网格渲染样例：OBJ、贴图和场景 JSON。
│   ├── Part0OnWhiteNoBlack/               默认体素渲染样例：材料索引 NPZ 和场景 JSON。
│   └── fall-guys-trice-skin/              多视角网格渲染样例。
├── tests/
│   ├── test_bmp_zip_to_render_voxel.py    [测试] 验证 BMP 层序、掩码极性、材料合并、打包和重叠报错。
│   ├── test_contact_sheet.py              [测试] 验证拼图顺序、宽高比和空白格。
│   ├── test_render_voxel_gpu_dispatch.py  [测试] 验证 GPU 选择、1–4 卡波段划分和光谱合并。
│   └── test_render_mesh.py                [测试] 验证无光照底色、纹理与顶点色、轮廓以及光照模式。
└── docs/                                  命令示例、输入输出格式说明。
```

## 文档

- [渲染命令与输入输出](docs/rendering.md)
- [Vox4：Stable62 六视角打印预览](docs/vox4-rendering.md)
- [CMYKW 材料光谱联合反演](Experiment/joint-fit/README.md) · [离线实验报告](Experiment/joint-fit/results/index.html)
- [J850 色轮：实拍、Vox4、介质边界与路径深度对照实验](Experiment/colorwheel-j850/README.md)
- [变色龙 vox4：单卡耗时、采样器和重要性采样对照实验](Experiment/chameleon-vox4/README.md)
- [从 GCVF 切片到光谱体渲染](docs/gcvf-rendering.md)
- [DIY 打印机体素数据说明与三棱锥样例](docs/diy-printer-voxel-data.md)
- [4 bit 体素 NPZ 格式与 PNG 切片转换](config/VOXEL_FORMAT.md)
