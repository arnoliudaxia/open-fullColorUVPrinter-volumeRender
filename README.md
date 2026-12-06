# Open FullColor UV Printer · Volume Render

将材料索引体素渲染成全彩 UV 打印件的预览。渲染器读取 4 bit 材料索引和各材料的光谱数据，用 Mitsuba 逐波段计算光在体积中的传播，再将 31 个波段转换为 sRGB。

本仓库也提供 OBJ/GLB 表面渲染（颜色与轮廓参考）、3D Gaussian Splatting 渲染和占用体生成。**不包含**逆向材料优化、J55 切片导出或 GCVF 打包。

## 快速开始

环境：Linux x86-64、[uv](https://docs.astral.sh/uv/)、支持 CUDA 的 NVIDIA GPU 和驱动。项目使用 Python 3.13，由 uv 管理。Mitsuba 渲染入口目前固定使用 CUDA；PNG 转换和占用体生成可在 CPU 上运行。

在仓库根目录执行：

```bash
uv sync

# 随仓 4 bit 体素样例 → outputs/voxel/rgb.png
uv run Render/render_voxel.py --width 128 --height 128 --spp 16

# 随仓 OBJ + 贴图样例 → outputs/mesh/rgb.png 和 mask.png
uv run Render/test/render_mesh.py --width 128 --height 128 --spp 16

# 回归测试（表面渲染测试需要 CUDA）
uv run python -m unittest discover -s tests -v
```

## 目录与脚本

`[入口]` 可直接运行，`[模块]` 由其他脚本导入，`[测试]` 由 `unittest` 运行。目录树省略部分样例文件。

```text
.
├── Render/
│   ├── scene_layout.py                [模块] 读取并校验体素场景 JSON，处理相机、体积变换和光源配置。
│   ├── render_voxel.py                [入口] 默认用全部可见 GPU 渲染 31 个波段；支持手动选卡和多视角批处理，输出光谱和 sRGB 图像。
│   ├── _voxel_renderer.py            [模块] 读取材料索引与光谱、构建 Mitsuba 场景、渲染并导出结果。
│   └── test/                         表面渲染、占用体生成和样例
│       ├── render_mesh.py             [入口] 渲染 OBJ 纹理、顶点色或 GLB；默认直接输出底色，也可启用光照，并生成抗锯齿轮廓 mask。
│       ├── build_mesh_occupancy.py    [入口] 对封闭 OBJ/GLB 做射线奇偶判定，生成打印分辨率的占用体，可附带表面壳层掩码。
│       ├── build_visual_hull_occupancy.py
│       │                              [入口] 从多视角轮廓 mask 雕刻 Visual Hull，适用于非水密网格或 3DGS，输出占用体 NPZ。
│       └── example/                   体素 NPZ 和配套场景 JSON，可直接用于试跑。
├── utility/
│   ├── bmp_zip_to_render_voxel.py     [入口] 读取逐层 BMP 掩码 ZIP，输出材料索引 NPZ、材料映射和 DPI 元数据。
│   ├── pngs_to_render_voxel.py        [入口] 将材料色 PNG 切片映射并打包为 4 bit 材料索引 NPZ，同时输出颜色映射报告。
│   ├── render_gaussian_splat.py      [入口] 使用 CUDA gsplat 渲染 Graphdeco PLY，输出单视角或多视角的 RGB 与透明度 mask。
│   ├── gaussian_splatting.py         [模块] 解析 3DGS PLY，解码高斯参数，并提供模型归一化和相机计算。
│   └── color.py                      [模块] 按 D65/CIE 将光谱辐射度转换为 XYZ，再转换为 sRGB。
├── config/
│   ├── Material/                     材料索引映射及各材料的光谱 CSV。
│   └── Scene/                        体素场景布局配置。
├── Data/DIY-CMY渐变三棱锥/            DIY 打印切片、场景配置及本地渲染结果。
├── examples/                         3DGS 场景模板；需自备 PLY。
├── tests/
│   ├── test_bmp_zip_to_render_voxel.py [测试] 验证 BMP 层序、掩码极性、材料合并、打包和重叠报错。
│   ├── test_render_voxel_gpu_dispatch.py [测试] 验证 GPU 选择、1–4 卡波段划分和光谱合并。
│   ├── test_render_mesh.py            [测试] 验证无光照底色、纹理与顶点色、轮廓以及光照模式。
│   └── test_gaussian_splatting.py     [测试] 验证 PLY 解码、相机投影、模型归一化和输出目录保护。
└── docs/                             命令示例、输入输出格式与可选依赖说明。
```

占用体 NPZ 只描述几何，不能直接替代 `render_voxel.py` 所需的材料索引 NPZ。

## 文档

- [渲染命令、输入输出与 occupancy 生成](docs/rendering.md)
- [DIY 打印机体素数据说明与三棱锥样例](docs/diy-printer-voxel-data.md)
- [4 bit 体素 NPZ 格式与 PNG 切片转换](config/VOXEL_FORMAT.md)
- [3D Gaussian Splatting（可选 CUDA 依赖）](docs/gaussian-splatting.md)

## 来源

代码提取自 `simulateLayersLight` 工作区（基于 `28237d3`，包含当时尚未提交的表面渲染修改与回归测试），光谱体素渲染入口为 `Render/render_voxel.py`，其余 `Render/test/` 入口路径不变。本次提取没有添加许可证；发布前请确认代码、模型及贴图各自的授权。
