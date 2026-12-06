# Open FullColor UV Printer · Volume Render

将材料索引体素渲染成全彩 UV 打印件的预览。渲染器读取 4 bit 材料索引和各材料的光谱数据，用 Mitsuba 逐波段计算光在体积中的传播，再将 31 个波段转换为 sRGB。

本仓库也提供 OBJ/GLB 表面渲染（颜色与轮廓参考）、3D Gaussian Splatting 渲染和占用体生成。**不包含**逆向材料优化、J55 切片导出或 GCVF 打包。

## 快速开始

环境：Linux x86-64、[uv](https://docs.astral.sh/uv/)、支持 CUDA 的 NVIDIA GPU 和驱动。项目使用 Python 3.13，由 uv 管理。Mitsuba 渲染入口目前固定使用 CUDA；PNG 转换和占用体生成可在 CPU 上运行。

在仓库根目录执行：

```bash
uv sync

# 随仓 4 bit 体素样例 → outputs/voxel/rgb.png
uv run Render/test/render_voxel.py --width 128 --height 128 --spp 16

# 随仓 OBJ + 贴图样例 → outputs/mesh/rgb.png 和 mask.png
uv run Render/test/render_mesh.py --width 128 --height 128 --spp 16

# 回归测试（表面渲染测试需要 CUDA）
uv run python -m unittest discover -s tests -v
```

## 文档

- [渲染命令、输入输出与 occupancy 生成](docs/rendering.md)
- [4 bit 体素 NPZ 格式与 PNG 切片转换](config/VOXEL_FORMAT.md)
- [3D Gaussian Splatting（可选 CUDA 依赖）](docs/gaussian-splatting.md)

## 来源

代码提取自 `simulateLayersLight` 工作区（基于 `28237d3`，包含当时尚未提交的表面渲染修改与回归测试），保留了原来的 `Render/test/` 入口路径。本次提取没有添加许可证；发布前请确认代码、模型及贴图各自的授权。
