# CUDA 3D Gaussian Splatting 渲染器

`render_gaussian_splat.py` 使用 [gsplat](https://github.com/nerfstudio-project/gsplat) 的 CUDA rasterizer 渲染 Graphdeco/Inria 格式的 3DGS PLY。PLY 解析、参数激活和相机数学位于可独立导入的 `gaussian_splatting.py`；该模块本身不依赖 PyTorch。

### 安装

渲染器属于项目的 `cuda` 可选依赖：

```bash
uv sync --extra cuda
```

这会安装项目固定的 CUDA 12.8 PyTorch、`gsplat==1.5.3` 和 `ninja`。gsplat 首次渲染会 JIT 编译 CUDA 扩展；请准备与 PyTorch 构建兼容的 CUDA Toolkit（包括 `nvcc`）和 C++ 编译器。仅运行 Mitsuba 的网格和体素渲染不需要安装此 extra。

### 当前 PLY 支持

渲染器按属性名读取 `binary_little_endian` PLY，支持标准 Graphdeco 字段：

```text
x y z
f_dc_0 ... f_dc_2
f_rest_0 ... f_rest_N
opacity
scale_0 ... scale_2
rot_0 ... rot_3
```

解码约定：

- `f_rest_*` 按 Graphdeco 的 RGB channel-major 顺序恢复为 `(N, K, 3)`；
- `opacity` 使用 sigmoid；
- `scale_*` 使用 exp；
- `rot_*` 是 `(w, x, y, z)` 四元数，并在送入 gsplat 前归一化；
- 每通道 16 个 SH 系数的 PLY 最高为 degree 3。

### 渲染已有模型

把自己的 Graphdeco PLY 放在 `examples/point_cloud.ply`，或编辑 [`examples/gaussian_scene.json`](../examples/gaussian_scene.json) 中的 `gaussians.ply`。相对路径以场景 JSON 所在目录为基准。单视角快速检查：

```bash
uv run --extra cuda python -m utility.render_gaussian_splat \
  --scene-config examples/gaussian_scene.json \
  --output-dir outputs/gs_preview \
  --width 512 --height 512 \
  --device cuda:0 \
  --antialiased
```

渲染 32 个 Fibonacci sphere 视角：

```bash
uv run --extra cuda python -m utility.render_gaussian_splat \
  --scene-config examples/gaussian_scene.json \
  --output-dir outputs/gs_sphere32 \
  --width 256 --height 256 \
  --device cuda:0 \
  --sphere-views 32 \
  --view-batch-size 4 \
  --antialiased
```

每次运行都会在开始写出图像前**递归清空并重建 `--output-dir`**，从而避免旧的 `view_*` 混入新结果。请勿把输入模型或其他需要保留的文件放在输出目录中；脚本会拒绝清空根目录、当前工作目录、用户主目录、符号链接目录，以及包含 scene config/PLY 输入文件的目录。

`--view-batch-size` 控制一次传给 gsplat 的相机数，降低它可以减少显存使用。`--sh-degree 0` 可只检查 DC 颜色，默认使用 PLY 中的最高 SH degree。`--opacity-threshold` 可提前剔除低 opacity Gaussian，默认 `0` 表示不剔除。

### Scene JSON

`normalized_gaussians` 场景示例：

```json
{
  "schema_version": 1,
  "coordinate_space": "normalized_gaussians",
  "gaussians": {
    "ply": "point_cloud.ply",
    "center": [0.0, 0.0, 0.0],
    "rotation_degrees_xyz": [0.0, 0.0, 0.0],
    "longest_extent": 1.0
  },
  "camera": {
    "position": [0.0, 0.0, 2.4],
    "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0],
    "fov_degrees": 32.0
  },
  "background": {"rgb": [1.0, 1.0, 1.0]},
  "environment": {
    "type": "constant",
    "radiance_rgb": [1.0, 1.0, 1.0],
    "scale": 1.0
  },
  "color_space": "srgb"
}
```

PLY 的 Gaussian means 会以其精确 AABB 中心归零，再统一缩放，使最长 mean extent 等于 `longest_extent`；Gaussian scales 乘同一个缩放系数。源 bounds、中心及 uniform scale 都写入 metadata。

当前有意拒绝非零 `rotation_degrees_xyz`：旋转 Gaussian covariance 的同时还必须正确旋转方向性 SH，不能只旋转位置和四元数。

相机使用 OpenCV pinhole 约定：camera `+X` 向右、`+Y` 向下、`+Z` 向前；JSON 中 `fov_degrees` 是垂直 FOV。look-at 转换由工具自动完成。

### 输出

单视角直接写入 `--output-dir`；多视角写入 `view_00/`、`view_01/` 等目录。每个视角包含：

| 文件 | 内容 |
| --- | --- |
| `rgb.png` | 显示用 sRGB PNG |
| `rgb.npz` | `linear_srgb`、`srgb`、未经 clipping 的 `gsplat_rgb` |
| `mask.png` | gsplat accumulated alpha 的灰度预览 |
| `mask.npz` | float32 `coverage` 和阈值化 `binary` |
| `scene_config.json` | 该视角的绝对 PLY 路径和相机配置 |
| `run_metadata.json` | PLY、SH、激活、归一化、相机及耗时信息 |

Graphdeco 通常直接用 8-bit 训练图像数值进行优化，因此示例配置将 gsplat 输出声明为 `"color_space": "srgb"`：PNG 直接使用该值，`linear_srgb` 通过 inverse sRGB transfer function 得到。若模型训练数据已在线性空间中，可改为 `"linear_srgb"`。

`mask.npz["coverage"]` 直接来自 alpha accumulation，不依赖 RGB 或白色背景，适合后续作为颜色优化 mask。

### 当前限制

- 需要 NVIDIA CUDA GPU，不提供对 16 万 Gaussian 可实用的 CPU fallback；
- 当前没有原训练相机文件，只能使用配置中的 look-at/orbit/sphere 相机，不能保证复现训练视角；
- `build_visual_hull_occupancy.py` 支持 `normalized_gaussians` 和 `--required-view-fraction`，可用多视角 alpha mask 构建 Visual Hull；不包含 depth/TSDF 收紧。
