# 前向渲染与占用体工具

请从仓库根目录运行下列命令。

所有脚本均可通过 `uv run` 直接执行。渲染脚本使用 Mitsuba 的 `ldsampler`；`--spp` 必须同时是完全平方数和 2 的幂，例如 `4`、`16`、`64`、`256` 或 `1024`。

## 3D Gaussian Splatting PLY

Graphdeco 格式的 3DGS PLY 使用 `utility/render_gaussian_splat.py` 和 CUDA gsplat 渲染。请自备 PLY；安装、场景配置和输出说明参见 [3D Gaussian Splatting](gaussian-splatting.md)。

## 表面网格渲染（OBJ/GLB）

`Render/test/render_mesh.py` 默认使用 `cuda_ad_rgb + unlit` 渲染表面网格：相机射线命中第一个可见表面后直接读取 base color，不计算光照、阴影、高光或间接反射，也不受 roughness、metallic、transmission 影响。几何遮挡与抗锯齿保留，背景固定为黑色。使用 `--integrator path` 可恢复原来的物理光照渲染。

场景 JSON 使用 `normalized_mesh` 坐标空间，提供网格归一化参数、相机、恒定环境光和材质参数；为兼容现有配置，unlit 模式仍读取并校验环境光和材质字段，但不使用它们计算光照。每个视角还会通过独立的 primary-ray hit integrator 输出抗锯齿轮廓 mask；mask 只取决于网格覆盖范围，不受材质颜色和灯光影响，也不要求网格水密。

颜色按 sRGB → 线性 RGB → sRGB PNG 的流程处理，不额外做曝光或色调映射。纹理内部的烘焙阴影不会被去除；纹理过滤和轮廓抗锯齿仍可能产生混合颜色。

### 支持的网格与颜色来源

- OBJ 纹理：使用 `mesh.obj` 和 `mesh.texture` 指定模型及 bitmap 贴图。未填写 `mesh.color_source` 时默认使用此模式。
- OBJ 顶点色：设置 `mesh.color_source` 为 `"vertex_color"`。OBJ 顶点必须使用 `v x y z r g b` 格式，颜色范围为 `[0, 1]`；渲染器会将 sRGB 顶点色转换为线性 RGB。面可以携带纹理或法线索引，多边形会以 triangle fan 方式三角化。
- GLB：使用 `mesh.glb` 指定文件。渲染器会读取 glTF 网格及 PBR base color、metallic、roughness 和 transmission 信息。

OBJ 纹理网格的 `mesh` 配置示例：

```json
{
  "obj": "color.obj",
  "texture": "OOO.png",
  "center": [0.0, 0.0, 0.0],
  "rotation_degrees_xyz": [0.0, 0.0, 0.0],
  "longest_extent": 1.0
}
```

OBJ 顶点色模式只需用以下字段替换贴图字段：

```json
{
  "obj": "colored.obj",
  "color_source": "vertex_color"
}
```

GLB 模式使用：

```json
{
  "glb": "model.glb",
  "center": [0.0, 0.0, 0.0],
  "rotation_degrees_xyz": [0.0, 0.0, 0.0],
  "longest_extent": 1.0
}
```

### 单视角示例

```bash
uv run Render/test/render_mesh.py \
  --scene-config Render/test/ColorWheelSaturated/colorwheel_scene.json \
  --output-dir outputs/colorwheel \
  --width 512 --height 512 --spp 64 --seed 61000
```

常用选项：

- `--integrator unlit|path`：默认 `unlit`，直接输出底色；`path` 启用物理光照。
- `--max-depth`：路径最大深度，默认 `12`，仅 `path` 模式生效。
- `--show-emitters`：让环境发光体直接对相机可见，仅 `path` 模式生效；默认隐藏发光体。
- `--width`、`--height`、`--spp`、`--seed`：设置分辨率和采样参数。

### 多视角示例

围绕相机目标沿水平轨道均匀渲染：

```bash
uv run Render/test/render_mesh.py \
  --scene-config Render/test/fall-guys-trice-skin/trice_scene.json \
  --output-dir outputs/orbit8 \
  --width 128 --height 128 --spp 256 --orbit-views 8
```

使用 Fibonacci sphere 生成近似均匀的球面视角：

```bash
uv run Render/test/render_mesh.py \
  --scene-config Render/test/fall-guys-trice-skin/trice_scene.json \
  --output-dir outputs/sphere16 \
  --width 128 --height 128 --spp 256 --sphere-views 16
```

`--orbit-views` 和 `--sphere-views` 不能同时大于 `1`。多视角结果分别写入 `view_00/`、`view_01/` 等子目录。

### 表面渲染输出

单视角输出目录或每个多视角子目录包含：

| 文件 | 内容 |
| --- | --- |
| `linear_rgb.exr` | float32 线性 RGB 图像 |
| `rgb.png` | 经过 sRGB 编码的显示图像 |
| `rgb.npz` | `linear_srgb` 和 `srgb` 数组 |
| `mask.exr` | float32 抗锯齿表面覆盖率，范围 `[0, 1]` |
| `mask.png` | 8 bit 灰度轮廓图，黑色为背景、白色为网格 |
| `mask.npz` | `coverage` float32 覆盖率和以 `0.5` 阈值生成的 `binary` mask |
| `scene_config.json` | 本次视角配置；资源路径已转换为绝对路径 |
| `run_metadata.json` | 渲染参数、相机、材质、网格和耗时等元数据 |

## 光谱体素渲染

`Render/render_voxel.py` 使用 `cuda_ad_mono + prbvolpath + hdrfilm` 渲染 4 bit 材料索引体素：

- 固定渲染 400–700 nm、间隔 10 nm 的 31 个单色波段；
- 每个波段使用同一个 seed 渲染一次，不进行多 seed 或 MAD 聚合；
- 默认 seed 为 `61000`，默认每波段 `64 spp`，默认分辨率为 `512 × 512`；
- 相机、体积变换、D65 环境光和可选矩形 D65 面光源来自场景 JSON；
- 材料的光谱消光系数和反照率来自 `config/Material/`；
- 使用 `utility/color.py` 按 D65/CIE 将 31 波段辐射度转换为 sRGB。

默认输入位于 `Render/test/example/`；也可显式指定：

```bash
uv run Render/render_voxel.py \
  --voxel-npz Render/test/example/part0OnWhiteNoBlack.npz \
  --scene-config Render/test/example/part0_layout.json \
  --output-dir outputs/voxel \
  --seed 61000 \
  --spp 64 \
  --width 512 \
  --height 512
```

重复传入 `--scene-config` 会启用 Mitsuba `batch` sensor，将多个视角在水平方向拼接后同时渲染。每个波长只调用一次 `mi.render()`，因此 6 个视角仍然只进行 31 次单色 batch 渲染，而不是 186 次独立渲染：

```bash
uv run Render/render_voxel.py \
  --voxel-npz path/to/voxel.npz \
  --scene-config path/to/view_00.json \
  --scene-config path/to/view_01.json \
  --scene-config path/to/view_02.json \
  --output-dir path/to/batch_views \
  --width 256 --height 256 --spp 64
```

多视角输出写入以场景配置文件名命名的子目录，例如 `batch_views/view_00/`。所有 batch 布局必须具有相同的体积、环境光和面光源设置，只允许相机不同。

输入 NPZ 必须包含：

| 数组 | 要求 |
| --- | --- |
| `material_indices_packed` | `uint8`，形状为 `(Z, Y, ceil(X/2))`，沿 X 轴每字节打包两个 4 bit 材料索引 |
| `shape_zyx` | 原始体素形状 `(Z, Y, X)` |
| `bits_per_index` | 必须为 `4` |
| `density` | 可选 float32 数组，形状为 `(Z, Y, X)`，范围 `[0, 1]`；用于缩放 `sigma_t` |

可通过 `--material-map`、`--material-dir`、`--xy-dpi`、`--layer-thickness-um`、`--scene-units-per-mm` 和 `--max-depth` 覆盖材料、物理尺寸及路径深度设置。非等距切片可用 `--x-dpi`、`--y-dpi` 分别覆盖 XY DPI；若光谱 CSV 的标定层厚不同于体素层厚，可用 `--material-reference-layer-um` 单独指定。使用 `--hide-emitters` 可隐藏相机直接看到的环境光或面光源，但光源仍会继续照亮体素。

### 自动或手动选择 GPU

统一使用 `Render/render_voxel.py`。不传 `--gpus` 时自动使用所有 CUDA 可见设备（最多 31 张，每张至少一个波段）。也可用 `--gpus` 手动指定 1–4 个不同的 GPU 编号。例如：

```bash
uv run Render/render_voxel.py --gpus 0 1 \
  --width 512 --height 512 --spp 64
```

只传 `--gpus 0` 时，所有 31 个波段都在 GPU 0 上按原顺序渲染。传入多卡时，每张卡开启一个独立进程并交错分配波段；单视角和批量视角均可使用。每个波段仍使用同一 seed，合并按波长排序的辐射度后才转换为 sRGB。单卡与多卡的输出格式相同，`run_metadata.json` 记录 GPU 波段分配。若设置了 `CUDA_VISIBLE_DEVICES`，`--gpus` 按该列表内的序号选择。

每张卡都必须能装下完整体素网格，双卡不会增加单个体数据可用的显存。低分辨率的小任务可能因进程启动和交换数据而更慢。

### 体素渲染输出

| 文件 | 内容 |
| --- | --- |
| `rgb.png` | 显示用 sRGB 图像 |
| `linear_rgb.exr` | float32 线性 sRGB 图像 |
| `mono31_single_seed.npz` | 31 波段辐射度、参考白、XYZ、线性及编码后的 sRGB |
| `spectral_rgb.npz` | 波长、辐射度、XYZ、线性及编码后的 sRGB |
| `metadata.json` | 相机和核心渲染设置 |
| `run_metadata.json` | 输入、几何、逐波段耗时和完整运行参数 |

单视角时这些文件直接写入 `--output-dir`；batch 多视角时，每个视角写入独立子目录，并在 `--output-dir/run_metadata.json` 保存整批视角的汇总信息。

当前正式方案采用固定单波长的 `cuda_ad_mono + prbvolpath`。关于 `prbvolpath`、`volpathmis` 与 `specfilm` 的差异和选择依据，参见 [`.prbvolpathAndVolpathmis.md`](../Render/test/.prbvolpathAndVolpathmis.md)。

## 从封闭网格生成 occupancy

`Render/test/build_mesh_occupancy.py` 从场景 JSON 指定的封闭 OBJ 或 GLB 网格生成打印分辨率的初始占用体。内部区域通过沿体素 Z 轴的 even-odd 三角网格射线判定得到，而不是使用凸包近似。

示例：

```bash
uv run Render/test/build_mesh_occupancy.py \
  --scene-config Render/test/fall-guys-trice-skin/trice_scene.json \
  --output outputs/initial_occupancy.npz \
  --bbox-longest-edge-cm 5.0 \
  --xy-dpi 300 \
  --layer-thickness-um 14 \
  --active-shell-depth-mm 0.8
```

主要参数：

- `--bbox-longest-edge-cm`：网格最长边对应的实际厘米数；
- `--xy-dpi`：XY 打印分辨率；
- `--layer-thickness-um`：Z 方向层厚；
- `--active-shell-depth-mm`：可选；传入时限制后续优化使用的内部表面壳层深度，省略时所有占据体素均为 active；
- `--occupancy-min`、`--occupancy-max`：网格外部和内部的占用值，默认分别为 `0` 和 `1`。

输出 NPZ 包含：

- `occupancy`：形状为 `(Z, Y, X)` 的 float32 占用体；
- `active_shell_mask`：后续优化使用的布尔 active 掩码；省略壳层深度时等于全部占据区域；
- `surface_distance_mm`：与 `occupancy` 同为 `(Z, Y, X)` 的 float32 数组，记录每个占据体素中心到最近外部体素中心的各向异性欧氏距离（毫米），外部体素为 `0`；
- `shape_zyx`、体素间距、物理尺寸、场景尺寸、网格方向和中心；
- `initialization_json`：生成方式和参数记录。

occupancy 表示几何占用情况，不是 `render_voxel.py` 所需的材料索引 NPZ。由占用体求解材料分配的优化程序不在本仓库中。

## 从多视角 mask 生成 Visual Hull occupancy

对于非水密或拓扑有缺陷的网格，可使用 `Render/test/build_visual_hull_occupancy.py`。它不执行网格内外判断，而是把打印分辨率的体素中心投影到各个视角；默认只保留投影在所有轮廓内的体素。以下命令使用上面球面多视角示例的输出。

```bash
uv run Render/test/build_visual_hull_occupancy.py \
  --scene-config Render/test/fall-guys-trice-skin/trice_scene.json \
  --view-dir outputs/sphere16 \
  --bbox-longest-edge-cm 5.0 \
  --xy-dpi 300 \
  --layer-thickness-um 14 \
  --active-shell-depth-mm 0.8 \
  --mask-threshold 0.01 \
  --mask-dilation-pixels 1 \
  --output outputs/initial_visual_hull_occupancy_5cm.npz
```

`--view-dir`（兼容旧名 `--mesh-view-dir`）下必须存在 `view_*/scene_config.json` 和 `view_*/mask.npz`。输入 scene 可以是 `normalized_mesh` 或 `normalized_gaussians`。`--mask-threshold` 把抗锯齿 coverage 转为前景，`--mask-dilation-pixels` 在 carving 前保守地扩张轮廓，避免因像素离散化削掉模型边缘。对于有坏视角或 alpha 缺口的 GS，可用 `--required-view-fraction 0.95` 要求 95% 视角投票通过，而不是严格相交全部视角。输出 NPZ 与 `build_mesh_occupancy.py` 保持相同字段约定。

Visual Hull 不依赖水密性，但只能恢复多个轮廓的交集，无法重建任何视角都没有体现的凹陷。增加视角数量通常可以收紧外壳；本工具不使用深度或 TSDF 进一步收紧外壳。
