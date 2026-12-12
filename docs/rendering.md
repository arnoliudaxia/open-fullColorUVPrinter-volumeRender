# 前向渲染

请从仓库根目录运行下列命令。

所有脚本均可通过 `uv run` 直接执行。渲染脚本使用 Mitsuba 的 `ldsampler`；`--spp` 必须同时是完全平方数和 2 的幂，例如 `4`、`16`、`64`、`256` 或 `1024`。

## 表面网格渲染（OBJ/GLB）

`Render/render_mesh.py` 默认使用 `cuda_ad_rgb + unlit` 渲染表面网格：相机射线命中第一个可见表面后直接读取 base color，不计算光照、阴影、高光或间接反射，也不受 roughness、metallic、transmission 影响。几何遮挡与抗锯齿保留，背景固定为黑色。使用 `--integrator path` 可恢复原来的物理光照渲染。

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
uv run Render/render_mesh.py \
  --scene-config examples/ColorWheelSaturated/colorwheel_scene.json \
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
uv run Render/render_mesh.py \
  --scene-config examples/fall-guys-trice-skin/trice_scene.json \
  --output-dir outputs/orbit8 \
  --width 128 --height 128 --spp 256 --orbit-views 8
```

使用 Fibonacci sphere 生成近似均匀的球面视角：

```bash
uv run Render/render_mesh.py \
  --scene-config examples/fall-guys-trice-skin/trice_scene.json \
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

## 网页调整体素视角

使用与正式渲染一致的体素、映射、场景和物理尺寸参数生成独立 HTML。示例：

```bash
uv run utility/view_voxel.py \
  --voxel-npz examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz \
  --scene-config examples/Part0OnWhiteNoBlack/part0_layout.json \
  --output outputs/camera.html
```

生成后默认启动本地 HTTP 服务并打开浏览器，地址为 `http://127.0.0.1:8765/`，按 Ctrl+C 停止。`--port` 可更换端口，`--no-browser` 关闭自动打开，`--no-serve` 仅生成离线 HTML。服务只提供取景器页面；如需局域网访问，可在可信网络中指定 `--host 0.0.0.0`，用服务器局域网 IP 访问。

1. 用支持 WebGL 2 的浏览器访问取景器。左键旋转，右键或 Shift + 左键平移，滚轮调整距离，双击恢复初始机位。
2. 选择目标画幅，使用六个轴向按钮、居中适配、水平视场角和画面旋转调整构图。切换画幅会自动重新适配。
3. 下载 JSON，放在例如 `outputs/camera.json`；然后用 `uv run Render/render_voxel.py --scene-config outputs/camera.json --width 512 --height 512` 渲染该样例。画幅不写入 JSON，需用相应的宽高比。自有数据还需传入与预览一致的 NPZ、映射、DPI 和层厚。

预览只从非空气、非零密度的体素提取近似表面，不模拟颜色、透光或光照。若材料表没有空气且未提供密度，整个体积可能显示为实心长方体。细小结构可能在采样中丢失，可将 `--resolution` 从默认 192 提高至 256 或 384。此参数只影响预览网格，不影响最终渲染。

## 光谱体素渲染

`Render/render_voxel.py` 使用 `cuda_ad_mono + prbvolpath + hdrfilm` 渲染 4 bit 材料索引体素：

- 固定渲染 400–700 nm、间隔 10 nm 的 31 个单色波段；
- 每个波段使用同一个 seed 渲染一次，不进行多 seed 或 MAD 聚合；
- 默认 seed 为 `61000`，默认每波段 `64 spp`，默认分辨率为 `512 × 512`；
- 相机、体积变换、D65 环境光和可选矩形 D65 面光源来自场景 JSON；
- 材料的光谱消光系数和反照率来自 `config/Material/`；
- 使用 `utility/color.py` 按 D65/CIE 将 31 波段辐射度转换为 sRGB。

默认输入位于 `examples/Part0OnWhiteNoBlack/`；也可显式指定：

```bash
uv run Render/render_voxel.py \
  --voxel-npz examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz \
  --scene-config examples/Part0OnWhiteNoBlack/part0_layout.json \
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

### 材料映射与物理尺寸

渲染时使用与生成 NPZ 时一致的材料映射。例如，索引 `0` 在[默认映射](../config/Material/material_index.json)中表示白色，在 [DIY 映射](../config/Material/diy_material_index.json)中表示空气。渲染 DIY 转换器生成的 NPZ 时，需指定 `--material-map config/Material/diy_material_index.json`。使用 `--material-dir` 可指定光谱 CSV 目录。

详见 [DIY 打印机体素数据说明](diy-printer-voxel-data.md)和 [4 bit 材料索引体素格式](../config/VOXEL_FORMAT.md)。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--xy-dpi` | 300 | X、Y 方向共用的打印分辨率 |
| `--x-dpi` | 继承 `--xy-dpi` | 单独指定 X 方向分辨率 |
| `--y-dpi` | 继承 `--xy-dpi` | 单独指定 Y 方向分辨率 |
| `--layer-thickness-um` | 14 | 实际几何层厚（µm） |
| `--material-reference-layer-um` | 继承实际层厚 | 材料光谱标定层厚（µm） |
| `--scene-units-per-mm` | 1.0 | 每毫米对应的场景单位数 |

对于形状为 `(Z, Y, X)` 的体素数组，三个方向的物理尺寸（mm）为：

```text
Lx = X × 25.4 / DPIx
Ly = Y × 25.4 / DPIy
Lz = Z × layer_thickness_um / 1000
```

材料标定层厚用于换算消光系数，不改变几何尺寸。例如，实际层厚为 22 µm、光谱按 14 µm 标定时，使用 `--layer-thickness-um 22 --material-reference-layer-um 14`。

可用 `--max-depth` 设置路径深度。使用 `--hide-emitters` 可隐藏相机直接看到的环境光或面光源，但光源仍会继续照亮体素。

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
| `run_metadata.json` | 输入、几何、逐波段耗时、总耗时 `elapsed_seconds` 和完整运行参数 |

单视角时这些文件直接写入 `--output-dir`。batch 多视角时，每个视角写入独立子目录，渲染结束后按 `--scene-config` 的传入顺序生成带视角标签的 `--output-dir/contact_sheet.png`，并在 `--output-dir/run_metadata.json` 保存整批视角的汇总信息。

结束时会打印总墙钟耗时（秒），与 `run_metadata.json` 的 `elapsed_seconds` 对应。它包含 CUDA 初始化、渲染、波段合并、结果写盘及多视角拼图，不是各 GPU 耗时之和。
