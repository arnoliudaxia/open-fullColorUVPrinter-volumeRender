# 前向渲染

请从仓库根目录运行下列命令。

所有脚本均可通过 `uv run` 直接执行。网格和体素渲染均固定使用 Mitsuba 的 `independent` 独立随机采样器。`--spp` 可设为任意正整数，例如 `1`、`32`、`100` 或 `128`。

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

预览只从非空气体素提取近似表面，不模拟颜色、透光或光照。若材料表没有空气，整个体积可能显示为实心长方体。细小结构可能在采样中丢失，可将 `--resolution` 从默认 192 提高至 256 或 384。此参数只影响预览网格，不影响最终渲染。

## 光谱体素渲染

`Render/render_voxel.py` 默认使用 `cuda_ad_mono + prbvolpath + hdrfilm` 渲染 4 bit 材料索引体素：

- 固定渲染 400–700 nm、间隔 10 nm 的 31 个单色波段；
- 默认每个波段使用同一个 seed 渲染一次；指定 SPP 检查点后按增量分批渲染；
- 默认 seed 为 `61000`，默认每波段 `64 spp`，默认分辨率为 `512 × 512`；
- 默认关闭环境光，使用随相机移动的矩形 D65 面光源，每个视角独立自动测光；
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

### 渐进式 SPP 检查点

`--spp-checkpoints` 是可选参数，**默认不启用**。不传时只进行原有的单批渲染，不产生中间文件。指定时，`--spp` 仍是总采样预算，检查点是累计采样数。例如：

```bash
uv run Render/render_voxel.py --integrator backward --hide-emitters \
  --width 512 --height 512 --spp 128 \
  --spp-checkpoints 1 2 4 8 16 32 64 128 \
  --output-dir outputs/progressive
```

每个中间检查点**只保存一个 float32 线性 RGB EXR**，不做 sRGB 编码或裁剪，不额外保存 PNG、光谱 NPZ 或逐样本数据。多视角时，以下结构分别位于各视角的输出目录内。

```text
outputs/progressive/
├── spp_001/linear_rgb.exr   # 前 1 个样本的结果
├── spp_002/linear_rgb.exr   # 前 2 个样本的累计均值
├── …
├── spp_064/linear_rgb.exr   # 前 64 个样本的累计均值
├── linear_rgb.exr           # 最终 128 spp，不再重复写 spp_128/
├── rgb.png
├── spectral_rgb.npz
└── …                        # 其余最终输出不变
```

- 检查点必须是 `1` 到 `--spp` 之间的整数，自动排序、去重。可以省略最终值；只指定最终值等同于不启用检查点。
- 每批只计算新增路径，按样本数加权。例如 `--spp 10 --spp-checkpoints 2 7` 实际依次渲染 2、5、3 spp。总路径数不变，但分批调度和写盘会增加耗时。
- 支持三个积分器及多 GPU。多卡分别计算各自波段的线性 RGB 贡献，再相加。自动测光只根据每个视角的最终结果计算一次，所有检查点沿用该视角的最终增益，故中间 EXR 在所有波段完成后统一写出。
- 各批使用从 `--seed` 派生的不同随机序列；分批与单批的最终图像不保证逐像素一致。启用时，`run_metadata.json` 的 `spp_batches` 记录各批的增量、累计采样数和种子，`spp_checkpoints` 列出实际写出的中间级别。要复现实验，请保持检查点列表不变。

### 自定义正向和反向体积路径追踪

| `--integrator` | 路径起点 | 每次体散射时的连接目标 |
| --- | --- | --- |
| `prbvolpath`（默认） | 相机 | Mitsuba 通用积分器的光源采样，支持玻璃外边界 |
| `forward` | 光源 | 连接相机针孔，根据相机响应累加到投影像素 |
| `backward` | 相机 | 采样光源，累加到发射射线的像素 |

`forward` 和 `backward` 共用 `Render/volume_paths.py` 的 4 bit 体素查询、Woodcock 跟踪、HG 散射、俄罗斯轮盘赌以及 GPU 分批逻辑。两者均使用独立的消光采样估计连接段的透射率。不要将 `backward` 与 Mitsuba 的梯度反向传播混淆。以下示例分别渲染到不同目录：

```bash
for mode in forward backward; do
  uv run Render/render_voxel.py --integrator "$mode" --hide-emitters \
    --width 512 --height 512 --spp 256 --seed 61000 \
    --output-dir "outputs/voxel_$mode"
done
```

- 正向：均匀环境光按面积在包围盒六个面采样入射位置，按余弦分布采样朝内方向。矩形灯在灯面采样位置，再对包围盒的可见面做重要性采样。
- 反向：每个像素在像素内抖动采样，生成透视射线。对均匀环境光，按 HG 相函数采样连接方向，相函数与采样概率密度相消。对矩形灯，在灯面均匀采点，计入面积、余弦和距离平方衰减。继续传播的方向另行采样，离开包围盒时不重复计入光源。
- 每视角每波段发射 `width × height × spp` 条路径，正向**不保证每个像素收到相同数量的贡献**。例如 1024²、256 spp 对应每波段 268,435,456 条。噪声与反向模式不同。比较亮度时保持场景一致；有自动测光的场景可给两次渲染都加 `--no-auto-meter`。
- 目前只支持 `null` 外边界、隐藏直接可见光源，以及单一均匀环境光或单个外置矩形面光源。不要加 `--boundary-ior`。只统计至少一次体散射的路径，因此 `--max-depth 1` 为黑图，`--max-depth 2` 仅含单散射。多视角逐视角追踪，共用体素网格。
- CUDA 数值测试：`RUN_FORWARD_CUDA_TESTS=1 uv run python -m unittest discover -s tests -p 'test_forward_volume.py'`。

### 正向面光源重要性采样

选面概率、面积到立体角的换元、通量补偿和验证方法见[面光源重要性采样：如何保持光照积分不变](importance-sampling.md)。

`--integrator forward` 对矩形面光源固定使用包围盒重要性采样（`box`），无需指定发射策略。均匀环境光和逆向追踪不受影响。例如：

```bash
uv run Render/render_voxel.py --integrator forward --hide-emitters \
  --camera-light --no-auto-meter \
  --width 512 --height 512 --spp 256 --seed 61000 \
  --output-dir outputs/forward_box
```

从矩形灯面均匀取点后，`box` 在该点可见的盒面中按 `Aᵢ hᵢ` 选面（面积乘灯点到面的垂距），再在选中的面内均匀采点。令 `S = Σ Aᵢ hᵢ`，两点相距 `r`，则方向 PDF 为 `r³/S`，每条发射路径携带的通量权重为 `L × 灯面积 × max(0, cos θ灯) × S/r³`。背向灯的方向贡献为零；灯点落在包围盒内部或边界时退回余弦发射。

`metadata.json` 的 `lighting.emission_sampling` 记录使用的发射策略。盒面采样避免了许多未命中包围盒的路径，但盒内仍可能是空气。更多路径进入介质会增加每条路径的平均计算量，建议用多种子的方差和耗时一起评估，而非只看固定 spp 的用时。

### 随相机面光源和自动测光

默认场景和网页取景器的默认模板采用以下配置。场景 JSON 同时省略 `environment`、`area_light` 时也使用此默认值：

```json
{
  "environment": {"type": "constant_d65", "scale": 0},
  "area_light": {
    "type": "camera_rectangle_d65",
    "size": [3, 3],
    "scale": 5,
    "auto_meter": true
  }
}
```

面光源位于相机后方，距相机为相机到目标距离的 10%，朝向和上方向与相机一致。宽、高各为体素包围盒最长边的 3 倍。该模式要求环境光为零。取景器导出的 JSON 只保存跟随规则，渲染时按最终机位计算灯的位置。

- 老场景显式指定的环境光或固定 `rectangle_d65` 保持不变。加 `--camera-light` 可临时替换成默认随相机面光源，无需改原文件。
- 自动测光在所有 GPU 的波段合并后执行。用每个视角中 Y > 0 的像素测光，目标是让 CIE Y 中位数达到 0.18，同时尽量让线性 RGB 最大通道的第 99 百分位不超过 0.98。取两者中较小的增益，限制在 1/16 到 16 倍；全黑时用 1 倍。
- 关闭环境光时用单位 D65 作参考白。单灯照明时辐射度正比于灯强，因此将 31 波段统一乘以一个增益即可，无需额外试渲。NPZ、EXR、PNG 都反映调整后的灯强。每个视角的 `metadata.json` 中的 `lighting` 和汇总的 `run_metadata.json` 中的 `lighting_per_view` 记录基础强度、测光增益和等效强度 `effective_scale`。
- 测光会把纯白或纯黑物体往中灰调整。需要比较材料或保持序列亮度一致时，用 `--no-auto-meter` 或将 `auto_meter` 设为 `false`，并固定 `scale`。如需复现一次测光结果，可将其 `effective_scale` 填入场景的 `scale`，关闭测光，不再传 `--camera-light`。

### 多视角光谱渲染

重复传入 `--scene-config` 即可渲染多个视角。默认反向模式下，随相机光源需要为每个视角分别布灯，每个采样批次、每个波段调用 N 次 `mi.render()`，同一 GPU 复用体素网格。固定照明使用 Mitsuba `batch` sensor，每批每波段只调用一次：

```bash
uv run Render/render_voxel.py \
  --voxel-npz path/to/voxel.npz \
  --scene-config path/to/view_00.json \
  --scene-config path/to/view_01.json \
  --scene-config path/to/view_02.json \
  --output-dir path/to/batch_views \
  --width 256 --height 256 --spp 64
```

多视角输出写入以场景配置文件名命名的子目录，例如 `batch_views/view_00/`。所有视角必须使用相同的体积、照明模式和基础光源参数。随相机光源的位姿和测光增益可随视角变化。

输入 NPZ 必须包含：

| 数组 | 要求 |
| --- | --- |
| `material_indices_packed` | `uint8`，形状为 `(Z, Y, ceil(X/2))`，沿 X 轴每字节打包两个 4 bit 材料索引 |
| `shape_zyx` | 原始体素形状 `(Z, Y, X)` |
| `bits_per_index` | 必须为 `4` |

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

### 透明树脂与玻璃外边界

默认体素包围盒使用 `null` BSDF，不发生表面反射或折射。若透明树脂填满整个长方体的剩余空间，可传入 `--boundary-ior 1.50`，让六个外表面使用光滑玻璃（Mitsuba `dielectric`），模拟菲涅耳反射、折射和全反射。外部折射率为 1，内部折射率需为大于 1 的有限值；1.50 是示例值，不是 VeroClear 实测数据。

体内吸收和散射仍由各材料 CSV 控制。例如理想 VeroClear 可使用独立的 `transparent` 索引，并在 `transparent.csv` 中将所有波段的 `sigma_t_per_layer` 和 `albedo` 设为 0。彩色体素仍用各自的光谱。玻璃只作用于**整个包围盒**，不会在树脂与彩色体素之间生成界面。若物体周围是空气而不是透明树脂，启用此选项会额外引入长方体玻璃界面。

### 自动或手动选择 GPU

统一使用 `Render/render_voxel.py`。不传 `--gpus` 时自动使用所有 CUDA 可见设备（最多 31 张，每张至少一个波段）。也可用 `--gpus` 手动指定 1–4 个不同的 GPU 编号。例如：

```bash
uv run Render/render_voxel.py --gpus 0 1 \
  --width 512 --height 512 --spp 64
```

只传 `--gpus 0` 时，所有 31 个波段都在 GPU 0 上按原顺序渲染。传入多卡时，每张卡开启一个独立进程并交错分配波段；单视角和批量视角均可使用。同一采样批次内各波段使用相同 seed，最终图像在合并按波长排序的辐射度后转换为 sRGB。单卡与多卡的输出格式相同，`run_metadata.json` 记录 GPU 波段分配。若设置了 `CUDA_VISIBLE_DEVICES`，`--gpus` 按该列表内的序号选择。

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

单视角时这些文件直接写入 `--output-dir`。多视角时，每个视角写入独立子目录，渲染结束后按 `--scene-config` 的传入顺序生成带视角标签的 `--output-dir/contact_sheet.png`，并在 `--output-dir/run_metadata.json` 保存整批视角的汇总信息。

结束时会打印总墙钟耗时（秒），与 `run_metadata.json` 的 `elapsed_seconds` 对应。它包含 CUDA 初始化、渲染、波段合并、结果写盘及多视角拼图，不是各 GPU 耗时之和。
