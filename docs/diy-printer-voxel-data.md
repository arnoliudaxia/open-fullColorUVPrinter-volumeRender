# DIY 打印机体素数据说明

DIY 打印机用逐层的 **材料掩码** 描述体素：每层有 8 张 BMP，每张对应一个材料通道。它不是一张 RGB 彩图；要先把同层的掩码合成材料索引，再用材料的光谱数据渲染。

## 输入 ZIP 格式

- ZIP 根目录可用 `config.json` 的 `xdpi` / `ydpi`，也可在没有 `config.json` 时使用 `metadata.json` 的 `requested_dpi`。如果后者含 `spacing_mm`，转换器会记录其 Z 层厚；渲染时仍需用 `--layer-thickness-um` 显式传入。
- 层目录从 `1/` 开始连续编号，每层需有 `1.bmp` 到 `8.bmp` 中除 `3.bmp` 外的通道，参与转换的 BMP 都是同尺寸的 1 bit 图像。
- 黑像素表示该通道喷印材料，白像素表示该通道未激活。所有通道均未激活的位置为空气（零消光）；透明材料与空气并不等同。
- 转为 `(Z, Y, X)` 体素数组时，第 1 层对应 `z=0`，BMP 底行对应 `y=0`。

| BMP | 材料 | DIY 索引 | 使用的光谱文件 |
| --- | --- | ---: | --- |
| 无材料通道激活 | 空气 | 0 | 无 |
| `1.bmp` | 青 C | 1 | `blue.csv`（历史命名） |
| `2.bmp` | 品红 M | 2 | `red.csv`（历史命名） |
| `3.bmp` | 支撑 | — | 始终忽略；只有支撑的位置转为空气 |
| `4.bmp` | 黄 Y | 3 | `yellow.csv` |
| `5.bmp` / `6.bmp` | 透明 | 5 | `transparent.csv`（激活时需自备） |
| `7.bmp` / `8.bmp` | 白 | 4 | `white.csv` |

忽略支撑后，同种材料的两个通道取并集；不同材料若占据同一像素，转换器会报错。所有 DIY 数据使用固定的 [材料索引映射](../config/Material/diy_material_index.json)，转换只输出 `voxels.npz` 和 `conversion_metadata.json`，不再为每份数据生成映射。渲染只加载实际出现的材料光谱；仅当存在透明体素时才需要 `transparent.csv`。NPZ 打包规则见 [4 bit 材料索引体素格式](../config/VOXEL_FORMAT.md)。旧 NPZ 若由旧版转换器生成，请先确认旧映射中的已用编号与共享映射一致，否则重新转换。

## 样例：CMY 渐变三棱锥

原始 ZIP 为 `CMY渐变三棱锥-500层-30mm-1mm彩壳-无支撑.zip`。数据尺寸为 `(Z, Y, X) = (500, 709, 1511)`，X/Y 为 **1200/600 DPI**，实际层厚 **22 µm**，500 层共 **11 mm**。本样例仅激活 C、M、Y、白，不需要支撑或透明材料的光谱。共享光谱曲线在 [`config/Material/`](../config/Material/)；其消光量以 **14 µm** 标定，因此渲染时分别指定几何层厚 `22` 和材料标定层厚 `14`。

样例输入、场景和本地结果统一放在本地目录 `Data/DIY-CMY渐变三棱锥/`：

```text
Data/DIY-CMY渐变三棱锥/
├── CMY渐变三棱锥-500层-30mm-1mm彩壳-无支撑.zip  原始 DIY 打印切片
├── scenes/
│   ├── oblique.json                   斜视相机
│   └── faces/                         底面和三个侧面的正视相机
├── voxel/                             转换后的 NPZ 和元数据
└── renders/
    ├── mainShot/                      斜视渲染：rgb.png、EXR、光谱数据及元数据
    ├── faces/                         四面正视渲染与 contact_sheet.png
    └── experiments/                   历史预览、试渲染、单卡基准及旧输出
```

整个 `Data/` 目录都是本地数据，不纳入 Git；克隆仓库不会下载该样例的 ZIP、场景或渲染结果。

### 转换和渲染

在仓库根目录执行。已有 `voxel/` 时，可以直接运行渲染命令。

```bash
case_dir='Data/DIY-CMY渐变三棱锥'

uv run utility/bmp_zip_to_render_voxel.py \
  "$case_dir/CMY渐变三棱锥-500层-30mm-1mm彩壳-无支撑.zip" "$case_dir/voxel"

uv run Render/render_voxel.py \
  --voxel-npz "$case_dir/voxel/voxels.npz" \
  --material-map config/Material/diy_material_index.json \
  --scene-config "$case_dir/scenes/oblique.json" \
  --x-dpi 1200 --y-dpi 600 --layer-thickness-um 22 \
  --material-reference-layer-um 14 \
  --width 1024 --height 1024 --spp 256 --hide-emitters \
  --output-dir "$case_dir/renders/mainShot"
```


### 自选视角（可选）

转换出 `voxels.npz` 后，可以先用网页取景器代替上面的斜视渲染，确定机位后再计算光谱：

```bash
case_dir='Data/DIY-CMY渐变三棱锥'
uv run utility/view_voxel.py \
  --voxel-npz "$case_dir/voxel/voxels.npz" \
  --material-map config/Material/diy_material_index.json \
  --scene-config "$case_dir/scenes/oblique.json" \
  --x-dpi 1200 --y-dpi 600 --layer-thickness-um 22
```

在[网页取景器](rendering.md#网页调整体素视角)中调整构图，将下载的场景保存到 `$case_dir/scenes/selected.json`。复用上面的渲染命令，将 `--scene-config` 改为该文件，`--output-dir` 改为 `"$case_dir/renders/selected"`。保持所选画幅，并保留渲染时的 `--material-reference-layer-um 14`。

### 四个三角面正视图

相机沿从该样本体素轮廓拟合出的外法线放置，朝向对应面的中心。若修改物理尺寸，不应直接沿用这些相机法线。

```bash
case_dir='Data/DIY-CMY渐变三棱锥'

uv run Render/render_voxel.py \
  --voxel-npz "$case_dir/voxel/voxels.npz" \
  --material-map config/Material/diy_material_index.json \
  --scene-config "$case_dir/scenes/faces/base.json" \
  --scene-config "$case_dir/scenes/faces/side_neg_y.json" \
  --scene-config "$case_dir/scenes/faces/side_neg_x.json" \
  --scene-config "$case_dir/scenes/faces/side_pos_x.json" \
  --x-dpi 1200 --y-dpi 600 --layer-thickness-um 22 \
  --material-reference-layer-um 14 \
  --width 1024 --height 1024 --spp 256 --hide-emitters \
  --output-dir "$case_dir/renders/faces"
```

四个视角的图像分别位于 `renders/faces/<视角名>/rgb.png`，渲染结束后自动生成 `renders/faces/contact_sheet.png`。默认使用所有 CUDA 可见 GPU；如只想用一张卡，可给渲染命令加 `--gpus 0`。
