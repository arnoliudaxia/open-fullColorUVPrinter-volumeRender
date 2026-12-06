# DIY 打印机体素数据说明

DIY 打印机用逐层的 **材料掩码** 描述体素：每层有 8 张 BMP，每张对应一个材料通道。它不是一张 RGB 彩图；要先把同层的掩码合成材料索引，再用材料的光谱数据渲染。

## 输入 ZIP 格式

- ZIP 根目录包含 `config.json`，其中 `xdpi`、`ydpi` 分别给出 X/Y 方向每英寸的像素数。Z 层厚由实际打印参数给出，不从 DPI 或文件名推算。
- 层目录从 `1/` 开始连续编号，每层有 `1.bmp` 到 `8.bmp`，所有 BMP 都是同尺寸的 1 bit 图像。
- 黑像素表示该通道喷印材料，白像素表示该通道未激活。所有通道均未激活的位置为空气（零消光）；透明材料与空气并不等同。
- 转为 `(Z, Y, X)` 体素数组时，第 1 层对应 `z=0`，BMP 底行对应 `y=0`。

| BMP | 材料 | 使用的光谱文件 |
| --- | --- | --- |
| `1.bmp` | 青 C | `blue.csv`（历史命名） |
| `2.bmp` | 品红 M | `red.csv`（历史命名） |
| `3.bmp` | 支撑 | `support.csv`（激活时需自备） |
| `4.bmp` | 黄 Y | `yellow.csv` |
| `5.bmp` / `6.bmp` | 透明 | `transparent.csv`（激活时需自备） |
| `7.bmp` / `8.bmp` | 白 | `white.csv` |

同种材料的两个通道取并集；不同材料若占据同一像素，转换器会报错，不会擅自混色或选优先级。转换输出 `voxels.npz`、配套的 `material_index.json` 和记录原始 DPI 与计数的 `conversion_metadata.json`。NPZ 的打包规则见 [4 bit 材料索引体素格式](../config/VOXEL_FORMAT.md)。

## 样例：CMY 渐变三棱锥

原始 ZIP 为 `CMY渐变三棱锥-500层-30mm-1mm彩壳-无支撑.zip`。数据尺寸为 `(Z, Y, X) = (500, 709, 1511)`，X/Y 为 **1200/600 DPI**，实际层厚 **22 µm**，500 层共 **11 mm**。本样例仅激活 C、M、Y、白，不需要支撑或透明材料的光谱。共享光谱曲线在 [`config/Material/`](../config/Material/)；其消光量以 **14 µm** 标定，因此渲染时分别指定几何层厚 `22` 和材料标定层厚 `14`。

样例输入、场景和本地结果统一放在 [`Data/DIY-CMY渐变三棱锥/`](../Data/DIY-CMY渐变三棱锥/)：

```text
Data/DIY-CMY渐变三棱锥/
├── CMY渐变三棱锥-500层-30mm-1mm彩壳-无支撑.zip  原始 DIY 打印切片
├── scenes/
│   ├── oblique.json                   斜视相机
│   └── faces/                         底面和三个侧面的正视相机
├── voxel/                             转换后的 NPZ、材料索引映射和元数据
└── renders/
    ├── oblique/                       斜视渲染：rgb.png、EXR、光谱数据及元数据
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
  --material-map "$case_dir/voxel/material_index.json" \
  --scene-config "$case_dir/scenes/oblique.json" \
  --x-dpi 1200 --y-dpi 600 --layer-thickness-um 22 \
  --material-reference-layer-um 14 \
  --width 768 --height 768 --spp 64 --hide-emitters \
  --output-dir "$case_dir/renders/oblique"
```

斜视图为 `renders/oblique/rgb.png`。预览使用仓库现有的材料光谱，不代表这台 DIY 打印机的墨材实测色彩。

### 四个三角面正视图

相机沿从该样本体素轮廓拟合出的外法线放置，朝向对应面的中心。若修改物理尺寸，不应直接沿用这些相机法线。

```bash
case_dir='Data/DIY-CMY渐变三棱锥'

uv run Render/render_voxel.py \
  --voxel-npz outputs/cmy_bmp/voxels.npz \
  --material-map outputs/cmy_bmp/material_index.json \
  --scene-config config/Scene/cmy_bmp_faces/base.json \
  --scene-config config/Scene/cmy_bmp_faces/side_neg_y.json \
  --scene-config config/Scene/cmy_bmp_faces/side_neg_x.json \
  --scene-config config/Scene/cmy_bmp_faces/side_pos_x.json \
  --x-dpi 1200 --y-dpi 600 --layer-thickness-um 22 \
  --material-reference-layer-um 14 \
  --width 768 --height 768 --spp 256 --hide-emitters \
  --output-dir outputs/cmy_bmp/faces

```

四个视角的图像分别位于 `renders/faces/<视角名>/rgb.png`。默认使用所有 CUDA 可见 GPU；如只想用一张卡，可给渲染命令加 `--gpus 0`。
