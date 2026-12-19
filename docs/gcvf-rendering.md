# 从 GCVF 切片到光谱体渲染

`Render/render_voxel.py` 不直接读取 `.gcvf`。先从包中取出逐层 PNG，按 `ConfigFile.xml` 把每种 RGBA **材料编码**换成 4 bit 材料索引，再让渲染器根据索引查找光谱 CSV。PNG 的颜色不是打印件的外观。

```text
.gcvf（ZIP）
├── ConfigFile.xml ── 材料名称、RGBA、背景色 ──→ 材料映射 JSON + --map-rgba
│                  └─ X/Y DPI、层厚 ─────────→ 渲染器的物理尺寸参数
└── 逐层 PNG ──→ pngs_to_render_voxel.py ──→ voxels.npz

voxels.npz + 材料映射 JSON + 光谱 CSV + 场景 JSON ──→ render_voxel.py ──→ rgb.png
```

下面用 J850 篮球 `bask_j850.gcvf` 复现转换。请在仓库根目录执行 `uv sync`，然后在同一个 Bash 会话中按顺序执行命令。`Data/` 不随仓库分发；换用自己的文件时，按实际 XML 调整映射和尺寸。转换只需要 CPU，光谱渲染需要 CUDA。

## 1. 读取 XML，只取模型切片

按 [pngs2gcvf 的格式说明](https://github.com/Crysta-AI-Lab/pngs2gcvf/blob/main/README.md)，切片名由 `ImageFilePrefix`、十进制层号和 `.png` 拼成。只读取 `StartIndex` 起的 `NumberOfSlices` 层。**不要把 `Zbuffer.png` 当成切片**，也不要用预览网格 `Mesh.stl` 代替体素；它们不包含逐层材料分布。

```bash
src=Data/basketball_2version/bask_j850.gcvf
out=outputs/bask_j850
uv run python - "$src" "$out" <<'PY'
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

src, out = map(Path, sys.argv[1:])
slices = out / 'slices'
slices.mkdir(parents=True)  # 要求新目录，防止混入上一次的切片
with ZipFile(src) as archive:
    data = archive.read('ConfigFile.xml')
    (out / 'ConfigFile.xml').write_bytes(data)
    root = ET.fromstring(data)
    print(data.decode('utf-8-sig'))
    prefix = root.findtext('ImageFilePrefix', '')
    start = int(root.findtext('SliceRange/StartIndex'))
    count = int(root.findtext('SliceRange/NumberOfSlices'))
    for i in range(start, start + count):
        png = archive.read(f'{prefix}{i}.png')
        (slices / f'{i:06d}.png').write_bytes(png)
PY
```

本例前缀是 `00`，层号是 `0…1427`。包内的 `000.png` 和 `001427.png` 分别另存为 `000000.png` 和 `001427.png`。如果找不到切片，先核对包内命名与 XML，不要跳过缺层继续转换。

## 2. 按 XML 建立材料映射

先读 `MaterialList/BackGroundMaterialRGBA`，再读每个 `Material` 的 `Name`、`RGBA` 和 `VoxelCount`。前两列来自本例 XML，后两列是本次转换选定的编号和项目光谱：

| XML 名称 | 编码 `#RRGGBBAA` | 索引 | `config/Material/` 下的光谱 |
| --- | --- | ---: | --- |
| `BackGroundMaterialRGBA`（空气） | `#00000000` | 0 | `air.csv` |
| `VeroCY-V`（青） | `#00FFFFFF` | 1 | `blue.csv` |
| `VeroMGT-V`（品红） | `#FF00FFFF` | 2 | `red.csv` |
| `VeroYL-V`（黄） | `#FFFF00FF` | 3 | `yellow.csv` |
| `VUltraWhite`（白） | `#FFFFFFFF` | 4 | `white.csv` |
| `VUltraBlack`（黑） | `#000000FF` | 5 | `black.csv` |

**不能用 Alpha 判断空气。** 例如同目录下的 `bask_j850_veroclear.gcvf` 将 `#00000000` 定义为实体 `VeroClear`，背景是 `#800000FF`。这种文件需要单独的透明树脂索引、对应的 `--map-rgba` 和光谱（如 `transparent.csv`，仓库未提供），不能照搬下面的空气映射。若有支撑材料，也应先决定是模拟去支撑后的成品（映射到 `air`），还是保留支撑并提供其光谱。

## 3. 转为 4 bit NPZ 并校验

用 JSON 指定 **材料名 → 索引**，用 `--map-rgba` 指定 **切片编码 → 材料名**。两者不要混用。`--strict-colors` 禁用最近邻匹配，遇到没有精确映射的颜色就报错。默认材料表不含空气，因此本例单独建表。

```bash
printf '%s\n' '{
  "bits_per_index": 4,
  "material_to_index": {"air": 0, "blue": 1, "red": 2, "yellow": 3, "white": 4, "black": 5}
}' > "$out/material_index.json"

uv run utility/pngs_to_render_voxel.py "$out/slices" "$out/voxels.npz" \
  --material-map "$out/material_index.json" --strict-colors \
  --map-rgba '#00000000=air'    --map-rgba '#00FFFFFF=blue' \
  --map-rgba '#FF00FFFF=red'    --map-rgba '#FFFF00FF=yellow' \
  --map-rgba '#FFFFFFFF=white'  --map-rgba '#000000FF=black'
```

转换器默认反转自然层序，本例最后一层写入 `z=0`，第一层写入 `z=1427`。PNG 行列不翻转，首行对应数组 `y=0`。若源数据第一层就应写入 `z=0`，加 `--keep-z-order`。层序取决于源数据与目标坐标系，并非所有 GCVF 都要反转。

渲染前检查 `$out/voxels.material_mapping.json` 和同名 `.png`：

- `shape_zyx` 应等于 `[NumberOfSlices, SliceHeight, SliceWidth]`，本例为 `[1428, 236, 467]`。沿 X 每字节存两个索引，偶数 X 在低 4 位，奇数 X 在高 4 位，因此 `material_indices_packed` 形状为 `(1428, 236, 234)`。末字节高 4 位补零，不增加模型宽度。详见 [NPZ 格式](../config/VOXEL_FORMAT.md)。
- 对照 `assignments` 的 `source_rgba`、`material` 和 `voxel_count` 与 XML 的各材料声明。空气数应等于总体素数减去所有树脂和支撑的计数。本例空气为 **75,556,231**，黑色为 **2,081,245**。如果计数不符，先检查切片范围和映射。

## 4. 按实际打印尺寸渲染

`XDpi`、`YDpi` 分别传给 `--x-dpi`、`--y-dpi`；`SliceThicknessNanoMeter` 除以 1000 得到 `--layer-thickness-um`。本例是 **600 × 300 DPI、14 µm**，对应 `467 × 25.4 / 600`、`236 × 25.4 / 300`、`1428 × 14 / 1000`，约 **19.77 × 19.98 × 19.99 mm**。若误用默认的双轴 300 DPI，篮球会沿 X 拉宽一倍。

```bash
scene=Data/basketball_2version/viewer_selected.json
uv run Render/render_voxel.py \
  --voxel-npz "$out/voxels.npz" --material-map "$out/material_index.json" \
  --material-dir config/Material --scene-config "$scene" \
  --x-dpi 600 --y-dpi 300 --layer-thickness-um 14 --material-reference-layer-um 14 \
  --gpus 0 --width 1024 --height 1024 --spp 256 --hide-emitters \
  --output-dir "$out/render"
```

没有篮球的机位文件时，可把 `scene` 改为 `config/Scene/default_scene_layout.json`，或用[网页取景器](rendering.md#网页调整体素视角)选机位。取景和渲染需使用相同的 NPZ、材料表、DPI 和层厚。`--material-reference-layer-um` 是光谱标定层厚，不是几何层厚；若实际层厚改变，仍应按光谱的标定值设置。

首次检查建议先用 `--width 256 --height 256 --spp 16`。完成后查看 `$out/render/rgb.png`；可在 `run_metadata.json` 中复核 `geometry.extent_mm_xyz`，在 `spectral_rgb.npz` 中读取 31 波段结果。更多选项见[光谱体素渲染](rendering.md#光谱体素渲染)。
