# 4 bit 材料索引体素格式

本文档定义使用的体素存储格式。该格式只保存材料索引，不保存 RGB、光谱值、`albedo` 或 `sigma_t`；材料索引通过 `config/Material/material_index.json` 关联到材料光谱 CSV。

## 当前示例文件

`examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz` 的实际内容为：

| 字段 | dtype | shape | 当前值/含义 |
| --- | --- | --- | --- |
| `material_indices_packed` | `uint8` | `(357, 826, 413)` | 沿 X 轴打包的 4 bit 材料索引 |
| `shape_zyx` | `uint32` | `(3,)` | `[357, 826, 826]` |
| `bits_per_index` | `uint8` | 标量 `()` | `4` |

未打包体素的逻辑形状是：

```text
(Z, Y, X) = (357, 826, 826)
```

- 一张 PNG 对应一个 XY 切片。
- 按文件名排序的 PNG 序列对应 Z 轴。
- 数组访问顺序为 `volume[z, y, x]`。

## PNG 序列转换工具与 Z 方向

`utility/pngs_to_render_voxel.py` 可以把任意文件夹中的材料色 PNG 序列转换为本格式：

```bash
uv run utility/pngs_to_render_voxel.py PNG_FOLDER OUTPUT.npz \
  --material-map config/Material/material_index.json
```

工具使用自然文件名顺序，因此 `slice.2.png` 位于 `slice.10.png` 之前。当前 PNG 序列的切片方向与 Render 的 Z 方向相反，所以工具**默认反转**自然排序后的文件列表：最后一张 PNG 写入 `z=0`，第一张 PNG 写入 `z=Z-1`。

只有在输入 PNG 已经采用 Render 的 Z 方向时，才使用：

```bash
uv run utility/pngs_to_render_voxel.py PNG_FOLDER OUTPUT.npz --keep-z-order
```

默认支持项目中已有的 J55 规范 RGBA 和原始 GCVF RGBA。其他颜色会自动与当前 `material_to_index` 所允许材料的参考 RGBA 做最近邻匹配；alpha 通道的默认距离权重为 4。可用以下参数覆盖精确映射：

```bash
uv run utility/pngs_to_render_voxel.py PNG_FOLDER OUTPUT.npz \
  --map-rgba '#ffffff=white' \
  --map-rgba '255,255,0,255=yellow'
```

材料名必须存在于 `--material-map` 指定 JSON 的 `material_to_index` 中。如果需要恢复“未知颜色立即报错”的严格行为，添加 `--strict-colors`。

每次转换还会在 NPZ 旁生成：

```text
OUTPUT.material_mapping.json
OUTPUT.material_mapping.png
```

JSON 和 PNG 都会记录每种源 RGBA、目标参考 RGBA、材料名称与索引、匹配方式、RGBA 距离和体素数量。转换器还会检查所有切片尺寸和索引范围，并以原子替换方式写入 NPZ。

## 材料映射

材料名称和数值索引由 `config/Material/material_index.json` 定义。当前映射为：

```json
{
  "material_to_index": {
    "white": 0,
    "yellow": 1,
    "blue": 2,
    "red": 3,
    "black": 4
  },
  "bits_per_index": 4
}
```

因此，未打包体素中的：

- `0` 表示 `white`，使用 `config/Material/white.csv`。
- `1` 表示 `yellow`，使用 `config/Material/yellow.csv`。
- `2` 表示 `blue`，使用 `config/Material/blue.csv`。
- `3` 表示 `red`，使用 `config/Material/red.csv`。
- `4` 表示 `black`，使用 `config/Material/black.csv`。这份光谱来自白底上多种黑墨层数的反射率拟合，标定层厚为 **14 µm**；拟合得到的 `albedo` 为 0。

DIY 数据使用单独的 [`diy_material_index.json`](Material/diy_material_index.json)，其中黑色为索引 `6`，使用相同的 `black.csv`。目前的 8 通道 BMP 格式没有独立黑色通道，转换器不会把已有 CMY 体素重新解释成黑色。

索引范围是 `0..15`，最多可表示 16 种材料。索引必须唯一，并从 0 开始连续排列。修改 JSON 中已有索引会改变旧 NPZ 的材料含义。

## X 轴 4 bit 打包

每个材料索引只占 4 bit。一个 `uint8` 保存相邻的两个 X 轴体素：

```text
bit 7                      bit 0
┌────────────────┬────────────────┐
│ odd X，高 4 bit │ even X，低 4 bit│
└────────────────┴────────────────┘
```

对于未打包索引 `indices[z, y, x]`：

```text
packed[z, y, x // 2] = indices[z, y, 2k]
                      | (indices[z, y, 2k + 1] << 4)
```

等价写法：

```text
even_index = packed_byte & 0x0F
odd_index  = (packed_byte >> 4) & 0x0F
```

例如：

| 两个 X 体素 | 打包字节 | 十六进制 |
| --- | --- | --- |
| white(0), white(0) | `0000 0000` | `0x00` |
| yellow(1), white(0) | `0000 0001` | `0x01` |
| white(0), yellow(1) | `0001 0000` | `0x10` |
| yellow(1), yellow(1) | `0001 0001` | `0x11` |

当前示例文件中的最大字节值是 17，即 `0x11`，表示同一个字节中的两个体素都是 yellow(1)。

## 打包数组形状

如果逻辑体素形状为：

```text
(nz, ny, nx)
```

则打包数组形状必须为：

```text
(nz, ny, ceil(nx / 2))
```

NumPy 中可以写成：

```python
packed_shape = (nz, ny, (nx + 1) // 2)
```

当前示例中：

```text
ceil(826 / 2) = 413
```

所以打包形状是 `(357, 826, 413)`。

## 奇数 X 长度的 padding

当 `nx` 为奇数时，最后一个字节只有低 4 bit 对应真实体素；高 4 bit 没有对应的 X 坐标，必须填 0：

```text
最后一个字节：高 4 bit = 0000，低 4 bit = indices[z, y, nx - 1]
```

渲染器会检查 padding。如果奇数宽度行的最后一个字节高 4 bit 非零，将拒绝加载文件。

## 完整解包示例

```python
from pathlib import Path

import numpy as np


path = Path("examples/Part0OnWhiteNoBlack/part0OnWhiteNoBlack.npz")

with np.load(path, allow_pickle=False) as archive:
    packed = archive["material_indices_packed"]
    nz, ny, nx = (int(v) for v in archive["shape_zyx"])
    bits_per_index = int(archive["bits_per_index"])

if bits_per_index != 4:
    raise ValueError("expected 4-bit material indices")

expected_shape = (nz, ny, (nx + 1) // 2)
if packed.dtype != np.uint8 or packed.shape != expected_shape:
    raise ValueError(
        f"expected uint8 {expected_shape}, got {packed.dtype} {packed.shape}"
    )

indices = np.empty((nz, ny, nx), dtype=np.uint8)
indices[:, :, 0::2] = packed[:, :, : (nx + 1) // 2] & 0x0F
indices[:, :, 1::2] = (packed[:, :, : nx // 2] >> 4) & 0x0F

print(indices.shape)  # (357, 826, 826)
```

## 完整打包示例

```python
from pathlib import Path

import numpy as np


def pack_material_indices(indices: np.ndarray) -> np.ndarray:
    if indices.ndim != 3:
        raise ValueError("indices must have shape (Z, Y, X)")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("indices must use an integer dtype")
    if np.any(indices < 0) or np.any(indices > 15):
        raise ValueError("4-bit material indices must be in 0..15")

    indices = np.asarray(indices, dtype=np.uint8)
    nz, ny, nx = indices.shape
    packed = np.zeros((nz, ny, (nx + 1) // 2), dtype=np.uint8)

    packed |= indices[:, :, 0::2]
    packed[:, :, : nx // 2] |= indices[:, :, 1::2] << 4
    return packed


indices = np.zeros((357, 826, 826), dtype=np.uint8)
# 根据 PNG 颜色或其他数据源填写 indices[z, y, x]。

packed = pack_material_indices(indices)
output = Path("path/to/voxel_material_indices.npz")
np.savez_compressed(
    output,
    material_indices_packed=packed,
    shape_zyx=np.asarray(indices.shape, dtype=np.uint32),
    bits_per_index=np.asarray(4, dtype=np.uint8),
)
```

## 文件验证规则

加载前应验证：

1. NPZ 只使用普通 NumPy 数组，可通过 `allow_pickle=False` 安全读取。
2. 必须包含 `material_indices_packed`、`shape_zyx` 和 `bits_per_index`。
3. `bits_per_index` 必须等于 4。
4. `shape_zyx` 必须恰好包含 3 个正整数。
5. 打包数组必须是 `uint8`。
6. 打包数组形状必须等于 `(nz, ny, (nx + 1) // 2)`。
7. 解包后的材料索引必须存在于 `material_index.json`。
8. X 为奇数时，padding 高 4 bit 必须为 0。

注意：当前渲染器要求映射中的索引形成从 0 开始的连续序列，并会拒绝未映射的体素索引。

## 未存储的信息

该 NPZ 不保存以下内容：

- PNG 原始 RGBA 颜色
- 材料名称
- `albedo`、`sigma_a`、`sigma_s` 或 `sigma_t`
- 波长列表
- XY DPI
- Z 层厚
- 世界坐标原点或方向

这些信息分别来自：

- 材料映射：`config/Material/material_index.json`
- 材料光谱：`config/Material/<material>.csv`
- XY 尺寸：渲染参数 `--xy-dpi`，默认 300 DPI
- Z 尺寸：渲染参数 `--layer-thickness-um`，默认 14 μm

因此，NPZ 与材料映射必须配套使用。若需要长期归档，应同时保存 NPZ、`material_index.json`、所引用的材料 CSV，以及物理尺寸参数。

## 渲染器中的使用

默认渲染命令：

```bash
uv run Render/render_voxel.py
```

指定其他体素文件：

```bash
uv run Render/render_voxel.py \
  --voxel-npz path/to/voxel_material_indices.npz \
  --scene-config path/to/layout.json \
  --material-map config/Material/material_index.json \
  --material-dir config/Material
```

渲染时，`PackedMaterialGrid` 将打包数组上传到 GPU，并在查询点执行最近体素查找和 4 bit 解包。获得材料索引后，`IndexedScalarVolume` 选择该材料在当前固定波长下的 `albedo` 和 `sigma_t`。
