# Vox4：从 4 bit 体素生成 Stable62 打印预览

`Render/vox4/render_voxel.py` 是独立于 Mitsuba 的渲染入口。从已有的[材料索引 NPZ](../config/VOXEL_FORMAT.md) 开始，生成沿三个打印轴的六张正交视图，每个视图有黑底和白底。它不负责 Mesh 切片、材料反求或 3DGS，也不读取透视相机 JSON、光源、SPP 或 `config/Material/*.csv`。

## 快速开始

在仓库根目录运行。CPU 版使用 NumPy，CUDA 版使用 CuPy，均以双精度合并光学层。建议大模型使用 CUDA。

```bash
# 随仓样例，只计算一对视图；无须 GPU
uv run --locked python Render/vox4/render_voxel.py --device cpu --views 1 2

# 安装可选 CUDA 12 依赖并渲染全部六个视角
uv run --locked --extra vox4-cuda python Render/vox4/render_voxel.py --device cuda
```

`--device auto`（默认）优先使用可用的 CuPy CUDA 后端，否则用 CPU；显式指定 `--device cuda` 时无法初始化会报错。使用单张可见 GPU，可通过 `CUDA_VISIBLE_DEVICES` 选卡。`--ray-batch` 默认 8192，调整每批的体素列数，不改变采样精度。体素会在主存解包成每体素 1 字节，渲染按轴分批，不将整个体积上传显卡。

### 变色龙示例

```bash
CUDA_VISIBLE_DEVICES=1 uv run --locked --extra vox4-cuda python Render/vox4/render_voxel.py \
  --voxel-npz 'Data/变色龙vox4/voxel/voxels.npz' \
  --material-map 'Data/变色龙vox4/voxel/material_index.json' \
  --x-dpi 600 --y-dpi 300 --layer-thickness-um 14 \
  --reverse-z --device cuda --output-dir outputs/vox4-chameleon
```

**层序**：默认使用 NPZ 自身的 ZYX 数组顺序。若要复现原始 PNG 从 `00000.png` 开始递增的 VoxSlice 预览，检查转换器输出的 `*.material_mapping.json`。若 `z_order` 是 `reversed_natural`（如上例），使用 `--reverse-z`；若转换时使用 `--keep-z-order`，不需要该选项。只反转观察时的层序，不改写 NPZ。反转 Z 还会影响侧视图，不能只交换视图 1 和 2。

**物理尺寸**：`--xy-dpi` 默认 300，`--x-dpi`、`--y-dpi` 可独立覆盖。Z 层厚默认 14 µm。原版的 `pitch_row_col_slice_mm` 依次为 `25.4/Y_DPI`、`25.4/X_DPI`、`层厚/1000`。每个体素列按实际穿过的轴向间距积分。最后按 `--pixel-mm`（默认 0.125 mm）对物理宽高向上取整，用 OpenCV `INTER_AREA` 重采样。

**材料**：默认使用 [`config/Material/material_index.json`](../config/Material/material_index.json)。不同 NPZ 必须传入各自配套的映射，不能直接把打包索引当作 VoxSlice 标签。

| 本项目材料名（不区分大小写） | Stable62 标签 |
|---|---|
| `blue` / `cyan` / `C` | 0，青墨 |
| `red` / `magenta` / `M` | 1，品红墨 |
| `yellow` / `Y` | 2，黄墨 |
| `black` / `K` | 3，黑墨 |
| `white` / `W` | 4，白墨 |
| `transparent` / `clear` / `E` | 5，透明墨 |
| `air` / `A` | 6，空气 |

上述别名按打印通道对应，不代表两套光谱参数相同。透明墨与空气均不吸收、不散射。`--footprint box`（默认）对整幅投影应用界面修正；`--footprint material` 对纯空气列直接使用背景响应，含透明墨的列仍经过界面修正。若转换时将透明墨合并成了空气，后者可能与原始 PNG 预览不同。

## 视图与输出

`--views` 后接一个或多个编号（默认全选）。下表为应用 `--reverse-z` 后实际送入渲染器的数组坐标；X、Y、Z 分别对应列、行、层。采用 VoxSlice 生产流程的旋转约定，不是其独立预览脚本的全零旋转默认值。

| 视图 | 相机所在侧 | 输出宽 × 高对应轴 |
|---|---|---|
| 1 / 2 | +Z / −Z | X × Y |
| 3 / 4 | +Y / −Y | Z × X |
| 5 / 6 | +X / −X | Z × Y |

默认输出在 `outputs/vox4/`。同名文件会被覆盖，比较不同模型请分别指定 `--output-dir`。

- `contact_sheet.png`：选中视图的黑白底 `camera` 拼图。
- `v2_white_optical.png`：例如视图 2 的白底光学响应，未应用相机增益与黑电平。
- `v2_white_camera.png`：再应用标定的相机增益与黑电平，接近原版生产预览的显示口径。
- 每张 PNG 对应一份 `.f32`：**小端 float32、H×W×3、线性相机通道，不是线性 sRGB**。PNG 在此基础上应用相机到线性 sRGB 的矩阵、固定显示倍率 1.85656 和 sRGB 编码。
- `result.json`：材料映射路径、层序、物理间距、参数包校验值、设备、耗时、视角及输出文件名。`extent_mm` 沿用原版旋转前的高宽，读文件请使用各图的 `shape`。

```python
import json
from pathlib import Path
import numpy as np

out = Path('outputs/vox4')
record = json.loads((out / 'result.json').read_text())
item = record['views']['2']['backgrounds']['white']['camera']
raw = np.fromfile(out / item['linear'], dtype='<f4').reshape(item['shape'])
```

## 模型与来源

光学计算移植自 [VoxSlice_4_0 `f37e108`](https://github.com/Crysta-AI-Lab/VoxSlice_4_0/tree/f37e108) 的 `previewer/stable62/{io,preview}.py`，视图约定来自 `voxslice/mesh_optix/pipeline.py`。`Render/vox4/pack.json` 是原版 `color/stable62/pack.json`（v1.1.0）的副本，运行不依赖外部仓库。

每个波段按实际层厚用 Kubelka–Munk 双通量模型求单层反射和透射；同一列一次计算正面反射、背面反射及透射，然后分别加入黑/白背板、界面内反射和相机响应。十个有效波段中心为 400–760 nm、间隔 40 nm，D65 已包含在标定投影中。该模型没有跨列横向传播，参数是照片拟合值，不等同于 31 波段路径追踪器中的消光系数和单次散射反照率。

回归测试包含来自原版的非等距六视图参考像素；以下命令同时验证 CPU 与 CUDA 的一致性：

```bash
RUN_VOX4_CUDA_TESTS=1 uv run --locked --extra vox4-cuda python -m unittest discover -s tests -p 'test_vox4*.py'
```
