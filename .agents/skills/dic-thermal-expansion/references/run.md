# 用 StrainTrace 复核面内表观热膨胀

便携包使用 `ezDIC-cli.exe thermal`。源码版在仓库内安装 `python -m pip install ".[thermal]"` 后，用 `straintrace thermal` 执行同一流程。以下 PowerShell 命令在新的派生目录中运行，先改为实际程序路径。示例帧号应替换为批次中存在的非参考帧。

```powershell
$cli = 'C:\path\to\ezDIC-cli.exe'
& $cli thermal align config.json aligned.csv
& $cli thermal check config.json aligned.csv quality.csv --frames 1 100 200
& $cli thermal measure config.json aligned.csv run01
& $cli thermal report run01 试样CTE汇总.pdf --detailed-output 试样热膨胀响应.pdf
```

## 配置字段

下面是字段示意。装入真实首帧坐标、通道和已论证的阈值后运行。相对 images 路径以原配置所在目录为基准。

```json
{
  "regions_confirmed": false,
  "images": "C:/example/images",
  "alignment": {
    "index": "camera.csv", "thermometer": "temperature.xlsx",
    "utc_offset_hours": 8, "channels": ["通道一", "通道二"],
    "clock_confirmed": false, "clock": "mtime_each", "method": "nearest", "max_nearest_s": 1, "max_gap_s": 3
  },
  "tracking": {"subset_px": 41, "radius_px": 24, "min_corr": 0.80, "max_fb_px": 0.60},
  "directions": [{
    "id": "A1", "sample": "试样-1", "display_name": "处理态试样-1",
    "direction": "轴向", "min_valid": 2,
    "gauges": [[[500,400],[500,800]],[[543,395],[543,795]]]
  }],
  "windows": [{"name":"全温区"},{"name":"低温段","high":100},{"name":"高温段","low":100,"open_low":true}]
}
```


## 逐步审核

1. `align` 接受原始灰度 TIFF 序列和相机索引的 Count、Filename_1_0、Time_1_0 列。帧号从零连续计数。TA612 工作簿第二行为表头，日期列采用 `HH:MM:SS YYYY-MM-DD`，Unit 列为 ℃。核实温度通道、时区和图像文件时间确为采集时间后，才将 `clock_confirmed` 设为 true。mtime_each 用各帧落盘时刻，mtime_median_anchor 以落盘时刻减相机相对秒数的中位数作为锚点。程序拒绝重复或倒序的测温时间、无支撑端点和等距的最近值。nearest 限制最大距离，linear 限制最大插值间隔。
2. `check` 在所选帧检查纹理、饱和度、相关性和往返回差。每个方向的端点用首帧左上角为原点的 x、y 像素坐标。核实试样编号、方向、自由段和窗口余量后，才将 `regions_confirmed` 设为 true。阈值和几何仅为示例。
3. `measure` 重新核对对齐表与原始记录。使用经独立批准的外部表时，将 clock 设为 external，填写 source_note 和 alignment_sha256，并直接从 check 开始。表中需有 frame、filename、temperature_C，保留来源支撑列。未通过跟踪的帧仍保留，低于 min_valid 的均值记为缺测。方向和拟合窗口名称必须是唯一的非空字符串。升温与降温按实验程序配置 first_frame 和 last_frame，均包含边界。温度在窗口内反向时会停止该次拟合，需核对相应支路。low 默认包含下界，open_low 可改为开区间，high 包含上界。每个方向在每帧最多贡献一个应变均值。
4. `report` 按 provenance.json 核对 config.json、alignment.csv、gauges.csv、frames.csv、fits.csv 及首帧。报告默认使用第一个窗口，可设置 report.window。可以用 --summary-only 仅生成简版。保留逐帧工程应变、拟合斜率（微应变/K）、截距、R² 和有效帧数。按 id、frame、temperature_C、microstrain 提供同坐标的 grid.csv 时，可另作匹配帧的网格复核。网格参考独立提供，不自动证明主结果有效。

输出使用新文件和新目录。测量未写出完整 provenance.json 时应先保留现场排查，修复后选择新的输出目录。未经原始记录核准的时钟和标距不能用于物理结论。
