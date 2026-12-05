# Windows 下运行

使用可导入 numpy、pandas、Pillow、matplotlib、openpyxl、cv2 和目标 StrainTrace 的 Python。导出双 PDF 还需要 PyMuPDF（fitz）。以下 PowerShell 示例从本次实验的派生结果目录运行，先修改 $repo 指向实际的 StrainTrace 仓库根目录。

```powershell
$repo = 'C:/path/to/StrainTrace'
$tool = Join-Path $repo '.agents/skills/dic-thermal-expansion/scripts'
python "$tool/align.py" config.json aligned.csv
python "$tool/check_regions.py" config.json aligned.csv quality.csv --repo "$repo" --frames 1 100 200 299
python "$tool/measure.py" config.json aligned.csv run01 --repo "$repo"
python "$tool/report.py" run01 "试样CTE汇总.pdf" --detailed-output "试样热膨胀响应.pdf"
```

按请求选择步骤。抽查帧号根据实际帧数选择。measure 的输出是一个新目录，避免覆盖已有分析。中途失败的输出不能作为已完成的测量使用；成功完成时才写入 provenance.json。复算图像不注册到系统软件或更改仓库。

## 配置字段

下面是字段示意。装入真实首帧坐标、通道和已论证的阈值后运行。相对 images 路径以原配置所在目录为基准。

```json
{
  "images": "C:/example/images",
  "alignment": {
    "index": "camera.csv", "thermometer": "temperature.xlsx",
    "utc_offset_hours": 8, "channels": ["通道一", "通道二"],
    "clock": "mtime_each", "method": "nearest", "max_nearest_s": 1, "max_gap_s": 3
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

- align 适用于已测过的 TA612 工作簿（第二行表头，日期列为时分秒、年月日，Unit 为 ℃）与相机 CSV（Count、Filename_1_0、Time_1_0）。`mtime_each` 用每帧落盘时刻；`mtime_median_anchor` 取“落盘时刻减相机相对时刻”的中位数作锚点。nearest 取最近记录，平局取较早时刻，重复时间戳取该时刻首行。linear 对重复时刻按通道取均值后插值，允许的端点距离和最大插值间隔由配置指定。
- 若仪器格式或时钟策略不适用，可用该批既有对齐程序，将结果规范为 `frame,filename,temperature_C` 三列和相应支撑列；measure 接受该 CSV。示例脚本按完整灰度 TIFF 序列运行，图像名与首帧起算的文件清单须一一对应。需要排除的帧保留原始编号与排除原因，按该批规则在汇总或拟合时显式实现。脚本的温区筛选只按温度；多支路须先按时间切分逐帧记录，再分别调用 fit_windows。
- gauges 是首帧像素中心，原点左上，每个点依次为 x、y。每个方向单独分配 id、最低有效标距数。窗口为正奇数边长，最小边缘余量需同时容纳搜索半径。check_regions 读取若干候选方向或测区的点，输出每个抽查帧的纹理、饱和比例、前向相关分数和回差。轮廓、夹具、窗口重叠和红框边界仍需在原图核对。
- windows 可用 low、high、open_low 和可选 ids（方向 ID 列表）。low 默认闭区间，high 包含上界。更复杂的共同帧对照和热分支可以依据 frames.csv 单独拟合。输入温度恒定时无法估计斜率，应变方差为零时 R² 记缺测。
- run01 里的 config.json、alignment.csv、gauges.csv、frames.csv、fits.csv、provenance.json 配套使用。gauges 中 valid 为两端都通过质量检验，失败点的候选坐标只供诊断。frames 给出有效标距数和方向均值。拟合使用每帧一次观测，不按标距数或温度分箱重新加权。
- report 以首帧叠加实际端点和窗口，使用 fits.csv 与同次运行的配置。可选 report.title、report.window，默认绘制首个拟合温区。label_xy 可给出每个方向编号的摆放坐标；display_name 用于排版。默认另出曲线详版（省略 --detailed-output 时在简版文件名后附“_热膨胀响应”）。仅要求简版时可传 --summary-only。详版脚本用 frames.csv 和 fits.csv 验证拟合帧数、斜率、截距与 R²，然后生成逐帧折线页、散点与线性拟合页。若批次有专用的首页与独立网格复核，可用 curve_report.curve_report(run, cover, output) 将同一批次的两页曲线并入已核对的详版首页。


如已作网格复核，可将配套逐帧表放在 run01/grid.csv，或在 report.grid_file 中指定相对于 run01 的路径。所需列为 id、frame、temperature_C、microstrain。详版首页将按相同方向和拟合帧配对计算网格 CTE，并显示两种有效帧数。
