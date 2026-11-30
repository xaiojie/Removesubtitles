# Lite 修补区域的帧间波动实验

本实验读取已有的 Lite v6 成片和对应原片，估计相邻帧的运动，在修补区域对齐可信的相邻画面。Web 和 PHP 使用的默认配置见 `php/product_modes.json`。实验基线是测试分支提交 `5ea7b9c`。

在仓库根目录运行。Python 需要 NumPy 和 OpenCV，系统需要支持 H.264 的 FFmpeg。将三个路径替换成本机位置。素材目录含 `素材清单.csv` 和对应片段，媒体目录含 `trials/<编号>-lama-v6/result.mp4` 和 `干净参考/G01.mp4`。

```sh
data_dir="/path/to/去字幕素材_第二轮_30秒"
media_dir="/path/to/收尾汇总_20261128/媒体"
output_dir="/path/to/本次运行结果"

for clip in N03 R01 U02 G01; do
  python3 benchmarks/l20/temporal/compare.py "$clip" \
    --data "$data_dir" --media "$media_dir" --output "$output_dir" || exit 1
done

python3 benchmarks/l20/temporal/check_exports.py \
  --data "$data_dir" --videos "$output_dir" --output "$output_dir/export_checks.json"
```

N03、R01、U02 输出完整左右对比视频，JSON 中的 `variant_side` 记录实验版在哪一侧。指定 `--side left` 或 `--side right` 可以复现固定排列。G01 只输出评分，干净原片仅参与评分。

当次的五份记录在 `benchmarks/l20/results/20261130-temporal/`。各片 `aligned_luma_change` 的两个值依次是旧 Lite 和实验版，仅统计两帧运动对齐可靠且均发生修补的位置。导出复查文件的两个值按成片左、右记录。工程机械的螺栓边缘匹配率由 97.0% 降至 95.0%，说明波动减轻的同时仍需检查细节。此次在本机离线评估，服务器运行开销待测。
