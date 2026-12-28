# 三档视频处理 API

普通网页和 PHP API 共用档位、SQLite 队列和后台处理程序。PHP 接收视频、校验选区并保存原片和任务参数。后台按档位调用本仓库的推理程序。每个请求提交一个视频，可以同时指定多个选区。批量处理时逐个提交，保存每个视频返回的任务 ID。

| mode | 用途 | 处理方式 |
| --- | --- | --- |
| Lite · 快速（`lite`） | 纯字幕、批量预览 | GPU PP-OCRv5 Mobile 每 8 帧定位、换句补检，追踪双行、逐词高亮和底板。字框外扩 9 px、上下文 60 px，Big-LaMa 每批最多 8 帧。 |
| Pro · 标准（`pro`，默认） | 多处字幕和水印 | CLEAR 5 步，LoRA 强度 1.15，自动推理分辨率、较大上下文、33 帧分块、4 帧重叠，必要时调用 LaMa 预填。混合任务先处理字幕，再用 ProPainter 去水印。 |
| Max · 增加（`max`） | 运动背景、粗描边或带底板的字幕，以及需要复查的水印 | CLEAR 7 步，使用对齐的邻帧和 LaMa 预填。包含水印时再用 ProPainter 去水印、逐帧复查水印选区并局部精修。 |

档位实际生效的阶段和参数随每个任务保存。各版本的历史数据可查阅[三档实测依据](../docs/quality-modes.md)。

## 在 Linux 启动

从仓库根目录运行下面的命令即可部署原网页、三档 PHP 接口和后台队列。需要 Linux、可用的 NVIDIA 驱动及磁盘空间。脚本安装 PHP、系统 FFmpeg 和两个独立的推理环境，下载并校验模型，启动后通过接口核对三个档位。

```bash
bash scripts/deploy.sh all --components both --with-api --network auto --yes
bash scripts/deploy.sh api-status
```

默认启动共享队列双 HTTP 端口（**`8811`** 与 **`8812`**，直接配合前端 Nginx `8810` 负载均衡，零 404），后端由单个多卡调度进程自动将任务负载均衡至本机全部可用 NVIDIA GPU。单条命令即可启停：

```bash
bash scripts/deploy.sh api-start    # 启动 8811 + 8812 共享队列 + 自动多卡调度
bash scripts/deploy.sh api-status
curl -fsS http://127.0.0.1:8811/api/modes
curl -fsS http://127.0.0.1:8812/api/modes
```

只管理 PHP 服务可使用 `api-start`、`api-status`、`api-stop`。后台进程支持断开 SSH 后继续运行。机器重启后执行 `api-start`。接口和队列日志分别在 `.deploy/api/http/service.log`、`.deploy/api/worker/service.log`。网页提交的三档任务和直接提交的 API 任务都进入该队列，每个视频有独立任务 ID。LTX 测试、MuseTalk 和显式自定义模型调用沿用网页服务的处理路径。[调度配置与资源记录](../docs/queue-scheduling.md)

一键启动使用 PHP CLI 的 HTTP 服务供测试。生产环境可用 HTTPS 反向代理和 PHP-FPM，对外站点根目录指向 `php/public`，将 `/api/*` 路由到 `index.php`。自行管理时，接口和 `php php/bin/worker.php` 应使用同一任务目录与读写权限。分步安装、离线模型、服务升级及端口设置见 [Linux 部署教程](../docs/linux-deployment.md#php-api)。

| 环境变量 | 默认值或用途 |
| --- | --- |
| `SUBTITLE_DATA_DIR` | 默认为 `php/var/`。网页、PHP 接口和队列须共享该目录及读写权限，保存 SQLite、原片、阶段文件和结果，预留磁盘空间。 |
| `SUBTITLE_LOCAL_ROOTS` | `POST /api/jobs` 传入本地路径 `video_path` 时允许读取的根目录白名单，多个目录用冒号 `:` 分隔，默认为 `/var/www`。 |
| `SUBTITLE_URL_ALLOWED_HOSTS` | 可选。限制 `video_path` / `video_url` 远程下载允许访问的主机白名单（逗号分隔，支持 `*.example.com` 通配符），默认不限制。 |
| `SUBTITLE_URL_TIMEOUT` | 可选。远程 URL 视频下载总超时时间（秒），默认为 `300`。 |
| `SUBTITLE_URL_MAX_BYTES` | 可选。远程 URL 视频允许下载的最大体积（支持 `500M`、`2G` 或字节数），默认为 `2G`。 |
| `SUBTITLE_API_URL` | 网页后端访问 PHP 服务的地址。部署脚本管理时自动从 `.deploy/api/settings.json` 读取监听地址、端口和数据目录。手动部署若使用 8801，可设置为 `http://127.0.0.1:8801`。 |
| `CLEAR_PYTHON`、`CLEAR_WORKSPACE` | Pro 和 Max 使用的绝对解释器路径、模型工作目录。默认分别为仓库内的 `.venv/bin/python` 和仓库根目录。 |
| `PROPAINTER_ROOT`、`PROPAINTER_PYTHON` | ProPainter 源码和权重目录、解释器。默认使用仓库内的 `ProPainter/` 和 Pro 使用的解释器。 |
| `VSR_PYTHON`、`VSR_MODEL_DIR` | 默认使用 `video-subtitle-remover/.venv/bin/python` 和 `video-subtitle-remover/backend/models/`。 |
| `LITE_DEVICE` | 默认为 `cuda`。在 CPU 测试机可设为 `cpu`，届时 Paddle 检测器和 LaMa 均在 CPU 运行。 |
| `DETECT_DEVICE` | 可选。自动识别模块（`POST /api/detect` 及自动选区）使用的设备，默认跟随 `LITE_DEVICE`（`cuda`，不可用时自动降级 `cpu`）。 |
| `SUBTITLE_DETECT_PYTHON` | 可选。自动识别脚本使用的 Python 解释器路径，默认跟随 `VSR_PYTHON`。 |

## 接口

| 方法与路径 | 用途 | 成功返回 |
| --- | --- | --- |
| `GET /api/modes` | 列出三档及各自支持的选区类型 | 200，含 `default`、`modes`、`stages`、`parameters`、`catalog_version` 和 `catalog_sha256` |
| `POST /api/detect` | 自动识别视频中的字幕与水印区域（复用 PP-OCRv5 Mobile + 时序静态梯度检测，零额外模型权重） | 200，含 `dimensions`、`areas`、`regions`、`recommended_mode`、`sample_frames`、`ocr_device`、`elapsed_seconds` |
| `POST /api/jobs` | 通过文件上传（`video`）、本地路径（`video_path`）或远程 URL（`video_path` / `video_url`）提交异步任务；省略 `areas`/`regions` 时可自动识别选区 | 202，含 `id`、`mode`、`dimensions`、`status_url`、`resolved_plan`（自动识别时附带 `auto_detected` 与 `areas`） |
| `GET /api/jobs/{id}` | 查询状态 | 200，含 `state`、`percent`（0–100）、`stage`、`error` 和 `output_url` |
| `GET /api/jobs/{id}/output` | 下载处理后的 MP4，保留音轨 | 200，文件名为「原视频名_处理后.mp4」 |
| `POST /api/jobs/{id}/retry` | 将失败任务重新排队，复用已上传的视频 | 202，沿用同一个 ID |
| `DELETE /api/jobs/{id}` | 删除单个已完成或失败任务及其缓存文件 | 200，含 `id`、`deleted`、`freed_bytes`、`freed_mb` |
| `GET /api/cache` | 查询当前任务目录缓存占用和各状态任务数 | 200，含 `counts`、`total_mb`、`cleanable_mb`、`intermediates_mb`、`disk_free_mb` |
| `POST /api/cache/cleanup` | 批量清理历史任务缓存（自动跳过排队中与运行中的任务） | 200，含 `deleted_jobs`、`cleaned_jobs`、`deleted_orphans`、`skipped_active`、`freed_mb` |

提交支持 `multipart/form-data`、普通表单以及 `application/json`（使用 `video_path` / `video_url` 时）。支持三种原片来源：
- **文件上传**：`multipart/form-data` 传入文件字段 `video`；
- **服务器本地路径**：传入 `video_path=/var/www/...` 跳过上传（服务端以 `realpath()` 校验为普通可读文件且位于 `SUBTITLE_LOCAL_ROOTS` 白名单内，默认 `/var/www`，不合法返回 422；任务目录通过软链接零拷贝关联原片并在 `request.json` 记录 `source_path`，跨文件系统失败时降级复制；清理缓存或 `DELETE /api/jobs/{id}` 仅移除软链接，绝不删除原视频文件）；
- **远程 URL**：`video_path` 直接传 `http://` / `https://` 地址，或使用别名参数 `video_url`（服务端仅允许 `http`/`https` 协议及最多 5 次同协议重定向，下载至任务目录并在 `request.json` 记录 `source_url`，超限返回 413，地址无效或下载失败返回 422）。

档位字段为 `mode`，可选 `lite`、`pro`、`max`，省略时使用 `pro`。选区推荐使用 `areas` JSON 数组（归一化 `0~1` 坐标，格式 `[{"x1":0.1,"y1":0.59,"x2":0.9,"y2":0.79,"erasureType":"subtitle","area":"0.10 0.59 0.90 0.79"}]`，服务端自动按视频显示尺寸换算为像素），同时向后兼容像素坐标的 `regions` 数组（`[{"type":"subtitle","roi":[左,上,右,下]}]`）。Lite 只接受字幕选区。

### 自动识别字幕与水印

支持两种使用方式，均复用本机已部署的 `PP-OCRv5 Mobile`（GPU ONNX，异常时自动降级 CPU）与角标静态梯度分析，无需下载新权重：

1. **先识别后确认（`POST /api/detect`）**：接收与 `POST /api/jobs` 相同的视频来源（`video` / `video_path` / `video_url`，支持表单或 JSON），可选参数 `types`（`all`、`subtitle`、`watermark`，默认 `all`）与 `max_samples`（抽帧数 `2~60`，默认 `24`）。直接返回可直接回传给 `POST /api/jobs` 的 `areas` 数组、像素 `regions` 与 `recommended_mode`。
2. **一步自动识别并提交（`POST /api/jobs`）**：不传 `areas` 和 `regions`（且未传 `auto_detect=false`）时，服务端自动调用识别模块生成选区并创建任务。`mode=lite` 默认只检测字幕（`detect_types=subtitle`），`pro`/`max` 默认检测全部（`all`），也可通过 `detect_types`、`max_samples` 显式控制；未检测到区域返回 422，显式传 `auto_detect=true` 且识别环境不可用时返回 503。

以下例子展示自动识别与提交视频：

```bash
BASE=http://127.0.0.1:8810
curl -sS "$BASE/api/modes"

# 自动识别视频中的字幕与水印坐标（返回可直接用于 /api/jobs 的 areas）
curl -sS "$BASE/api/detect" \
  -F 'video_path=/var/www/videos/片段.mp4' -F 'types=all'

# 方式一：上传本地文件（省略 areas 时自动识别）
curl -sS "$BASE/api/jobs" \
  -F 'video=@./片段.mp4' -F 'mode=lite' \
  -F 'areas=[{"x1":0.1,"y1":0.59,"x2":0.9,"y2":0.79,"erasureType":"subtitle","area":"0.10 0.59 0.90 0.79"}]'

# 方式二：同机免上传，直接传服务器本地路径（需位于 SUBTITLE_LOCAL_ROOTS 白名单内）
curl -sS "$BASE/api/jobs" \
  -F 'video_path=/var/www/videos/片段.mp4' -F 'mode=lite' \
  -F 'areas=[{"x1":0.1,"y1":0.59,"x2":0.9,"y2":0.79,"erasureType":"subtitle","area":"0.10 0.59 0.90 0.79"}]'

# 方式三：传远程视频 URL（video_path 或 video_url 均可，也支持 application/json；省略 areas 自动识别）
curl -sS "$BASE/api/jobs" \
  -H 'Content-Type: application/json' \
  -d '{"video_path":"https://example.com/videos/片段.mp4","mode":"pro","auto_detect":true}'

# 把返回的 id 填入变量
ID='替换为返回的任务ID'
curl -sS "$BASE/api/jobs/$ID"
# state 为 done 时下载
curl -fS "$BASE/api/jobs/$ID/output" -o '片段_处理后.mp4'
# state 为 failed 时可重试
curl -sS -X POST "$BASE/api/jobs/$ID/retry"
```

通过网页或 API 任一入口提交后，`GET /api/jobs/{id}` 均可读取 `submitted_via`、`resolved_plan` 和进度。任务在创建时冻结档位版本、配置文件 SHA-256、按选区筛选的执行阶段及具体参数。重试沿用原始快照。推理启动后，`execution` 提供本次使用的参数和入口程序校验值。队列支持时，附带 `run_id`、`queue_wait_seconds` 和 `elapsed_seconds`。旧任务的冻结配置可能为空。

提交时可传 `catalog_sha256` 校验选择档位时看到的版本，版本过期返回 409。网页上传时也会传 `dimensions`，与 PHP 从视频读取的显示尺寸不符会返回 422。浏览器可在网页服务的 `/api/jobs/{id}/output?inline=1` 播放，在同一网址去掉查询参数可下载成片。网页服务的 `POST /api/jobs/{id}/comparison` 生成左右对比，同一路径的 GET 返回生成状态和下载地址。

状态依次为 `queued`、`running` 和 `done`，处理出错时为 `failed`，原因见 `error`。成片就绪前下载、重试非失败任务返回 409，找不到任务返回 404，缺少文件返回 400，上传或远程下载超限返回 413，无效视频、`video_path`/`video_url` 不合法或下载失败、选区或档位不匹配返回 422。错误响应含 `error` 字段。每个任务的 `worker.log` 记录推理日志。Max 档的 `review.json` 记录逐个选区的可疑帧区间，帧从 0 开始，结束帧不包含在区间内。
