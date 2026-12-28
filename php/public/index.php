<?php
declare(strict_types=1);
require dirname(__DIR__) . '/common.php';

function respond(int $code, array $value): never
{
    http_response_code($code);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode($value, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRESERVE_ZERO_FRACTION | JSON_THROW_ON_ERROR);
    exit;
}

function parseSizeBytes(string $raw, int $default): int
{
    $raw = trim($raw);
    if ($raw === '') {
        return $default;
    }
    if (preg_match('/^(\d+)\s*([kmg])?b?$/i', $raw, $m)) {
        $scale = ['g' => 1024 ** 3, 'm' => 1024 ** 2, 'k' => 1024];
        $unit = strtolower($m[2] ?? '');
        $value = (int)$m[1] * ($scale[$unit] ?? 1);
        return $value > 0 ? $value : $default;
    }
    return $default;
}

function isAllowedUrlHost(string $host): bool
{
    $hostsEnv = getenv('SUBTITLE_URL_ALLOWED_HOSTS');
    if ($hostsEnv === false || trim($hostsEnv) === '') {
        return true;
    }
    $host = strtolower(trim($host, "[] ."));
    foreach (preg_split('/[\s,]+/', $hostsEnv) ?: [] as $rule) {
        $rule = strtolower(trim($rule));
        if ($rule === '') {
            continue;
        }
        if (str_starts_with($rule, '*.')) {
            $suffix = substr($rule, 1);
            if (str_ends_with($host, $suffix) && strlen($host) > strlen($suffix)) {
                return true;
            }
        } elseif (str_starts_with($rule, '.')) {
            if (str_ends_with($host, $rule) && strlen($host) > strlen($rule)) {
                return true;
            }
        } elseif ($host === trim($rule, '[]')) {
            return true;
        }
    }
    return false;
}

function validateVideoUrl(string $url, string $field = 'video_url'): string
{
    if ($url === '' || preg_match('/[\x00-\x1f\x7f\s]/', $url)) {
        throw new InvalidArgumentException("$field 地址格式无效");
    }
    $parts = parse_url($url);
    $scheme = is_array($parts) ? strtolower((string)($parts['scheme'] ?? '')) : '';
    $host = is_array($parts) ? (string)($parts['host'] ?? '') : '';
    if (!in_array($scheme, ['http', 'https'], true) || $host === '') {
        throw new InvalidArgumentException("$field 仅支持有效的 http/https 地址");
    }
    if (isset($parts['port']) && ((int)$parts['port'] < 1 || (int)$parts['port'] > 65535)) {
        throw new InvalidArgumentException("$field 端口无效");
    }
    if (!isAllowedUrlHost($host)) {
        throw new InvalidArgumentException("$field 主机不在允许的白名单内");
    }
    return $url;
}

function filenameFromUrl(string $url): string
{
    $urlPath = (string)(parse_url($url, PHP_URL_PATH) ?? '');
    $decoded = rawurldecode($urlPath);
    $name = basename(str_replace('\\', '/', $decoded));
    $name = preg_replace('/[[:cntrl:]]/u', '', $name) ?? '';
    return ($name !== '' && $name !== '.' && $name !== '..') ? $name : 'video';
}

function downloadRemoteVideo(string $url): string
{
    $maxBytes = parseSizeBytes((string)(getenv('SUBTITLE_URL_MAX_BYTES') ?: ''), 2 * 1024 ** 3);
    $timeoutEnv = getenv('SUBTITLE_URL_TIMEOUT');
    $timeout = ($timeoutEnv !== false && is_numeric(trim($timeoutEnv)) && (int)$timeoutEnv > 0)
        ? (int)$timeoutEnv
        : 300;
    $connectTimeout = min(15, $timeout);

    $tmp = tempnam(dataDir(), 'dl_');
    if ($tmp === false) {
        throw new RuntimeException('无法创建远程下载临时文件');
    }

    $host = strtolower(trim((string)(parse_url($url, PHP_URL_HOST) ?? ''), '[]'));
    $cmd = [
        getenv('CURL') ?: 'curl',
        '-sS',
        '-L',
        '--fail',
        '--proto', '=http,https',
        '--proto-redir', '=http,https',
        '--max-redirs', '5',
        '--connect-timeout', (string)$connectTimeout,
        '--max-time', (string)$timeout,
        '--max-filesize', (string)$maxBytes,
        '-o', $tmp,
        '-w', "%{http_code}\t%{url_effective}",
    ];
    if (in_array($host, ['127.0.0.1', 'localhost', '::1'], true)) {
        $cmd[] = '--noproxy';
        $cmd[] = '*';
    }
    $cmd[] = '--';
    $cmd[] = $url;

    $descriptors = [0 => ['file', '/dev/null', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
    $proc = proc_open($cmd, $descriptors, $pipes);
    if (!is_resource($proc)) {
        @unlink($tmp);
        throw new RuntimeException('无法启动 curl 下载远程视频');
    }
    $stdout = stream_get_contents($pipes[1]);
    $stderr = stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    $rc = proc_close($proc);

    if ($rc === 127) {
        @unlink($tmp);
        throw new RuntimeException('未安装 curl');
    }
    [$httpCodeRaw, $effectiveUrl] = array_pad(explode("\t", trim((string)$stdout), 2), 2, '');
    $httpCode = (int)$httpCodeRaw;

    if ($rc === 63) {
        @unlink($tmp);
        throw new RuntimeException('URL_TOO_LARGE', 413);
    }
    if ($rc !== 0) {
        @unlink($tmp);
        $detail = $httpCode >= 400 ? "HTTP $httpCode" : strtok(trim((string)$stderr), "\r\n");
        throw new InvalidArgumentException('无法下载远程视频' . ($detail ? "：$detail" : ''));
    }
    if ($effectiveUrl !== '') {
        $effectiveScheme = strtolower((string)(parse_url($effectiveUrl, PHP_URL_SCHEME) ?? ''));
        $effectiveHost = (string)(parse_url($effectiveUrl, PHP_URL_HOST) ?? '');
        if (!in_array($effectiveScheme, ['http', 'https'], true) || $effectiveHost === '' || !isAllowedUrlHost($effectiveHost)) {
            @unlink($tmp);
            throw new InvalidArgumentException('远程视频重定向地址不在允许范围内');
        }
    }
    clearstatcache(true, $tmp);
    $size = @filesize($tmp);
    if ($size === false || $size <= 0) {
        @unlink($tmp);
        throw new InvalidArgumentException('远程视频内容为空');
    }
    if ($size > $maxBytes) {
        @unlink($tmp);
        throw new RuntimeException('URL_TOO_LARGE', 413);
    }
    return $tmp;
}

function resolveLocalVideoPath(string $videoPath): string
{
    if ($videoPath === '' || str_contains($videoPath, "\0")) {
        throw new InvalidArgumentException('video_path 无效');
    }
    $real = realpath($videoPath);
    if ($real === false || !is_file($real) || !is_readable($real)) {
        throw new InvalidArgumentException('video_path 指定的本地文件不存在或不可读');
    }
    $rootsEnv = getenv('SUBTITLE_LOCAL_ROOTS');
    $rawRoots = ($rootsEnv !== false && trim($rootsEnv) !== '') ? $rootsEnv : '/var/www';
    $allowed = false;
    foreach (explode(':', $rawRoots) as $entry) {
        $entry = trim($entry);
        if ($entry === '') {
            continue;
        }
        $rootReal = realpath($entry);
        if ($rootReal === false || !is_dir($rootReal)) {
            continue;
        }
        $prefix = rtrim($rootReal, '/') . '/';
        if (str_starts_with($real, $prefix)) {
            $allowed = true;
            break;
        }
    }
    if (!$allowed) {
        throw new InvalidArgumentException('video_path 不在允许的本地目录白名单内');
    }
    return $real;
}

function requestParams(): array
{
    $params = $_POST;
    if (stripos($_SERVER['CONTENT_TYPE'] ?? '', 'application/json') !== false) {
        $rawBody = file_get_contents('php://input');
        if (is_string($rawBody) && trim($rawBody) !== '') {
            $decoded = json_decode($rawBody, true);
            if (!is_array($decoded)) {
                respond(400, ['error' => '请求体不是有效的 JSON 对象']);
            }
            $params = array_merge($params, $decoded);
        }
    }
    return $params;
}

function parseOptionalBool(mixed $raw): ?bool
{
    if ($raw === null || $raw === '') {
        return null;
    }
    if (is_bool($raw)) {
        return $raw;
    }
    $val = strtolower(trim((string)$raw));
    if (in_array($val, ['1', 'true', 'yes', 'on'], true)) {
        return true;
    }
    if (in_array($val, ['0', 'false', 'no', 'off'], true)) {
        return false;
    }
    throw new InvalidArgumentException('布尔参数值无效');
}

function parseDetectTypesParam(mixed $raw, string $default = 'all'): string
{
    if ($raw === null || $raw === '') {
        return $default;
    }
    if (is_array($raw)) {
        $parts = array_map(static fn($v) => strtolower(trim((string)$v)), $raw);
    } elseif (is_string($raw)) {
        $trimmed = trim($raw);
        if (str_starts_with($trimmed, '[')) {
            $decoded = json_decode($trimmed, true);
            if (!is_array($decoded)) {
                throw new InvalidArgumentException('types 格式无效，可选 all、subtitle、watermark');
            }
            $parts = array_map(static fn($v) => strtolower(trim((string)$v)), $decoded);
        } else {
            $lower = strtolower($trimmed);
            if (in_array($lower, ['all', 'both'], true)) {
                return 'all';
            }
            $parts = array_map('trim', explode(',', $lower));
        }
    } else {
        throw new InvalidArgumentException('types 格式无效，可选 all、subtitle、watermark');
    }
    $parts = array_values(array_unique(array_filter($parts, static fn($v) => $v !== '')));
    if (!$parts || array_diff($parts, ['subtitle', 'watermark'])) {
        throw new InvalidArgumentException('types 仅支持 all、subtitle、watermark');
    }
    return count($parts) === 2 ? 'all' : $parts[0];
}

function parseMaxSamplesParam(mixed $raw, int $default = 24): int
{
    if ($raw === null || $raw === '') {
        return $default;
    }
    if (!is_numeric($raw) || (int)$raw != (float)$raw) {
        throw new InvalidArgumentException('max_samples 须为 2 到 60 之间的整数');
    }
    $value = (int)$raw;
    if ($value < 2 || $value > 60) {
        throw new InvalidArgumentException('max_samples 须为 2 到 60 之间的整数');
    }
    return $value;
}

function resolveRequestVideo(array $params): array
{
    $videoPathRaw = $params['video_path'] ?? null;
    if ($videoPathRaw !== null && !is_string($videoPathRaw)) {
        respond(422, ['error' => 'video_path 须为本地路径或 URL 字符串']);
    }
    $videoUrlRaw = $params['video_url'] ?? null;
    if ($videoUrlRaw !== null && !is_string($videoUrlRaw)) {
        respond(422, ['error' => 'video_url 须为 URL 字符串']);
    }
    $videoPath = is_string($videoPathRaw) ? trim($videoPathRaw) : '';
    $videoUrl = is_string($videoUrlRaw) ? trim($videoUrlRaw) : '';
    if ($videoPath !== '' && $videoUrl !== '' && $videoPath !== $videoUrl) {
        respond(422, ['error' => 'video_path 与 video_url 不能同时传入不同地址']);
    }

    $localSource = null;
    $remoteUrl = null;
    $file = null;
    $tmp = null;
    if ($videoUrl !== '') {
        $remoteUrl = validateVideoUrl($videoUrl, 'video_url');
    } elseif ($videoPath !== '') {
        if (preg_match('/^[a-z][a-z0-9+.-]*:\/\//i', $videoPath)) {
            if (!preg_match('/^https?:\/\//i', $videoPath)) {
                respond(422, ['error' => 'video_path 仅支持 http/https 地址或本地文件路径']);
            }
            $remoteUrl = validateVideoUrl($videoPath, 'video_path');
        } else {
            $localSource = resolveLocalVideoPath($videoPath);
        }
    } else {
        $file = $_FILES['video'] ?? null;
        if (($file['error'] ?? null) !== UPLOAD_ERR_OK) {
            // When the entire POST is too large, PHP discards both form fields and files.
            $limit = trim(ini_get('post_max_size'));
            $scale = ['g' => 1024 ** 3, 'm' => 1024 ** 2, 'k' => 1024];
            $bytes = (int)$limit * ($scale[strtolower(substr($limit, -1))] ?? 1);
            $tooLarge = ($bytes > 0 && (int)($_SERVER['CONTENT_LENGTH'] ?? 0) > $bytes)
                || in_array($file['error'] ?? null, [UPLOAD_ERR_INI_SIZE, UPLOAD_ERR_FORM_SIZE], true);
            respond($tooLarge ? 413 : 400, [
                'error' => $tooLarge ? '上传超出大小限制' : '需要上传完整的 video 文件',
            ]);
        }
        $tmp = $file['tmp_name'];
        if (!is_string($tmp) || !is_uploaded_file($tmp)) {
            respond(400, ['error' => '无效上传']);
        }
    }

    return [
        'local_source' => $localSource,
        'remote_url' => $remoteUrl,
        'file' => $file,
        'tmp' => $tmp,
    ];
}

function runAutoDetect(string $videoFile, string $types = 'all', int $maxSamples = 24): array
{
    $python = getenv('SUBTITLE_DETECT_PYTHON')
        ?: (getenv('VSR_PYTHON') ?: ROOT . '/video-subtitle-remover/.venv/bin/python');
    $script = getenv('SUBTITLE_DETECT_SCRIPT') ?: ROOT . '/php/inference/detect_regions.py';
    if (!is_string($python) || !is_executable($python) || !is_file($script)) {
        throw new RuntimeException('DETECT_UNAVAILABLE', 503);
    }

    $outTmp = tempnam(dataDir(), 'det_');
    if ($outTmp === false) {
        throw new RuntimeException('无法创建自动识别临时结果文件');
    }

    try {
        $cmd = [$python, '-u', $script, $videoFile, '--types', $types, '--max-samples', (string)$maxSamples, '--output', $outTmp];
        $descriptors = [0 => ['file', '/dev/null', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
        $proc = proc_open($cmd, $descriptors, $pipes);
        if (!is_resource($proc)) {
            throw new RuntimeException('无法启动自动识别进程');
        }
        stream_get_contents($pipes[1]);
        $stderr = stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        $rc = proc_close($proc);

        if ($rc !== 0) {
            $errMsg = '自动识别失败';
            foreach (array_reverse(preg_split('/\r?\n/', trim((string)$stderr)) ?: []) as $line) {
                $decoded = json_decode($line, true);
                if (is_array($decoded) && !empty($decoded['error'])) {
                    $errMsg = (string)$decoded['error'];
                    break;
                }
                if (trim($line) !== '') {
                    $errMsg = trim($line);
                    break;
                }
            }
            throw new RuntimeException(mb_substr($errMsg, 0, 400));
        }

        $rawOut = @file_get_contents($outTmp);
        $data = is_string($rawOut) ? json_decode($rawOut, true) : null;
        if (!is_array($data) || !isset($data['areas'], $data['regions'], $data['dimensions'])) {
            throw new RuntimeException('自动识别返回了无效结果');
        }
        return $data;
    } finally {
        @unlink($outTmp);
    }
}

function detectEndpoint(): never
{
    $params = requestParams();
    $types = parseDetectTypesParam($params['types'] ?? ($params['detect_types'] ?? null), 'all');
    $maxSamples = parseMaxSamplesParam($params['max_samples'] ?? null, 24);
    $video = resolveRequestVideo($params);

    $downloadedTmp = null;
    if ($video['remote_url'] !== null) {
        try {
            $downloadedTmp = downloadRemoteVideo($video['remote_url']);
        } catch (RuntimeException $e) {
            if ($e->getCode() === 413) {
                respond(413, ['error' => '远程视频超出大小限制']);
            }
            throw $e;
        }
        $sourceFile = $downloadedTmp;
    } elseif ($video['local_source'] !== null) {
        $sourceFile = $video['local_source'];
    } else {
        $sourceFile = $video['tmp'];
    }

    $result = null;
    $unavailable = false;
    try {
        dimensions($sourceFile);
        try {
            $result = runAutoDetect($sourceFile, $types, $maxSamples);
        } catch (RuntimeException $e) {
            if ($e->getCode() === 503 && $e->getMessage() === 'DETECT_UNAVAILABLE') {
                $unavailable = true;
            } else {
                throw $e;
            }
        }
    } finally {
        if ($downloadedTmp !== null && is_file($downloadedTmp)) {
            @unlink($downloadedTmp);
        }
    }
    if ($unavailable) {
        respond(503, ['error' => '自动识别环境不可用，请检查 Lite 推理环境与模型']);
    }
    respond(200, $result);
}

function submit(): never
{
    $params = requestParams();
    $video = resolveRequestVideo($params);
    $localSource = $video['local_source'];
    $remoteUrl = $video['remote_url'];
    $file = $video['file'];
    $tmp = $video['tmp'];

    $catalog = productCatalog();
    $mode = $params['mode'] ?? $catalog['default'];
    if (!is_string($mode) || !isset($catalog['modes'][$mode])) {
        respond(422, ['error' => 'mode 可选 ' . implode('、', array_keys($catalog['modes']))]);
    }
    if (array_key_exists('engine', $params) || array_key_exists('inference', $params)) {
        respond(422, ['error' => '三档处理使用所选档位的固定参数']);
    }
    if (isset($params['catalog_sha256']) && $params['catalog_sha256'] !== $catalog['catalog_sha256']) {
        respond(409, ['error' => '处理档位配置已更新，请刷新后重新提交']);
    }
    $hasAreas = array_key_exists('areas', $params) && $params['areas'] !== '' && $params['areas'] !== null;
    $hasRegions = array_key_exists('regions', $params) && $params['regions'] !== '' && $params['regions'] !== null;
    $autoDetectFlag = parseOptionalBool($params['auto_detect'] ?? null);
    $useAutoDetect = !$hasAreas && !$hasRegions && $autoDetectFlag !== false;
    if (!$hasAreas && !$hasRegions && !$useAutoDetect) {
        respond(422, ['error' => '需要提供 areas（或 regions）JSON 数组']);
    }
    if (!$hasAreas && $hasRegions && !is_string($params['regions']) && !is_array($params['regions'])) {
        respond(422, ['error' => 'regions 需要 JSON 数组']);
    }
    $detectTypes = $useAutoDetect
        ? parseDetectTypesParam($params['detect_types'] ?? ($params['types'] ?? null), $mode === 'lite' ? 'subtitle' : 'all')
        : 'all';
    $maxSamples = $useAutoDetect ? parseMaxSamplesParam($params['max_samples'] ?? null, 24) : 24;

    $downloadedTmp = null;
    if ($remoteUrl !== null) {
        try {
            $downloadedTmp = downloadRemoteVideo($remoteUrl);
        } catch (RuntimeException $e) {
            if ($e->getCode() === 413) {
                respond(413, ['error' => '远程视频超出大小限制']);
            }
            throw $e;
        }
        $sourceFile = $downloadedTmp;
    } elseif ($localSource !== null) {
        $sourceFile = $localSource;
    } else {
        $sourceFile = $tmp;
    }

    try {
        $size = dimensions($sourceFile);
        if (isset($params['dimensions'])) {
            $rawDimensions = $params['dimensions'];
            $expectedSize = is_string($rawDimensions) ? json_decode($rawDimensions, true) : $rawDimensions;
            if ($expectedSize !== $size) {
                throw new InvalidArgumentException('选区使用的显示尺寸与视频不一致');
            }
        }
        $sourceAreas = null;
        $autoDetected = false;
        if ($useAutoDetect) {
            try {
                $detected = runAutoDetect($sourceFile, $detectTypes, $maxSamples);
            } catch (RuntimeException $e) {
                if ($e->getCode() === 503 && $e->getMessage() === 'DETECT_UNAVAILABLE') {
                    if ($downloadedTmp !== null && is_file($downloadedTmp)) {
                        @unlink($downloadedTmp);
                    }
                    if ($autoDetectFlag === true) {
                        respond(503, ['error' => '自动识别环境不可用，请检查 Lite 推理环境与模型']);
                    }
                    respond(422, ['error' => '需要提供 areas（或 regions）JSON 数组']);
                }
                throw $e;
            }
            if (empty($detected['regions'])) {
                if ($downloadedTmp !== null && is_file($downloadedTmp)) {
                    @unlink($downloadedTmp);
                }
                respond(422, ['error' => '未自动检测到字幕或水印区域，请手动指定 areas 或 regions']);
            }
            $regions = validRegions(json_decode(json_encode($detected['regions'])), $size);
            $sourceAreas = $detected['areas'];
            $autoDetected = true;
        } elseif ($hasAreas) {
            $rawAreas = $params['areas'];
            $decodedAreas = is_string($rawAreas) ? json_decode($rawAreas) : json_decode(json_encode($rawAreas));
            $regions = validAreas($decodedAreas, $size);
            $sourceAreas = is_string($rawAreas) ? json_decode($rawAreas, true) : $rawAreas;
        } else {
            $raw = $params['regions'];
            $decodedRegions = is_string($raw) ? json_decode($raw) : json_decode(json_encode($raw));
            $regions = validRegions($decodedRegions, $size);
        }
        $plan = resolveProductPlan($mode, array_column($regions, 'type'));
        $source = ($_SERVER['HTTP_X_SUBTITLE_CLIENT'] ?? '') === 'web' ? 'web' : 'api';
        if ($remoteUrl !== null) {
            $name = filenameFromUrl($remoteUrl);
        } else {
            $rawName = $localSource !== null ? basename($localSource) : (string)$file['name'];
            $name = basename(str_replace('\\', '/', $rawName));
            $name = preg_replace('/[[:cntrl:]]/u', '', $name) ?: 'video';
        }
        $id = bin2hex(random_bytes(16));
        $dir = dataDir() . '/' . $id;
        if (!mkdir($dir, 0770)) {
            throw new RuntimeException('无法创建任务');
        }
        try {
            if ($downloadedTmp !== null) {
                if (!rename($downloadedTmp, "$dir/source.video")) {
                    throw new RuntimeException('保存远程视频文件失败');
                }
                $downloadedTmp = null;
            } elseif ($localSource !== null) {
                if (!@symlink($localSource, "$dir/source.video") && !copy($localSource, "$dir/source.video")) {
                    throw new RuntimeException('关联本地视频文件失败');
                }
            } elseif (!move_uploaded_file($tmp, "$dir/source.video")) {
                throw new RuntimeException('保存上传文件失败');
            }
            $config = ['mode' => $mode, 'dimensions' => $size, 'regions' => $regions, 'original_filename' => $name,
                'submitted_via' => $source, 'resolved_plan' => $plan];
            if ($localSource !== null) {
                $config['source_path'] = $localSource;
            }
            if ($remoteUrl !== null) {
                $config['source_url'] = $remoteUrl;
            }
            if ($sourceAreas !== null) {
                $config['areas'] = $sourceAreas;
            }
            if ($autoDetected) {
                $config['auto_detected'] = true;
            }
            $json = json_encode($config, JSON_THROW_ON_ERROR | JSON_PRESERVE_ZERO_FRACTION | JSON_UNESCAPED_UNICODE);
            if (file_put_contents("$dir/request.json", $json) === false) {
                throw new RuntimeException('保存任务信息失败');
            }
            $now = microtime(true);
            query("INSERT INTO jobs (id, name, mode, state, stage, created, queued_at) VALUES (?, ?, ?, 'queued', '排队中', ?, ?)",
                [$id, $name, $mode, (int)$now, $now]);
        } catch (Throwable $e) {
            foreach (['source.video', 'request.json'] as $f) {
                if (is_link("$dir/$f") || is_file("$dir/$f")) {
                    unlink("$dir/$f");
                }
            }
            rmdir($dir);
            throw $e;
        }
    } finally {
        if ($downloadedTmp !== null && is_file($downloadedTmp)) {
            @unlink($downloadedTmp);
        }
    }
    header("Location: /api/jobs/$id");
    $response = [
        'id' => $id, 'mode' => $mode, 'state' => 'queued', 'dimensions' => $size, 'regions' => $regions,
        'status_url' => "/api/jobs/$id", 'submitted_via' => $source, 'resolved_plan' => $plan,
    ];
    if ($autoDetected) {
        $response['auto_detected'] = true;
        $response['areas'] = $sourceAreas;
    }
    respond(202, $response);
}

try {
    header('Cache-Control: no-store');
    $path = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);
    $method = $_SERVER['REQUEST_METHOD'];
    if ($path === '/api/modes' && $method === 'GET') {
        respond(200, productCatalog());
    }
    if ($path === '/api/detect' && $method === 'POST') {
        detectEndpoint();
    }
    if ($path === '/api/cache' && $method === 'GET') {
        respond(200, cacheSummary());
    }
    if ($path === '/api/cache/cleanup' && $method === 'POST') {
        $params = array_merge($_GET, $_POST);
        $rawBody = file_get_contents('php://input');
        if (is_string($rawBody) && trim($rawBody) !== ''
            && stripos($_SERVER['CONTENT_TYPE'] ?? '', 'application/json') !== false) {
            $decoded = json_decode($rawBody, true);
            if (!is_array($decoded)) {
                respond(400, ['error' => '请求体不是有效的 JSON 对象']);
            }
            $params = array_merge($params, $decoded);
        }
        respond(200, cleanupCache($params));
    }
    if ($method === 'POST' && ($path === '/api/jobs' || str_ends_with($path, '/retry'))) {
        // Hold until submission commits. Maintenance takes the exclusive lock before draining.
        $submission = fopen(dataDir() . '/submissions.lock', 'c');
        if (!$submission) {
            throw new RuntimeException('无法打开队列提交锁');
        }
        if (!flock($submission, LOCK_SH | LOCK_NB)) {
            respond(503, ['error' => '服务正在维护，请稍后重新提交']);
        }
    }
    if ($path === '/api/jobs' && $method === 'POST') {
        submit();
    }
    if (!preg_match('~^/api/jobs/([a-f0-9]{32})(/output|/retry)?$~D', $path, $m)) {
        respond(404, ['error' => '接口不存在']);
    }
    $id = $m[1];
    $job = query('SELECT * FROM jobs WHERE id=?', [$id])->fetch(PDO::FETCH_ASSOC);
    if (!$job) {
        respond(404, ['error' => '任务不存在']);
    }
    $action = $m[2] ?? '';
    if ($action === '' && $method === 'GET') {
        $folder = dataDir() . "/$id";
        $config = is_file("$folder/request.json") ? json_decode(file_get_contents("$folder/request.json"), true) : [];
        $job['output_url'] = $job['state'] === 'done' ? "/api/jobs/$id/output" : null;
        $job['can_retry'] = $job['state'] === 'failed';
        $job['submitted_via'] = $config['submitted_via'] ?? null;
        $job['resolved_plan'] = $config['resolved_plan'] ?? null;
        $job['regions'] = $config['regions'] ?? null;
        $job['dimensions'] = $config['dimensions'] ?? null;
        if (isset($config['areas'])) {
            $job['areas'] = $config['areas'];
        }
        if (!empty($config['auto_detected'])) {
            $job['auto_detected'] = true;
        }
        $job['pipeline'] = $job['resolved_plan']['stages'] ?? null;
        if ($job['state'] === 'done' && is_file("$folder/standard/quality.json")) {
            $job['quality'] = json_decode(file_get_contents("$folder/standard/quality.json"), true);
        }
        $queued = (float)($job['queued_at'] ?? $job['created']);
        if ($job['state'] === 'queued') {
            $job['queue_wait_seconds'] = round(max(0, microtime(true) - $queued), 2);
        } elseif (query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_runs'")->fetchColumn()) {
            $run = query('SELECT run_id, started_at, finished_at FROM job_runs WHERE job_id=? ORDER BY started_at DESC LIMIT 1',
                [$id])->fetch(PDO::FETCH_ASSOC);
            if ($run) {
                $job['run_id'] = $run['run_id'];
                $job['started_at'] = (float)$run['started_at'];
                $job['queue_wait_seconds'] = round(max(0, $job['started_at'] - $queued), 2);
                $job['elapsed_seconds'] = round(max(0, ($run['finished_at'] ?? microtime(true)) - $job['started_at']), 2);
            }
        }
        if ($job['state'] !== 'queued' && is_file("$folder/execution.json")) {
            $execution = json_decode(file_get_contents("$folder/execution.json"), true);
            if (($execution['run_id'] ?? null) === ($job['run_id'] ?? null)) {
                $job['execution'] = $execution;
            }
        }
        respond(200, $job);
    }
    if ($action === '' && $method === 'DELETE') {
        try {
            respond(200, deleteSingleJob($id));
        } catch (RuntimeException $e) {
            if ($e->getMessage() === 'JOB_NOT_FOUND') {
                respond(404, ['error' => '任务不存在']);
            }
            if ($e->getMessage() === 'JOB_ACTIVE') {
                respond(409, ['error' => '正在排队或处理中的任务不能删除']);
            }
            throw $e;
        }
    }
    if ($action === '/retry' && $method === 'POST') {
        $update = query("UPDATE jobs SET state='queued', queued_at=?, percent=0, stage='等待重试', error=NULL WHERE id=? AND state='failed'", [microtime(true), $id]);
        if (!$update->rowCount()) {
            respond(409, ['error' => '只能重试失败任务']);
        }
        respond(202, ['id' => $id, 'state' => 'queued']);
    }
    if ($action !== '/output' || $method !== 'GET') {
        respond(405, ['error' => '请求方法不支持']);
    }
    if ($job['state'] !== 'done') {
        respond(409, ['error' => '成片尚未就绪']);
    }
    $file = dataDir() . "/$id/result.mp4";
    if (!is_file($file)) {
        throw new RuntimeException('成片文件缺失');
    }
    $filename = pathinfo($job['name'], PATHINFO_FILENAME) . '_处理后.mp4';
    header('Content-Type: video/mp4');
    header("Content-Disposition: attachment; filename=\"processed.mp4\"; filename*=UTF-8''" . rawurlencode($filename));
    header('Content-Length: ' . filesize($file));
    readfile($file);
} catch (InvalidArgumentException $e) {
    respond(422, ['error' => $e->getMessage()]);
} catch (Throwable $e) {
    error_log((string)$e);
    respond(500, ['error' => '服务未能完成请求，请查看服务日志']);
}
