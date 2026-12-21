<?php
declare(strict_types=1);

const ROOT = __DIR__ . '/..';
require_once __DIR__ . '/product_modes.php';

function dataDir(): string
{
    $dir = getenv('SUBTITLE_DATA_DIR') ?: ROOT . '/php/var';
    if (!is_dir($dir) && !mkdir($dir, 0770, true) && !is_dir($dir)) {
        throw new RuntimeException('无法建立任务目录');
    }
    return realpath($dir);
}

function db(): PDO
{
    static $pdo;
    if ($pdo) {
        return $pdo;
    }
    $pdo = new PDO('sqlite:' . dataDir() . '/queue.sqlite', null, null, [PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION]);
    $pdo->exec('PRAGMA busy_timeout=10000');
    $pdo->exec("CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, mode TEXT NOT NULL, state TEXT NOT NULL,
        percent INTEGER NOT NULL DEFAULT 0, stage TEXT NOT NULL, error TEXT, created INTEGER NOT NULL, queued_at REAL
    )");
    if ((int)$pdo->query('PRAGMA user_version')->fetchColumn() < 2) {
        // Separate HTTP workers and the scheduler can open an old database at the same time.
        $pdo->exec('BEGIN IMMEDIATE');
        try {
            $version = (int)$pdo->query('PRAGMA user_version')->fetchColumn();
            if ($version === 0) {
                $pdo->exec("UPDATE jobs SET mode='pro' WHERE mode='standard'");
                $pdo->exec("UPDATE jobs SET mode='max' WHERE mode='fine'");
            }
            if ($version < 2) {
                $columns = $pdo->query('PRAGMA table_info(jobs)')->fetchAll(PDO::FETCH_COLUMN, 1);
                if (!in_array('queued_at', $columns, true)) {
                    $pdo->exec('ALTER TABLE jobs ADD COLUMN queued_at REAL');
                }
                $pdo->exec('UPDATE jobs SET queued_at=created WHERE queued_at IS NULL');
                $pdo->exec('PRAGMA user_version=2');
            }
            $pdo->exec('COMMIT');
        } catch (Throwable $e) {
            $pdo->exec('ROLLBACK');
            throw $e;
        }
    }
    return $pdo;
}

function query(string $sql, array $values = []): PDOStatement
{
    $s = db()->prepare($sql);
    $s->execute($values);
    return $s;
}

function validRegions(mixed $regions, array $size): array
{
    if (!is_array($regions) || !array_is_list($regions) || !$regions) {
        throw new InvalidArgumentException('regions 需要至少一个字幕或水印框');
    }
    $normalized = [];
    foreach ($regions as $region) {
        $type = $region->type ?? null;
        $box = $region->roi ?? null;
        if (!in_array($type, ['subtitle', 'watermark'], true) ||
            !is_array($box) || !array_is_list($box) || count($box) !== 4 ||
            count(array_filter($box, 'is_int')) !== 4) {
            throw new InvalidArgumentException('每个区域需要 type 和四个整数 roi 坐标');
        }
        [$x, $y, $r, $b] = $box;
        if ($x < 0 || $y < 0 || $r - $x < 2 || $b - $y < 2 || $r > $size[0] || $b > $size[1]) {
            throw new InvalidArgumentException('选区超出视频显示尺寸或过小');
        }
        $normalized[] = ['type' => $type, 'roi' => $box];
    }
    return $normalized;
}

function validAreas(mixed $areas, array $size): array
{
    if (!is_array($areas) || !array_is_list($areas) || !$areas) {
        throw new InvalidArgumentException('areas 需要至少一个字幕或水印框');
    }
    [$width, $height] = $size;
    $normalized = [];
    foreach ($areas as $item) {
        if (!is_object($item)) {
            throw new InvalidArgumentException('areas 每项需要包含坐标和 erasureType 对象');
        }
        $type = $item->erasureType ?? ($item->type ?? null);
        if (!in_array($type, ['subtitle', 'watermark'], true)) {
            throw new InvalidArgumentException('erasureType 仅支持 subtitle 或 watermark');
        }
        if (isset($item->x1, $item->y1, $item->x2, $item->y2)
            && is_numeric($item->x1) && is_numeric($item->y1)
            && is_numeric($item->x2) && is_numeric($item->y2)) {
            $coords = [(float)$item->x1, (float)$item->y1, (float)$item->x2, (float)$item->y2];
        } elseif (isset($item->area) && is_string($item->area)) {
            $parts = preg_split('/[\s,]+/', trim($item->area));
            if (!$parts || count($parts) !== 4 || count(array_filter($parts, 'is_numeric')) !== 4) {
                throw new InvalidArgumentException('area 需要 4 个 0 到 1 之间的坐标数值');
            }
            $coords = array_map('floatval', $parts);
        } else {
            throw new InvalidArgumentException('每个区域需要 x1/y1/x2/y2 或 area 坐标');
        }
        [$x1, $y1, $x2, $y2] = $coords;
        foreach ($coords as $v) {
            if (!is_finite($v) || $v < 0.0 || $v > 1.0) {
                throw new InvalidArgumentException('areas 归一化坐标须在 0 到 1 之间');
            }
        }
        if ($x2 <= $x1 || $y2 <= $y1) {
            throw new InvalidArgumentException('areas 坐标须满足 x1 < x2 且 y1 < y2');
        }
        $px1 = max(0, min($width - 2, (int)round($x1 * $width)));
        $py1 = max(0, min($height - 2, (int)round($y1 * $height)));
        $px2 = max($px1 + 2, min($width, (int)round($x2 * $width)));
        $py2 = max($py1 + 2, min($height, (int)round($y2 * $height)));
        $normalized[] = ['type' => $type, 'roi' => [$px1, $py1, $px2, $py2]];
    }
    return $normalized;
}

function dimensions(string $file): array
{
    $cmd = [getenv('FFPROBE') ?: 'ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-format_whitelist', 'mov,matroska,webm,avi,flv,mpegts,mpeg,asf,ogg',
        '-select_streams', 'v:0', '-show_streams',
        '-of', 'json', $file];
    $descriptors = [0 => ['file', '/dev/null', 'r'], 1 => ['pipe', 'w'], 2 => ['file', '/dev/null', 'w']];
    $proc = proc_open($cmd, $descriptors, $pipes);
    if (!is_resource($proc)) {
        throw new RuntimeException('无法启动 ffprobe');
    }
    $info = json_decode(stream_get_contents($pipes[1]), true);
    fclose($pipes[1]);
    $rc = proc_close($proc);
    if ($rc === 127) {
        throw new RuntimeException('未安装 ffprobe');
    }
    $s = $info['streams'][0] ?? [];
    if ($rc || empty($s['width']) || empty($s['height'])) {
        throw new InvalidArgumentException('文件中没有可读取的视频轨道');
    }
    $w = (int)$s['width'];
    $h = (int)$s['height'];
    if (preg_match('~^(\d+):(\d+)$~', $s['sample_aspect_ratio'] ?? '', $m) && (int)$m[1] > 0 && (int)$m[2] > 0) {
        $w = max(1, (int)round($w * (int)$m[1] / (int)$m[2]));
    }
    foreach ($s['side_data_list'] ?? [] as $side) {
        if (abs((int)($side['rotation'] ?? 0)) % 180 === 90) {
            return [$h, $w];
        }
    }
    if (abs((int)($s['tags']['rotate'] ?? 0)) % 180 === 90) {
        return [$h, $w];
    }
    return [$w, $h];
}

function tableExists(string $name): bool
{
    return (bool)query("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [$name])->fetchColumn();
}

function activeRunJobIds(): array
{
    if (!tableExists('job_runs')) {
        return [];
    }
    $rows = query('SELECT DISTINCT job_id FROM job_runs WHERE finished_at IS NULL')->fetchAll(PDO::FETCH_COLUMN);
    return array_fill_keys($rows ?: [], true);
}

function hasActiveLease(string $folder): bool
{
    $locks = glob("$folder/runs/*/lease.lock") ?: [];
    foreach ($locks as $lock) {
        $fp = @fopen($lock, 'c');
        if (!$fp) {
            continue;
        }
        $locked = !flock($fp, LOCK_EX | LOCK_NB);
        if (!$locked) {
            flock($fp, LOCK_UN);
        }
        fclose($fp);
        if ($locked) {
            return true;
        }
    }
    return false;
}

function pathSizeBytes(string $path): int
{
    if (is_link($path)) {
        return 0;
    }
    if (is_file($path)) {
        return max(0, (int)@filesize($path));
    }
    if (!is_dir($path)) {
        return 0;
    }
    $bytes = 0;
    $entries = @scandir($path);
    if ($entries === false) {
        return 0;
    }
    foreach ($entries as $entry) {
        if ($entry === '.' || $entry === '..') {
            continue;
        }
        $bytes += pathSizeBytes("$path/$entry");
    }
    return $bytes;
}

function removeTree(string $path): int
{
    if (is_link($path)) {
        @unlink($path);
        return 0;
    }
    if (is_file($path)) {
        $size = max(0, (int)@filesize($path));
        return @unlink($path) ? $size : 0;
    }
    if (!is_dir($path)) {
        return 0;
    }
    $freed = 0;
    $entries = @scandir($path);
    if ($entries !== false) {
        foreach ($entries as $entry) {
            if ($entry === '.' || $entry === '..') {
                continue;
            }
            $freed += removeTree("$path/$entry");
        }
    }
    @rmdir($path);
    return $freed;
}

function intermediateTargets(string $folder): array
{
    if (!is_dir($folder)) {
        return [];
    }
    $targets = [];
    foreach (['standard', 'fine', 'runs', 'comparison.mp4', 'worker.log'] as $name) {
        $path = "$folder/$name";
        if (file_exists($path) || is_link($path)) {
            $targets[] = $path;
        }
    }
    $entries = @scandir($folder) ?: [];
    foreach ($entries as $entry) {
        if ($entry === '.' || $entry === '..') {
            continue;
        }
        if (str_ends_with($entry, '.tmp') || str_contains($entry, '.partial')) {
            $targets[] = "$folder/$entry";
        }
    }
    return array_values(array_unique($targets));
}

function jobLastActivity(array $job, string $folder): float
{
    $ts = max((float)($job['created'] ?? 0), (float)($job['queued_at'] ?? 0));
    if (tableExists('job_runs')) {
        $runTs = query('SELECT MAX(COALESCE(finished_at, started_at)) FROM job_runs WHERE job_id=?', [$job['id']])->fetchColumn();
        if ($runTs !== false && $runTs !== null) {
            $ts = max($ts, (float)$runTs);
        }
    }
    foreach (["$folder/result.mp4", $folder] as $p) {
        $mtime = @filemtime($p);
        if ($mtime !== false) {
            $ts = max($ts, (float)$mtime);
        }
    }
    return $ts;
}

function deleteJobDbRow(string $id, array $allowedStates): bool
{
    $pdo = db();
    $placeholders = implode(',', array_fill(0, count($allowedStates), '?'));
    $hasRuns = tableExists('job_runs');
    $hasWait = tableExists('scheduler_wait');
    $pdo->exec('BEGIN IMMEDIATE');
    try {
        if ($hasRuns) {
            $active = $pdo->prepare('SELECT 1 FROM job_runs WHERE job_id=? AND finished_at IS NULL LIMIT 1');
            $active->execute([$id]);
            if ($active->fetchColumn()) {
                $pdo->exec('ROLLBACK');
                return false;
            }
        }
        $stmt = $pdo->prepare("DELETE FROM jobs WHERE id=? AND state IN ($placeholders)");
        $stmt->execute([$id, ...$allowedStates]);
        if ($stmt->rowCount() !== 1) {
            $pdo->exec('ROLLBACK');
            return false;
        }
        if ($hasWait) {
            $pdo->prepare('DELETE FROM scheduler_wait WHERE job_id=?')->execute([$id]);
        }
        if ($hasRuns) {
            $pdo->prepare('DELETE FROM job_runs WHERE job_id=?')->execute([$id]);
        }
        $pdo->exec('COMMIT');
        return true;
    } catch (Throwable $e) {
        $pdo->exec('ROLLBACK');
        throw $e;
    }
}

function cacheSummary(): array
{
    $dir = dataDir();
    $jobs = query('SELECT id, state FROM jobs')->fetchAll(PDO::FETCH_ASSOC);
    $known = [];
    $counts = ['queued' => 0, 'running' => 0, 'done' => 0, 'failed' => 0, 'orphan_dirs' => 0];
    $totalBytes = 0;
    $cleanableBytes = 0;
    $intermediatesBytes = 0;
    $activeRuns = activeRunJobIds();

    foreach ($jobs as $job) {
        $id = (string)$job['id'];
        $state = (string)$job['state'];
        $known[$id] = true;
        if (isset($counts[$state])) {
            $counts[$state]++;
        }
        $folder = "$dir/$id";
        $size = pathSizeBytes($folder);
        $totalBytes += $size;
        $isFinished = in_array($state, ['done', 'failed'], true) && empty($activeRuns[$id]) && !hasActiveLease($folder);
        if ($isFinished) {
            $cleanableBytes += $size;
            foreach (intermediateTargets($folder) as $target) {
                $intermediatesBytes += pathSizeBytes($target);
            }
        }
    }

    foreach (@scandir($dir) ?: [] as $entry) {
        if (!preg_match('/^[a-f0-9]{32}$/', $entry) || isset($known[$entry])) {
            continue;
        }
        $folder = "$dir/$entry";
        if (!is_dir($folder) || is_link($folder)) {
            continue;
        }
        $counts['orphan_dirs']++;
        $size = pathSizeBytes($folder);
        $totalBytes += $size;
        if (!hasActiveLease($folder)) {
            $cleanableBytes += $size;
        }
    }

    $diskFree = max(0, (int)@disk_free_space($dir));
    return [
        'counts' => $counts,
        'total_bytes' => $totalBytes,
        'total_mb' => round($totalBytes / 1048576, 2),
        'cleanable_bytes' => $cleanableBytes,
        'cleanable_mb' => round($cleanableBytes / 1048576, 2),
        'intermediates_bytes' => $intermediatesBytes,
        'intermediates_mb' => round($intermediatesBytes / 1048576, 2),
        'disk_free_bytes' => $diskFree,
        'disk_free_mb' => round($diskFree / 1048576, 2),
    ];
}

function deleteSingleJob(string $id): array
{
    $job = query('SELECT id, state FROM jobs WHERE id=?', [$id])->fetch(PDO::FETCH_ASSOC);
    if (!$job) {
        throw new RuntimeException('JOB_NOT_FOUND');
    }
    $folder = dataDir() . "/$id";
    $activeRuns = activeRunJobIds();
    if (!in_array($job['state'], ['done', 'failed'], true) || !empty($activeRuns[$id]) || hasActiveLease($folder)) {
        throw new RuntimeException('JOB_ACTIVE');
    }
    if (!deleteJobDbRow($id, ['done', 'failed'])) {
        throw new RuntimeException('JOB_ACTIVE');
    }
    $freed = removeTree($folder);
    $diskFree = max(0, (int)@disk_free_space(dataDir()));
    return [
        'id' => $id,
        'deleted' => true,
        'freed_bytes' => $freed,
        'freed_mb' => round($freed / 1048576, 2),
        'disk_free_mb' => round($diskFree / 1048576, 2),
    ];
}

function cleanupCache(array $params): array
{
    $scope = isset($params['scope']) && $params['scope'] !== '' ? (string)$params['scope'] : 'finished';
    if (!in_array($scope, ['finished', 'done', 'failed', 'intermediates'], true)) {
        throw new InvalidArgumentException('scope 可选 finished、done、failed、intermediates');
    }
    $olderRaw = $params['older_than_seconds'] ?? 0;
    if (!is_numeric($olderRaw) || (float)$olderRaw < 0) {
        throw new InvalidArgumentException('older_than_seconds 须为非负整数');
    }
    $olderThan = (int)$olderRaw;
    $dryRunRaw = $params['dry_run'] ?? false;
    $dryRun = is_bool($dryRunRaw)
        ? $dryRunRaw
        : in_array(strtolower(trim((string)$dryRunRaw)), ['1', 'true', 'yes'], true);

    $filterIds = null;
    if (array_key_exists('job_ids', $params) && $params['job_ids'] !== null && $params['job_ids'] !== '') {
        $rawIds = is_string($params['job_ids']) ? json_decode($params['job_ids'], true) : $params['job_ids'];
        if (!is_array($rawIds) || !array_is_list($rawIds)) {
            throw new InvalidArgumentException('job_ids 需要任务 ID 数组');
        }
        $filterIds = [];
        foreach ($rawIds as $jid) {
            if (!is_string($jid) || !preg_match('/^[a-f0-9]{32}$/', $jid)) {
                throw new InvalidArgumentException('job_ids 包含无效的任务 ID');
            }
            $filterIds[$jid] = true;
        }
    }

    $allowedStates = match ($scope) {
        'done' => ['done'],
        'failed' => ['failed'],
        default => ['done', 'failed'],
    };
    $cutoff = $olderThan > 0 ? (microtime(true) - $olderThan) : null;
    $dir = dataDir();
    $jobs = query('SELECT id, state, created, queued_at FROM jobs')->fetchAll(PDO::FETCH_ASSOC);
    $known = [];
    $activeRuns = activeRunJobIds();
    $deletedJobs = [];
    $cleanedJobs = [];
    $deletedOrphans = [];
    $skippedActive = [];
    $freedBytes = 0;

    foreach ($jobs as $job) {
        $id = (string)$job['id'];
        $state = (string)$job['state'];
        $known[$id] = true;
        if ($filterIds !== null && !isset($filterIds[$id])) {
            continue;
        }
        $folder = "$dir/$id";
        if (!in_array($state, $allowedStates, true)) {
            if (in_array($state, ['queued', 'running'], true)) {
                $skippedActive[] = $id;
            }
            continue;
        }
        if (!empty($activeRuns[$id]) || hasActiveLease($folder)) {
            $skippedActive[] = $id;
            continue;
        }
        if ($cutoff !== null && jobLastActivity($job, $folder) > $cutoff) {
            continue;
        }

        if ($scope === 'intermediates') {
            $targets = intermediateTargets($folder);
            $jobFreed = 0;
            foreach ($targets as $target) {
                $jobFreed += $dryRun ? pathSizeBytes($target) : removeTree($target);
            }
            if ($jobFreed > 0 || $targets) {
                $cleanedJobs[] = $id;
                $freedBytes += $jobFreed;
            }
            continue;
        }

        if ($dryRun) {
            $deletedJobs[] = $id;
            $freedBytes += pathSizeBytes($folder);
        } elseif (deleteJobDbRow($id, $allowedStates)) {
            $deletedJobs[] = $id;
            $freedBytes += removeTree($folder);
        } else {
            $skippedActive[] = $id;
        }
    }

    if ($scope === 'finished' && $filterIds === null) {
        foreach (@scandir($dir) ?: [] as $entry) {
            if (!preg_match('/^[a-f0-9]{32}$/', $entry) || isset($known[$entry])) {
                continue;
            }
            $folder = "$dir/$entry";
            if (!is_dir($folder) || is_link($folder)) {
                continue;
            }
            if (hasActiveLease($folder)) {
                $skippedActive[] = $entry;
                continue;
            }
            if ($cutoff !== null && (float)@filemtime($folder) > $cutoff) {
                continue;
            }
            $deletedOrphans[] = $entry;
            $freedBytes += $dryRun ? pathSizeBytes($folder) : removeTree($folder);
        }
    }

    $diskFree = max(0, (int)@disk_free_space($dir));
    return [
        'scope' => $scope,
        'dry_run' => $dryRun,
        'older_than_seconds' => $olderThan,
        'deleted_jobs' => $deletedJobs,
        'cleaned_jobs' => $cleanedJobs,
        'deleted_orphans' => $deletedOrphans,
        'skipped_active' => $skippedActive,
        'freed_bytes' => $freedBytes,
        'freed_mb' => round($freedBytes / 1048576, 2),
        'disk_free_mb' => round($diskFree / 1048576, 2),
    ];
}
