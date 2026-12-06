<?php
/**
 * BiteLens PHP -> Python ML API Bridge (XAMPP Ready)
 *
 * Routes web requests (`health`, `overview`, `predict`, `history`, `detail`,
 * `delete`, `clear`, `export`, `train`) directly to `ml/cli_bridge.py` using
 * the project's virtual environment Python interpreter.
 *
 * Requires no extra PHP extensions (uses Python's built-in sqlite3 + scikit-learn).
 */

declare(strict_types=1);

error_reporting(E_ALL);
ini_set('display_errors', '0');

header('Access-Control-Allow-Origin: *');
header('Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS');
header('Access-Control-Allow-Headers: Content-Type');

if (($_SERVER['REQUEST_METHOD'] ?? 'GET') === 'OPTIONS') {
    http_response_code(204);
    exit;
}

/**
 * Send a JSON error response and terminate.
 */
function send_json_error(string $message, int $status = 500): void
{
    http_response_code($status);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode(['error' => $message], JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
    exit;
}

/**
 * Locate the project virtual environment Python interpreter, falling back to system python.
 */
function resolve_python_binary(): string
{
    $candidates = [
        __DIR__ . DIRECTORY_SEPARATOR . '.venv' . DIRECTORY_SEPARATOR . 'Scripts' . DIRECTORY_SEPARATOR . 'python.exe',
        __DIR__ . DIRECTORY_SEPARATOR . '.venv' . DIRECTORY_SEPARATOR . 'bin' . DIRECTORY_SEPARATOR . 'python',
    ];
    foreach ($candidates as $path) {
        if (is_file($path)) {
            return $path;
        }
    }
    return 'python';
}

/**
 * Execute `ml/cli_bridge.py` passing JSON over stdin and decoding JSON from stdout.
 *
 * @param array<string, mixed> $payload
 * @return array{http_status: int, data: mixed}
 */
function invoke_python_bridge(array $payload): array
{
    $pythonBin = resolve_python_binary();
    $bridgeScript = __DIR__ . DIRECTORY_SEPARATOR . 'ml' . DIRECTORY_SEPARATOR . 'cli_bridge.py';

    if (!is_file($bridgeScript)) {
        send_json_error('Python bridge script ml/cli_bridge.py was not found.', 500);
    }

    putenv('PYTHONIOENCODING=utf-8');

    $descriptors = [
        0 => ['pipe', 'r'], // stdin
        1 => ['pipe', 'w'], // stdout
        2 => ['pipe', 'w'], // stderr
    ];

    $cmd = PHP_VERSION_ID >= 70400
        ? [$pythonBin, $bridgeScript]
        : '"' . $pythonBin . '" "' . $bridgeScript . '"';

    $process = @proc_open($cmd, $descriptors, $pipes, __DIR__);
    if (!is_resource($process)) {
        send_json_error(
            'Unable to start Python interpreter from PHP. Check the project virtual environment or install Python.',
            500
        );
    }

    $jsonInput = json_encode($payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
    fwrite($pipes[0], $jsonInput !== false ? $jsonInput : '{}');
    fclose($pipes[0]);

    $stdout = stream_get_contents($pipes[1]);
    $stderr = stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);

    $exitCode = proc_close($process);

    $decoded = json_decode((string) $stdout, true);
    if (!is_array($decoded) || !array_key_exists('data', $decoded)) {
        $detail = trim((string) $stderr);
        if ($detail === '') {
            $detail = trim((string) $stdout);
        }
        send_json_error(
            'Python ML bridge failed (exit ' . $exitCode . ')' . ($detail !== '' ? ': ' . $detail : '.'),
            500
        );
    }

    return [
        'http_status' => isset($decoded['http_status']) ? (int) $decoded['http_status'] : 200,
        'data' => $decoded['data'],
    ];
}

// Parse action & request parameters
$action = strtolower(trim((string) ($_GET['action'] ?? $_POST['action'] ?? 'health')));
$method = strtoupper((string) ($_SERVER['REQUEST_METHOD'] ?? 'GET'));

// Allow DELETE on action=history to clear all records cleanly
if ($action === 'history' && $method === 'DELETE') {
    $action = 'clear';
}

$payload = ['action' => $action];
$tempUploadPath = null;
register_shutdown_function(static function () use (&$tempUploadPath): void {
    if ($tempUploadPath !== null && is_file($tempUploadPath)) {
        @unlink($tempUploadPath);
    }
});

try {
    if ($action === 'predict') {
        if ($method !== 'POST') {
            send_json_error('POST method required for prediction.', 405);
        }

        // Case 1: Multipart image file upload
        if (isset($_FILES['file']) && is_array($_FILES['file']) && ($_FILES['file']['name'] ?? '') !== '') {
            $file = $_FILES['file'];
            if (($file['error'] ?? UPLOAD_ERR_NO_FILE) !== UPLOAD_ERR_OK) {
                send_json_error('File upload error code: ' . (string) $file['error'], 400);
            }
            if (($file['size'] ?? 0) > 10 * 1024 * 1024) {
                send_json_error('Uploaded image exceeds the 10 MB limit.', 400);
            }

            $origName = basename((string) $file['name']);
            $ext = strtolower(pathinfo($origName, PATHINFO_EXTENSION));
            $allowedExts = ['jpg', 'jpeg', 'png', 'webp', 'bmp'];
            if ($ext !== '' && !in_array($ext, $allowedExts, true)) {
                send_json_error("Unsupported image format '.{$ext}'. Use JPG, PNG, WEBP, or BMP.", 400);
            }

            $tmpDir = __DIR__ . DIRECTORY_SEPARATOR . 'data';
            if (!is_dir($tmpDir)) {
                @mkdir($tmpDir, 0775, true);
            }

            $safeExt = $ext !== '' ? $ext : 'jpg';
            $tempUploadPath = $tmpDir . DIRECTORY_SEPARATOR . 'tmp_php_' . bin2hex(random_bytes(8)) . '.' . $safeExt;
            if (!move_uploaded_file((string) $file['tmp_name'], $tempUploadPath)) {
                if (!copy((string) $file['tmp_name'], $tempUploadPath)) {
                    send_json_error('Failed to read uploaded temporary image file.', 500);
                }
            }

            $payload['image_path'] = $tempUploadPath;
            $payload['source_label'] = preg_replace('/[^A-Za-z0-9._ -]/', '_', $origName) ?: 'upload.jpg';
            if (!empty($_POST['context'])) {
                $parsedCtx = json_decode((string) $_POST['context'], true);
                if (is_array($parsedCtx)) {
                    $payload['context'] = $parsedCtx;
                }
            }
        } else {
            // Case 2: JSON body with dataset sample_path
            $rawBody = file_get_contents('php://input');
            $jsonBody = is_string($rawBody) ? json_decode($rawBody, true) : null;
            if (is_array($jsonBody) && !empty($jsonBody['sample_path'])) {
                $payload['sample_path'] = (string) $jsonBody['sample_path'];
                if (isset($jsonBody['context']) && is_array($jsonBody['context'])) {
                    $payload['context'] = $jsonBody['context'];
                }
            } elseif (!empty($_POST['sample_path'])) {
                $payload['sample_path'] = (string) $_POST['sample_path'];
            } else {
                send_json_error('Please upload an image file or select a dataset test sample.', 400);
            }
        }
    } elseif ($action === 'history') {
        $payload['category'] = (string) ($_GET['category'] ?? 'all');
        $payload['search'] = (string) ($_GET['search'] ?? '');
        $payload['limit'] = (int) ($_GET['limit'] ?? 50);
    } elseif ($action === 'detail' || $action === 'delete') {
        $payload['id'] = (int) ($_GET['id'] ?? $_POST['id'] ?? 0);
    } elseif ($action === 'train') {
        if ($method !== 'POST') {
            send_json_error('POST method required to retrain model.', 405);
        }
        @set_time_limit(420);
    }

    $result = invoke_python_bridge($payload);

    // Special CSV download handling for action=export
    if ($action === 'export' && $result['http_status'] === 200 && is_array($result['data']) && isset($result['data']['csv'])) {
        http_response_code(200);
        header('Content-Type: text/csv; charset=utf-8');
        header('Content-Disposition: attachment; filename="bitelens_prediction_history.csv"');
        echo (string) $result['data']['csv'];
        exit;
    }

    http_response_code($result['http_status']);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode($result['data'], JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
} finally {
    if ($tempUploadPath !== null && is_file($tempUploadPath)) {
        @unlink($tempUploadPath);
    }
}
