<?php
/**
 * BiteLens — Insect Bite Pattern Recognition & Classification System
 * Main XAMPP PHP Website Entrypoint (`http://localhost/IPT_102/`)
 *
 * Server-renders live dataset & trained model metrics directly from disk,
 * busts static CSS/JS cache automatically, and connects live inference,
 * SQLite history, CSV export, and retraining through `api.php` -> Python ML.
 */

declare(strict_types=1);

$rootDir = __DIR__;

// Load live dataset metadata (server-side)
$datasetInfo = [
    'total_images' => 720,
    'num_classes' => 6,
    'image_size' => [224, 224],
    'splits' => ['train' => 504, 'val' => 108, 'test' => 108],
];
$dsPath = $rootDir . DIRECTORY_SEPARATOR . 'dataset' . DIRECTORY_SEPARATOR . 'dataset_info.json';
if (is_file($dsPath)) {
    $parsedDs = json_decode((string) file_get_contents($dsPath), true);
    if (is_array($parsedDs)) {
        $datasetInfo = array_merge($datasetInfo, $parsedDs);
    }
}

// Load live model metrics (server-side)
$modelMetrics = [
    'feature_count' => 116,
];
$mlPath = $rootDir . DIRECTORY_SEPARATOR . 'models' . DIRECTORY_SEPARATOR . 'metrics.json';
if (is_file($mlPath)) {
    $parsedMl = json_decode((string) file_get_contents($mlPath), true);
    if (is_array($parsedMl)) {
        $modelMetrics = array_merge($modelMetrics, $parsedMl);
    }
}

$totalImages = (int) ($datasetInfo['total_images'] ?? 720);
$numClasses = (int) ($datasetInfo['num_classes'] ?? 6);
$imgW = (int) ($datasetInfo['image_size'][0] ?? 224);
$imgH = (int) ($datasetInfo['image_size'][1] ?? 224);
$trainCount = (int) ($datasetInfo['splits']['train'] ?? 504);
$valCount = (int) ($datasetInfo['splits']['val'] ?? 108);
$testCount = (int) ($datasetInfo['splits']['test'] ?? 108);

$formatMetric = static fn ($value): string => is_numeric($value) ? number_format((float) $value * 100, 1) . '%' : '—';
$testAccPct = $formatMetric($modelMetrics['test_metrics']['accuracy'] ?? null);
$valAccPct = $formatMetric($modelMetrics['validation_metrics']['accuracy'] ?? null);
$macroF1Pct = $formatMetric($modelMetrics['test_metrics']['macro_f1'] ?? null);
$featureCount = (int) ($modelMetrics['feature_count'] ?? 116);

// Cache-busting asset versions based on file modified timestamps
$cssVer = is_file($rootDir . '/static/css/styles.css') ? (string) filemtime($rootDir . '/static/css/styles.css') : '1';
$jsVer = is_file($rootDir . '/static/js/app.js') ? (string) filemtime($rootDir . '/static/js/app.js') : '1';
$cmVer = is_file($rootDir . '/models/confusion_matrix.png') ? (string) filemtime($rootDir . '/models/confusion_matrix.png') : '1';

$pythonReady = is_file($rootDir . '/.venv/Scripts/python.exe') && is_file($rootDir . '/models/model.joblib');

// Locate first real test sample for immediate hero preview (no hardcoded numbering)
$heroMatches = glob($rootDir . '/dataset/test/bed_bug_bite/*.jpg') ?: [];
sort($heroMatches);
$heroPreviewRel = !empty($heroMatches)
    ? 'dataset/test/bed_bug_bite/' . basename($heroMatches[0])
    : 'static/img/hero-optics.jpg';
?>
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BiteLens — Insect Bite Pattern Recognition &amp; ML Classification</title>
  <meta name="description" content="PHP + Python Machine Learning web application for insect bite visual pattern recognition, erythema heatmap overlays, calibrated probability estimation, and ready-to-train image dataset." />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="static/css/styles.css?v=<?= htmlspecialchars($cssVer, ENT_QUOTES, 'UTF-8') ?>" />
</head>
<body>
  <!-- Sticky Adaptive Glass Header -->
  <header class="site-header" id="siteHeader">
    <div class="container header-inner">
      <a href="#top" class="brand" aria-label="BiteLens Home">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="2" y="2" width="32" height="32" rx="10" stroke="currentColor" stroke-width="1.9" />
            <circle cx="18" cy="18" r="8.5" stroke="currentColor" stroke-width="1.7" stroke-dasharray="3.2 2.4" />
            <circle cx="18" cy="18" r="3.2" fill="#E66C46" />
            <path d="M18 5.5V9.2M18 26.8V30.5M5.5 18H9.2M26.8 18H30.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
          </svg>
        </span>
        <span class="brand-text">
          <strong>BiteLens</strong>
          <small>Pattern Recognition ML</small>
        </span>
      </a>

      <nav class="main-nav" aria-label="Primary">
        <a href="#overview" data-nav="overview">Architecture</a>
        <a href="#analyzer" data-nav="analyzer">Live Analyzer</a>
        <a href="#history" data-nav="history" class="nav-history-link">
          History <span class="nav-badge" id="navHistoryCount">0</span>
        </a>
      </nav>

      <div class="header-right">
        <button type="button" class="engine-pill" id="engineStatusPill" title="Inference runtime status">
          <span class="engine-dot <?= $pythonReady ? 'python' : '' ?>" id="engineDot"></span>
          <span id="engineStatusText"><?= $pythonReady ? 'PHP + Python ML' : 'Detecting Engine&hellip;' ?></span>
        </button>
        <a href="#analyzer" class="btn btn-coral btn-sm header-cta">Analyze Photo</a>
        <button type="button" class="mobile-menu-btn" id="mobileMenuBtn" aria-label="Toggle navigation menu" aria-expanded="false">
          <span></span><span></span><span></span>
        </button>
      </div>
    </div>

    <!-- Mobile Navigation Drawer -->
    <div class="mobile-nav hidden" id="mobileNav">
      <div class="container mobile-nav-inner">
        <a href="#overview">Architecture</a>
        <a href="#analyzer">Live Analyzer</a>
        <a href="#history">Prediction History</a>
      </div>
    </div>
  </header>

  <main id="top">
    <!-- Flagship Dark Forest-Emerald Hero with Bespoke Optical Artwork -->
    <section class="hero">
      <div class="hero-media" aria-hidden="true">
        <img src="static/img/hero-optics.jpg" alt="" class="hero-bg-img" />
        <div class="hero-scrim"></div>
        <div class="hero-grid-overlay"></div>
      </div>

      <div class="container hero-content">
        <div class="hero-left">
          <div class="hero-disclaimer-tag">
            <span class="pulse-coral"></span>
            Educational ML System &bull; Non-Diagnostic Awareness Tool
          </div>

          <h1 class="hero-title">
            Precision visual pattern recognition for <em>insect bite</em> awareness.
          </h1>

          <p class="hero-subtitle">
            Analyze visible skin-reaction photos with skin-tone-adaptive erythema mapping, morphological geometry detection, calibrated probability estimates, and structured educational insights&mdash;backed by a ready-to-train <?= $totalImages ?>-image dataset.
          </p>

          <div class="hero-actions">
            <a href="#analyzer" class="btn btn-coral btn-lg">
              <span>Launch Live Analyzer</span>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </a>
            <a href="#dataset" class="btn btn-glass btn-lg">Explore Dataset &amp; Model</a>
          </div>

          <div class="hero-metrics-bar" aria-label="Model and dataset summary">
            <div class="hero-metric">
              <span class="hm-val mono" id="heroTotalImages"><?= $totalImages ?></span>
              <span class="hm-label">Ready-to-Train Images</span>
            </div>
            <div class="hm-sep"></div>
            <div class="hero-metric">
              <span class="hm-val mono" id="heroClassCount"><?= $numClasses ?></span>
              <span class="hm-label">Morphology Classes</span>
            </div>
            <div class="hm-sep"></div>
            <div class="hero-metric">
              <span class="hm-val mono" id="heroTestAcc"><?= htmlspecialchars($testAccPct, ENT_QUOTES, 'UTF-8') ?></span>
              <span class="hm-label">Held-Out Test Accuracy</span>
            </div>
            <div class="hm-sep"></div>
            <div class="hero-metric">
              <span class="hm-val mono"><?= $featureCount ?></span>
              <span class="hm-label">CV Vision Features</span>
            </div>
          </div>
        </div>

        <!-- Floating Glass Diagnostic Specimen Showcase -->
        <div class="hero-right">
          <div class="glass-specimen-card">
            <div class="gsc-top">
              <div class="gsc-live-label">
                <span class="live-beacon"></span>
                <span>Specimen Pattern Preview</span>
              </div>
              <div class="gsc-tabs" id="heroShowcaseTabs" role="tablist">
                <button type="button" class="gsc-tab active" data-hero-class="bed_bug_bite">Bed Bug</button>
                <button type="button" class="gsc-tab" data-hero-class="tick_bite">Tick</button>
                <button type="button" class="gsc-tab" data-hero-class="flea_bite">Flea</button>
                <button type="button" class="gsc-tab" data-hero-class="ant_bite">Fire Ant</button>
              </div>
            </div>

            <div class="gsc-grid">
              <div class="gsc-viewport">
                <img id="heroPreviewImg" src="<?= htmlspecialchars($heroPreviewRel, ENT_QUOTES, 'UTF-8') ?>" alt="Featured insect bite pattern sample" />
                <div class="scan-laser" aria-hidden="true"></div>
                <div class="reticle-corners" aria-hidden="true">
                  <span></span><span></span><span></span><span></span>
                </div>
                <div class="gsc-tag mono" id="heroPatternTag">Linear Row Pattern</div>
              </div>

              <div class="gsc-telemetry">
                <div class="gsc-head-row">
                  <div>
                    <span class="gsc-micro">Detected Signature</span>
                    <h3 id="heroPredName">Bed Bug Bite</h3>
                  </div>
                  <div class="gsc-score">
                    <span class="mono" id="heroPredConf">97.2%</span>
                    <small>Est. Match</small>
                  </div>
                </div>

                <div class="gsc-bars" id="heroMiniBars"></div>

                <a class="btn btn-teal-glow btn-full" href="#dropzone">Upload a Photo &rarr;</a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Architecture & Capabilities Bento Section -->
    <section class="section bento-section" id="overview">
      <div class="container">
        <div class="section-head reveal">
          <div>
            <span class="section-kicker">Computer Vision &amp; Machine Learning</span>
            <h2>Engineered for morphological clarity, not black-box guesswork.</h2>
          </div>
          <p class="section-lead">
            Every uploaded image passes through a transparent 4-stage pipeline extracting vascular erythema intensity, spatial arrangement geometry, and localized center contrast before calibrated probability scoring.
          </p>
        </div>

        <div class="bento-grid">
          <article class="bento-card bento-wide reveal">
            <div class="bento-badge mono">01 &bull; SPATIAL GEOMETRY</div>
            <h3>Distinguishing Patterns by Shape, Arrangement &amp; Contrast</h3>
            <p>Instead of raw pixel memorization, BiteLens measures PCA collinearity, concentric radial ring troughs, hemorrhagic punctum darkness, and central pustule contrast.</p>

            <div class="morphology-strip" aria-label="Recognized spatial morphologies">
              <div class="morph-chip">
                <svg viewBox="0 0 44 44" fill="none"><circle cx="22" cy="22" r="14" fill="#D95D39" fill-opacity="0.18"/><circle cx="22" cy="22" r="7" fill="#D95D39"/></svg>
                <strong>Mosquito</strong>
                <span>Isolated Wheal</span>
              </div>
              <div class="morph-chip">
                <svg viewBox="0 0 44 44" fill="none"><circle cx="15" cy="17" r="4" fill="#B91C1C"/><circle cx="26" cy="14" r="3.5" fill="#B91C1C"/><circle cx="21" cy="24" r="4" fill="#B91C1C"/><circle cx="30" cy="27" r="3.5" fill="#B91C1C"/><circle cx="14" cy="29" r="3.5" fill="#B91C1C"/><circle cx="15" cy="17" r="1.4" fill="#3B0A0A"/><circle cx="21" cy="24" r="1.4" fill="#3B0A0A"/></svg>
                <strong>Flea</strong>
                <span>Dark Punctum Cluster</span>
              </div>
              <div class="morph-chip">
                <svg viewBox="0 0 44 44" fill="none"><line x1="10" y1="32" x2="34" y2="12" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="2.5 2"/><circle cx="12" cy="30" r="4.5" fill="#9A3412"/><circle cx="22" cy="22" r="4.5" fill="#9A3412"/><circle cx="32" cy="14" r="4.5" fill="#9A3412"/></svg>
                <strong>Bed Bug</strong>
                <span>Linear / Zigzag Row</span>
              </div>
              <div class="morph-chip">
                <svg viewBox="0 0 44 44" fill="none"><circle cx="22" cy="22" r="15" stroke="#B45309" stroke-width="4.5" stroke-opacity="0.72"/><circle cx="22" cy="22" r="3.2" fill="#7C2D12"/></svg>
                <strong>Tick</strong>
                <span>Annular Target Ring</span>
              </div>
              <div class="morph-chip">
                <svg viewBox="0 0 44 44" fill="none"><circle cx="14" cy="22" r="5" fill="#C2410C"/><circle cx="14" cy="22" r="2.2" fill="#FEF9C3"/><circle cx="23" cy="15" r="5" fill="#C2410C"/><circle cx="23" cy="15" r="2.2" fill="#FEF9C3"/><circle cx="31" cy="23" r="5" fill="#C2410C"/><circle cx="31" cy="23" r="2.2" fill="#FEF9C3"/><circle cx="23" cy="30" r="5" fill="#C2410C"/><circle cx="23" cy="30" r="2.2" fill="#FEF9C3"/></svg>
                <strong>Fire Ant</strong>
                <span>Pale Center Cluster</span>
              </div>
            </div>
          </article>

          <article class="bento-card reveal">
            <div class="bento-badge mono">02 &bull; INCLUSIVE OPTICS</div>
            <h3>Fitzpatrick I&ndash;VI Adaptive</h3>
            <p>Erythema maps are computed relative to each photo&rsquo;s own surrounding skin luminance and baseline tone, ensuring consistent visibility across light, medium, and deep complexions.</p>
            <div class="fitzpatrick-bar" aria-label="Fitzpatrick skin tones I through VI">
              <span style="background:#F2D6C6" title="Fitzpatrick I">I</span>
              <span style="background:#E8C2AA" title="Fitzpatrick II">II</span>
              <span style="background:#D4A686" title="Fitzpatrick III">III</span>
              <span style="background:#B48360; color:#FFF" title="Fitzpatrick IV">IV</span>
              <span style="background:#8A5C40; color:#FFF" title="Fitzpatrick V">V</span>
              <span style="background:#5C3A29; color:#FFF" title="Fitzpatrick VI">VI</span>
            </div>
          </article>

          <article class="bento-card reveal">
            <div class="bento-badge mono">03 &bull; DUAL-BACKBONE TRANSFER ML</div>
            <h3>Fine-Tuned EfficientNet + ConvNeXt</h3>
            <p>Blends an end-to-end fine-tuned EfficientNet-B0 CNN (edge-safe multi-crop TTA) with ConvNeXt-Tiny + 116 clinical vision features and optional context fusion.</p>
            <div class="ensemble-pills mono">
              <span>Fine-Tuned EffNet-B0</span>
              <span>ConvNeXt-Tiny</span>
              <span>Calibrated SVC</span>
              <span>Context Fusion</span>
            </div>
          </article>

          <article class="bento-card bento-wide bento-dark reveal">
            <div class="bento-badge mono light">04 &bull; XAMPP PHP + PYTHON BRIDGE</div>
            <h3>Interactive Thermal Overlays, SQLite History &amp; One-Click Retraining</h3>
            <p>Powered directly through PHP (<code>index.php</code> &amp; <code>api.php</code>) bridged to the trained Python ML pipeline&mdash;compare raw uploads against erythema heatmaps and spot geometry using a tactile split slider, inspect persisted SQLite logs, export CSV reports, and retrain live.</p>
          </article>
        </div>
      </div>
    </section>

    <!-- Interactive Live ML Analyzer Workspace -->
    <section class="section analyzer-section" id="analyzer">
      <div class="container">
        <div class="section-head reveal">
          <div>
            <span class="section-kicker">Interactive Classification Workspace</span>
            <h2>Live Insect Bite Pattern Analyzer</h2>
          </div>
          <p class="section-lead">
            Upload or take a close-up skin photo, review the preview, then run the analysis.
          </p>
        </div>

        <div class="analyzer-layout">
          <!-- Left Column: Upload & Sample Picker -->
          <div class="analyzer-input-col">
            <div class="panel reveal">
              <div class="panel-header">
                <div>
                  <h3>1. Upload Skin-Reaction Photo</h3>
                  <p class="panel-sub">Well-lit close-up recommended (JPG, PNG, WEBP)</p>
                </div>
                <span class="mono muted-tag">MAX 10 MB</span>
              </div>

              <div class="dropzone" id="dropzone" tabindex="0" role="button" aria-label="Upload an insect bite photo">
                <input type="file" id="fileInput" accept="image/jpeg,image/png,image/webp,image/bmp" hidden />
                <div class="dropzone-empty" id="dropzoneEmpty">
                  <div class="upload-orb" aria-hidden="true">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                  </div>
                  <p class="dropzone-title">Drag &amp; drop an image, or <span>browse device</span></p>
                  <p class="dropzone-sub">Processed locally on your XAMPP + Python machine</p>
                </div>

                <div class="dropzone-preview hidden" id="dropzonePreview">
                  <div class="crop-frame" id="cropFrame">
                    <img id="uploadPreviewImg" alt="Selected upload preview" draggable="false" />
                    <div class="crop-reticle hidden" id="cropReticle" aria-hidden="true"></div>
                  </div>
                  <label class="crop-option"><input type="checkbox" id="cropEnabled" /> Crop before analysis</label>
                  <div class="crop-controls hidden" id="cropControls">
                    <label class="crop-zoom-label" for="cropZoom">
                      <span>Zoom</span>
                      <input type="range" id="cropZoom" min="1" max="3" step="0.05" value="1" />
                      <span class="mono" id="cropZoomVal">1.0&times;</span>
                    </label>
                    <button type="button" class="link-btn" id="resetCropBtn">Reset</button>
                  </div>
                  <p class="crop-hint" id="cropHint">The full photo will be analyzed.</p>
                  <div class="preview-meta">
                    <span id="uploadFileName" class="mono">photo.jpg</span>
                    <button type="button" class="link-btn" id="clearFileBtn">Replace Photo</button>
                  </div>
                </div>
              </div>

              <button type="button" class="btn btn-ghost btn-full take-photo-btn" id="takePhotoBtn">Take Photo</button>
              <input type="file" id="cameraInput" accept="image/*" capture="environment" hidden />
              <dialog class="camera-dialog" id="cameraDialog" aria-labelledby="cameraHeading">
                <h4 id="cameraHeading">Take Photo</h4>
                <video id="cameraPreview" autoplay playsinline muted></video>
                <p id="cameraStatus" role="status">Starting camera…</p>
                <div class="camera-actions">
                  <button type="button" class="btn btn-ghost" id="cancelCameraBtn">Cancel</button>
                  <button type="button" class="btn btn-primary" id="capturePhotoBtn" disabled>Capture Photo</button>
                </div>
              </dialog>

              <!-- Optional Context Refiner (Photo + Context Fusion) -->
              <div class="context-box">
                <div class="context-box-head">
                  <span class="micro-label">Optional Context Boost (Improves Similar-Bite Accuracy)</span>
                  <button type="button" class="link-btn small-link" id="clearContextBtn">Reset</button>
                </div>
                <div class="context-grid">
                  <select id="ctxLocation" aria-label="Body location">
                    <option value="">Body area (optional)</option>
                    <option value="ankles_legs">Ankles / Lower legs / Feet</option>
                    <option value="exposed_sleep">Exposed skin during sleep</option>
                    <option value="waist_sock_line">Waistband / Sock line</option>
                    <option value="warm_creases">Warm creases / Scalp</option>
                    <option value="exposed_outdoors">Exposed arms / Face outdoors</option>
                  </select>
                  <select id="ctxSensation" aria-label="Sensation">
                    <option value="">Sensation (optional)</option>
                    <option value="instant_sting_burn">Immediate sting / burning</option>
                    <option value="puffy_quick_itch">Quick puffy itchy bump</option>
                    <option value="intense_delayed_itch">Intense delayed itching</option>
                    <option value="tender_firm_sore">Firm, tender, or sore</option>
                    <option value="painless_or_none">Painless / clear skin</option>
                  </select>
                  <select id="ctxExposure" aria-label="Recent exposure">
                    <option value="">Exposure context (optional)</option>
                    <option value="woke_up_marks">Woke up with marks (bed/hotel)</option>
                    <option value="pets_indoors">Pets / rugs indoors</option>
                    <option value="tall_grass_woods">Tall grass / woods / trail</option>
                    <option value="soil_mound_yard">Yard / garden / ant mound</option>
                    <option value="dusk_outdoor_water">Outdoors at dusk / near water</option>
                  </select>
                </div>
              </div>

              <div class="upload-actions">
                <button type="button" class="btn btn-primary btn-full" id="analyzeBtn" disabled>
                  <span id="analyzeBtnText">Run Pattern Classification</span>
                </button>
              </div>
              <div class="alert-error hidden" id="analyzerError" role="alert"></div>
            </div>

            <!-- Quick-Test Held-Out Dataset Samples -->
            <div class="panel reveal">
              <div class="panel-header">
                <div>
                  <h3>2. Reference Photo Gallery</h3>
                  <p class="panel-sub">Example photos from the dataset</p>
                </div>
                <button type="button" class="btn btn-ghost btn-xs" id="shuffleSamplesBtn">
                  Variant <span class="mono" id="variantNum">1</span>/3 &#8635;
                </button>
              </div>

              <div class="sample-grid" id="sampleGrid" aria-live="polite"></div>
            </div>
          </div>

          <!-- Right Column: Prediction Results & Interactive Overlays -->
          <div class="analyzer-result-col">
            <div class="panel result-panel reveal" id="resultPanel">
              <div class="result-empty" id="resultEmpty">
                <div class="empty-reticle" aria-hidden="true">
                  <svg width="68" height="68" viewBox="0 0 68 68" fill="none">
                    <circle cx="34" cy="34" r="30" stroke="#0F766E" stroke-opacity="0.20" stroke-width="1.5" stroke-dasharray="5 4"/>
                    <circle cx="34" cy="34" r="18" stroke="#0F766E" stroke-opacity="0.45" stroke-width="1.5"/>
                    <path d="M34 8V15M34 53V60M8 34H15M53 34H60" stroke="#0F766E" stroke-opacity="0.4" stroke-width="1.5" stroke-linecap="round"/>
                    <circle cx="34" cy="34" r="5" fill="#E66C46"/>
                  </svg>
                </div>
                <h3>Ready for Pattern Analysis</h3>
                <p>Add a close-up photo to enable Run Pattern Classification.</p>
                <a class="btn btn-outline btn-sm" href="#dropzone">Go to Photo Upload &rarr;</a>
              </div>

              <div class="result-loading hidden" id="resultLoading" aria-live="polite">
                <div class="spinner"></div>
                <h4>Analyzing Visual Morphology&hellip;</h4>
                <p class="mono">Computing erythema excess map, spot peaks, spatial linearity &amp; class probabilities</p>
              </div>

              <div class="result-content hidden" id="resultContent">
                <div class="result-top-banner">
                  <div class="result-identity">
                    <div class="pill-row">
                      <span class="category-pill" id="resCategoryPill">Mosquito Bite</span>
                      <span class="engine-mini-tag mono" id="resEngineTag">PHP + Python ML</span>
                    </div>
                    <h3 class="result-heading" id="resPredictedName">Mosquito Bite</h3>
                    <p class="result-source mono" id="resSourceLabel">Dataset Sample</p>
                  </div>
                  <div class="result-confidence-box" id="resultConfidenceBox">
                    <span class="confidence-number mono" id="resConfidence">95.4%</span>
                    <span class="confidence-level" id="resConfidenceLevel">High Visual Match</span>
                  </div>
                </div>

                <div class="skin-gate-banner hidden" id="skinGateBanner" role="status">
                  <strong id="skinGateTitle">Please retake the photo</strong>
                  <span id="skinGateReason">Upload a well-lit close-up photo of human skin for bite pattern classification.</span>
                </div>

                <!-- Interactive Visual Overlay + Before/After Split Comparison -->
                <div class="visual-inspection-grid">
                  <div class="visual-viewer">
                    <div class="segmented-control" role="tablist" aria-label="Visual overlay mode">
                      <button type="button" class="seg-btn active" data-view="compare_geometry">Split Geometry</button>
                      <button type="button" class="seg-btn" data-view="compare_heatmap">Split Heatmap</button>
                      <button type="button" class="seg-btn" data-view="original">Original</button>
                    </div>

                    <div class="compare-stage" id="compareStage">
                      <img id="compareBaseImg" class="compare-img" alt="Original normalized image" />
                      <div class="compare-overlay-clip" id="compareOverlayClip">
                        <img id="compareOverlayImg" class="compare-img" alt="Processed pattern overlay" />
                      </div>
                      <div class="compare-divider" id="compareDivider" aria-hidden="true">
                        <div class="compare-handle">
                          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 18 9 12 15 6"/></svg>
                          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>
                        </div>
                      </div>
                      <input type="range" min="0" max="100" value="68" class="compare-range" id="compareRange" aria-label="Slide to compare original image and processed overlay" />
                      <span class="compare-chip left mono" id="compareLeftLabel">OVERLAY</span>
                      <span class="compare-chip right mono" id="compareRightLabel">ORIGINAL</span>
                    </div>

                    <p class="visual-caption" id="resVisualCaption">Drag the slider left or right to compare detected pattern geometry against the original photo.</p>
                  </div>

                  <div class="telemetry-panel">
                    <span class="micro-label">Extracted Vision Telemetry</span>
                    <div class="telemetry-grid">
                      <div class="telemetry-tile">
                        <span class="t-label">Detected Spots</span>
                        <strong class="mono" id="metPeaks">0</strong>
                        <div class="t-bar"><span id="barPeaks" style="width:0%"></span></div>
                      </div>
                      <div class="telemetry-tile">
                        <span class="t-label">Erythema Level</span>
                        <strong class="mono" id="metErythema">0%</strong>
                        <div class="t-bar coral"><span id="barErythema" style="width:0%"></span></div>
                      </div>
                      <div class="telemetry-tile">
                        <span class="t-label">Linearity Index</span>
                        <strong class="mono" id="metLinearity">0%</strong>
                        <div class="t-bar"><span id="barLinearity" style="width:0%"></span></div>
                      </div>
                      <div class="telemetry-tile">
                        <span class="t-label">Annular Ring</span>
                        <strong class="mono" id="metRing">0%</strong>
                        <div class="t-bar coral"><span id="barRing" style="width:0%"></span></div>
                      </div>
                      <div class="telemetry-tile">
                        <span class="t-label">Dark Punctum</span>
                        <strong class="mono" id="metPunctum">0%</strong>
                        <div class="t-bar"><span id="barPunctum" style="width:0%"></span></div>
                      </div>
                      <div class="telemetry-tile">
                        <span class="t-label">Pale Center</span>
                        <strong class="mono" id="metPale">0%</strong>
                        <div class="t-bar coral"><span id="barPale" style="width:0%"></span></div>
                      </div>
                    </div>

                    <div class="donut-summary" id="resultDonut">
                      <svg class="donut-svg" viewBox="0 0 120 120" id="probDonutSvg" aria-label="Probability donut visualization"></svg>
                      <div class="donut-legend" id="probDonutLegend"></div>
                    </div>
                  </div>
                </div>

                <div class="prob-section" id="resultProbabilities">
                  <div class="sub-header">
                    <h4>Category Probability Breakdown</h4>
                    <span class="mono muted-tag">Model scores</span>
                  </div>
                  <div class="prob-bars" id="resProbBars"></div>
                </div>

                <div class="edu-card" id="resultEducation">
                  <div class="edu-header">
                    <div>
                      <span class="micro-label">Structured Educational Guide</span>
                      <h4 id="eduTitle">About This Skin-Reaction Pattern</h4>
                    </div>
                    <span class="edu-pattern-badge" id="eduPatternType">Pattern Type</span>
                  </div>

                  <p class="edu-overview" id="eduOverview"></p>

                  <div class="edu-details-grid">
                    <div class="edu-detail">
                      <h5>Visual Signature</h5>
                      <p id="eduVisualSig"></p>
                    </div>
                    <div class="edu-detail">
                      <h5>Spatial Arrangement</h5>
                      <p id="eduSpatial"></p>
                    </div>
                    <div class="edu-detail">
                      <h5>Common Skin Areas</h5>
                      <p id="eduLocations"></p>
                    </div>
                    <div class="edu-detail">
                      <h5>Typical Onset &amp; Duration</h5>
                      <p id="eduTimeline"></p>
                    </div>
                  </div>

                  <div class="edu-tips">
                    <h5>General Skin-Care &amp; Prevention Awareness</h5>
                    <ul id="eduTipsList"></ul>
                  </div>

                  <div class="care-callout">
                    <strong>When to Seek Professional Medical Care:</strong>
                    <span id="eduSeekCare"></span>
                  </div>

                  <p class="disclaimer-note" id="eduDisclaimer"></p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Ready-to-Train Dataset & Model Diagnostics -->
    <section class="section dataset-section" id="dataset">
      <div class="container">
        <div class="section-head reveal">
          <div>
            <span class="section-kicker">Dataset Ready for Training</span>
            <h2>ImageFolder Dataset &amp; Live Model Evaluation</h2>
          </div>
          <div class="dataset-head-actions">
            <button type="button" class="btn btn-primary" id="retrainBtn">
              <span id="retrainBtnText">Retrain Model on Current Dataset</span>
            </button>
          </div>
        </div>

        <div class="train-status-banner hidden" id="trainStatusBanner" role="status"></div>

        <div class="kpi-grid reveal">
          <div class="kpi-card">
            <span class="micro-label">Total Labeled Images</span>
            <strong class="mono" id="dsTotal"><?= $totalImages ?></strong>
            <small id="dsResolution"><?= $imgW ?> &times; <?= $imgH ?> RGB JPEG</small>
          </div>
          <div class="kpi-card">
            <span class="micro-label">Stratified Splits</span>
            <strong class="mono" id="dsSplits"><?= $trainCount ?> / <?= $valCount ?> / <?= $testCount ?></strong>
            <small>Train (70%) &bull; Val (15%) &bull; Test (15%)</small>
          </div>
          <div class="kpi-card">
            <span class="micro-label">Held-Out Test Accuracy</span>
            <strong class="mono accent-teal" id="mlTestAcc"><?= htmlspecialchars($testAccPct, ENT_QUOTES, 'UTF-8') ?></strong>
            <small id="mlValAcc">Validation Accuracy: <?= htmlspecialchars($valAccPct, ENT_QUOTES, 'UTF-8') ?></small>
          </div>
          <div class="kpi-card">
            <span class="micro-label">Macro F1 Score</span>
            <strong class="mono accent-coral" id="mlMacroF1"><?= htmlspecialchars($macroF1Pct, ENT_QUOTES, 'UTF-8') ?></strong>
            <small id="mlTrainedTime"><?= $featureCount ?> features &bull; Soft-Voting Ensemble</small>
          </div>
        </div>

        <div class="dataset-main-grid">
          <div class="dataset-left-col">
            <div class="panel reveal">
              <div class="panel-header">
                <h3>Class Split Balance</h3>
                <span class="mono muted-tag">dataset/metadata.csv</span>
              </div>
              <div class="table-wrap">
                <table class="data-table" aria-label="Dataset image counts per class">
                  <thead>
                    <tr>
                      <th>Class Folder</th>
                      <th>Train</th>
                      <th>Val</th>
                      <th>Test</th>
                      <th>Total</th>
                    </tr>
                  </thead>
                  <tbody id="datasetTableBody"></tbody>
                </table>
              </div>

              <div class="tone-dist-wrap" id="toneDistWrap">
                <span class="micro-label">Skin-Tone Representation (Fitzpatrick I&ndash;VI)</span>
                <div class="tone-bars" id="toneBars"></div>
              </div>

              <p class="panel-footnote">
                Custom photos in <code>dataset/raw/</code>: <strong class="mono" id="rawCustomCount">0</strong>. Place real Kaggle or Roboflow images inside <code>dataset/raw/&lt;class&gt;/</code> and re-run preparation.
              </p>
            </div>

            <div class="panel terminal-panel reveal">
              <div class="terminal-chrome">
                <div class="term-dots" aria-hidden="true"><span></span><span></span><span></span></div>
                <span class="mono">Training &amp; Preparation CLI</span>
                <span class="term-pill mono">PyTorch / Keras / sklearn</span>
              </div>

              <div class="cmd-list">
                <div class="cmd-item">
                  <span class="cmd-label">1. Validate Kaggle dataset integrity &amp; split balance</span>
                  <div class="cmd-box">
                    <code id="cmdGen">python scripts/prepare_dataset.py --validate-only</code>
                    <button type="button" class="copy-btn" data-copy="cmdGen">Copy</button>
                  </div>
                </div>
                <div class="cmd-item">
                  <span class="cmd-label">2. Prepare &amp; augment custom photos in dataset/raw/</span>
                  <div class="cmd-box">
                    <code id="cmdPrep">python scripts/prepare_dataset.py --augment --augment-factor 3</code>
                    <button type="button" class="copy-btn" data-copy="cmdPrep">Copy</button>
                  </div>
                </div>
                <div class="cmd-item">
                  <span class="cmd-label">3. Train Hybrid ConvNeXt-Tiny + Clinical Ensemble</span>
                  <div class="cmd-box">
                    <code id="cmdTrain">python ml/train.py</code>
                    <button type="button" class="copy-btn" data-copy="cmdTrain">Copy</button>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="panel chart-panel reveal">
            <div class="panel-header">
              <div>
                <h3>Evaluation Diagnostics</h3>
                <p class="panel-sub">Real charts exported by <code>ml/train.py</code> on the held-out test set</p>
              </div>
              <div class="segmented-control" role="tablist" aria-label="Evaluation charts">
                <button type="button" class="seg-btn active" data-chart="confusion_matrix">Confusion Matrix</button>
                <button type="button" class="seg-btn" data-chart="class_performance">Per-Class F1</button>
                <button type="button" class="seg-btn" data-chart="feature_importance">Top Features</button>
              </div>
            </div>

            <div class="chart-stage">
              <img id="modelChartImg" src="models/confusion_matrix.png?v=<?= htmlspecialchars($cmVer, ENT_QUOTES, 'UTF-8') ?>" alt="Model evaluation diagnostic plot" />
            </div>

            <div class="dataset-folder-strip mono">
              <span>index.php</span>
              <span>api.php</span>
              <span>dataset/train/</span>
              <span>dataset/val/</span>
              <span>dataset/test/</span>
              <span>models/model.joblib</span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Visual Pattern Reference Atlas -->
    <section class="section guide-section" id="guide">
      <div class="container">
        <div class="section-head reveal">
          <div>
            <span class="section-kicker">Morphological Reference Atlas</span>
            <h2><?= $numClasses ?> Visual Skin-Reaction Categories</h2>
          </div>
          <p class="section-lead">
            Explore the distinct visual signatures, spatial arrangements, and common anatomical sites modeled in BiteLens. Click any card to run a live test scan.
          </p>
        </div>

        <div class="guide-grid" id="guideGrid"></div>
      </div>
    </section>

    <!-- Prediction History Dashboard -->
    <section class="section history-section" id="history">
      <div class="container">
        <div class="section-head reveal">
          <div>
            <span class="section-kicker">Persisted SQLite Scan Log</span>
            <h2>Prediction History</h2>
          </div>
          <div class="history-controls">
            <select id="historyCategoryFilter" aria-label="Filter by category">
              <option value="all">All Categories</option>
              <option value="mosquito_bite">Mosquito Bite</option>
              <option value="flea_bite">Flea Bite</option>
              <option value="bed_bug_bite">Bed Bug Bite</option>
              <option value="tick_bite">Tick Bite</option>
              <option value="ant_bite">Ant Bite</option>
              <option value="chigger_bite">Chigger Bite</option>
              <option value="spider_bite">Spider Bite</option>
              <option value="healthy_skin">No Bite / Clear Skin</option>
            </select>
            <input type="search" id="historySearch" placeholder="Search filename or class&hellip;" aria-label="Search history" />
            <button type="button" class="btn btn-secondary btn-sm" id="exportCsvBtn">Export CSV</button>
            <button type="button" class="btn btn-ghost btn-sm danger-text" id="clearHistoryBtn">Clear All</button>
          </div>
        </div>

        <div class="panel history-panel reveal">
          <div class="history-empty hidden" id="historyEmpty">
            <p>No saved classifications yet. Analyze a photo to start logging scans.</p>
          </div>

          <div class="table-wrap" id="historyTableWrap">
            <table class="data-table history-table" aria-label="Prediction history records">
              <thead>
                <tr>
                  <th>Photo</th>
                  <th>Predicted Category</th>
                  <th>Confidence</th>
                  <th>Vision Telemetry</th>
                  <th>Source &amp; Time</th>
                  <th class="text-right">Actions</th>
                </tr>
              </thead>
              <tbody id="historyTableBody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  </main>

  <!-- History Detail Modal -->
  <div class="modal-backdrop hidden" id="historyModal" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
    <div class="modal-card">
      <div class="modal-header">
        <div>
          <span class="micro-label">Classification Record</span>
          <h3 id="modalTitle">Prediction Detail</h3>
        </div>
        <button type="button" class="icon-close" id="closeModalBtn" aria-label="Close modal">&times;</button>
      </div>
      <div class="modal-body" id="modalBody"></div>
    </div>
  </div>

  <!-- Toast Container -->
  <div class="toast-stack" id="toastStack" aria-live="polite"></div>

  <!-- Footer -->
  <footer class="site-footer">
    <div class="container footer-grid">
      <div class="footer-brand">
        <div class="footer-logo-row">
          <span class="brand-mark small" aria-hidden="true">
            <svg viewBox="0 0 36 36" fill="none"><rect x="2" y="2" width="32" height="32" rx="10" stroke="currentColor" stroke-width="2"/><circle cx="18" cy="18" r="8" stroke="currentColor" stroke-width="1.7" stroke-dasharray="3 2.5"/><circle cx="18" cy="18" r="3" fill="#E66C46"/></svg>
          </span>
          <strong>BiteLens</strong>
        </div>
        <p>Insect Bite Pattern Recognition and Classification System Using Machine Learning.</p>
        <p class="footer-stack mono">PHP (XAMPP) &bull; Python &bull; scikit-learn &bull; NumPy / SciPy &bull; Pillow &bull; SQLite</p>
      </div>
      <div class="footer-disclaimer">
        <h4>Educational Purpose &amp; Medical Disclaimer</h4>
        <p>
          This application demonstrates how computer vision image processing and trained machine learning models analyze visual skin-reaction patterns and estimate category probabilities from a labeled image dataset. It is strictly for educational awareness and academic demonstration and does <strong>not</strong> replace professional medical diagnosis or clinical evaluation.
        </p>
      </div>
    </div>
  </footer>

  <script src="static/js/app.js?v=<?= htmlspecialchars($jsVer, ENT_QUOTES, 'UTF-8') ?>" defer></script>
</body>
</html>
