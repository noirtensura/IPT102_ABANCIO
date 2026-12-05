/* ==========================================================================
   BiteLens Interactive Controller
   Dual-Mode Engine:
     1) Live Python Flask + scikit-learn Soft-Voting Ensemble (same-origin or :5000)
     2) Standalone Browser Canvas Vision Engine (works directly in XAMPP Apache!)
   ========================================================================== */

(() => {
  "use strict";

  const LOCAL_HISTORY_KEY = "bitelens_local_history_v1";

  const MEDICAL_DISCLAIMER =
    "Educational Use Only: This system demonstrates machine learning image pattern recognition for general skin-reaction awareness. It is NOT a medical device and does NOT provide a clinical diagnosis. Always consult a qualified healthcare professional for medical advice or diagnosis.";

  const CLASS_CATALOG = [
    {
      id: "mosquito_bite",
      name: "Mosquito Bite",
      short_name: "Mosquito",
      pattern_type: "Isolated Raised Wheal",
      badge_color: "#D95D39",
      accent_bg: "#FDF1EC",
      visual_signature:
        "Typically appears as a single isolated, puffy, round or oval raised bump (wheal/papule) with a soft, diffuse pinkish-red halo of mild erythema.",
      spatial_arrangement: "Single isolated bump or widely scattered random marks.",
      common_locations: "Exposed skin areas such as forearms, hands, neck, face, and lower legs.",
      typical_timeline:
        "Raised puffy bump often develops within minutes, becomes firmer and itchier over 12–24 hours, and commonly fades within 2–5 days.",
      educational_overview:
        "Mosquitoes pierce the skin to feed and introduce trace saliva proteins that trigger a localized histamine response, producing a soft swollen wheal and itching.",
      general_awareness_tips: [
        "Gently wash the skin area with mild soap and cool water.",
        "Applying a clean, cool compress for 10 minutes may help soothe mild itchiness.",
        "Avoid scratching to lower the chance of skin irritation or secondary infection.",
        "Preventive habits include window screens, protective clothing, and EPA-registered repellents.",
      ],
      seek_care_signs:
        "Seek medical attention if swelling spreads rapidly, redness becomes hot or tender, pus develops, or if systemic symptoms like fever or body aches appear.",
    },
    {
      id: "flea_bite",
      name: "Flea Bite",
      short_name: "Flea",
      pattern_type: "Irregular Cluster with Dark Punctum",
      badge_color: "#B91C1C",
      accent_bg: "#FEF2F2",
      visual_signature:
        "Small, sharply bordered reddish papules grouped in tight irregular clusters, frequently displaying a tiny darker crimson-brown pinpoint center (hemorrhagic punctum).",
      spatial_arrangement: "Tight irregular clusters or small scattered groups of 3–8 marks.",
      common_locations: "Lower legs, ankles, feet, calves, and occasionally waist or skin folds.",
      typical_timeline:
        "Itchy red spots typically emerge within hours and can remain noticeable for several days to a week, especially if scratched.",
      educational_overview:
        "Fleas are wingless jumping insects often associated with household pets or outdoor environments. Because fleas test-feed multiple times in one area, bites often appear grouped.",
      general_awareness_tips: [
        "Clean the affected skin gently with soap and cool water.",
        "Keep nails trimmed and avoid scratching clusters to prevent skin breakdown.",
        "Wash bedding, rugs, and pet blankets in hot water if household flea exposure is suspected.",
        "Consult a veterinarian for routine flea prevention if pets live in the home.",
      ],
      seek_care_signs:
        "Consult a healthcare professional if bites become severely swollen, ooze fluid, show spreading warm redness, or trigger hives or allergic reactions.",
    },
    {
      id: "bed_bug_bite",
      name: "Bed Bug Bite",
      short_name: "Bed Bug",
      pattern_type: "Linear / Zigzag Row Pattern",
      badge_color: "#9A3412",
      accent_bg: "#FFF7ED",
      visual_signature:
        "Three or more moderately raised erythematous papules arranged in a noticeable straight line or gentle zigzag trail—commonly nicknamed the 'breakfast, lunch, and dinner' pattern.",
      spatial_arrangement: "Linear row or short zigzag alignment of 3–5 evenly spaced marks.",
      common_locations: "Skin left uncovered during sleep: shoulders, arms, neck, back, and hands.",
      typical_timeline:
        "Skin reactions can appear immediately or be delayed by 1–7 days after exposure, gradually resolving over 1–2 weeks.",
      educational_overview:
        "Bed bugs feed primarily at night while a person is resting. Moving briefly along exposed skin between probes produces their characteristic aligned track.",
      general_awareness_tips: [
        "Wash the area gently with soap and water and use a cool damp cloth for comfort.",
        "Inspect mattress seams, headboards, and bed frames for signs of insects or dark specks.",
        "Launder sheets and sleeping garments using high-heat wash and dry cycles.",
        "Avoid scratching to reduce the risk of irritation or skin infection.",
      ],
      seek_care_signs:
        "Seek medical advice if blisters form, signs of localized infection appear, or intense itching interferes with sleep.",
    },
    {
      id: "tick_bite",
      name: "Tick Bite",
      short_name: "Tick",
      pattern_type: "Annular / Target-Like Ring",
      badge_color: "#B45309",
      accent_bg: "#FEF3C7",
      visual_signature:
        "Central small red or crusted puncture point surrounded by a concentric expanding red ring or bull's-eye target pattern with partial inner clearing.",
      spatial_arrangement: "Single focal attachment site with an expanding circular or annular outer halo.",
      common_locations: "Warm, tucked areas such as behind the knees, waist, armpits, groin, and scalp.",
      typical_timeline:
        "A small red bump may occur right away; expanding ring-like redness—when present—can develop days to weeks after tick attachment.",
      educational_overview:
        "Ticks attach firmly to the skin while feeding in wooded, brushy, or grassy areas. While mild localized redness is common, an expanding ring rash warrants prompt medical evaluation.",
      general_awareness_tips: [
        "If an attached tick is found, remove it gently with fine-tipped tweezers close to the skin, pulling straight upward.",
        "Clean the site thoroughly with rubbing alcohol or soap and water after removal.",
        "Note the date and location of exposure and monitor the skin over the next 30 days.",
        "Check clothing and skin thoroughly after spending time in tall grass or wooded trails.",
      ],
      seek_care_signs:
        "Promptly consult a healthcare professional if you notice an expanding ring or target rash, fever, chills, fatigue, headache, or joint pain within weeks of a tick bite.",
    },
    {
      id: "ant_bite",
      name: "Ant Bite",
      short_name: "Ant",
      pattern_type: "Clustered Papules / Pustules",
      badge_color: "#C2410C",
      accent_bg: "#FFEDD5",
      visual_signature:
        "Multiple small red inflamed bumps grouped tightly together, often marked by tiny pale whitish or yellowish central vesicle/pustule-like domes.",
      spatial_arrangement: "Clustered semicircular or patchy group of 4–8 uniform small marks.",
      common_locations: "Feet, ankles, toes, and lower legs—especially after stepping near outdoor soil mounds.",
      typical_timeline:
        "Immediate stinging or burning sensation followed by red bumps; pale central blister-like spots commonly develop within 12–24 hours and fade over 5–10 days.",
      educational_overview:
        "Stinging ants such as fire ants grip the skin with their mandibles and deliver multiple stings in an arc or cluster, often producing small inflamed papules or white pustules.",
      general_awareness_tips: [
        "Gently wash the skin with mild soap and cool water.",
        "Apply a cool compress intermittently to ease localized stinging or swelling.",
        "Do NOT pop or squeeze pale central spots, as intact skin helps guard against infection.",
        "Wear closed shoes and watch for soil mounds in grassy or sandy outdoor areas.",
      ],
      seek_care_signs:
        "Seek urgent medical care immediately for signs of systemic allergic reaction (widespread hives, facial/throat swelling, dizziness, or breathing difficulty).",
    },
    {
      id: "chigger_bite",
      name: "Chigger Bite",
      short_name: "Chigger",
      pattern_type: "Dense Banded Welts & Papules",
      badge_color: "#BE185D",
      accent_bg: "#FCE7F3",
      visual_signature:
        "Dense clusters of bright red flat spots, raised papules, or small blister-like welts concentrating along tight clothing lines and skin creases.",
      spatial_arrangement: "Crowded clusters or belt-like bands of numerous small intensely red papules.",
      common_locations: "Ankles, sock lines, waistband, behind the knees, groin, and armpits.",
      typical_timeline:
        "Intense itching starts 3–6 hours after outdoor exposure, peaks around 24–48 hours, and gradually improves over 1–2 weeks.",
      educational_overview:
        "Chiggers are microscopic mite larvae found in tall grass and wooded edges. Their saliva enzymes irritate surface skin cells, creating itchy grouped welts where clothing fits snugly.",
      general_awareness_tips: [
        "Shower promptly with soap and warm water after walking through tall grass or brush.",
        "Wash outdoor clothing in hot water to remove lingering mites.",
        "Use cool compresses and avoid scratching to reduce the risk of skin infection.",
        "Wear long pants tucked into socks when walking through overgrown trails.",
      ],
      seek_care_signs:
        "Consult a healthcare provider if bites become severely swollen, painful, warm, ooze pus, or if intense itching persists beyond two weeks.",
    },
    {
      id: "spider_bite",
      name: "Spider Bite",
      short_name: "Spider",
      pattern_type: "Focal Erythematous Lesion",
      badge_color: "#6D28D9",
      accent_bg: "#F3E8FF",
      visual_signature:
        "Usually a single localized red, swollen bump or tender plaque, occasionally with two tiny closely spaced puncture dots, a central blister, or darker central discoloration.",
      spatial_arrangement: "Typically a single isolated focal lesion rather than a multi-spot trail.",
      common_locations: "Hands, arms, legs, feet, or areas where a spider was accidentally pressed against skin.",
      typical_timeline:
        "Most common spider bites cause mild localized redness and tenderness for 2–7 days; rare venomous bites can worsen over 24–72 hours.",
      educational_overview:
        "Most spiders are harmless and bite only defensively when trapped against skin or inside shoes/clothing. Because skin infections can mimic spider bites visually, monitoring is essential.",
      general_awareness_tips: [
        "Wash the area thoroughly with mild soap and water.",
        "Apply a cool compress wrapped in clean cloth and elevate the limb if mildly swollen.",
        "Shake out shoes, gloves, and stored clothing before wearing.",
        "Do not cut, squeeze, or attempt to drain a swollen or blistered lesion.",
      ],
      seek_care_signs:
        "Seek prompt medical care if pain becomes severe, muscle cramps or nausea develop, a dark or ulcerating center forms, redness spreads rapidly, or fever appears.",
    },
    {
      id: "healthy_skin",
      name: "No Bite / Clear Skin",
      short_name: "No Bite",
      pattern_type: "Baseline Unaffected Skin",
      badge_color: "#0F766E",
      accent_bg: "#ECFDF5",
      visual_signature:
        "Even skin tone and continuous natural texture without localized erythematous rings, raised inflammatory wheals, or clustered bite puncta.",
      spatial_arrangement: "No inflammatory bite cluster or distinct lesion pattern detected.",
      common_locations: "General uninvolved skin surface (control baseline category).",
      typical_timeline: "Baseline healthy skin appearance.",
      educational_overview:
        "This baseline control class helps the classifier distinguish typical unaffected skin from visible insect-bite skin reactions, reducing false positives on clear photos.",
      general_awareness_tips: [
        "If you feel itching or discomfort despite no visible pattern, re-check in good natural lighting.",
        "Capture photos cleanly in focus, roughly 10–15 cm from the skin, without harsh glare.",
        "Some subtle early skin reactions may not be visually clear on camera.",
      ],
      seek_care_signs:
        "If you experience persistent pain, severe itching, rash, or unexplained symptoms even without a clearly visible pattern in the photo, consult a healthcare provider.",
    },
  ];

  const CLASS_MAP = Object.fromEntries(CLASS_CATALOG.map((c) => [c.id, c]));

  const TONE_SWATCHES = {
    Fitzpatrick_I: { label: "I", hex: "#F2D6C6" },
    Fitzpatrick_II: { label: "II", hex: "#E8C2AA" },
    Fitzpatrick_III: { label: "III", hex: "#D4A686" },
    Fitzpatrick_IV: { label: "IV", hex: "#B48360" },
    Fitzpatrick_V: { label: "V", hex: "#8A5C40" },
    Fitzpatrick_VI: { label: "VI", hex: "#5C3A29" },
  };

  const HERO_PRESETS = {
    bed_bug_bite: {
      name: "Bed Bug Bite",
      tag: "Linear Row Pattern",
      conf: "97.2%",
      bars: [
        { label: "Bed Bug Bite", pct: 97.2, primary: true },
        { label: "Flea Bite", pct: 1.6 },
        { label: "Mosquito Bite", pct: 0.7 },
      ],
    },
    tick_bite: {
      name: "Tick Bite",
      tag: "Annular Target Ring",
      conf: "98.4%",
      bars: [
        { label: "Tick Bite", pct: 98.4, primary: true },
        { label: "Mosquito Bite", pct: 0.9 },
        { label: "Bed Bug Bite", pct: 0.4 },
      ],
    },
    flea_bite: {
      name: "Flea Bite",
      tag: "Dark Punctum Cluster",
      conf: "95.3%",
      bars: [
        { label: "Flea Bite", pct: 95.3, primary: true },
        { label: "Bed Bug Bite", pct: 2.4 },
        { label: "Fire Ant Bite", pct: 1.2 },
      ],
    },
    ant_bite: {
      name: "Fire Ant Bite",
      tag: "Pale Center Cluster",
      conf: "94.1%",
      bars: [
        { label: "Fire Ant Bite", pct: 94.1, primary: true },
        { label: "Flea Bite", pct: 3.1 },
        { label: "Bed Bug Bite", pct: 1.4 },
      ],
    },
  };

  const VISUAL_CAPTIONS = {
    compare_geometry:
      "Drag the handle left or right to compare detected spot reticles & spatial geometry against the raw skin photo.",
    compare_heatmap:
      "Drag the handle left or right to compare skin-tone-adaptive vascular erythema thermal intensity against the original photo.",
    original:
      "Normalized center-cropped RGB specimen evaluated by the pattern recognition pipeline.",
  };

  const state = {
    backendMode: "browser", // "php" | "flask" | "browser"
    apiBase: null, // "" if same-origin Flask, "http://127.0.0.1:5000" if cross-origin Flask
    pythonOnline: false,
    overview: null,
    selectedFile: null,
    photoSelection: 0,
    isAnalyzing: false,
    currentVariant: 1,
    lastResult: null,
    activeVisualMode: "compare_geometry",
    activeHeroClass: "bed_bug_bite",
    heroPreviewSamples: {},
    crop: {
      imgEl: null,
      natW: 0,
      natH: 0,
      baseScale: 1,
      zoom: 1,
      offsetX: 0,
      offsetY: 0,
      dragging: false,
      startX: 0,
      startY: 0,
    },
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const stack = $("toastStack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(8px)";
      el.style.transition = "all 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3000);
  }

  function formatDate(isoStr) {
    try {
      return new Date(isoStr).toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return isoStr;
    }
  }

  function resolveApiAsset(url) {
    if (!url) return "";
    if (url.startsWith("data:") || url.startsWith("http://") || url.startsWith("https://")) return url;
    if (state.apiBase && url.startsWith("/")) return `${state.apiBase}${url}`;
    return url;
  }

  /* ==========================================================================
     1. Tri-Mode Runtime Detection (XAMPP PHP+Python -> Flask -> Browser Mode)
     ========================================================================== */
  async function probeJsonEndpoint(url, timeoutMs = 2600) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      const res = await fetch(url, { signal: controller.signal });
      clearTimeout(timer);
      if (!res.ok) return null;
      const ctype = res.headers.get("content-type") || "";
      if (!ctype.includes("application/json")) return null;
      const data = await res.json();
      return data && data.status === "ok" ? data : null;
    } catch {
      return null;
    }
  }

  async function detectBackend() {
    // 1. Check same-origin XAMPP PHP -> Python ML bridge first
    const phpHealth = await probeJsonEndpoint("api.php?action=health", 4500);
    if (phpHealth) {
      state.backendMode = "php";
      state.apiBase = "";
      state.pythonOnline = true;
      updateEngineBadge("php");
      return true;
    }

    // 2. Check Flask backend (same-origin first, then localhost:5000)
    for (const base of ["", "http://127.0.0.1:5000"]) {
      const flaskHealth = await probeJsonEndpoint(`${base}/api/health`, 1500);
      if (flaskHealth) {
        state.backendMode = "flask";
        state.apiBase = base;
        state.pythonOnline = true;
        updateEngineBadge("flask");
        return true;
      }
    }

    // 3. Standalone browser vision fallback
    state.backendMode = "browser";
    state.apiBase = null;
    state.pythonOnline = false;
    updateEngineBadge("browser");
    return false;
  }

  function updateEngineBadge(mode) {
    const dot = $("engineDot");
    const txt = $("engineStatusText");
    if (mode === "php") {
      dot.className = "engine-dot python";
      txt.textContent = "PHP + Python ML";
    } else if (mode === "flask") {
      dot.className = "engine-dot python";
      txt.textContent = "Python ML Ensemble";
    } else {
      dot.className = "engine-dot browser";
      txt.textContent = "Browser Vision Mode";
    }
  }

  function apiUrl(endpoint, extraParams = {}) {
    if (state.backendMode === "php") {
      const params = new URLSearchParams({ action: endpoint, ...extraParams });
      return `api.php?${params.toString()}`;
    }
    const base = state.apiBase || "";
    if (endpoint === "overview") return `${base}/api/overview`;
    if (endpoint === "predict") return `${base}/api/predict`;
    if (endpoint === "train") return `${base}/api/train`;
    if (endpoint === "export") return `${base}/api/history/export`;
    if (endpoint === "detail" || endpoint === "delete") return `${base}/api/history/${extraParams.id}`;
    if (endpoint === "clear") return `${base}/api/history`;
    if (endpoint === "history") {
      const params = new URLSearchParams(extraParams);
      const q = params.toString();
      return q ? `${base}/api/history?${q}` : `${base}/api/history`;
    }
    return `${base}/api/${endpoint}`;
  }

  function buildDefaultSamples() {
    const samples = [];
    const indices = [103, 104, 105];
    CLASS_CATALOG.forEach((c) => {
      indices.forEach((num, idx) => {
        const fname = `${c.id}_test_0${num}.jpg`;
        samples.push({
          class_id: c.id,
          class_name: c.name,
          short_name: c.short_name,
          pattern_type: c.pattern_type,
          badge_color: c.badge_color,
          sample_path: `test/${c.id}/${fname}`,
          image_url: `dataset/test/${c.id}/${fname}`,
          variant: idx + 1,
        });
      });
    });
    return samples;
  }

  async function loadOverview() {
    await detectBackend();

    if (state.pythonOnline) {
      try {
        const res = await fetch(apiUrl("overview"));
        if (res.ok) {
          const data = await res.json();
          hydrateOverview(data);
          return;
        }
      } catch (err) {
        console.warn("Falling back to static asset bootstrap:", err);
      }
    }

    // Standalone XAMPP / Static bootstrap directly from dataset/ & models/ JSON files
    let datasetInfo = {
      total_images: 720,
      num_classes: 6,
      image_size: [224, 224],
      splits: { train: 504, val: 108, test: 108 },
      raw_custom_total: 0,
      per_class: Object.fromEntries(
        CLASS_CATALOG.map((c) => [c.id, { train: 84, val: 18, test: 18, total: 120 }])
      ),
      skin_tone_distribution: {
        Fitzpatrick_I: 120,
        Fitzpatrick_II: 120,
        Fitzpatrick_III: 120,
        Fitzpatrick_IV: 120,
        Fitzpatrick_V: 120,
        Fitzpatrick_VI: 120,
      },
    };
    let modelMetrics = {
      ready: false,
      feature_count: 116,
      charts: {
        confusion_matrix: "models/confusion_matrix.png",
        class_performance: "models/class_performance.png",
        feature_importance: "models/feature_importance.png",
      },
    };

    try {
      const dsRes = await fetch("dataset/dataset_info.json");
      if (dsRes.ok) datasetInfo = await dsRes.json();
    } catch { /* fallback defaults */ }

    try {
      const mlRes = await fetch("models/metrics.json", { cache: "no-cache" });
      if (mlRes.ok) {
        const parsed = await mlRes.json();
        modelMetrics = {
          ...parsed,
          ready: true,
          charts: {
            confusion_matrix: "models/confusion_matrix.png",
            class_performance: "models/class_performance.png",
            feature_importance: "models/feature_importance.png",
          },
        };
      }
    } catch { /* fallback defaults */ }

    hydrateOverview({
      classes: CLASS_CATALOG,
      disclaimer: MEDICAL_DISCLAIMER,
      dataset: datasetInfo,
      model: modelMetrics,
      samples: buildDefaultSamples(),
      history_count: readLocalHistory().length,
    });
  }

  function hydrateOverview(data) {
    state.overview = data;
    state.heroPreviewSamples = {};
    (data.samples || []).forEach((s) => {
      if (!state.heroPreviewSamples[s.class_id]) {
        state.heroPreviewSamples[s.class_id] = s;
      }
    });

    renderHeroStats(data);
    renderHeroShowcase(state.activeHeroClass);
    renderQuickSamples();
    renderDatasetAndMetrics(data.dataset, data.model);
    renderPatternGuide(data.classes || CLASS_CATALOG);
    $("navHistoryCount").textContent = data.history_count ?? 0;
  }

  /* ==========================================================================
     2. Hero & Showcase Rendering
     ========================================================================== */
  function renderHeroStats(data) {
    const ds = data.dataset || {};
    const ml = data.model || {};
    $("heroTotalImages").textContent = ds.total_images ?? 720;
    $("heroClassCount").textContent = ds.num_classes ?? 6;
    if (ml.test_metrics && typeof ml.test_metrics.accuracy === "number") {
      $("heroTestAcc").textContent = `${(ml.test_metrics.accuracy * 100).toFixed(1)}%`;
    }
  }

  function renderHeroShowcase(classId) {
    state.activeHeroClass = classId;
    const preset = HERO_PRESETS[classId] || HERO_PRESETS.bed_bug_bite;
    const sample = state.heroPreviewSamples[classId];

    if (sample) {
      $("heroPreviewImg").src = sample.image_url;
      $("heroPreviewImg").alt = `${sample.class_name} specimen preview`;
    }
    $("heroPatternTag").textContent = preset.tag;
    $("heroPredName").textContent = preset.name;
    $("heroPredConf").textContent = preset.conf;

    $("heroMiniBars").innerHTML = preset.bars
      .map(
        (b) => `
        <div class="mini-bar-row">
          <span>${escapeHtml(b.label)}</span>
          <div class="mini-track"><div class="mini-fill ${b.primary ? "primary" : ""}" style="width:${b.pct}%"></div></div>
          <span class="mono">${b.pct.toFixed(1)}%</span>
        </div>`
      )
      .join("");

    document.querySelectorAll("#heroShowcaseTabs .gsc-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.heroClass === classId);
    });
  }

  /* ==========================================================================
     3. Quick-Test Dataset Sample Gallery
     ========================================================================== */
  function renderQuickSamples() {
    const grid = $("sampleGrid");
    $("variantNum").textContent = state.currentVariant;
    const samples = (state.overview?.samples || []).filter(
      (s) => s.variant === state.currentVariant
    );
    if (!samples.length) {
      grid.innerHTML = `<p class="panel-sub">No test samples found in dataset/test/.</p>`;
      return;
    }

    grid.innerHTML = samples
      .map(
        (s) => `
        <div class="sample-card">
          <img src="${escapeHtml(s.image_url)}" alt="${escapeHtml(s.class_name)} sample" loading="lazy" />
          <span class="sample-card-label">${escapeHtml(s.short_name)}</span>
        </div>`
      )
      .join("");

  }

  /* ==========================================================================
     4. Client-Side Browser Vision Engine (Fallback when Flask isn't running)
        Real Canvas erythema extraction, peak spot detection, PCA linearity,
        annular ring profile, punctum/pustule scoring & live heatmap/reticle PNGs
     ========================================================================== */
  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not load image for browser analysis."));
      img.src = src;
    });
  }

  function boxBlur2D(src, size, radius) {
    const tmp = new Float32Array(size * size);
    const out = new Float32Array(size * size);
    const win = radius * 2 + 1;

    for (let y = 0; y < size; y++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const cx = Math.max(0, Math.min(size - 1, k));
        sum += src[y * size + cx];
      }
      for (let x = 0; x < size; x++) {
        tmp[y * size + x] = sum / win;
        const xOut = Math.max(0, x - radius);
        const xIn = Math.min(size - 1, x + radius + 1);
        sum += src[y * size + xIn] - src[y * size + xOut];
      }
    }
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (let k = -radius; k <= radius; k++) {
        const cy = Math.max(0, Math.min(size - 1, k));
        sum += tmp[cy * size + x];
      }
      for (let y = 0; y < size; y++) {
        out[y * size + x] = sum / win;
        const yOut = Math.max(0, y - radius);
        const yIn = Math.min(size - 1, y + radius + 1);
        sum += tmp[yIn * size + x] - tmp[yOut * size + x];
      }
    }
    return out;
  }

  async function runBrowserVisionAnalysis(imgSrc, sourceLabel) {
    const img = await loadImageElement(imgSrc);
    const N = 160;
    const canvas = document.createElement("canvas");
    canvas.width = N;
    canvas.height = N;
    const ctx = canvas.getContext("2d");

    // Center-square crop
    const side = Math.min(img.naturalWidth || img.width, img.naturalHeight || img.height);
    const sx = ((img.naturalWidth || img.width) - side) / 2;
    const sy = ((img.naturalHeight || img.height) - side) / 2;
    ctx.drawImage(img, sx, sy, side, side, 0, 0, N, N);

    const { data } = ctx.getImageData(0, 0, N, N);
    const lum = new Float32Array(N * N);
    const erythRaw = new Float32Array(N * N);

    let meanLum = 0;
    for (let i = 0; i < N * N; i++) {
      const r = data[i * 4] / 255;
      const g = data[i * 4 + 1] / 255;
      const b = data[i * 4 + 2] / 255;
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      lum[i] = l;
      meanLum += l;
    }
    meanLum /= N * N;
    const toneGain = Math.max(0.85, Math.min(1.95, 0.68 / (meanLum + 0.18)));

    const rawSorted = [];
    for (let i = 0; i < N * N; i++) {
      const r = data[i * 4] / 255;
      const g = data[i * 4 + 1] / 255;
      const b = data[i * 4 + 2] / 255;
      const e = (r - 0.53 * g - 0.47 * b) * toneGain;
      erythRaw[i] = e;
      if (i % 4 === 0) rawSorted.push(e);
    }
    rawSorted.sort((a, b) => a - b);
    const baseline = rawSorted[Math.floor(rawSorted.length * 0.22)] || 0;

    const lumBg = boxBlur2D(lum, N, 12);
    const eryBg = boxBlur2D(erythRaw, N, 18);

    const eryMap = new Float32Array(N * N);
    const lumDiff = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) {
      const eg = Math.max(0, erythRaw[i] - baseline);
      const el = Math.max(0, erythRaw[i] - eryBg[i]);
      eryMap[i] = 0.58 * eg + 0.42 * el;
      lumDiff[i] = lum[i] - lumBg[i];
    }
    const erySmooth = boxBlur2D(eryMap, N, 2);

    // Compute stats & center of mass
    let maxE = 0;
    let sumE = 0;
    let comX = 0;
    let comY = 0;
    let wSum = 0;
    for (let y = 6; y < N - 6; y++) {
      for (let x = 6; x < N - 6; x++) {
        const v = erySmooth[y * N + x];
        if (v > maxE) maxE = v;
        sumE += v;
      }
    }
    const meanE = sumE / ((N - 12) * (N - 12));
    for (let y = 6; y < N - 6; y++) {
      for (let x = 6; x < N - 6; x++) {
        const w = Math.max(0, erySmooth[y * N + x] - meanE);
        comX += x * w;
        comY += y * w;
        wSum += w;
      }
    }
    comX = wSum > 1e-4 ? comX / wSum : N / 2;
    comY = wSum > 1e-4 ? comY / wSum : N / 2;

    // Detect local maxima peaks
    const peakThresh = Math.max(0.068, maxE * 0.4);
    const candidates = [];
    for (let y = 8; y < N - 8; y++) {
      for (let x = 8; x < N - 8; x++) {
        const v = erySmooth[y * N + x];
        if (v < peakThresh) continue;
        let isMax = true;
        for (let dy = -5; dy <= 5 && isMax; dy++) {
          for (let dx = -5; dx <= 5; dx++) {
            if (erySmooth[(y + dy) * N + (x + dx)] > v) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) candidates.push({ x, y, v });
      }
    }
    candidates.sort((a, b) => b.v - a.v);
    const peaks = [];
    for (const c of candidates) {
      if (peaks.every((p) => Math.hypot(p.x - c.x, p.y - c.y) >= 10)) {
        peaks.push(c);
        if (peaks.length >= 14) break;
      }
    }

    // Radial profile for annular ring detection
    const nBins = 12;
    const radSum = new Float32Array(nBins);
    const radCnt = new Float32Array(nBins);
    const radCov = new Float32Array(nBins);
    const sectorHits = Array.from({ length: nBins }, () => new Uint8Array(16));
    const secThresh = Math.max(0.042, maxE * 0.25);

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const d = Math.hypot(x - comX, y - comY);
        const bi = Math.floor((d / 60) * nBins);
        if (bi >= 0 && bi < nBins) {
          const val = erySmooth[y * N + x];
          radSum[bi] += val;
          radCnt[bi] += 1;
          if (val >= secThresh) {
            const ang = Math.atan2(y - comY, x - comX);
            const si = Math.min(15, Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 16));
            sectorHits[bi][si] = 1;
          }
        }
      }
    }
    const radial = Array.from({ length: nBins }, (_, i) => (radCnt[i] > 0 ? radSum[i] / radCnt[i] : 0));
    for (let i = 0; i < nBins; i++) {
      radCov[i] = sectorHits[i].reduce((a, b) => a + b, 0) / 16;
    }

    const midTrough = Math.min(...radial.slice(2, 6));
    let outerIdx = 4;
    let outerPeak = 0;
    for (let i = 4; i < 10; i++) {
      if (radial[i] > outerPeak) {
        outerPeak = radial[i];
        outerIdx = i;
      }
    }
    const outerCov = radCov[outerIdx];
    const ringDip = Math.max(0, outerPeak - midTrough) * outerCov;

    // Spatial PCA linearity for 3+ peaks
    let linearity = 0;
    let pcaAxis = null;
    if (peaks.length >= 3) {
      const mx = peaks.reduce((s, p) => s + p.x, 0) / peaks.length;
      const my = peaks.reduce((s, p) => s + p.y, 0) / peaks.length;
      let cxx = 0, cyy = 0, cxy = 0;
      for (const p of peaks) {
        const dx = p.x - mx;
        const dy = p.y - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
      }
      const tr = cxx + cyy;
      const det = cxx * cyy - cxy * cxy;
      const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
      const l1 = tr / 2 + disc;
      const l2 = Math.max(0, tr / 2 - disc);
      linearity = l1 / (l1 + l2 + 1e-6);

      const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
      const ux = Math.cos(angle);
      const uy = Math.sin(angle);
      let minP = Infinity, maxP = -Infinity;
      for (const p of peaks) {
        const proj = (p.x - mx) * ux + (p.y - my) * uy;
        if (proj < minP) minP = proj;
        if (proj > maxP) maxP = proj;
      }
      pcaAxis = [mx + minP * ux, my + minP * uy, mx + maxP * ux, my + maxP * uy];
    }

    // Dark punctum vs pale pustule core contrast around peaks
    let maxDark = 0;
    let maxPale = 0;
    for (const p of peaks.slice(0, 10)) {
      let coreMin = 1, coreMax = 0, rimSum = 0, rimN = 0, coreDiffMin = 0, coreDiffMax = 0;
      for (let dy = -8; dy <= 8; dy++) {
        for (let dx = -8; dx <= 8; dx++) {
          const xx = p.x + dx;
          const yy = p.y + dy;
          if (xx < 0 || xx >= N || yy < 0 || yy >= N) continue;
          const d = Math.hypot(dx, dy);
          const idx = yy * N + xx;
          if (d <= 3.1) {
            if (lum[idx] < coreMin) coreMin = lum[idx];
            if (lum[idx] > coreMax) coreMax = lum[idx];
            if (lumDiff[idx] < coreDiffMin) coreDiffMin = lumDiff[idx];
            if (lumDiff[idx] > coreDiffMax) coreDiffMax = lumDiff[idx];
          } else if (d > 3.6 && d <= 8.5) {
            rimSum += lum[idx];
            rimN += 1;
          }
        }
      }
      if (rimN > 0) {
        const rimMean = rimSum / rimN;
        const darkScore = Math.max(0, rimMean - coreMin) + Math.max(0, -coreDiffMin);
        const paleScore = Math.max(0, coreMax - rimMean) + Math.max(0, coreDiffMax);
        if (darkScore > maxDark) maxDark = darkScore;
        if (paleScore > maxPale) maxPale = paleScore;
      }
    }

    // Browser Vision fallback skin-surface check (Fitzpatrick I-VI inclusive YCbCr + warm RGB)
    let skinPx = 0;
    for (let i = 0; i < N * N; i++) {
      const r255 = data[i * 4];
      const g255 = data[i * 4 + 1];
      const b255 = data[i * 4 + 2];
      const y = 0.299 * r255 + 0.587 * g255 + 0.114 * b255;
      const cb = 128 - 0.168736 * r255 - 0.331264 * g255 + 0.5 * b255;
      const cr = 128 + 0.5 * r255 - 0.418688 * g255 - 0.081312 * b255;
      if (y >= 22 && cb >= 75 && cb <= 134 && cr >= 129 && cr <= 182 && r255 >= g255 * 0.96) {
        skinPx++;
      }
    }
    const skinFrac = skinPx / (N * N);
    const isBrowserSkin = skinFrac >= 0.18;

    // Compute calibrated class scores (softmax over domain morphological evidence)
    const scores = !isBrowserSkin
      ? {
          healthy_skin: 6.0,
          mosquito_bite: -2.0,
          flea_bite: -2.0,
          bed_bug_bite: -2.0,
          tick_bite: -2.0,
          ant_bite: -2.0,
          chigger_bite: -2.0,
          spider_bite: -2.0,
        }
      : {
          healthy_skin: maxE < 0.075 ? 4.4 : -2.6,
          tick_bite: ringDip > 0.01 && outerCov >= 0.55 ? 3.8 + ringDip * 35 : -1.5,
          bed_bug_bite:
            peaks.length >= 3 && peaks.length <= 6 && linearity >= 0.84 && maxPale < 0.14
              ? 3.4 + (linearity - 0.8) * 14
              : -1.2,
          ant_bite:
            peaks.length >= 3 && maxPale >= 0.14
              ? 3.6 + maxPale * 10
              : -1.4,
          flea_bite:
            peaks.length >= 3 && maxDark >= 0.14 && linearity < 0.86 && ringDip <= 0.012
              ? 3.5 + maxDark * 9
              : -1.1,
          chigger_bite:
            peaks.length >= 6 && maxDark < 0.14 && maxPale < 0.14 ? 3.2 : -1.3,
          spider_bite:
            maxE >= 0.10 && peaks.length <= 2 && maxDark >= 0.12 ? 3.2 : -1.3,
          mosquito_bite:
            maxE >= 0.075 && ringDip <= 0.01 && maxDark < 0.14 && maxPale < 0.14 && linearity < 0.86
              ? 3.3 + Math.max(0, 1 - peaks.length * 0.12) * 1.4
              : -0.6,
        };

    const maxScore = Math.max(...Object.values(scores));
    const exps = Object.fromEntries(
      Object.entries(scores).map(([k, v]) => [k, Math.exp((v - maxScore) * 1.15)])
    );
    const expSum = Object.values(exps).reduce((a, b) => a + b, 0);

    const probabilities = CLASS_CATALOG.map((c) => ({
      class_id: c.id,
      name: c.name,
      short_name: c.short_name,
      pattern_type: c.pattern_type,
      badge_color: c.badge_color,
      probability: Number(((exps[c.id] / expSum) * 100).toFixed(2)),
    })).sort((a, b) => b.probability - a.probability);

    // Render 320x320 visual overlays (Original, Erythema Heatmap, Pattern Geometry)
    const OUT = 320;
    const origC = document.createElement("canvas");
    origC.width = OUT;
    origC.height = OUT;
    const octx = origC.getContext("2d");
    octx.drawImage(canvas, 0, 0, OUT, OUT);
    const origUri = origC.toDataURL("image/jpeg", 0.9);

    // Erythema heatmap canvas
    const hmSmall = document.createElement("canvas");
    hmSmall.width = N;
    hmSmall.height = N;
    const hctx = hmSmall.getContext("2d");
    const hmImg = hctx.createImageData(N, N);
    const hi = Math.max(0.11, maxE * 0.98);
    const lo = meanE * 0.7;
    for (let i = 0; i < N * N; i++) {
      const t = Math.max(0, Math.min(1, (erySmooth[i] - lo) / Math.max(0.06, hi - lo)));
      const a = Math.min(0.78, Math.pow(t, 0.85) * 0.78);
      // teal -> amber -> coral -> crimson
      let hr, hg, hb;
      if (t < 0.35) {
        const u = t / 0.35;
        hr = 15 + u * (245 - 15);
        hg = 118 + u * (198 - 118);
        hb = 110 + u * (48 - 110);
      } else if (t < 0.7) {
        const u = (t - 0.35) / 0.35;
        hr = 245 + u * (226 - 245);
        hg = 198 + u * (92 - 198);
        hb = 48 + u * (50 - 48);
      } else {
        const u = (t - 0.7) / 0.3;
        hr = 226 + u * (178 - 226);
        hg = 92 + u * (24 - 92);
        hb = 50 + u * (38 - 50);
      }
      hmImg.data[i * 4] = Math.round(data[i * 4] * (1 - a) + hr * a);
      hmImg.data[i * 4 + 1] = Math.round(data[i * 4 + 1] * (1 - a) + hg * a);
      hmImg.data[i * 4 + 2] = Math.round(data[i * 4 + 2] * (1 - a) + hb * a);
      hmImg.data[i * 4 + 3] = 255;
    }
    hctx.putImageData(hmImg, 0, 0);
    const hmOut = document.createElement("canvas");
    hmOut.width = OUT;
    hmOut.height = OUT;
    hmOut.getContext("2d").drawImage(hmSmall, 0, 0, OUT, OUT);
    const heatmapUri = hmOut.toDataURL("image/png");

    // Geometry reticle overlay canvas
    const geoC = document.createElement("canvas");
    geoC.width = OUT;
    geoC.height = OUT;
    const gctx = geoC.getContext("2d");
    gctx.drawImage(origC, 0, 0);
    const sc = OUT / N;

    if (pcaAxis && linearity >= 0.78) {
      gctx.strokeStyle = "rgba(15, 118, 110, 0.92)";
      gctx.lineWidth = 4;
      gctx.beginPath();
      gctx.moveTo(pcaAxis[0] * sc, pcaAxis[1] * sc);
      gctx.lineTo(pcaAxis[2] * sc, pcaAxis[3] * sc);
      gctx.stroke();
    }

    if (ringDip >= 0.01 && outerCov >= 0.55) {
      const rRing = (outerIdx + 0.5) * (60 / nBins) * sc;
      gctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      gctx.lineWidth = 3;
      gctx.beginPath();
      gctx.arc(comX * sc, comY * sc, rRing, 0, Math.PI * 2);
      gctx.stroke();

      gctx.strokeStyle = "rgba(217, 93, 57, 0.95)";
      gctx.lineWidth = 3;
      gctx.beginPath();
      gctx.arc(comX * sc, comY * sc, 10, 0, Math.PI * 2);
      gctx.stroke();
    }

    for (const p of peaks) {
      const px = p.x * sc;
      const py = p.y * sc;
      gctx.fillStyle = "rgba(15, 118, 110, 0.18)";
      gctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      gctx.lineWidth = 2;
      gctx.beginPath();
      gctx.arc(px, py, 14, 0, Math.PI * 2);
      gctx.fill();
      gctx.stroke();

      gctx.fillStyle = "rgba(224, 99, 60, 0.96)";
      gctx.beginPath();
      gctx.arc(px, py, 4, 0, Math.PI * 2);
      gctx.fill();
    }

    gctx.fillStyle = "rgba(5, 27, 22, 0.82)";
    gctx.fillRect(10, OUT - 34, OUT - 20, 24);
    gctx.fillStyle = "#F4F8F6";
    gctx.font = "11px 'JetBrains Mono', monospace";
    gctx.fillText(`Detected spots: ${peaks.length} | Linearity: ${Math.round(linearity * 100)}%`, 18, OUT - 18);

    const geometryUri = geoC.toDataURL("image/png");

    const top = probabilities[0];
    const conf = top.probability;
    const confidenceLevel =
      conf >= 75 ? "High Visual Match" : conf >= 50 ? "Moderate Visual Match" : "Uncertain / Mixed Pattern";

    const patternMetrics = {
      detected_peaks: peaks.length,
      erythema_intensity_pct: Number(Math.min(100, (maxE / 0.32) * 100).toFixed(1)),
      linearity_score_pct: Number((linearity * 100).toFixed(1)),
      annular_ring_score_pct: Number(Math.min(100, (ringDip / 0.09) * 100).toFixed(1)),
      dark_punctum_score_pct: Number(Math.min(100, (maxDark / 0.22) * 100).toFixed(1)),
      pale_center_score_pct: Number(Math.min(100, (maxPale / 0.24) * 100).toFixed(1)),
    };

    const record = {
      id: Date.now(),
      history_id: Date.now(),
      created_at: new Date().toISOString(),
      source_label: sourceLabel,
      thumbnail_url: origUri,
      predicted_class: top.class_id,
      predicted_name: isBrowserSkin ? top.name : "No Bite (Not Human Skin)",
      short_name: top.short_name,
      badge_color: top.badge_color,
      confidence: conf,
      confidence_level: isBrowserSkin ? confidenceLevel : "Not Human Skin — Classified as No Bite",
      is_human_skin: isBrowserSkin,
      skin_gate: {
        is_human_skin: isBrowserSkin,
        skin_probability: Number((skinFrac * 100).toFixed(1)),
        reason: isBrowserSkin ? "Human skin surface confirmed" : "No human skin surface detected in photo",
      },
      probabilities,
      pattern_metrics: patternMetrics,
      visuals: { original: origUri, heatmap: heatmapUri, geometry: geometryUri },
      educational_info: CLASS_MAP[top.class_id] || CLASS_CATALOG[5],
      disclaimer: MEDICAL_DISCLAIMER,
      engine: "Browser Vision Engine",
    };

    saveLocalHistoryRecord(record);
    return record;
  }

  /* ==========================================================================
     5. LocalStorage History Helpers (Standalone XAMPP Mode)
     ========================================================================== */
  function readLocalHistory() {
    try {
      const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function writeLocalHistory(items) {
    try {
      localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(items.slice(0, 40)));
    } catch {
      /* storage quota */
    }
  }

  function saveLocalHistoryRecord(rec) {
    const items = readLocalHistory();
    items.unshift({
      id: rec.id,
      created_at: rec.created_at,
      source_label: rec.source_label,
      thumbnail_url: rec.thumbnail_url,
      predicted_class: rec.predicted_class,
      predicted_name: rec.predicted_name,
      short_name: rec.short_name,
      badge_color: rec.badge_color,
      confidence: rec.confidence,
      confidence_level: rec.confidence_level,
      probabilities: rec.probabilities,
      pattern_metrics: rec.pattern_metrics,
      educational_info: rec.educational_info,
    });
    writeLocalHistory(items);
  }

  /* ==========================================================================
     6. Upload, Predict & Split-Slider UI Rendering
     ========================================================================== */
  function setAnalyzerError(msg) {
    const box = $("analyzerError");
    if (!msg) {
      box.textContent = "";
      box.classList.add("hidden");
    } else {
      box.textContent = msg;
      box.classList.remove("hidden");
    }
  }

  function setLoadingState(loading) {
    state.isAnalyzing = loading;
    $("resultEmpty").classList.add("hidden");
    if (loading) {
      $("resultContent").classList.add("hidden");
      $("resultLoading").classList.remove("hidden");
      $("analyzeBtn").disabled = true;
      $("analyzeBtnText").textContent = "Analyzing Visual Patterns...";
    } else {
      $("resultLoading").classList.add("hidden");
      $("analyzeBtn").disabled = !state.selectedFile;
      $("analyzeBtnText").textContent = "Run Pattern Classification";
    }
  }

  function getSelectedContext() {
    const loc = $("ctxLocation")?.value || "";
    const sen = $("ctxSensation")?.value || "";
    const exp = $("ctxExposure")?.value || "";
    const ctx = {};
    if (loc) ctx.location = loc;
    if (sen) ctx.sensation = sen;
    if (exp) ctx.exposure = exp;
    return Object.keys(ctx).length ? ctx : null;
  }

  function updateCropTransform() {
    const c = state.crop;
    const img = $("uploadPreviewImg");
    const frameSize = $("cropFrame").clientWidth;
    if (!frameSize || !c.natW || !c.natH) return;

    const fit = $("cropEnabled").checked ? Math.max : Math.min;
    c.baseScale = fit(frameSize / c.natW, frameSize / c.natH);
    const dispW = c.natW * c.baseScale * c.zoom;
    const dispH = c.natH * c.baseScale * c.zoom;
    const maxX = Math.max(0, (dispW - frameSize) / 2);
    const maxY = Math.max(0, (dispH - frameSize) / 2);
    c.offsetX = Math.max(-maxX, Math.min(maxX, c.offsetX));
    c.offsetY = Math.max(-maxY, Math.min(maxY, c.offsetY));

    img.style.width = `${dispW}px`;
    img.style.height = `${dispH}px`;
    img.style.transform = `translate(calc(-50% + ${c.offsetX}px), calc(-50% + ${c.offsetY}px))`;
    $("cropZoomVal").textContent = `${c.zoom.toFixed(1)}×`;
  }

  function resetCropState() {
    state.crop.zoom = 1;
    state.crop.offsetX = 0;
    state.crop.offsetY = 0;
    if ($("cropZoom")) $("cropZoom").value = "1";
    updateCropTransform();
  }

  function updateCropMode() {
    const enabled = $("cropEnabled").checked;
    $("cropFrame").classList.toggle("is-cropping", enabled);
    $("cropReticle").classList.toggle("hidden", !enabled);
    $("cropControls").classList.toggle("hidden", !enabled);
    $("cropHint").textContent = enabled
      ? "Drag and zoom to keep the whole skin reaction inside the frame."
      : "The full photo will be analyzed.";
    resetCropState();
  }

  function exportCroppedBlob(photo, outSize = 384) {
    if (!$("cropEnabled").checked) return Promise.resolve(photo);
    return new Promise((resolve) => {
      const c = state.crop;
      const img = $("uploadPreviewImg");
      const frameSize = $("cropFrame").clientWidth;
      if (!frameSize || !c.natW || !c.natH || !img.complete) {
        resolve(photo);
        return;
      }
      const totalScale = c.baseScale * c.zoom;
      const srcSide = frameSize / totalScale;
      const srcCenterX = c.natW / 2 - c.offsetX / totalScale;
      const srcCenterY = c.natH / 2 - c.offsetY / totalScale;
      const sx = Math.max(0, Math.min(c.natW - srcSide, srcCenterX - srcSide / 2));
      const sy = Math.max(0, Math.min(c.natH - srcSide, srcCenterY - srcSide / 2));

      const canvas = document.createElement("canvas");
      canvas.width = outSize;
      canvas.height = outSize;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, sx, sy, srcSide, srcSide, 0, 0, outSize, outSize);
      canvas.toBlob(
        (blob) => {
          resolve(blob ? new File([blob], photo.name, { type: "image/jpeg" }) : photo);
        },
        "image/jpeg",
        0.93
      );
    });
  }

  function handleSelectedFile(file) {
    setAnalyzerError("");
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setAnalyzerError("Please choose a valid image file (JPG, PNG, WEBP, or BMP).");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setAnalyzerError("Image exceeds 10 MB limit. Please choose a smaller photo.");
      return;
    }

    const selection = ++state.photoSelection;
    state.selectedFile = null;
    $("analyzeBtn").disabled = true;
    $("dropzonePreview").classList.add("hidden");
    $("dropzoneEmpty").classList.remove("hidden");

    const reader = new FileReader();
    const reportPhotoError = () => {
      if (selection === state.photoSelection) {
        setAnalyzerError("Could not read this photo. Please choose another image.");
      }
    };
    reader.onerror = reportPhotoError;
    reader.onload = (e) => {
      if (selection !== state.photoSelection) return;
      const previewImg = $("uploadPreviewImg");
      previewImg.onerror = reportPhotoError;
      previewImg.onload = () => {
        if (selection !== state.photoSelection) return;
        state.crop.natW = previewImg.naturalWidth;
        state.crop.natH = previewImg.naturalHeight;
        state.selectedFile = file;
        $("uploadFileName").textContent = file.name;
        $("dropzoneEmpty").classList.add("hidden");
        $("dropzonePreview").classList.remove("hidden");
        $("cropEnabled").checked = false;
        updateCropMode();
        $("analyzeBtn").disabled = state.isAnalyzing;
      };
      previewImg.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  function bindCameraCapture() {
    const input = $("cameraInput");
    const dialog = $("cameraDialog");
    const preview = $("cameraPreview");
    const capture = $("capturePhotoBtn");
    const status = $("cameraStatus");
    let requestId = 0;

    function stopCamera() {
      requestId++;
      preview.srcObject?.getTracks().forEach((track) => track.stop());
      preview.srcObject = null;
      capture.disabled = true;
    }

    $("takePhotoBtn").addEventListener("click", async () => {
      setAnalyzerError("");
      if (window.matchMedia("(pointer: coarse)").matches || !dialog.showModal) {
        input.click();
        return;
      }
      if (!navigator.mediaDevices?.getUserMedia) {
        setAnalyzerError("Open BiteLens on HTTPS or localhost to use your webcam.");
        return;
      }

      const currentRequest = ++requestId;
      status.textContent = "Starting camera…";
      capture.disabled = true;
      dialog.showModal();
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } },
        });
        if (!dialog.open || currentRequest !== requestId) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        preview.srcObject = stream;
        await preview.play();
        if (dialog.open && currentRequest === requestId) {
          status.textContent = "Center the skin area in the preview.";
          capture.disabled = false;
        }
      } catch (error) {
        if (!dialog.open || currentRequest !== requestId) return;
        stopCamera();
        dialog.close();
        setAnalyzerError(error.name === "NotAllowedError"
          ? "Allow camera access in your browser, or browse for a photo."
          : "Could not open the camera. Check that it is connected and available.");
      }
    });

    input.addEventListener("change", () => {
      const photo = input.files?.[0];
      input.value = "";
      if (photo) handleSelectedFile(photo);
    });
    $("cancelCameraBtn").addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => {
      if (!dialog.open) stopCamera();
    });
    window.addEventListener("pagehide", () => {
      stopCamera();
      if (dialog.open) dialog.close();
    });

    capture.addEventListener("click", () => {
      if (!preview.videoWidth || !preview.videoHeight) return;
      const currentRequest = requestId;
      const scale = Math.min(1, 1600 / Math.max(preview.videoWidth, preview.videoHeight));
      const frame = document.createElement("canvas");
      frame.width = Math.max(1, Math.round(preview.videoWidth * scale));
      frame.height = Math.max(1, Math.round(preview.videoHeight * scale));
      frame.getContext("2d").drawImage(preview, 0, 0, frame.width, frame.height);
      capture.disabled = true;
      frame.toBlob((photo) => {
        if (!dialog.open || currentRequest !== requestId) return;
        stopCamera();
        dialog.close();
        if (photo) {
          handleSelectedFile(new File([photo], "camera-photo.jpg", { type: photo.type }));
        } else {
          setAnalyzerError("Could not save the camera photo. Please try again.");
        }
      }, "image/jpeg", 0.9);
    });
  }

  function clearSelectedFile() {
    state.photoSelection++;
    state.selectedFile = null;
    $("fileInput").value = "";
    $("dropzonePreview").classList.add("hidden");
    $("dropzoneEmpty").classList.remove("hidden");
    $("analyzeBtn").disabled = true;
    setAnalyzerError("");
  }

  async function predictUploadedFile() {
    const photo = state.selectedFile;
    if (!photo || state.isAnalyzing) return;
    setAnalyzerError("");
    setLoadingState(true);

    try {
      const ctx = getSelectedContext();
      const croppedFile = await exportCroppedBlob(photo);
      let data;
      if (state.pythonOnline) {
        const formData = new FormData();
        formData.append("file", croppedFile);
        if (ctx) formData.append("context", JSON.stringify(ctx));
        const res = await fetch(apiUrl("predict"), { method: "POST", body: formData });
        data = await res.json();
        if (!res.ok) throw new Error(data.error || "Classification request failed.");
      } else {
        const reader = new FileReader();
        const dataUrl = await new Promise((r) => {
          reader.onload = (ev) => r(ev.target.result);
          reader.readAsDataURL(croppedFile);
        });
        data = await runBrowserVisionAnalysis(dataUrl, photo.name);
      }
      renderPredictionResult(data);
      await loadHistory();
      showToast(predictionDisplay(data).title);
    } catch (err) {
      setAnalyzerError(err.message);
      if (!state.lastResult) $("resultEmpty").classList.remove("hidden");
      else $("resultContent").classList.remove("hidden");
    } finally {
      setLoadingState(false);
    }
  }

  function updateSplitPosition(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct)));
    $("compareOverlayClip").style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    $("compareDivider").style.left = `${clamped}%`;
  }

  function updateVisualMode(mode) {
    if (!state.lastResult || !state.lastResult.visuals) return;
    state.activeVisualMode = mode;
    const vis = state.lastResult.visuals;
    const stage = $("compareStage");

    $("compareBaseImg").src = vis.original;
    if (mode === "original") {
      stage.classList.add("single-view");
    } else if (mode === "compare_heatmap") {
      stage.classList.remove("single-view");
      $("compareOverlayImg").src = vis.heatmap;
      $("compareLeftLabel").textContent = "ERYTHEMA MAP";
      $("compareRightLabel").textContent = "ORIGINAL";
      updateSplitPosition($("compareRange").value);
    } else {
      stage.classList.remove("single-view");
      $("compareOverlayImg").src = vis.geometry;
      $("compareLeftLabel").textContent = "GEOMETRY";
      $("compareRightLabel").textContent = "ORIGINAL";
      updateSplitPosition($("compareRange").value);
    }

    $("resVisualCaption").textContent = VISUAL_CAPTIONS[mode] || "";
    document.querySelectorAll(".visual-viewer .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === mode);
    });
  }

  function predictionDisplay(data) {
    const rejected = data.is_human_skin === false ||
      /^not human skin/i.test(data.confidence_level || "");
    const score = Number(data.confidence);
    const [top, runnerUp] = data.probabilities || [];
    const uncertain = !rejected && (score < 58 || (runnerUp && score - Number(runnerUp.probability) <= 22));
    if (rejected) return { rejected, uncertain, title: "Photo could not be classified", score: "—" };
    return {
      rejected,
      uncertain,
      title: uncertain ? "Uncertain match" : data.predicted_name,
      score: `${score.toFixed(1)}%`,
      matches: [top, runnerUp].filter(Boolean)
        .map((match) => `${match.name} (${Number(match.probability).toFixed(1)}%)`).join(" · "),
    };
  }

  function renderPredictionResult(data) {
    state.lastResult = data;

    $("resultEmpty").classList.add("hidden");
    $("resultLoading").classList.add("hidden");
    $("resultContent").classList.remove("hidden");

    const info = data.educational_info || CLASS_MAP[data.predicted_class] || {};
    const display = predictionDisplay(data);
    const showCategory = !display.rejected && !display.uncertain;
    const pill = $("resCategoryPill");
    pill.classList.toggle("hidden", !showCategory);
    pill.textContent = info.pattern_type || data.predicted_name;
    pill.style.backgroundColor = info.accent_bg || "#FDF0EB";
    pill.style.color = info.badge_color || "#D95D39";

    const baseTag = data.model_tag || data.engine || (state.pythonOnline ? "Python ML Ensemble" : "Browser Vision Engine");
    $("resEngineTag").textContent = data.context_applied ? `${baseTag} • Context Refined` : baseTag;
    $("resPredictedName").textContent = display.title;
    $("resSourceLabel").textContent = [data.source_label, display.uncertain ? display.matches : ""].filter(Boolean).join(" · ");
    $("resConfidence").textContent = display.score;
    $("resConfidenceLevel").textContent = display.uncertain ? "Top model score" : data.confidence_level || "";
    $("resultConfidenceBox").classList.toggle("hidden", display.rejected);
    $("resultDonut").classList.toggle("hidden", display.rejected);
    $("resultProbabilities").classList.toggle("hidden", display.rejected);
    $("resultEducation").classList.toggle("hidden", !showCategory);

    // Human-Skin Gatekeeper notice banner when non-skin object/scene is uploaded
    const gateBanner = $("skinGateBanner");
    if (gateBanner) {
      if (display.rejected) {
        const sg = data.skin_gate || {};
        $("skinGateTitle").textContent = "Please retake the photo";
        $("skinGateReason").textContent =
          sg.reason ? `${sg.reason} Try a well-lit close-up of the skin area.` : "Try a well-lit close-up of the skin area.";
        gateBanner.classList.remove("hidden");
      } else {
        gateBanner.classList.add("hidden");
      }
    }

    // Pattern telemetry tiles + micro progress bars
    const pm = data.pattern_metrics || {};
    const peaks = pm.detected_peaks ?? 0;
    const eryth = pm.erythema_intensity_pct ?? 0;
    const lin = pm.linearity_score_pct ?? 0;
    const ring = pm.annular_ring_score_pct ?? 0;
    const punc = pm.dark_punctum_score_pct ?? 0;
    const pale = pm.pale_center_score_pct ?? 0;

    $("metPeaks").textContent = peaks;
    $("barPeaks").style.width = `${Math.min(100, peaks * 12)}%`;
    $("metErythema").textContent = `${eryth}%`;
    $("barErythema").style.width = `${Math.min(100, eryth)}%`;
    $("metLinearity").textContent = `${lin}%`;
    $("barLinearity").style.width = `${Math.min(100, lin)}%`;
    $("metRing").textContent = `${ring}%`;
    $("barRing").style.width = `${Math.min(100, ring)}%`;
    $("metPunctum").textContent = `${punc}%`;
    $("barPunctum").style.width = `${Math.min(100, punc)}%`;
    $("metPale").textContent = `${pale}%`;
    $("barPale").style.width = `${Math.min(100, pale)}%`;

    // Initialize interactive split comparison slider
    $("compareRange").value = 68;
    updateVisualMode("compare_geometry");

    // Ranked Probability Bars
    const probs = data.probabilities || [];
    $("resProbBars").innerHTML = probs
      .map((p, idx) => {
        const barColor = idx === 0 ? p.badge_color || "#0F766E" : "#9DB2AC";
        const visNote =
          typeof p.visual_probability === "number"
            ? `<span class="prob-visual-sub mono">(img ${Number(p.visual_probability).toFixed(0)}%)</span>`
            : "";
        return `
          <div class="prob-row">
            <span class="prob-name">${escapeHtml(p.name)}${visNote}</span>
            <div class="prob-track">
              <div class="prob-fill" style="width:${Math.max(p.probability, 0.8)}%; background:${barColor}"></div>
            </div>
            <span class="prob-val mono">${Number(p.probability).toFixed(1)}%</span>
          </div>`;
      })
      .join("");

    renderProbabilityDonut(probs);

    // Structured educational reference
    $("eduTitle").textContent = `${info.name || data.predicted_name} — Educational Overview`;
    $("eduPatternType").textContent = info.pattern_type || "";
    $("eduOverview").textContent = info.educational_overview || "";
    $("eduVisualSig").textContent = info.visual_signature || "";
    $("eduSpatial").textContent = info.spatial_arrangement || "";
    $("eduLocations").textContent = info.common_locations || "";
    $("eduTimeline").textContent = info.typical_timeline || "";
    $("eduSeekCare").textContent = info.seek_care_signs || "";
    $("eduDisclaimer").textContent = data.disclaimer || MEDICAL_DISCLAIMER;

    const tips = info.general_awareness_tips || [];
    $("eduTipsList").innerHTML = tips.map((t) => `<li>${escapeHtml(t)}</li>`).join("");
  }

  function renderProbabilityDonut(probs) {
    const svg = $("probDonutSvg");
    const legend = $("probDonutLegend");
    const palette = ["#0F766E", "#E0633C", "#C28B2C", "#5E746C", "#9CAFA8", "#CBD5D1"];
    const r = 42;
    const circumference = 2 * Math.PI * r;
    let offset = 0;

    const segments = probs
      .map((p, i) => {
        const frac = Math.max(0, Number(p.probability) / 100);
        const dash = frac * circumference;
        const color = i === 0 ? p.badge_color || palette[0] : palette[i % palette.length];
        const seg = `<circle cx="60" cy="60" r="${r}" fill="none" stroke="${color}" stroke-width="14"
            stroke-dasharray="${dash.toFixed(2)} ${circumference.toFixed(2)}"
            stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 60 60)" />`;
        offset += dash;
        return seg;
      })
      .join("");

    const topPct = probs[0] ? `${Math.round(probs[0].probability)}%` : "--";
    svg.innerHTML = `
      <circle cx="60" cy="60" r="${r}" fill="none" stroke="#E8EBE7" stroke-width="14" />
      ${segments}
      <text x="60" y="64" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="16" font-weight="600" fill="#0E221C">${topPct}</text>
    `;

    legend.innerHTML = probs
      .slice(0, 4)
      .map((p, i) => {
        const color = i === 0 ? p.badge_color || palette[0] : palette[i % palette.length];
        return `
          <div class="legend-item">
            <span class="legend-left">
              <span class="legend-swatch" style="background:${color}"></span>
              <span>${escapeHtml(p.short_name)}</span>
            </span>
            <span class="mono">${Number(p.probability).toFixed(1)}%</span>
          </div>`;
      })
      .join("");
  }

  /* ==========================================================================
     7. Dataset Balance, Fitzpatrick Skin Tone Chart & Model Diagnostics
     ========================================================================== */
  function renderDatasetAndMetrics(ds = {}, ml = {}) {
    $("dsTotal").textContent = ds.total_images ?? 720;
    if (Array.isArray(ds.image_size)) {
      $("dsResolution").textContent = `${ds.image_size[0]} × ${ds.image_size[1]} RGB JPEG`;
    }
    const splits = ds.splits || {};
    $("dsSplits").textContent = `${splits.train ?? 504} / ${splits.val ?? 108} / ${splits.test ?? 108}`;
    $("rawCustomCount").textContent = ds.raw_custom_total ?? 0;

    if (ml.test_metrics) {
      $("mlTestAcc").textContent = `${(ml.test_metrics.accuracy * 100).toFixed(1)}%`;
      $("mlMacroF1").textContent = `${(ml.test_metrics.macro_f1 * 100).toFixed(1)}%`;
    }
    if (ml.validation_metrics && typeof ml.validation_metrics.accuracy === "number") {
      $("mlValAcc").textContent = `Validation Accuracy: ${(ml.validation_metrics.accuracy * 100).toFixed(1)}%`;
    }
    if (ml.training_seconds) {
      $("mlTrainedTime").textContent = `${ml.feature_count || 116} features • trained in ${ml.training_seconds}s`;
    }

    const tbody = $("datasetTableBody");
    const perClass = ds.per_class || {};
    tbody.innerHTML = Object.keys(perClass)
      .map((cls) => {
        const row = perClass[cls];
        return `
          <tr>
            <td><code>${escapeHtml(cls)}</code></td>
            <td class="mono">${row.train ?? 0}</td>
            <td class="mono">${row.val ?? 0}</td>
            <td class="mono">${row.test ?? 0}</td>
            <td class="mono"><strong>${row.total ?? 0}</strong></td>
          </tr>`;
      })
      .join("");

    // Render Kaggle Source Diversity OR Fitzpatrick distribution tiles
    const toneDist = ds.skin_tone_distribution || {};
    const sourceDist = ds.source_distribution || {};
    const toneWrap = $("toneBars");
    const distLabel = $("toneDistWrap")?.querySelector(".micro-label");
    if (toneWrap && Object.keys(sourceDist).length) {
      if (distLabel) distLabel.textContent = "Kaggle Real-Photo Sources & Diversity (moonfallidk/bug-bite-images)";
      const cards = [
        { title: "Kaggle Train+Val", count: sourceDist.kaggle_training ?? 0, color: "#0F766E" },
        { title: "Standard Test", count: sourceDist.kaggle_testing ?? 0, color: "#E0633C" },
        { title: "Skin of Color Test", count: sourceDist.kaggle_skin_of_color_testing ?? 0, color: "#8A5C40" },
        { title: "Dupes Removed", count: ds.duplicates_removed ?? 0, color: "#435952" },
      ];
      toneWrap.innerHTML = cards
        .map(
          (c) => `
            <div class="tone-item">
              <div class="tone-swatch" style="background:${c.color}"></div>
              <strong class="mono">${c.count}</strong>
              <small>${escapeHtml(c.title)}</small>
            </div>`
        )
        .join("");
    } else if (toneWrap && Object.keys(toneDist).length) {
      if (distLabel) distLabel.textContent = "Skin-Tone Representation (Fitzpatrick I–VI)";
      toneWrap.innerHTML = Object.entries(TONE_SWATCHES)
        .map(([key, meta]) => {
          const count = toneDist[key] ?? 0;
          return `
            <div class="tone-item">
              <div class="tone-swatch" style="background:${meta.hex}"></div>
              <strong class="mono">${count}</strong>
              <small>Type ${meta.label}</small>
            </div>`;
        })
        .join("");
    }

    // Update model evaluation chart
    if (ml.charts) {
      const activeBtn = document.querySelector(".chart-panel .seg-btn.active");
      const key = activeBtn ? activeBtn.dataset.chart : "confusion_matrix";
      if (ml.charts[key]) $("modelChartImg").src = resolveApiAsset(ml.charts[key]);
    }
  }

  async function triggerRetrain() {
    if (!state.pythonOnline) {
      showToast("Start app.py (or double-click start_app.bat) to retrain the Python ML model.");
      const banner = $("trainStatusBanner");
      banner.textContent =
        "Live one-click retraining requires the local Python Flask server. Double-click start_app.bat or run `.\\.venv\\Scripts\\python.exe app.py`, then refresh.";
      banner.classList.remove("hidden");
      return;
    }

    const btn = $("retrainBtn");
    const txt = $("retrainBtnText");
    const banner = $("trainStatusBanner");

    btn.disabled = true;
    txt.textContent = "Training Ensemble Model...";
    banner.textContent =
      "Extracting 116 visual pattern features across dataset/train, val, and test splits and fitting the calibrated soft-voting ensemble...";
    banner.classList.remove("hidden");

    try {
      const res = await fetch(apiUrl("train"), { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Retraining failed.");
      const acc = (data.summary.accuracy * 100).toFixed(1);
      const f1 = (data.summary.macro_f1 * 100).toFixed(1);
      banner.textContent = `Model retrained successfully! Held-Out Test Accuracy: ${acc}% | Macro F1: ${f1}%. Evaluation charts updated.`;
      showToast(`Retrained successfully (${acc}% test accuracy)`);
      await loadOverview();
    } catch (err) {
      banner.textContent = `Retraining error: ${err.message}`;
    } finally {
      btn.disabled = false;
      txt.textContent = "Retrain Model on Current Dataset";
    }
  }

  /* ==========================================================================
     8. Pattern Reference Atlas
     ========================================================================== */
  function renderPatternGuide(classes = CLASS_CATALOG) {
    const grid = $("guideGrid");
    grid.innerHTML = classes
      .map((c) => {
        const sample = state.heroPreviewSamples[c.id];
        const imgUrl = sample ? sample.image_url : `dataset/test/${c.id}/${c.id}_test_0103.jpg`;
        return `
          <article class="guide-card reveal visible">
            <div class="guide-card-top">
              <img class="guide-thumb" src="${escapeHtml(imgUrl)}" alt="${escapeHtml(c.name)} specimen" loading="lazy" />
              <div>
                <span class="guide-pattern-tag" style="color:${escapeHtml(c.badge_color)}">${escapeHtml(c.pattern_type)}</span>
                <h3>${escapeHtml(c.name)}</h3>
              </div>
            </div>
            <div class="guide-card-body">
              <p>${escapeHtml(c.visual_signature)}</p>
              <div class="guide-meta-line">
                <strong>Common areas:</strong> ${escapeHtml(c.common_locations)}
              </div>
            </div>
          </article>`;
      })
      .join("");

  }

  /* ==========================================================================
     9. Prediction History (SQLite via Flask OR LocalStorage in Standalone Mode)
     ========================================================================== */
  async function loadHistory() {
    const category = $("historyCategoryFilter").value;
    const search = $("historySearch").value.trim().toLowerCase();

    let items = [];
    let total = 0;

    if (state.pythonOnline) {
      try {
        const query = {};
        if (category && category !== "all") query.category = category;
        if (search) query.search = search;
        const res = await fetch(apiUrl("history", query));
        if (res.ok) {
          const data = await res.json();
          items = data.items || [];
          total = data.total ?? items.length;
        }
      } catch (err) {
        console.error(err);
      }
    } else {
      const all = readLocalHistory();
      total = all.length;
      items = all.filter((item) => {
        if (category !== "all" && item.predicted_class !== category) return false;
        if (
          search &&
          !`${item.source_label} ${item.predicted_name}`.toLowerCase().includes(search)
        ) {
          return false;
        }
        return true;
      });
    }

    $("navHistoryCount").textContent = total;
    if (!items.length) {
      $("historyEmpty").classList.remove("hidden");
      $("historyTableWrap").classList.add("hidden");
      return;
    }

    $("historyEmpty").classList.add("hidden");
    $("historyTableWrap").classList.remove("hidden");

    $("historyTableBody").innerHTML = items
      .map((item) => {
        const pm = item.pattern_metrics || {};
        const thumb = resolveApiAsset(item.thumbnail_url);
        const display = predictionDisplay(item);
        return `
          <tr>
            <td><img class="history-thumb" src="${escapeHtml(thumb)}" alt="Analyzed photo" loading="lazy" /></td>
            <td>
              <span class="history-cat-pill">
                <span class="history-dot" style="background:${escapeHtml(item.badge_color)}"></span>
                ${escapeHtml(display.title)}
              </span>
            </td>
            <td class="mono"><strong>${display.score}</strong></td>
            <td class="mono" style="font-size:0.78rem; color:#435952;">
              Spots: ${pm.detected_peaks ?? 0} &bull; Erythema: ${pm.erythema_intensity_pct ?? 0}% &bull; Lin: ${pm.linearity_score_pct ?? 0}%
            </td>
            <td>
              <div style="font-weight:600; font-size:0.84rem;">${escapeHtml(item.source_label)}</div>
              <div class="mono" style="font-size:0.74rem; color:#6C8079;">${escapeHtml(formatDate(item.created_at))}</div>
            </td>
            <td class="text-right">
              <div class="row-actions">
                <button type="button" class="btn btn-secondary btn-xs history-inspect-btn" data-id="${item.id}">Inspect</button>
                <button type="button" class="btn btn-ghost btn-xs danger-text history-delete-btn" data-id="${item.id}">Delete</button>
              </div>
            </td>
          </tr>`;
      })
      .join("");

    document.querySelectorAll(".history-inspect-btn").forEach((btn) => {
      btn.addEventListener("click", () => inspectHistoryItem(btn.dataset.id));
    });
    document.querySelectorAll(".history-delete-btn").forEach((btn) => {
      btn.addEventListener("click", () => deleteHistoryItem(btn.dataset.id));
    });
  }

  async function inspectHistoryItem(id) {
    let item = null;
    if (state.pythonOnline) {
      const res = await fetch(apiUrl("detail", { id }));
      if (res.ok) item = await res.json();
    } else {
      item = readLocalHistory().find((r) => String(r.id) === String(id));
    }
    if (!item) return;

    const info = item.educational_info || CLASS_MAP[item.predicted_class] || {};
    const display = predictionDisplay(item);
    const showCategory = !display.rejected && !display.uncertain;
    const probs = display.rejected ? [] : item.probabilities || [];
    const thumb = resolveApiAsset(item.thumbnail_url);

    $("modalTitle").textContent = showCategory ? `${display.title} (${display.score})` : display.title;
    $("modalBody").innerHTML = `
      <div class="modal-top">
        <img src="${escapeHtml(thumb)}" alt="Analyzed photo" />
        <div>
          <span class="category-pill" style="background:${escapeHtml(info.accent_bg || "#FDF0EB")}; color:${escapeHtml(item.badge_color)}">
            ${escapeHtml(showCategory ? info.pattern_type || display.title : display.title)}
          </span>
          <p class="mono" style="font-size:0.77rem; color:#6C8079; margin:0.35rem 0;">
            ${escapeHtml(item.source_label)} &bull; ${escapeHtml(formatDate(item.created_at))}
          </p>
          <p style="margin:0.4rem 0 0; font-size:0.88rem; color:#435952;">${escapeHtml(showCategory ? info.educational_overview || "" : display.matches || "")}</p>
        </div>
      </div>
      <div class="prob-bars" style="margin-bottom:1.1rem;">
        ${probs
          .map(
            (p, i) => `
            <div class="prob-row">
              <span class="prob-name">${escapeHtml(p.name)}</span>
              <div class="prob-track"><div class="prob-fill" style="width:${Math.max(p.probability, 0.8)}%; background:${i === 0 ? p.badge_color : "#9DB2AC"}"></div></div>
              <span class="prob-val mono">${Number(p.probability).toFixed(1)}%</span>
            </div>`
          )
          .join("")}
      </div>
      <div class="care-callout">
        <strong>Educational Reminder:</strong> ${escapeHtml(info.seek_care_signs || "")}
      </div>
    `;
    $("historyModal").classList.remove("hidden");
  }

  async function deleteHistoryItem(id) {
    if (state.pythonOnline) {
      const method = state.backendMode === "php" ? "POST" : "DELETE";
      await fetch(apiUrl("delete", { id }), { method });
    } else {
      const remaining = readLocalHistory().filter((r) => String(r.id) !== String(id));
      writeLocalHistory(remaining);
    }
    await loadHistory();
    showToast("Record deleted from history.");
  }

  async function clearAllHistory() {
    if (state.pythonOnline) {
      const method = state.backendMode === "php" ? "POST" : "DELETE";
      await fetch(apiUrl("clear"), { method });
    } else {
      writeLocalHistory([]);
    }
    await loadHistory();
    showToast("Prediction history cleared.");
  }

  function exportHistoryCsv() {
    if (state.pythonOnline) {
      window.location.href = apiUrl("export");
      showToast("Downloading SQLite prediction log (CSV)...");
      return;
    }

    const items = readLocalHistory();
    if (!items.length) {
      showToast("No predictions to export yet.");
      return;
    }
    const header = ["ID", "Timestamp", "Source", "Predicted Category", "Confidence (%)", "Spots", "Erythema (%)", "Linearity (%)"];
    const rows = items.map((r) => [
      r.id,
      r.created_at,
      `"${String(r.source_label).replace(/"/g, '""')}"`,
      `"${r.predicted_name}"`,
      r.confidence,
      r.pattern_metrics?.detected_peaks ?? 0,
      r.pattern_metrics?.erythema_intensity_pct ?? 0,
      r.pattern_metrics?.linearity_score_pct ?? 0,
    ]);
    const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "bitelens_prediction_history.csv";
    link.click();
    URL.revokeObjectURL(link.href);
    showToast("Exported prediction history to CSV.");
  }

  /* ==========================================================================
     10. Scroll Polish, Header Transition & Event Wiring
     ========================================================================== */
  function initScrollEffects() {
    const header = $("siteHeader");
    const onScroll = () => {
      header.classList.toggle("scrolled", window.scrollY > 56);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // Reveal animations
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));

    // Active section nav spy
    const sections = ["overview", "analyzer", "dataset", "guide", "history"]
      .map((id) => $(id))
      .filter(Boolean);
    const navLinks = document.querySelectorAll(".main-nav a[data-nav]");

    const spy = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            navLinks.forEach((a) => a.classList.toggle("active", a.dataset.nav === id));
          }
        });
      },
      { rootMargin: "-35% 0px -55% 0px" }
    );
    sections.forEach((s) => spy.observe(s));
  }

  function bindEvents() {
    // Mobile nav toggle
    const mobileBtn = $("mobileMenuBtn");
    const mobileNav = $("mobileNav");
    mobileBtn.addEventListener("click", () => {
      const isHidden = mobileNav.classList.toggle("hidden");
      mobileBtn.setAttribute("aria-expanded", String(!isHidden));
    });
    mobileNav.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => {
        mobileNav.classList.add("hidden");
        mobileBtn.setAttribute("aria-expanded", "false");
      });
    });

    // Engine pill click info
    $("engineStatusPill").addEventListener("click", () => {
      if (state.backendMode === "php") {
        showToast("Running via XAMPP PHP (`api.php`) bridged directly to the trained Python scikit-learn ML Ensemble.");
      } else if (state.backendMode === "flask") {
        showToast("Connected to the trained BiteLens model through Python Flask.");
      } else {
        showToast("Running Browser Vision Mode. Open via XAMPP Apache (`index.php`) or run start_app.bat for full Python ML.");
      }
    });

    // Hero tabs & live CTA
    document.querySelectorAll("#heroShowcaseTabs .gsc-tab").forEach((btn) => {
      btn.addEventListener("click", () => renderHeroShowcase(btn.dataset.heroClass));
    });

    // Dropzone, file upload & interactive bite cropper
    const dropzone = $("dropzone");
    const fileInput = $("fileInput");
    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("#dropzonePreview")) return;
      fileInput.click();
    });

    const cropFrame = $("cropFrame");
    $("cropEnabled").addEventListener("change", updateCropMode);
    new ResizeObserver(updateCropTransform).observe(cropFrame);
    if (cropFrame) {
      cropFrame.addEventListener("pointerdown", (e) => {
        if (!$("cropEnabled").checked) return;
        state.crop.dragging = true;
        state.crop.startX = e.clientX - state.crop.offsetX;
        state.crop.startY = e.clientY - state.crop.offsetY;
        cropFrame.setPointerCapture(e.pointerId);
      });
      cropFrame.addEventListener("pointermove", (e) => {
        if (!state.crop.dragging) return;
        state.crop.offsetX = e.clientX - state.crop.startX;
        state.crop.offsetY = e.clientY - state.crop.startY;
        updateCropTransform();
      });
      cropFrame.addEventListener("pointerup", () => {
        state.crop.dragging = false;
      });
      cropFrame.addEventListener("pointercancel", () => {
        state.crop.dragging = false;
      });
    }

    $("cropZoom")?.addEventListener("input", (e) => {
      state.crop.zoom = Number(e.target.value);
      updateCropTransform();
    });
    $("resetCropBtn")?.addEventListener("click", (e) => {
      e.stopPropagation();
      resetCropState();
    });
    $("clearContextBtn")?.addEventListener("click", () => {
      if ($("ctxLocation")) $("ctxLocation").value = "";
      if ($("ctxSensation")) $("ctxSensation").value = "";
      if ($("ctxExposure")) $("ctxExposure").value = "";
      showToast("Context filters reset to Photo-Only mode.");
    });
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleSelectedFile(file);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files?.[0]) handleSelectedFile(fileInput.files[0]);
    });
    bindCameraCapture();
    $("clearFileBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      clearSelectedFile();
    });
    $("analyzeBtn").addEventListener("click", predictUploadedFile);

    // Sample variant cycler
    $("shuffleSamplesBtn").addEventListener("click", () => {
      state.currentVariant = (state.currentVariant % 3) + 1;
      renderQuickSamples();
    });

    // Split comparison range slider & view mode tabs
    $("compareRange").addEventListener("input", (e) => updateSplitPosition(e.target.value));
    document.querySelectorAll(".visual-viewer .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => updateVisualMode(btn.dataset.view));
    });

    // Model evaluation charts tabs
    document.querySelectorAll(".chart-panel .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".chart-panel .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const charts = state.overview?.model?.charts || {};
        const key = btn.dataset.chart;
        $("modelChartImg").src = resolveApiAsset(charts[key] || `models/${key}.png`);
      });
    });

    // Copy CLI buttons
    document.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = $(btn.dataset.copy);
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent);
          const orig = btn.textContent;
          btn.textContent = "Copied!";
          showToast("CLI command copied to clipboard.");
          setTimeout(() => (btn.textContent = orig), 1400);
        } catch {
          showToast("Copy unavailable in this browser context.");
        }
      });
    });

    // Retrain button
    $("retrainBtn").addEventListener("click", triggerRetrain);

    // History filters, CSV export & modal
    $("historyCategoryFilter").addEventListener("change", loadHistory);
    let timer = null;
    $("historySearch").addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(loadHistory, 200);
    });
    $("exportCsvBtn").addEventListener("click", exportHistoryCsv);
    $("clearHistoryBtn").addEventListener("click", clearAllHistory);

    $("closeModalBtn").addEventListener("click", () => $("historyModal").classList.add("hidden"));
    $("historyModal").addEventListener("click", (e) => {
      if (e.target.id === "historyModal") $("historyModal").classList.add("hidden");
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") $("historyModal").classList.add("hidden");
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    initScrollEffects();
    bindEvents();
    await loadOverview();
    await loadHistory();
  });
})();
