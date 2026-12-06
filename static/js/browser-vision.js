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

export function estimatePattern(img) {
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

  // YCbCr and RGB screening for skin-like colors.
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

  if (!isBrowserSkin) return { is_human_skin: false };

  // shortcut: rule-based demo scores are uncalibrated, use the trained API when available.
  const scores = {
    healthy_skin: maxE < 0.075 ? 4.4 : -2.6,
    tick_bite: ringDip > 0.01 && outerCov >= 0.55 ? 3.8 + ringDip * 35 : -1.5,
    bed_bug_bite:
      peaks.length >= 3 && peaks.length <= 6 && linearity >= 0.84 && maxPale < 0.14
        ? 3.4 + (linearity - 0.8) * 14
        : -1.2,
    ant_bite: peaks.length >= 3 && maxPale >= 0.14 ? 3.6 + maxPale * 10 : -1.4,
    flea_bite:
      peaks.length >= 3 && maxDark >= 0.14 && linearity < 0.86 && ringDip <= 0.012
        ? 3.5 + maxDark * 9
        : -1.1,
    chigger_bite: peaks.length >= 6 && maxDark < 0.14 && maxPale < 0.14 ? 3.2 : -1.3,
    spider_bite: maxE >= 0.10 && peaks.length <= 2 && maxDark >= 0.12 ? 3.2 : -1.3,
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

  const probabilities = Object.entries(exps).map(([classId, value]) => ({
    class_id: classId,
    probability: value / expSum * 100,
  })).sort((a, b) => b.probability - a.probability);
  const best = probabilities[0];
  return {
    is_human_skin: true,
    predicted_class: best.class_id,
    confidence: best.probability,
    probabilities,
  };
}
