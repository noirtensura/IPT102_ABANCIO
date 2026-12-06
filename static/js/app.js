import { estimatePattern } from "./browser-vision.js";

const byId = (id) => document.getElementById(id);
const photoPreview = byId("photoPreview");
const viewfinder = byId("viewfinder");
const cameraButton = byId("cameraButton");
const uploadButton = byId("uploadButton");
const cameraDialog = byId("cameraDialog");
const cameraPreview = byId("cameraPreview");
const cameraStatus = byId("cameraStatus");
const cameraBox = byId("cameraBox");
const cameraConfidence = byId("cameraConfidence");
const captureButton = byId("captureButton");
const photoHint = byId("scanStatus").textContent;
const patternNames = {
  mosquito_bite: "Mosquito bite",
  flea_bite: "Flea bite",
  bed_bug_bite: "Bed bug bite",
  tick_bite: "Tick bite",
  ant_bite: "Ant bite",
  chigger_bite: "Chigger bite",
  spider_bite: "Spider bite",
  healthy_skin: "No clear bite pattern",
};

let previewUrl;
let busy = false;
let cameraRequest = 0;
let cameraAnalysis;

function setStatus(message, isError = false) {
  const status = byId("scanStatus");
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function resetScan() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  photoPreview.removeAttribute("src");
  photoPreview.hidden = true;
  byId("viewfinderEmpty").hidden = false;
  byId("resultContent").hidden = true;
  byId("resultEmpty").hidden = false;
  byId("resultCard").dataset.state = "";
  byId("careCard").hidden = true;
  byId("resetButton").hidden = true;
  document.body.dataset.view = "scan";
  setStatus(photoHint);
}

function setBusy(value) {
  busy = value;
  cameraButton.disabled = value;
  uploadButton.disabled = value;
  byId("scanning").hidden = !value;
  byId("resultCard").setAttribute("aria-busy", String(value));
}

async function findModel() {
  const routes = [
    ["api.php?action=health", "api.php?action=predict"],
    ["api/health", "api/predict"],
  ];
  const probes = await Promise.all(routes.map(async ([health, predict]) => {
    try {
      const response = await fetch(health, { cache: "no-store", signal: AbortSignal.timeout(2500) });
      if (response.ok && (await response.json()).model_ready === true) return predict;
    } catch {
      // Try the other entry point or the browser estimator.
    }
    return null;
  }));
  return probes.find(Boolean);
}

async function predict(photo) {
  const endpoint = await findModel();
  if (endpoint) {
    const form = new FormData();
    form.append("file", photo);
    const response = await fetch(endpoint, { method: "POST", body: form, signal: AbortSignal.timeout(45000) });
    if (response.ok) return { data: await response.json(), demo: false };
    if (response.status === 400 || response.status === 413) {
      throw new Error("The scanner could not read this photo. Try a smaller JPG or PNG.");
    }
    if (response.status !== 503) throw new Error("The scanner is unavailable. Please try again.");
  }
  return { data: estimatePattern(photoPreview), demo: true };
}

function showResult(data, demo) {
  const rejected = data.is_human_skin === false;
  const confidence = data.confidence;
  const pattern = patternNames[data.predicted_class] || data.predicted_name;
  if (!rejected && (!pattern || !Number.isFinite(confidence) || confidence < 0 || confidence > 100)) {
    throw new Error("The scanner returned an incomplete result. Please try again.");
  }

  const runnerUp = data.probabilities?.[1]?.probability;
  const uncertain = !rejected && (confidence < 58 || (Number.isFinite(runnerUp) && confidence - runnerUp <= 22));
  const healthy = data.predicted_class === "healthy_skin";
  byId("patternLabel").textContent = rejected ? "Photo check" : demo ? "Browser estimate" : "Model estimate";
  byId("patternName").textContent = rejected ? "Retake the photo" : uncertain ? "Uncertain match" : pattern;
  byId("score").hidden = rejected;
  if (!rejected) {
    byId("scoreLabel").textContent = demo ? "Demo score" : "Confidence";
    byId("scoreLevel").textContent = uncertain ? "Low match" : confidence >= 68 ? "High match" : "Moderate match";
    byId("scoreValue").textContent = confidence.toFixed(1) + "%";
    byId("scoreMeter").value = confidence;
  }

  const note = rejected
    ? "Try a clear, well-lit close-up of the affected skin."
    : demo
      ? "Rule-based estimate. A trained model is unavailable."
      : "Image-based estimate for education.";
  const closest = uncertain && !healthy ? "Closest pattern: " + pattern + ". " : "";
  byId("resultNote").textContent = closest + note;
  byId("resultCard").dataset.state = rejected || uncertain ? "uncertain" : "matched";
  byId("resultEmpty").hidden = true;
  byId("resultContent").hidden = false;
  byId("careCard").hidden = rejected;
  byId("tickCare").hidden = data.predicted_class !== "tick_bite";
  byId("tickLink").hidden = data.predicted_class !== "tick_bite";
  byId("resetButton").hidden = false;
  document.body.dataset.view = "result";
}

async function scan(photo) {
  if (!photo || busy) return;
  resetScan();
  if (!/\.(jpe?g|png|webp|bmp)$/i.test(photo.name)) {
    setStatus("Choose a JPG, PNG, WebP or BMP photo.", true);
    return;
  }
  if (photo.size > 10 * 1024 * 1024 || photo.size === 0) {
    setStatus("Choose a non-empty photo up to 10 MB.", true);
    return;
  }

  setBusy(true);
  setStatus("Analyzing photo…");
  let completed = false;
  try {
    previewUrl = URL.createObjectURL(photo);
    photoPreview.src = previewUrl;
    try {
      await photoPreview.decode();
    } catch {
      throw new Error("This photo could not be opened. Try a clear JPG or PNG.");
    }
    byId("viewfinderEmpty").hidden = true;
    photoPreview.hidden = false;
    const { data, demo } = await predict(photo);
    showResult(data, demo);
    setStatus(photoHint);
    completed = true;
  } catch (error) {
    const message = error.name === "TimeoutError" || error instanceof TypeError
      ? "The scanner took too long or lost its connection. Please try again."
      : error.message;
    setStatus(message, true);
  } finally {
    setBusy(false);
    if (completed) byId("patternName").focus({ preventScroll: true });
  }
}

function drawCameraSquare(canvas, maxSide) {
  const { videoWidth, videoHeight } = cameraPreview;
  const side = Math.min(videoWidth, videoHeight);
  const context = canvas.getContext("2d", { alpha: false });
  if (!side || cameraPreview.readyState < 2 || !context) return false;
  canvas.width = canvas.height = Math.min(side, maxSide);
  context.drawImage(cameraPreview, (videoWidth - side) / 2, (videoHeight - side) / 2,
    side, side, 0, 0, canvas.width, canvas.height);
  return true;
}

function showCameraResult(result) {
  const [left, top, right, bottom] = result?.box ?? [];
  const name = patternNames[result?.predicted_class] || result?.predicted_name;
  const confidence = result?.confidence;
  const showBox = !!name && Number.isFinite(confidence) && confidence >= 0 && confidence <= 100 &&
    [left, top, right, bottom].every(Number.isFinite) && left >= 0 && top >= 0 &&
    right <= 1 && bottom <= 1 && left < right && top < bottom;
  cameraBox.hidden = cameraConfidence.hidden = !showBox;
  if (showBox) {
    Object.assign(cameraBox.style, {
      left: `${left * 100}%`, top: `${top * 100}%`,
      width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%`,
    });
    cameraConfidence.textContent = `${name} · ${confidence.toFixed(0)}% model confidence`;
  }
}

async function scanCamera(signal) {
  const canvas = document.createElement("canvas");
  const endpoint = location.port === "5000" ? "/api/camera-preview" : "http://127.0.0.1:5000/api/camera-preview";
  try {
    while (!signal.aborted) {
      if (drawCameraSquare(canvas, 480)) {
        const frame = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.8));
        if (signal.aborted) return;
        if (!frame) throw new Error("Could not encode the camera frame.");
        const response = await fetch(endpoint, {
          method: "POST", body: frame, signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
        });
        if (!response.ok && response.status !== 429) throw new Error("Live analysis unavailable.");
        const result = response.ok ? await response.json() : null;
        if (signal.aborted) return;
        showCameraResult(result);
        const hint = result?.is_human_skin === false
          ? "Center the affected skin in the frame."
          : "Hold the affected skin steady. Capture a photo for the full result.";
        if (cameraStatus.textContent !== hint) cameraStatus.textContent = hint;
      }
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  } catch {
    if (signal.aborted) return;
    showCameraResult();
    cameraStatus.textContent = "Live analysis unavailable. Open start_app.bat or capture a photo.";
  }
}

function stopCamera() {
  cameraRequest++;
  cameraAnalysis?.abort();
  cameraAnalysis = undefined;
  showCameraResult();
  cameraPreview.srcObject?.getTracks().forEach((track) => track.stop());
  cameraPreview.srcObject = null;
  captureButton.disabled = true;
}

cameraButton.addEventListener("click", async () => {
  setStatus(photoHint);
  if (!navigator.mediaDevices?.getUserMedia) {
    byId("cameraInput").click();
    return;
  }

  const request = ++cameraRequest;
  cameraStatus.textContent = "Starting camera…";
  cameraDialog.showModal();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } },
    });
    if (!cameraDialog.open || request !== cameraRequest) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraPreview.srcObject = stream;
    stream.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (cameraPreview.srcObject !== stream) return;
      stopCamera();
      cameraDialog.close();
      setStatus("Camera disconnected. You can upload a photo instead.", true);
    }, { once: true });
    await cameraPreview.play();
    if (cameraDialog.open && request === cameraRequest) {
      cameraStatus.textContent = "Center the affected skin in the frame.";
      captureButton.disabled = false;
      cameraAnalysis = new AbortController();
      void scanCamera(cameraAnalysis.signal);
    }
  } catch (error) {
    if (!cameraDialog.open || request !== cameraRequest) return;
    stopCamera();
    cameraDialog.close();
    setStatus(error.name === "NotAllowedError"
      ? "Allow camera access, or upload a photo."
      : "Camera unavailable. You can upload a photo instead.", true);
  }
});

captureButton.addEventListener("click", () => {
  const request = cameraRequest;
  const frame = document.createElement("canvas");
  if (!drawCameraSquare(frame, 1600)) return;
  captureButton.disabled = true;
  frame.toBlob((blob) => {
    if (!cameraDialog.open || request !== cameraRequest) return;
    stopCamera();
    cameraDialog.close();
    if (blob) scan(new File([blob], "camera.jpg", { type: blob.type }));
    else setStatus("The photo could not be captured. Please try again.", true);
  }, "image/jpeg", 0.9);
});

cameraDialog.addEventListener("close", () => {
  if (!cameraDialog.open) stopCamera();
});
window.addEventListener("pagehide", () => {
  if (cameraDialog.open) cameraDialog.close();
  stopCamera();
});

uploadButton.addEventListener("click", () => byId("uploadInput").click());
for (const id of ["uploadInput", "cameraInput"]) {
  byId(id).addEventListener("change", (event) => {
    const photo = event.currentTarget.files[0];
    event.currentTarget.value = "";
    scan(photo);
  });
}

viewfinder.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
});
viewfinder.addEventListener("drop", (event) => {
  event.preventDefault();
  scan(event.dataTransfer.files[0]);
});

byId("patternName").tabIndex = -1;
byId("resetButton").addEventListener("click", () => {
  resetScan();
  cameraButton.focus({ preventScroll: true });
});
byId("helpButton").addEventListener("click", () => byId("helpDialog").showModal());
