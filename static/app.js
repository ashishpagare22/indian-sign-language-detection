const bootstrap = JSON.parse(document.getElementById("bootstrap-data").textContent);

const state = {
  models: bootstrap.models,
  status: bootstrap.status,
  manualSettingsDirty: false,
};

const elements = {
  sessionStatus: document.getElementById("session-status"),
  videoStream: document.getElementById("video-stream"),
  predictionValue: document.getElementById("prediction-value"),
  previewCopy: document.getElementById("preview-copy"),
  confidenceValue: document.getElementById("confidence-value"),
  marginValue: document.getElementById("margin-value"),
  capturedText: document.getElementById("captured-text"),
  releaseChip: document.getElementById("release-chip"),
  errorChip: document.getElementById("error-chip"),
  hintCopy: document.getElementById("hint-copy"),
  fpsPill: document.getElementById("fps-pill"),
  modelPill: document.getElementById("model-pill"),
  cameraSelect: document.getElementById("camera-select"),
  cameraCopy: document.getElementById("camera-copy"),
  modelSelect: document.getElementById("model-select"),
  modelDescription: document.getElementById("model-description"),
  confidenceSlider: document.getElementById("confidence-threshold"),
  confidenceThresholdValue: document.getElementById("confidence-threshold-value"),
  marginSlider: document.getElementById("margin-threshold"),
  marginThresholdValue: document.getElementById("margin-threshold-value"),
  settingsForm: document.getElementById("settings-form"),
  clearButton: document.getElementById("clear-button"),
  backspaceButton: document.getElementById("backspace-button"),
};

function percent(value) {
  if (value === null || value === undefined) {
    return "--";
  }
  return `${(value * 100).toFixed(1)}%`;
}

function getModelDetails(modelId) {
  return state.models.find((model) => model.id === modelId);
}

function refreshVideoStream() {
  elements.videoStream.src = `/video_feed?ts=${Date.now()}`;
}

function renderCameraOptions(cameraOptions = [], activeCameraIndex = 0) {
  elements.cameraSelect.innerHTML = "";
  cameraOptions.forEach((cameraIndex) => {
    const option = document.createElement("option");
    option.value = String(cameraIndex);
    option.textContent = `Camera ${cameraIndex}`;
    option.selected = Number(cameraIndex) === Number(activeCameraIndex);
    elements.cameraSelect.appendChild(option);
  });
}

function renderModelOptions(activeModelId) {
  elements.modelSelect.innerHTML = "";
  state.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.name;
    option.selected = model.id === activeModelId;
    elements.modelSelect.appendChild(option);
  });
}

function renderStatus(status) {
  state.status = status;
  elements.sessionStatus.textContent = status.error ? "Camera issue" : "Streaming";
  elements.predictionValue.textContent = status.prediction || status.preview_label || "...";
  elements.previewCopy.textContent = status.prediction
    ? "Confident prediction accepted."
    : status.preview_label
      ? `Current best guess: ${status.preview_label}`
      : "Waiting for the first confident preview...";
  elements.confidenceValue.textContent = percent(status.confidence);
  elements.marginValue.textContent = percent(status.margin);
  elements.capturedText.textContent = status.captured_text || "Waiting for signs...";
  elements.releaseChip.textContent = status.awaiting_release
    ? "Remove your hand to capture the next letter"
    : "Ready for next gesture";
  elements.releaseChip.classList.toggle("active", !status.awaiting_release);
  elements.errorChip.textContent = status.error || "Camera status normal";
  elements.hintCopy.textContent = status.hint || "Show one sign clearly in front of the camera.";
  elements.fpsPill.textContent = `FPS ${status.fps || "--"}`;
  elements.modelPill.textContent = status.active_model_name || "Model --";
  renderCameraOptions(status.camera_options, status.camera_index);
  elements.cameraCopy.textContent = `Current camera index: ${status.camera_index}. If Camo is not here, try 1 or 2.`;
  if (!state.manualSettingsDirty) {
    elements.confidenceSlider.value = status.confidence_threshold;
    elements.marginSlider.value = status.margin_threshold;
    elements.confidenceThresholdValue.textContent = Number(status.confidence_threshold).toFixed(2);
    elements.marginThresholdValue.textContent = Number(status.margin_threshold).toFixed(2);
  }
  renderModelOptions(status.active_model_id);

  const activeModel = getModelDetails(status.active_model_id);
  elements.modelDescription.textContent = activeModel?.description || "No model description available.";
}

async function postJson(url, payload = {}) {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

async function pollStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const data = await response.json();
    renderStatus(data);
  } catch (error) {
    elements.sessionStatus.textContent = "Disconnected";
    elements.errorChip.textContent = error.message;
  }
}

elements.modelSelect.addEventListener("change", async (event) => {
  try {
    const data = await postJson("/api/model", { model_id: event.target.value });
    renderStatus(data);
  } catch (error) {
    elements.errorChip.textContent = error.message;
  }
});

elements.cameraSelect.addEventListener("change", async (event) => {
  try {
    elements.sessionStatus.textContent = "Switching camera";
    const data = await postJson("/api/camera", { camera_index: Number(event.target.value) });
    refreshVideoStream();
    renderStatus(data);
  } catch (error) {
    elements.errorChip.textContent = error.message;
    renderStatus(state.status);
  }
});

elements.settingsForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const data = await postJson("/api/settings", {
      confidence_threshold: Number(elements.confidenceSlider.value),
      margin_threshold: Number(elements.marginSlider.value),
    });
    state.manualSettingsDirty = false;
    renderStatus(data);
  } catch (error) {
    elements.errorChip.textContent = error.message;
  }
});

elements.clearButton.addEventListener("click", async () => {
  try {
    const data = await postJson("/api/text/clear");
    renderStatus(data);
  } catch (error) {
    elements.errorChip.textContent = error.message;
  }
});

elements.backspaceButton.addEventListener("click", async () => {
  try {
    const data = await postJson("/api/text/backspace");
    renderStatus(data);
  } catch (error) {
    elements.errorChip.textContent = error.message;
  }
});

[elements.confidenceSlider, elements.marginSlider].forEach((slider) => {
  slider.addEventListener("input", () => {
    state.manualSettingsDirty = true;
    elements.confidenceThresholdValue.textContent = Number(elements.confidenceSlider.value).toFixed(2);
    elements.marginThresholdValue.textContent = Number(elements.marginSlider.value).toFixed(2);
  });
});

renderStatus(state.status);
pollStatus();
setInterval(pollStatus, 600);
