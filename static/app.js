const bootstrap = JSON.parse(document.getElementById("bootstrap-data").textContent);

const state = {
  models: bootstrap.models,
  status: bootstrap.status,
  manualSettingsDirty: false,
};

const elements = {
  sessionStatus: document.getElementById("session-status"),
  predictionValue: document.getElementById("prediction-value"),
  confidenceValue: document.getElementById("confidence-value"),
  marginValue: document.getElementById("margin-value"),
  capturedText: document.getElementById("captured-text"),
  releaseChip: document.getElementById("release-chip"),
  errorChip: document.getElementById("error-chip"),
  fpsPill: document.getElementById("fps-pill"),
  modelPill: document.getElementById("model-pill"),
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
  elements.predictionValue.textContent = status.prediction || "…";
  elements.confidenceValue.textContent = percent(status.confidence);
  elements.marginValue.textContent = percent(status.margin);
  elements.capturedText.textContent = status.captured_text || "Waiting for signs...";
  elements.releaseChip.textContent = status.awaiting_release
    ? "Remove your hand to capture the next letter"
    : "Ready for next gesture";
  elements.releaseChip.classList.toggle("active", !status.awaiting_release);
  elements.errorChip.textContent = status.error || "Camera status normal";
  elements.fpsPill.textContent = `FPS ${status.fps || "--"}`;
  elements.modelPill.textContent = status.active_model_name || "Model --";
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
