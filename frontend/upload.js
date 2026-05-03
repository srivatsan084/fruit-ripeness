const API_BASE = "http://127.0.0.1:8000";
const PREDICT_ENDPOINT = `${API_BASE}/predict`;
const MAX_FILE_SIZE_MB = 5;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];

const UPLOAD_INPUT_ID = "file-input";
const PREVIEW_IMG_ID = "preview-img";
const DROP_ZONE_ID = "drop-zone";
const SUBMIT_BTN_ID = "submit-btn";
const LOADING_SPINNER_ID = "loading-spinner";
const ERROR_BOX_ID = "error-box";
const FORM_ID = "upload-form";
const PREVIEW_CONTAINER_ID = "preview-container";
const REMOVE_IMG_ID = "remove-img";

let selectedFile = null;

/**
 * Attach upload, drag/drop, and submit listeners after the DOM is ready.
 * @returns {void}
 */
function initUpload() {
  const input = document.getElementById(UPLOAD_INPUT_ID);
  const form = document.getElementById(FORM_ID);
  const removeButton = document.getElementById(REMOVE_IMG_ID);
  const scanAgainButton = document.getElementById("scan-again-btn");

  input?.addEventListener("change", handleFileSelect);
  form?.addEventListener("submit", submitPrediction);
  removeButton?.addEventListener("click", resetForm);
  scanAgainButton?.addEventListener("click", () => {
    resetForm();
    window.clearResult?.();
    document.getElementById("upload")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  setupDragAndDrop();
}

/**
 * Handle file input or synthetic drop events.
 * @param {Event|{target:{files: File[]}}} event - File selection event.
 * @returns {void}
 */
function handleFileSelect(event) {
  const file = event?.target?.files?.[0] || null;
  const submitButton = document.getElementById(SUBMIT_BTN_ID);

  clearError();
  if (!file) {
    showError("No file selected");
    return;
  }

  const validation = validateFile(file);
  if (!validation.valid) {
    selectedFile = null;
    if (submitButton) submitButton.disabled = true;
    showError(validation.error);
    return;
  }

  selectedFile = file;
  previewImage(file);
  if (submitButton) submitButton.disabled = false;
}

/**
 * Validate file MIME type and size.
 * @param {File|null} file - Selected image file.
 * @returns {{valid: boolean, error: string|null}} Validation result.
 */
function validateFile(file) {
  if (!file) return { valid: false, error: "No file selected" };
  if (!ALLOWED_TYPES.includes(file.type)) {
    return { valid: false, error: "Only JPG, PNG or WebP images allowed" };
  }
  if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
    return { valid: false, error: "File too large. Max 5MB allowed" };
  }
  return { valid: true, error: null };
}

/**
 * Render a client-side image preview.
 * @param {File} file - Valid selected image file.
 * @returns {void}
 */
function previewImage(file) {
  const preview = document.getElementById(PREVIEW_IMG_ID);
  if (!preview) return;

  const reader = new FileReader();
  reader.onload = () => {
    preview.src = String(reader.result || "");
    const container = document.getElementById(PREVIEW_CONTAINER_ID) || preview.parentElement;
    container?.classList.remove("hidden");
    preview.classList.add("preview-visible");
  };
  reader.onerror = () => showError("Could not preview image");
  reader.readAsDataURL(file);
}

/**
 * Attach drag and drop event handlers to the drop zone.
 * @returns {void}
 */
function setupDragAndDrop() {
  const dropZone = document.getElementById(DROP_ZONE_ID);
  const input = document.getElementById(UPLOAD_INPUT_ID);
  if (!dropZone) return;

  dropZone.addEventListener("click", (event) => {
    if (event.target instanceof HTMLLabelElement || event.target instanceof HTMLInputElement) return;
    input?.click();
  });
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input?.click();
    }
  });

  ["dragover", "dragleave", "dragenter", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => event.preventDefault());
  });

  ["dragover", "dragenter"].forEach((eventName) => {
    dropZone.addEventListener(eventName, () => dropZone.classList.add("drag-active"));
  });

  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-active"));
  dropZone.addEventListener("drop", (event) => {
    dropZone.classList.remove("drag-active");
    const file = event.dataTransfer?.files?.[0];
    if (file && input) {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      handleFileSelect({ target: { files: [file] } });
    }
  });
}

/**
 * Collect and validate non-file form values.
 * @returns {{valid: boolean, data: {temperature?: number, humidity?: number, storage_type?: string}, error: string|null}} Form values.
 */
function collectFormData() {
  const form = document.getElementById(FORM_ID);
  if (!form) return { valid: false, data: {}, error: "Upload form not found" };

  const temperature = Number.parseFloat(form.elements.temperature?.value);
  const humidity = Number.parseFloat(form.elements.humidity?.value);
  const storageType = form.elements.storage_type?.value;
  const allowedStorage = ["fridge", "room_temp", "freezer"];

  if (Number.isNaN(temperature) || temperature < -20 || temperature > 50) {
    return { valid: false, data: {}, error: "Temperature must be between -20 and 50°C" };
  }
  if (Number.isNaN(humidity) || humidity < 0 || humidity > 100) {
    return { valid: false, data: {}, error: "Humidity must be between 0 and 100%" };
  }
  if (!allowedStorage.includes(storageType)) {
    return { valid: false, data: {}, error: "Choose a valid storage type" };
  }

  return { valid: true, data: { temperature, humidity, storage_type: storageType }, error: null };
}

/**
 * Build multipart form data for the prediction endpoint.
 * @param {File} file - Valid selected image file.
 * @param {{temperature: number, humidity: number, storage_type: string}} formValues - Validated form values.
 * @returns {FormData} Multipart request payload.
 */
function buildFormData(file, formValues) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("temperature", String(formValues.temperature));
  formData.append("humidity", String(formValues.humidity));
  formData.append("storage_type", formValues.storage_type);
  return formData;
}

/**
 * Submit the selected image and form values to the backend.
 * @param {SubmitEvent} event - Form submit event.
 * @returns {Promise<void>}
 */
async function submitPrediction(event) {
  event.preventDefault();
  clearError();

  if (!selectedFile) {
    showError("Please select an image first");
    return;
  }

  const values = collectFormData();
  if (!values.valid) {
    showError(values.error);
    return;
  }

  const submitButton = document.getElementById(SUBMIT_BTN_ID);
  const spinner = document.getElementById(LOADING_SPINNER_ID);
  const formData = buildFormData(selectedFile, values.data);

  spinner?.classList.remove("hidden");
  if (submitButton) submitButton.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/predict`, { method: "POST", body: formData });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      throw new Error("Server returned a malformed response");
    }

    if (!response.ok) {
      showError(payload?.detail || payload?.error || "Prediction failed");
      return;
    }

    if (typeof window.renderResult !== "function") {
      throw new Error("Result renderer is not available");
    }

    window.renderResult(payload);
    document.getElementById("result")?.scrollIntoView({ behavior: "smooth", block: "start" });
    resetForm();
  } catch (error) {
    showError(error?.message === "Failed to fetch" ? "Could not reach server. Is the backend running?" : error.message);
  } finally {
    spinner?.classList.add("hidden");
    if (submitButton) submitButton.disabled = !selectedFile;
  }
}

/**
 * Show a temporary error message.
 * @param {string|null} message - Error message to display.
 * @returns {void}
 */
function showError(message) {
  const errorBox = document.getElementById(ERROR_BOX_ID);
  const errorText = document.getElementById("error-text");
  const text = message || "Something went wrong";
  console.error(text);
  if (!errorBox) return;
  if (errorText) errorText.textContent = text;
  else errorBox.textContent = text;
  errorBox.classList.remove("hidden");
  window.setTimeout(clearError, 5000);
}

/**
 * Hide and clear the error box.
 * @returns {void}
 */
function clearError() {
  const errorBox = document.getElementById(ERROR_BOX_ID);
  const errorText = document.getElementById("error-text");
  if (!errorBox) return;
  errorBox.classList.add("hidden");
  if (errorText) errorText.textContent = "";
  else errorBox.textContent = "";
}

/**
 * Reset file selection and transient upload UI.
 * @returns {void}
 */
function resetForm() {
  const input = document.getElementById(UPLOAD_INPUT_ID);
  const preview = document.getElementById(PREVIEW_IMG_ID);
  const submitButton = document.getElementById(SUBMIT_BTN_ID);

  selectedFile = null;
  if (input) input.value = "";
  if (preview) {
    preview.removeAttribute("src");
    preview.classList.remove("preview-visible");
    document.getElementById(PREVIEW_CONTAINER_ID)?.classList.add("hidden");
  }
  if (submitButton) submitButton.disabled = true;
  clearError();
}

export default initUpload;
