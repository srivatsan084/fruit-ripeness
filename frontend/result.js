const STATUS_CONFIG = {
  fresh: { label: "Fresh", color: "#1D9E75", emoji: "✓", bgClass: "status-fresh" },
  early_rot: { label: "Early rot", color: "#EF9F27", emoji: "!", bgClass: "status-early" },
  rotten: { label: "Rotten", color: "#E24B4A", emoji: "✕", bgClass: "status-rotten" },
};

const STORAGE_ICONS = { fridge: "❄", room_temp: "🌡", freezer: "🧊" };
const STORAGE_LABELS = { fridge: "Refrigerated", room_temp: "Room temp", freezer: "Frozen" };

const RESULT_SECTION_ID = "result";
const FRUIT_NAME_ID = "fruit-name";
const STATUS_BADGE_ID = "status-badge";
const CONFIDENCE_BAR_ID = "confidence-bar";
const SHELF_LIFE_GRID_ID = "shelf-life-grid";
const RECOMMENDATION_BOX_ID = "recommendation-box";
const SCAN_TIME_ID = "scan-time";

/**
 * Render a complete prediction result.
 * @param {{fruit: string, status: string, confidence: number, days_left: object, recommendation: string, scanned_at: string}} data - Prediction response.
 * @returns {void}
 * @throws {Error} When required fields are missing.
 */
function renderResult(data) {
  validateResultData(data);
  renderFruitName(data.fruit);
  renderStatusBadge(data.status, data.confidence);
  renderConfidenceBar(data.confidence);
  renderShelfLifeGrid(data.days_left);
  renderRecommendation(data.recommendation, data.status);
  renderScanTime(data.scanned_at);

  const section = getElement(RESULT_SECTION_ID);
  if (!section) return;
  section.classList.remove("hidden", "empty-state");
  requestAnimationFrame(() => section.classList.add("result-visible"));
  saveToHistory(data);
}

/**
 * Validate result response shape.
 * @param {object} data - Prediction response.
 * @returns {void}
 * @throws {Error} When the response is incomplete.
 */
function validateResultData(data) {
  const required = ["fruit", "status", "confidence", "days_left", "recommendation", "scanned_at"];
  for (const field of required) {
    if (data?.[field] === undefined || data?.[field] === null) {
      throw new Error(`Missing prediction field: ${field}`);
    }
  }
  if (!STATUS_CONFIG[data.status]) throw new Error(`Unknown status: ${data.status}`);
}

/**
 * Render the detected fruit name.
 * @param {string} fruit - Detected fruit.
 * @returns {void}
 */
function renderFruitName(fruit) {
  const element = getElement(FRUIT_NAME_ID);
  if (!element) return;
  element.textContent = fruit ? fruit.charAt(0).toUpperCase() + fruit.slice(1) : "Unknown";
  element.classList.add("slide-in");
}

/**
 * Render status badge with confidence warning when needed.
 * @param {string} status - Freshness status.
 * @param {number} confidence - Model confidence.
 * @returns {void}
 */
function renderStatusBadge(status, confidence) {
  const badge = getElement(STATUS_BADGE_ID);
  const config = STATUS_CONFIG[status];
  if (!badge || !config) return;

  badge.className = "status-badge";
  badge.classList.add(config.bgClass);
  if (confidence < 0.65) badge.classList.add("low-confidence");
  badge.style.backgroundColor = config.color;
  badge.textContent = `${config.emoji} ${config.label}${confidence < 0.65 ? " (low confidence)" : ""}`;
}

/**
 * Render animated confidence progress bar.
 * @param {number} confidence - Confidence between 0 and 1.
 * @returns {void}
 */
function renderConfidenceBar(confidence) {
  const bar = getElement(CONFIDENCE_BAR_ID);
  const label = getElement("confidence-value");
  if (!bar) return;

  const percent = Math.round(confidence * 100);
  const color = confidence >= 0.8 ? "var(--color-success)" : confidence >= 0.6 ? "var(--color-warning)" : "var(--color-danger)";
  bar.style.width = "0%";
  bar.style.backgroundColor = color;
  if (label) label.textContent = `${percent}% confident`;
  window.setTimeout(() => requestAnimationFrame(() => {
    bar.style.width = `${percent}%`;
  }), 50);
}

/**
 * Render shelf-life cards for each storage condition.
 * @param {{fridge: number, room_temp: number, freezer: number}} daysLeft - Shelf life object.
 * @returns {void}
 */
function renderShelfLifeGrid(daysLeft) {
  const grid = getElement(SHELF_LIFE_GRID_ID);
  if (!grid) return;

  grid.innerHTML = "";
  ["fridge", "room_temp", "freezer"].forEach((type, index) => {
    const days = Number(daysLeft?.[type] || 0);
    const card = document.createElement("article");
    card.className = "shelf-card";
    card.style.animationDelay = `${index * 100}ms`;
    if (days === 0) card.classList.add("do-not-store");
    card.innerHTML = `
      <span class="shelf-icon" aria-hidden="true">${STORAGE_ICONS[type]}</span>
      <span class="shelf-label">${STORAGE_LABELS[type]}</span>
      <strong class="shelf-days">${formatDays(days)}</strong>
    `;
    grid.appendChild(card);
  });
}

/**
 * Render recommendation text.
 * @param {string} recommendation - Human-readable recommendation.
 * @param {string} status - Freshness status.
 * @returns {void}
 */
function renderRecommendation(recommendation, status) {
  const box = getElement(RECOMMENDATION_BOX_ID);
  const config = STATUS_CONFIG[status];
  if (!box || !config) return;

  box.textContent = status === "rotten" ? `⚠ ${recommendation}` : recommendation;
  box.style.borderLeftColor = config.color;
  box.className = "recommendation-box fade-in";
  if (status === "rotten") box.classList.add("recommendation-danger");
}

/**
 * Render the scan timestamp.
 * @param {string} scannedAt - ISO timestamp.
 * @returns {void}
 */
function renderScanTime(scannedAt) {
  const element = getElement(SCAN_TIME_ID);
  if (!element) return;

  const date = new Date(scannedAt);
  if (Number.isNaN(date.getTime())) {
    element.textContent = "";
    return;
  }
  const day = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" }).format(date);
  const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(date);
  element.textContent = `Scanned on ${day} at ${time}`;
}

/**
 * Save a result to localStorage dashboard history.
 * @param {object} data - Prediction response.
 * @returns {void}
 */
function saveToHistory(data) {
  const existing = JSON.parse(localStorage.getItem("scan_history") || "[]");
  const entry = { ...data, scan_id: Date.now() };
  const history = [entry, ...existing].slice(0, 50);
  localStorage.setItem("scan_history", JSON.stringify(history));
}

/**
 * Clear the visible result UI.
 * @returns {void}
 */
function clearResult() {
  const section = getElement(RESULT_SECTION_ID);
  const badge = getElement(STATUS_BADGE_ID);
  const bar = getElement(CONFIDENCE_BAR_ID);
  const grid = getElement(SHELF_LIFE_GRID_ID);

  section?.classList.add("hidden");
  badge?.classList.remove("status-fresh", "status-early", "status-rotten", "low-confidence");
  if (badge) badge.style.backgroundColor = "";
  if (bar) bar.style.width = "0%";
  if (grid) grid.innerHTML = "";
}

/**
 * Format days into readable shelf-life text.
 * @param {number} days - Day count.
 * @returns {string} Formatted duration.
 */
function formatDays(days) {
  const value = Math.max(0, Math.round(Number(days) || 0));
  if (value === 0) return "Do not store";
  if (value === 1) return "1 day";
  if (value < 14) return `${value} days`;
  if (value < 30) return `~${Math.round(value / 7)} weeks`;
  return `~${Math.round(value / 30)} months`;
}

/**
 * Get a DOM element by ID and warn if missing.
 * @param {string} id - Element ID.
 * @returns {HTMLElement|null} Matching element or null.
 */
function getElement(id) {
  const element = document.getElementById(id);
  if (!element) console.warn(`Missing element: #${id}`);
  return element;
}

window.renderResult = renderResult;
window.clearResult = clearResult;

export { renderResult, clearResult };
