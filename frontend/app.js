const form = document.querySelector("#analysisForm");
const opinionInput = document.querySelector("#opinion");
const analyzeButton = document.querySelector("#analyzeButton");
const clearButton = document.querySelector("#clearButton");
const charCount = document.querySelector("#charCount");
const statusBadge = document.querySelector("#statusBadge");
const emptyState = document.querySelector("#emptyState");
const resultContent = document.querySelector("#resultContent");
const sentimentCard = document.querySelector("#sentimentCard");
const sentimentVisual = document.querySelector("#sentimentVisual");
const sentimentEmoji = document.querySelector("#sentimentEmoji");
const sentimentLabel = document.querySelector("#sentimentLabel");
const sentimentConfidence = document.querySelector("#sentimentConfidence");
const categoryLabel = document.querySelector("#categoryLabel");
const categoryConfidence = document.querySelector("#categoryConfidence");
const sentimentBars = document.querySelector("#sentimentBars");
const categoryBars = document.querySelector("#categoryBars");
const warningMessage = document.querySelector("#warningMessage");

function updateCounter() {
  const length = opinionInput.value.trim().length;
  charCount.textContent = `${length} caracteres`;
}

function setStatus(text, mode = "idle") {
  statusBadge.textContent = text;
  statusBadge.dataset.mode = mode;
}

function renderBars(container, probabilities, type) {
  container.innerHTML = "";

  Object.entries(probabilities).forEach(([label, value]) => {
    const row = document.createElement("div");
    row.className = "probability-row";
    row.innerHTML = `
      <header>
        <span>${label}</span>
        <span>${value}%</span>
      </header>
      <div class="bar-track">
        <div class="bar-fill ${type}" style="width: ${value}%"></div>
      </div>
    `;
    container.appendChild(row);
  });
}

function renderResult(data) {
  emptyState.classList.add("hidden");
  resultContent.classList.remove("hidden");
  setStatus("Analizado", "success");
  warningMessage.classList.toggle("hidden", !data.warning);
  warningMessage.textContent = data.warning || "";

  const isPositive = data.sentiment === "POSITIVO";
  sentimentCard.dataset.sentiment = isPositive ? "positive" : "negative";
  sentimentEmoji.textContent = isPositive ? "🙂" : "☹️";
  sentimentVisual.setAttribute(
    "aria-label",
    isPositive ? "Sentimiento positivo" : "Sentimiento negativo",
  );
  sentimentCard.classList.remove("is-updated");
  void sentimentCard.offsetWidth;
  sentimentCard.classList.add("is-updated");

  sentimentLabel.textContent = data.sentiment;
  sentimentConfidence.textContent = `Confianza de esta predicción: ${data.sentiment_confidence}%`;
  categoryLabel.textContent = data.category;
  categoryConfidence.textContent = `Confianza de esta predicción: ${data.category_confidence}%`;

  renderBars(sentimentBars, data.sentiment_probabilities, "sentiment");
  renderBars(categoryBars, data.category_probabilities, "category");
}

function renderError(message) {
  emptyState.classList.remove("hidden");
  resultContent.classList.add("hidden");
  setStatus("Error", "error");
  emptyState.textContent = "";
  const paragraph = document.createElement("p");
  paragraph.textContent = message;
  emptyState.appendChild(paragraph);
}

async function analyzeOpinion(event) {
  event.preventDefault();

  const text = opinionInput.value.trim();

  if (!text) {
    renderError("Ingrese una opinión para analizar.");
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analizando...";
  setStatus("Procesando", "loading");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
    });

    const data = await response.json();

    if (!response.ok) {
      renderError(data.error || "No se pudo procesar la opinión.");
      return;
    }

    renderResult(data);
  } catch (error) {
    renderError("No se pudo conectar con la API local.");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analizar opinión";
  }
}

function clearForm() {
  opinionInput.value = "";
  updateCounter();
  setStatus("En espera");
  sentimentCard.removeAttribute("data-sentiment");
  sentimentCard.classList.remove("is-updated");
  sentimentEmoji.textContent = "-";
  resultContent.classList.add("hidden");
  warningMessage.classList.add("hidden");
  warningMessage.textContent = "";
  emptyState.classList.remove("hidden");
  emptyState.textContent = "";
  const paragraph = document.createElement("p");
  paragraph.textContent = "Ingresa una opinión y presiona analizar para ver la clasificación.";
  emptyState.appendChild(paragraph);
}

form.addEventListener("submit", analyzeOpinion);
clearButton.addEventListener("click", clearForm);
opinionInput.addEventListener("input", updateCounter);
updateCounter();
