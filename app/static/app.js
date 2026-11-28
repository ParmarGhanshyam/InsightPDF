const elements = {
  healthBadge: document.querySelector("#healthBadge"),
  uploadForm: document.querySelector("#uploadForm"),
  uploadButton: document.querySelector("#uploadButton"),
  uploadStatus: document.querySelector("#uploadStatus"),
  refreshButton: document.querySelector("#refreshButton"),
  documentSelect: document.querySelector("#documentSelect"),
  documentMeta: document.querySelector("#documentMeta"),
  deleteButton: document.querySelector("#deleteButton"),
  askForm: document.querySelector("#askForm"),
  askButton: document.querySelector("#askButton"),
  askStatus: document.querySelector("#askStatus"),
  question: document.querySelector("#question"),
  answerArea: document.querySelector("#answerArea"),
  answerEmpty: document.querySelector("#answerEmpty"),
  answerContent: document.querySelector("#answerContent"),
  answerModel: document.querySelector("#answerModel"),
  answerText: document.querySelector("#answerText"),
  citationCount: document.querySelector("#citationCount"),
  citations: document.querySelector("#citations"),
};

const state = {
  documents: [],
  selectedId: "",
  mode: "demo",
};

const modeLabels = {
  demo: "Demo mode",
  groq: "Groq + local embeddings",
  openai: "OpenAI mode",
};

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 204) return null;
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : { detail: await response.text() };
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed with status ${response.status}.`);
  }
  return payload;
}

function setStatus(element, message, tone = "") {
  element.textContent = message;
  element.classList.remove("is-error", "is-success");
  if (tone) element.classList.add(tone);
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Unknown date" : date.toLocaleString();
}

function updateDocumentControls() {
  const hasSelection = Boolean(state.selectedId);
  elements.documentSelect.value = state.selectedId;
  elements.question.disabled = !hasSelection;
  elements.askButton.disabled = !hasSelection;
  elements.deleteButton.disabled = !hasSelection;

  const document = state.documents.find((item) => item.id === state.selectedId);
  if (!document) {
    elements.documentMeta.textContent = "Upload a document to begin.";
    return;
  }
  const pages = document.page_count === 1 ? "page" : "pages";
  elements.documentMeta.textContent = `${document.chunk_count} chunks · ${document.page_count} ${pages} · ${document.splitter.replaceAll("_", " ")} · indexed ${formatDate(document.created_at)}`;
}

function resetAnswer() {
  elements.answerArea.classList.add("is-empty");
  elements.answerEmpty.hidden = false;
  elements.answerContent.hidden = true;
  elements.answerText.textContent = "";
  elements.citations.replaceChildren();
}

async function loadHealth() {
  try {
    const health = await requestJson("/health");
    state.mode = health.mode;
    elements.healthBadge.textContent = modeLabels[health.mode];
    elements.healthBadge.className = `badge ${health.mode === "demo" ? "badge-warning" : "badge-success"}`;
  } catch (error) {
    elements.healthBadge.textContent = "Service unavailable";
    elements.healthBadge.className = "badge badge-error";
  }
}

async function loadDocuments(preferredId = state.selectedId) {
  elements.refreshButton.disabled = true;
  try {
    const payload = await requestJson("/api/documents");
    state.documents = payload.documents;
    elements.documentSelect.replaceChildren();

    if (state.documents.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No documents indexed";
      elements.documentSelect.append(option);
      state.selectedId = "";
      resetAnswer();
    } else {
      for (const item of state.documents) {
        const option = document.createElement("option");
        option.value = item.id;
        option.textContent = item.filename;
        elements.documentSelect.append(option);
      }
      state.selectedId = state.documents.some((item) => item.id === preferredId)
        ? preferredId
        : state.documents[0].id;
    }
    updateDocumentControls();
  } catch (error) {
    setStatus(elements.askStatus, error.message, "is-error");
  } finally {
    elements.refreshButton.disabled = false;
  }
}

elements.uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(elements.uploadForm);
  for (const [key, value] of formData.entries()) {
    if (value === "") formData.delete(key);
  }

  elements.uploadButton.disabled = true;
  elements.uploadButton.textContent = "Indexing...";
  setStatus(elements.uploadStatus, "Reading, chunking, and embedding the document...");
  try {
    const metadata = await requestJson("/api/documents", {
      method: "POST",
      body: formData,
    });
    elements.uploadForm.reset();
    setStatus(
      elements.uploadStatus,
      `Indexed '${metadata.filename}' into ${metadata.chunk_count} chunks.`,
      "is-success",
    );
    await loadDocuments(metadata.id);
    resetAnswer();
  } catch (error) {
    setStatus(elements.uploadStatus, error.message, "is-error");
  } finally {
    elements.uploadButton.disabled = false;
    elements.uploadButton.textContent = "Index document";
  }
});

elements.refreshButton.addEventListener("click", () => loadDocuments());

elements.documentSelect.addEventListener("change", () => {
  state.selectedId = elements.documentSelect.value;
  updateDocumentControls();
  resetAnswer();
  setStatus(elements.askStatus, "");
});

elements.deleteButton.addEventListener("click", async () => {
  const document = state.documents.find((item) => item.id === state.selectedId);
  if (!document || !window.confirm(`Delete '${document.filename}' and its index?`)) return;

  elements.deleteButton.disabled = true;
  try {
    await requestJson(`/api/documents/${encodeURIComponent(state.selectedId)}`, {
      method: "DELETE",
    });
    setStatus(elements.askStatus, `Deleted '${document.filename}'.`, "is-success");
    await loadDocuments("");
  } catch (error) {
    setStatus(elements.askStatus, error.message, "is-error");
    updateDocumentControls();
  }
});

function renderCitation(citation) {
  const article = document.createElement("article");
  article.className = "citation";

  const topline = document.createElement("div");
  topline.className = "citation-topline";

  const source = document.createElement("span");
  source.className = "citation-source";
  const page = citation.page === null ? "" : ` · page ${citation.page}`;
  source.textContent = `[${citation.number}] ${citation.source}${page}`;

  const score = document.createElement("span");
  score.className = "citation-score";
  score.textContent = `similarity ${citation.score.toFixed(3)}`;

  const excerpt = document.createElement("p");
  excerpt.className = "citation-excerpt";
  excerpt.textContent = citation.excerpt;

  topline.append(source, score);
  article.append(topline, excerpt);
  return article;
}

function renderAnswer(payload) {
  elements.answerArea.classList.remove("is-empty");
  elements.answerEmpty.hidden = true;
  elements.answerContent.hidden = false;
  elements.answerModel.textContent =
    payload.mode === "demo" ? "Demo extract" : payload.mode === "groq" ? "Groq" : payload.model;
  elements.answerModel.className = `badge ${payload.mode === "demo" ? "badge-warning" : "badge-success"}`;
  elements.answerText.textContent = payload.answer;
  elements.citationCount.textContent = `${payload.citations.length} ${payload.citations.length === 1 ? "source" : "sources"}`;
  elements.citations.replaceChildren(...payload.citations.map(renderCitation));
}

elements.askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.selectedId) return;

  const question = elements.question.value.trim();
  if (question.length < 3) {
    setStatus(elements.askStatus, "Enter a question with at least 3 characters.", "is-error");
    return;
  }

  elements.askButton.disabled = true;
  elements.askButton.textContent = "Retrieving...";
  setStatus(elements.askStatus, "Searching the vector index and generating a grounded answer...");
  resetAnswer();
  try {
    const payload = await requestJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: state.selectedId,
        question,
        top_k: 4,
      }),
    });
    renderAnswer(payload);
    setStatus(
      elements.askStatus,
      payload.had_context
        ? `Answer generated from ${payload.citations.length} retrieved passages.`
        : "No passage passed the relevance threshold.",
      payload.had_context ? "is-success" : "",
    );
  } catch (error) {
    elements.answerArea.classList.add("is-empty");
    elements.answerEmpty.hidden = false;
    setStatus(elements.askStatus, error.message, "is-error");
  } finally {
    elements.askButton.disabled = false;
    elements.askButton.textContent = "Ask document";
  }
});

async function initialize() {
  resetAnswer();
  await Promise.all([loadHealth(), loadDocuments("")]);
}

initialize();
