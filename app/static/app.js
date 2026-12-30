(() => {
  "use strict";

  const ASSISTANT_ICON = `
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M4 6.5C4 4.6 7.6 3 12 3s8 1.6 8 3.5S16.4 10 12 10 4 8.4 4 6.5Z"/>
      <path d="M4 6.5v5c0 1.9 3.6 3.5 8 3.5 1.1 0 2.2-.1 3.1-.3"/>
      <path d="M4 11.5v5c0 1.9 3.6 3.5 8 3.5 1 0 2-.1 2.9-.3"/>
      <circle cx="17.5" cy="17.5" r="3"/>
      <path d="m19.8 19.8 1.7 1.7"/>
    </svg>`;

  const numberFormatter = new Intl.NumberFormat("fr-FR");
  const costFormatter = new Intl.NumberFormat("fr-FR", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 4,
    maximumFractionDigits: 6,
  });
  const shortDateFormatter = new Intl.DateTimeFormat("fr-FR", { day: "2-digit", month: "short" });
  const longDateFormatter = new Intl.DateTimeFormat("fr-FR", {
    dateStyle: "medium",
    timeStyle: "short",
  });
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const MAX_HISTORY_MESSAGES = 12;
  const state = { documents: [], uploading: false, asking: false, history: [] };
  const els = {};
  let uploadStatusTimer = null;

  function makeEl(tag, className = "", text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function api(path, options = {}) {
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      throw new Error("Impossible de joindre le serveur. Vérifiez que l'API est démarrée.");
    }

    let data = null;
    if ((response.headers.get("content-type") || "").includes("application/json")) {
      data = await response.json().catch(() => null);
    }

    if (!response.ok) {
      let detail = data && typeof data === "object" ? data.detail : null;
      if (Array.isArray(detail)) {
        detail = detail
          .map((item) => (item && typeof item === "object" ? item.msg || "" : String(item)))
          .filter(Boolean)
          .join(" · ");
      } else if (detail && typeof detail === "object") {
        detail = detail.msg || "";
      }
      throw new Error(detail || `La requête a échoué (${response.status}).`);
    }
    return data;
  }

  /* ---------- Bibliothèque ---------- */

  function getExtension(filename) {
    const name = String(filename || "");
    const dot = name.lastIndexOf(".");
    return dot >= 0 ? name.slice(dot + 1).toLowerCase() : "";
  }

  function isSupportedFile(file) {
    return ["md", "markdown", "pdf"].includes(getExtension(file.name));
  }

  function docType(filename) {
    return getExtension(filename) === "pdf" ? "PDF" : "MD";
  }

  function setDocumentCount() {
    const count = state.documents.length;
    els.docCount.textContent = String(count);
    els.docCount.setAttribute(
      "aria-label",
      `${count} document${count > 1 ? "s" : ""} indexé${count > 1 ? "s" : ""}`,
    );
  }

  function renderDocumentsLoading() {
    els.docList.replaceChildren();
    for (let index = 0; index < 2; index += 1) {
      const item = makeEl("li", "doc-item doc-item--skeleton");
      const badge = makeEl("span", "skeleton skeleton-badge");
      const lines = makeEl("div", "skeleton-lines");
      lines.append(
        makeEl("span", "skeleton skeleton-line"),
        makeEl("span", "skeleton skeleton-line skeleton-line--short"),
      );
      item.append(badge, lines);
      els.docList.append(item);
    }
  }

  function renderDocuments() {
    setDocumentCount();
    els.docList.replaceChildren();

    if (!state.documents.length) {
      const empty = makeEl("li", "doc-list-empty");
      empty.append(
        makeEl("strong", "", "Aucun document indexé"),
        makeEl("span", "", "Déposez un fichier Markdown ou PDF pour commencer."),
      );
      els.docList.append(empty);
      return;
    }

    for (const doc of state.documents) {
      const filename = String(doc.filename || "Document");
      const type = docType(filename);
      const chunks = Number(doc.chunk_count) || 0;
      const item = makeEl("li", "doc-item");

      const badge = makeEl("span", `doc-type doc-type--${type.toLowerCase()}`, type);
      const info = makeEl("div", "doc-info");
      const name = makeEl("span", "doc-name", filename);
      name.title = filename;

      let dateLabel = "";
      const created = new Date(doc.created_at);
      if (!Number.isNaN(created.getTime())) {
        dateLabel = ` · ${shortDateFormatter.format(created)}`;
      }
      const meta = makeEl(
        "span",
        "doc-meta",
        `${chunks} extrait${chunks > 1 ? "s" : ""}${dateLabel}`,
      );
      if (!Number.isNaN(created.getTime())) {
        meta.title = longDateFormatter.format(created);
      }

      const check = makeEl("span", "doc-check", "✓");
      check.setAttribute("aria-hidden", "true");
      info.append(name, meta);
      item.append(badge, info, check);
      els.docList.append(item);
    }
  }

  async function loadDocuments() {
    try {
      const docs = await api("/api/documents");
      state.documents = Array.isArray(docs) ? docs : [];
      renderDocuments();
    } catch (error) {
      els.docList.replaceChildren();
      const item = makeEl("li", "doc-list-empty doc-list-empty--error");
      item.append(
        makeEl("strong", "", "Bibliothèque indisponible"),
        makeEl("span", "", error instanceof Error ? error.message : "Erreur inconnue."),
      );
      els.docList.append(item);
    }
  }

  function setUploadStatus(kind, message) {
    window.clearTimeout(uploadStatusTimer);
    els.uploadStatus.hidden = false;
    els.uploadStatus.className = `upload-status is-${kind}`;
    els.uploadStatus.replaceChildren(makeEl("span", "upload-status-text", message));

    if (kind === "success") {
      uploadStatusTimer = window.setTimeout(() => {
        if (els.uploadStatus.classList.contains("is-success")) {
          els.uploadStatus.hidden = true;
        }
      }, 6000);
    }
  }

  async function uploadFile(file) {
    if (state.uploading) return;
    if (!isSupportedFile(file)) {
      setUploadStatus(
        "error",
        "Format non pris en charge. Choisissez un fichier .md, .markdown ou .pdf.",
      );
      return;
    }

    state.uploading = true;
    els.dropzone.classList.add("is-uploading");
    els.dropzone.setAttribute("aria-disabled", "true");
    els.fileInput.disabled = true;
    setUploadStatus("loading", `Indexation de « ${file.name} »…`);

    const formData = new FormData();
    formData.append("file", file, file.name);

    try {
      const doc = await api("/api/documents", { method: "POST", body: formData });
      const chunks = Number(doc.chunks) || 0;
      await loadDocuments();
      setUploadStatus(
        "success",
        `« ${doc.filename} » indexé · ${chunks} extrait${chunks > 1 ? "s" : ""}`,
      );
    } catch (error) {
      setUploadStatus(
        "error",
        error instanceof Error ? error.message : "L'indexation a échoué.",
      );
    } finally {
      state.uploading = false;
      els.dropzone.classList.remove("is-uploading", "is-dragging");
      els.dropzone.removeAttribute("aria-disabled");
      els.fileInput.disabled = false;
      els.fileInput.value = "";
    }
  }

  function setupDropzone() {
    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) uploadFile(file);
    });

    els.dropzone.addEventListener("keydown", (event) => {
      if (event.target !== els.dropzone) return;
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      if (!state.uploading) els.fileInput.click();
    });

    for (const type of ["dragenter", "dragover"]) {
      els.dropzone.addEventListener(type, (event) => {
        event.preventDefault();
        if (state.uploading) return;
        els.dropzone.classList.add("is-dragging");
        if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      });
    }

    els.dropzone.addEventListener("dragleave", (event) => {
      if (!els.dropzone.contains(event.relatedTarget)) {
        els.dropzone.classList.remove("is-dragging");
      }
    });

    els.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("is-dragging");
      if (state.uploading) return;
      const file =
        event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) uploadFile(file);
    });

    const hasFiles = (event) =>
      Boolean(
        event.dataTransfer &&
          Array.from(event.dataTransfer.types || []).includes("Files"),
      );

    window.addEventListener("dragover", (event) => {
      if (hasFiles(event)) event.preventDefault();
    });
    window.addEventListener("drop", (event) => {
      if (hasFiles(event)) event.preventDefault();
    });
  }

  /* ---------- Conversation ---------- */

  function autoGrow() {
    els.question.style.height = "auto";
    els.question.style.height = `${Math.min(els.question.scrollHeight, 160)}px`;
  }

  function scrollToLatest(smooth = true) {
    const target = els.messages.lastElementChild || els.emptyState;
    if (!target) return;
    target.scrollIntoView({
      behavior: smooth && !reduceMotion.matches ? "smooth" : "auto",
      block: "end",
    });
  }

  function appendUserMessage(text) {
    const article = makeEl("article", "message message--user");
    article.append(makeEl("div", "user-bubble", text));
    els.messages.append(article);
    return article;
  }

  function createAssistantMessage() {
    const article = makeEl("article", "message message--assistant");
    const avatar = makeEl("div", "assistant-avatar");
    avatar.setAttribute("aria-hidden", "true");
    avatar.innerHTML = ASSISTANT_ICON;
    const body = makeEl("div", "assistant-body");
    const card = makeEl("div", "assistant-card");
    const answer = makeEl("div", "answer-content");
    card.append(answer);
    body.append(card);
    article.append(avatar, body);
    els.messages.append(article);
    return { article, card, answer };
  }

  function showLoading(message) {
    const typing = makeEl("div", "typing");
    const dots = makeEl("span", "typing-dots");
    dots.setAttribute("aria-hidden", "true");
    dots.append(makeEl("span"), makeEl("span"), makeEl("span"));
    typing.append(dots, makeEl("span", "typing-label", "L'assistant répond…"));
    message.answer.classList.add("answer-content--loading");
    message.answer.replaceChildren(typing);
  }

  function appendAnswerText(container, text, sources) {
    const sourceIndices = new Set(
      sources.map((source, index) => Number(source && source.index) || index + 1),
    );
    const parts = String(text).split(/(\[\d+\]|\*\*[^*\n]+\*\*)/g);
    for (const part of parts) {
      if (!part) continue;
      const citation = part.match(/^\[(\d+)\]$/);
      if (citation && sourceIndices.has(Number(citation[1]))) {
        container.append(makeEl("span", "citation", part));
      } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        container.append(makeEl("strong", "", part.slice(2, -2)));
      } else {
        container.append(document.createTextNode(part));
      }
    }
  }

  function buildSources(sources) {
    const wrap = makeEl("div", "sources");
    wrap.append(makeEl("p", "sources-title", `Sources · ${sources.length}`));

    const list = makeEl("div", "source-list");
    sources.forEach((source, index) => {
      const item = source && typeof source === "object" ? source : {};
      const sourceIndex = Number(item.index) || index + 1;
      const filename = String(item.filename || "Document");
      const chunkIndex = Number(item.chunk_index);
      const excerptNumber = Number.isFinite(chunkIndex) ? chunkIndex + 1 : 1;
      const similarity = Number(item.similarity);
      const score = Number.isFinite(similarity)
        ? ` · ${Math.round(similarity * 100)} %`
        : "";

      const card = document.createElement("details");
      card.className = "source-card";
      if (sources.length === 1) card.open = true;

      const summary = document.createElement("summary");
      const chevron = makeEl("span", "source-chevron", "›");
      chevron.setAttribute("aria-hidden", "true");
      const file = makeEl("span", "source-file", filename);
      file.title = filename;
      summary.append(
        chevron,
        makeEl("span", "source-index", `[${sourceIndex}]`),
        file,
        makeEl("span", "source-stats", `Extrait ${excerptNumber}${score}`),
      );

      const excerpt = makeEl(
        "p",
        "source-excerpt",
        String(item.excerpt || "Extrait indisponible."),
      );
      card.append(summary, excerpt);
      list.append(card);
    });

    wrap.append(list);
    return wrap;
  }

  function renderAssistantMessage(message, data) {
    const sources = Array.isArray(data.sources) ? data.sources : [];
    message.answer.classList.remove("answer-content--loading");
    message.answer.replaceChildren();
    appendAnswerText(
      message.answer,
      String(data.answer || "Aucune réponse n'a été renvoyée."),
      sources,
    );

    const usage = data.usage && typeof data.usage === "object" ? data.usage : {};
    const inputTokens = Number(usage.input_tokens) || 0;
    const outputTokens = Number(usage.output_tokens) || 0;
    const cost = Number(usage.estimated_cost_usd) || 0;

    const meta = makeEl("div", "answer-meta");
    if (data.model) meta.append(makeEl("span", "model-tag", String(data.model)));
    meta.append(
      makeEl("span", "", `${numberFormatter.format(inputTokens)} tokens entrée`),
      makeEl("span", "", `${numberFormatter.format(outputTokens)} tokens sortie`),
      makeEl("span", "", `≈ ${costFormatter.format(cost)} estimé`),
    );
    message.card.append(meta);

    if (sources.length) message.card.append(buildSources(sources));
  }

  function showAssistantError(message, errorText) {
    message.card.classList.add("is-error");
    message.answer.classList.remove("answer-content--loading");
    message.answer.replaceChildren(
      makeEl("p", "error-title", "La requête n'a pas abouti."),
      makeEl("p", "error-detail", errorText || "Erreur inconnue."),
    );
  }

  function setAsking(asking) {
    state.asking = asking;
    els.askButton.disabled = asking;
    els.newChat.disabled = asking;
    els.askButton.classList.toggle("is-loading", asking);
    els.sendLabel.textContent = asking ? "Envoi…" : "Envoyer";
    els.askButton.setAttribute(
      "aria-label",
      asking ? "Envoi en cours" : "Envoyer le message",
    );
  }

  async function askQuestion(preset) {
    if (state.asking) return;
    const raw = typeof preset === "string" ? preset : els.question.value;
    const question = raw.trim();
    if (!question) {
      els.question.focus();
      return;
    }

    els.emptyState.hidden = true;
    if (typeof preset !== "string") {
      els.question.value = "";
      autoGrow();
    }

    appendUserMessage(question);
    const pending = createAssistantMessage();
    showLoading(pending);
    setAsking(true);
    scrollToLatest();

    const history = state.history.slice(-MAX_HISTORY_MESSAGES);
    try {
      const data = await api("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });
      const payload = data && typeof data === "object" ? data : {};
      renderAssistantMessage(pending, payload);
      const answer = String(payload.answer || "");
      if (answer) {
        state.history.push(
          { role: "user", content: question },
          { role: "assistant", content: answer },
        );
        if (state.history.length > MAX_HISTORY_MESSAGES) {
          state.history = state.history.slice(-MAX_HISTORY_MESSAGES);
        }
      }
    } catch (error) {
      showAssistantError(pending, error instanceof Error ? error.message : "");
    } finally {
      setAsking(false);
      scrollToLatest();
    }
  }

  function resetConversation() {
    if (state.asking) return;
    state.history = [];
    els.messages.replaceChildren();
    els.emptyState.hidden = false;
    els.question.value = "";
    autoGrow();
    els.question.focus();
  }

  /* ---------- Initialisation ---------- */

  async function checkHealth() {
    els.apiStatus.dataset.state = "checking";
    els.apiStatusLabel.textContent = "Vérification…";
    try {
      await api("/health");
      els.apiStatus.dataset.state = "online";
      els.apiStatusLabel.textContent = "En ligne";
    } catch {
      els.apiStatus.dataset.state = "offline";
      els.apiStatusLabel.textContent = "Hors ligne";
    }
  }

  function bindEvents() {
    setupDropzone();

    els.askForm.addEventListener("submit", (event) => {
      event.preventDefault();
      askQuestion();
    });

    els.question.addEventListener("input", autoGrow);
    els.question.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (!state.asking) els.askForm.requestSubmit();
      }
    });

    els.suggestions.addEventListener("click", (event) => {
      if (!(event.target instanceof Element)) return;
      const button = event.target.closest(".suggestion");
      if (!button) return;
      askQuestion(button.textContent.trim());
    });

    els.newChat.addEventListener("click", resetConversation);
  }

  function init() {
    Object.assign(els, {
      apiStatus: document.getElementById("api-status"),
      apiStatusLabel: document.getElementById("api-status-label"),
      docCount: document.getElementById("doc-count"),
      dropzone: document.getElementById("dropzone"),
      fileInput: document.getElementById("file-input"),
      uploadStatus: document.getElementById("upload-status"),
      docList: document.getElementById("doc-list"),
      emptyState: document.getElementById("empty-state"),
      messages: document.getElementById("messages"),
      suggestions: document.getElementById("suggestions"),
      askForm: document.getElementById("ask-form"),
      question: document.getElementById("question"),
      askButton: document.getElementById("ask-button"),
      sendLabel: document.getElementById("send-label"),
      newChat: document.getElementById("new-chat"),
    });

    bindEvents();
    setDocumentCount();
    renderDocumentsLoading();
    checkHealth();
    loadDocuments();
    autoGrow();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
