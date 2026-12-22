(function (root) {
  "use strict";

  var Core = root.LichCore;
  if (!Core) {
    return;
  }

  var STORAGE_API_URL_KEY = "lich.apiBaseUrl";
  var STORAGE_TOKEN_KEY = "lich.apiToken";
  var STORAGE_HISTORY_KEY = "lich.chatHistory";
  var HEALTH_POLL_INTERVAL_MS = 20000;
  var HEALTH_TIMEOUT_MS = 5000;

  var state = {
    apiUrl: null,
    apiToken: "",
    messages: [],
    health: {
      state: "unconfigured",
      label: "Sin configurar",
      detail: "Configura la URL del servidor",
      canSend: false,
    },
    isStreaming: false,
    abortController: null,
    cooldownUntilMs: 0,
    cooldownTimerId: null,
    healthTimerId: null,
  };

  var el = {
    statusBadge: document.getElementById("status-badge"),
    statusLabel: document.getElementById("status-label"),
    statusDetail: document.getElementById("status-detail"),
    refreshHealthBtn: document.getElementById("refresh-health-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    settingsBtn: document.getElementById("settings-btn"),
    alertBanner: document.getElementById("alert-banner"),
    alertText: document.getElementById("alert-text"),
    alertActionBtn: document.getElementById("alert-action-btn"),
    chatMessages: document.getElementById("chat-messages"),
    typingIndicator: document.getElementById("typing-indicator"),
    chatForm: document.getElementById("chat-form"),
    messageInput: document.getElementById("message-input"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    cooldownText: document.getElementById("cooldown-text"),
    charCount: document.getElementById("char-count"),
    settingsModal: document.getElementById("settings-modal"),
    closeSettingsBtn: document.getElementById("close-settings-btn"),
    settingsForm: document.getElementById("settings-form"),
    apiUrlInput: document.getElementById("api-url-input"),
    apiTokenInput: document.getElementById("api-token-input"),
    settingsError: document.getElementById("settings-error"),
    clearSettingsBtn: document.getElementById("clear-settings-btn"),
  };

  function safeStorageGet(storage, key) {
    try {
      return storage.getItem(key);
    } catch (_err) {
      return null;
    }
  }

  function safeStorageSet(storage, key, value) {
    try {
      storage.setItem(key, value);
    } catch (_err) {
      // Ignorar si el navegador bloquea almacenamiento en modo privado estricto.
    }
  }

  function safeStorageRemove(storage, key) {
    try {
      storage.removeItem(key);
    } catch (_err) {
      // Sin accion.
    }
  }

  function buildHeaders(includeJson) {
    var headers = {
      "ngrok-skip-browser-warning": "true",
    };
    if (includeJson) {
      headers["Content-Type"] = "application/json";
    }
    if (state.apiToken) {
      headers.Authorization = "Bearer " + state.apiToken;
    }
    return headers;
  }

  function saveSessionHistory() {
    safeStorageSet(
      window.sessionStorage,
      STORAGE_HISTORY_KEY,
      JSON.stringify(state.messages)
    );
  }

  function loadSessionHistory() {
    var raw = safeStorageGet(window.sessionStorage, STORAGE_HISTORY_KEY);
    if (!raw) {
      return [];
    }
    try {
      var parsed = JSON.parse(raw);
      return Core.trimHistory(parsed, 50);
    } catch (_err) {
      return [];
    }
  }

  function showAlert(message, actionLabel, onAction) {
    if (!message) {
      el.alertBanner.hidden = true;
      el.alertText.textContent = "";
      el.alertActionBtn.hidden = true;
      el.alertActionBtn.onclick = null;
      return;
    }
    el.alertText.textContent = message;
    el.alertBanner.hidden = false;
    if (actionLabel && typeof onAction === "function") {
      el.alertActionBtn.textContent = actionLabel;
      el.alertActionBtn.hidden = false;
      el.alertActionBtn.onclick = onAction;
    } else {
      el.alertActionBtn.hidden = true;
      el.alertActionBtn.onclick = null;
    }
  }

  function clearAlert() {
    showAlert("", "", null);
  }

  function updateComposerState() {
    var remainingCooldown = Math.max(
      0,
      Math.ceil((state.cooldownUntilMs - Date.now()) / 1000)
    );
    var inCooldown = remainingCooldown > 0;

    if (inCooldown) {
      el.cooldownText.textContent = "Espera " + remainingCooldown + " s para volver a enviar";
      el.cooldownText.hidden = false;
    } else {
      el.cooldownText.textContent = "";
      el.cooldownText.hidden = true;
    }

    el.sendBtn.hidden = state.isStreaming;
    el.stopBtn.hidden = !state.isStreaming;

    var hasText = Boolean(el.messageInput.value.trim());
    var canSendNow = Boolean(
      state.apiUrl &&
      !state.isStreaming &&
      !inCooldown &&
      hasText &&
      state.health.state !== "busy" &&
      state.health.state !== "ollama_down"
    );

    el.sendBtn.disabled = !canSendNow;
    el.messageInput.disabled = state.isStreaming;
    el.typingIndicator.hidden = !state.isStreaming;
    el.charCount.textContent =
      el.messageInput.value.length + " / " + Core.DEFAULT_MAX_MESSAGE_LENGTH;
  }

  function startCooldown(seconds) {
    var secs = Math.max(1, Math.ceil(seconds));
    state.cooldownUntilMs = Date.now() + secs * 1000;
    if (state.cooldownTimerId) {
      window.clearInterval(state.cooldownTimerId);
    }
    updateComposerState();
    state.cooldownTimerId = window.setInterval(function () {
      if (Date.now() >= state.cooldownUntilMs) {
        window.clearInterval(state.cooldownTimerId);
        state.cooldownTimerId = null;
        state.cooldownUntilMs = 0;
      }
      updateComposerState();
    }, 500);
  }

  function setHealthState(healthState) {
    state.health = healthState;
    el.statusBadge.setAttribute("data-state", healthState.state);
    el.statusLabel.textContent = healthState.label;
    el.statusDetail.textContent = healthState.detail ? "· " + healthState.detail : "";
    updateComposerState();
  }

  function createMessageNode(role, content, isCancelled) {
    var row = document.createElement("div");
    row.className = "message-row " + role;

    var bubble = document.createElement("div");
    bubble.className = "message-bubble" + (isCancelled ? " is-cancelled" : "");
    bubble.textContent = content;

    row.appendChild(bubble);
    return { row: row, bubble: bubble };
  }

  function renderMessages() {
    el.chatMessages.replaceChildren();
    if (state.messages.length === 0) {
      var empty = document.createElement("div");
      empty.className = "empty-state";

      var heading = document.createElement("h2");
      heading.textContent = "Bienvenido a L.I.C.H";

      var desc = document.createElement("p");
      desc.textContent = state.apiUrl
        ? "Escribe un mensaje para iniciar la conversación."
        : "Configura la URL del túnel para conectar con tu portátil.";

      empty.appendChild(heading);
      empty.appendChild(desc);
      el.chatMessages.appendChild(empty);
      return;
    }

    for (var i = 0; i < state.messages.length; i += 1) {
      var msg = state.messages[i];
      var node = createMessageNode(msg.role, msg.content, false);
      el.chatMessages.appendChild(node.row);
    }
    scrollToBottom();
  }

  function scrollToBottom() {
    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  }

  function autoResizeTextarea() {
    if (!el.messageInput.value) {
      el.messageInput.style.height = "";
      el.messageInput.style.overflowY = "hidden";
      return;
    }
    el.messageInput.style.height = "auto";
    var maxHeight = 136;
    var nextHeight = Math.min(el.messageInput.scrollHeight, maxHeight);
    el.messageInput.style.height = nextHeight + "px";
    el.messageInput.style.overflowY = el.messageInput.scrollHeight > maxHeight ? "auto" : "hidden";
  }

  function openSettingsModal(errorMessage) {
    el.apiUrlInput.value = state.apiUrl || "";
    el.apiTokenInput.value = state.apiToken || "";
    if (errorMessage) {
      el.settingsError.textContent = errorMessage;
      el.settingsError.hidden = false;
    } else {
      el.settingsError.textContent = "";
      el.settingsError.hidden = true;
    }
    el.settingsModal.hidden = false;
    el.apiUrlInput.focus();
  }

  function closeSettingsModal() {
    el.settingsModal.hidden = true;
    el.settingsError.hidden = true;
    el.settingsError.textContent = "";
  }

  async function checkHealth() {
    if (!state.apiUrl) {
      setHealthState(Core.classifyHealthState(null, false, false));
      return;
    }

    var controller = new AbortController();
    var timeoutId = window.setTimeout(function () {
      controller.abort();
    }, HEALTH_TIMEOUT_MS);

    try {
      var response = await window.fetch(state.apiUrl + "/health", {
        method: "GET",
        headers: buildHeaders(false),
        signal: controller.signal,
      });
      if (!response.ok) {
        setHealthState(Core.classifyHealthState(null, true, true));
        return;
      }
      var payload = await response.json();
      setHealthState(Core.classifyHealthState(payload, true, false));
    } catch (_err) {
      setHealthState(Core.classifyHealthState(null, true, true));
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  function stopHealthPolling() {
    if (state.healthTimerId) {
      window.clearInterval(state.healthTimerId);
      state.healthTimerId = null;
    }
  }

  function startHealthPolling() {
    stopHealthPolling();
    if (document.hidden || !state.apiUrl) {
      return;
    }
    state.healthTimerId = window.setInterval(function () {
      if (!document.hidden && !state.isStreaming) {
        checkHealth();
      }
    }, HEALTH_POLL_INTERVAL_MS);
  }

  async function readErrorPayload(response) {
    try {
      return await response.json();
    } catch (_err) {
      return null;
    }
  }

  async function sendMessage(text) {
    if (!state.apiUrl) {
      openSettingsModal("Configura primero la URL del servidor.");
      return;
    }

    clearAlert();
    var historyToSend = Core.trimHistory(state.messages, Core.DEFAULT_MAX_HISTORY);

    state.messages.push({ role: "user", content: text });
    saveSessionHistory();
    renderMessages();

    el.messageInput.value = "";
    autoResizeTextarea();

    var assistantNode = createMessageNode("assistant", "", false);
    el.chatMessages.appendChild(assistantNode.row);
    scrollToBottom();

    var controller = new AbortController();
    state.abortController = controller;
    state.isStreaming = true;
    updateComposerState();

    var assistantText = "";
    var parser = Core.createSseParser();
    var decoder = new TextDecoder("utf-8");
    var completedNormally = false;
    var receivedErrorEvent = false;

    function processEvents(events) {
      for (var i = 0; i < events.length; i += 1) {
        var evt = events[i];
        if (evt.event === "token" && evt.data && typeof evt.data.content === "string") {
          if (!assistantText) {
            el.typingIndicator.hidden = true;
          }
          assistantText += evt.data.content;
          assistantNode.bubble.textContent = assistantText;
          scrollToBottom();
        } else if (evt.event === "error") {
          receivedErrorEvent = true;
          var errMsg = evt.data && evt.data.error
            ? String(evt.data.error)
            : "Error al generar la respuesta.";
          showAlert(errMsg, "Reintentar estado", function () {
            checkHealth();
          });
        } else if (evt.event === "done") {
          completedNormally = true;
        }
      }
    }

    try {
      var response = await window.fetch(state.apiUrl + "/chat", {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify({
          message: text,
          history: historyToSend,
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        var errBody = await readErrorPayload(response);
        var serverMsg = errBody && errBody.error ? String(errBody.error) : null;
        assistantNode.row.remove();

        if (response.status === 401) {
          showAlert(
            serverMsg || "Token no válido o ausente.",
            "Configurar token",
            function () {
              openSettingsModal("Introduce el token compartido correcto.");
            }
          );
        } else if (response.status === 429 || response.status === 503) {
          var retrySecs = Core.parseRetryAfterSeconds(
            response.headers.get("Retry-After"),
            5
          );
          startCooldown(retrySecs);
          showAlert(
            (serverMsg || "Servidor ocupado o límite alcanzado.") +
              " Espera " +
              retrySecs +
              " s."
          );
          if (response.status === 503) {
            checkHealth();
          }
        } else {
          showAlert(serverMsg || "No se pudo completar la petición (HTTP " + response.status + ").");
        }
        return;
      }

      if (!response.body || typeof response.body.getReader !== "function") {
        assistantNode.row.remove();
        showAlert("El navegador no soporta lectura progresiva de stream.");
        return;
      }

      var reader = response.body.getReader();
      while (true) {
        var chunk = await reader.read();
        if (chunk.done) {
          break;
        }
        var decoded = decoder.decode(chunk.value, { stream: true });
        processEvents(parser.feed(decoded));
      }
      var finalDecoded = decoder.decode();
      if (finalDecoded) {
        processEvents(parser.feed(finalDecoded));
      }
      processEvents(parser.finish());

      if (assistantText.trim()) {
        state.messages.push({ role: "assistant", content: assistantText });
        saveSessionHistory();
      } else if (!receivedErrorEvent && !completedNormally) {
        assistantNode.row.remove();
        showAlert("La conexión se cerró sin recibir respuesta.");
      } else if (!assistantText.trim()) {
        assistantNode.row.remove();
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        if (assistantText.trim()) {
          assistantNode.bubble.classList.add("is-cancelled");
          state.messages.push({ role: "assistant", content: assistantText });
          saveSessionHistory();
        } else {
          assistantNode.row.remove();
        }
        showAlert("Generación detenida por el usuario.");
      } else {
        assistantNode.row.remove();
        setHealthState(Core.classifyHealthState(null, true, true));
        showAlert(
          "No se pudo conectar con el portátil.",
          "Reintentar",
          function () {
            checkHealth();
          }
        );
      }
    } finally {
      state.isStreaming = false;
      state.abortController = null;
      updateComposerState();
      checkHealth();
    }
  }

  function applyHashApiConfig(isLiveHashChange) {
    var hashResult = Core.extractApiUrlFromHash(window.location.hash);
    if (!hashResult.found) {
      return false;
    }

    var cleanUrl =
      window.location.pathname +
      window.location.search +
      hashResult.cleanedHash;
    window.history.replaceState(null, "", cleanUrl);

    if (hashResult.apiUrl) {
      state.apiUrl = hashResult.apiUrl;
      safeStorageSet(window.localStorage, STORAGE_API_URL_KEY, hashResult.apiUrl);
      if (isLiveHashChange) {
        closeSettingsModal();
        clearAlert();
        renderMessages();
        checkHealth();
        startHealthPolling();
      }
      return true;
    }

    var invalidMsg = "La URL recibida en el enlace no es válida.";
    if (isLiveHashChange) {
      openSettingsModal(invalidMsg);
    } else {
      showAlert(invalidMsg, "Configurar", function () {
        openSettingsModal("Introduce una URL válida (http:// o https://).");
      });
    }
    return true;
  }

  function bootstrapConfigFromHashAndStorage() {
    applyHashApiConfig(false);

    if (!state.apiUrl) {
      var savedUrl = safeStorageGet(window.localStorage, STORAGE_API_URL_KEY);
      state.apiUrl = Core.normalizeApiBaseUrl(savedUrl);
    }

    var savedToken = safeStorageGet(window.sessionStorage, STORAGE_TOKEN_KEY);
    state.apiToken = typeof savedToken === "string" ? savedToken : "";
    state.messages = loadSessionHistory();
  }

  function bindEvents() {
    el.chatForm.addEventListener("submit", function (event) {
      event.preventDefault();
      var text = el.messageInput.value.trim();
      if (!text || el.sendBtn.disabled) {
        return;
      }
      sendMessage(text);
    });

    el.messageInput.addEventListener("input", function () {
      autoResizeTextarea();
      updateComposerState();
    });

    el.messageInput.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!el.sendBtn.disabled) {
          el.chatForm.requestSubmit();
        }
      }
    });

    el.stopBtn.addEventListener("click", function () {
      if (state.abortController) {
        state.abortController.abort();
      }
    });

    el.refreshHealthBtn.addEventListener("click", function () {
      checkHealth();
    });

    el.newChatBtn.addEventListener("click", function () {
      if (state.abortController) {
        state.abortController.abort();
      }
      state.messages = [];
      safeStorageRemove(window.sessionStorage, STORAGE_HISTORY_KEY);
      clearAlert();
      renderMessages();
      updateComposerState();
    });

    el.settingsBtn.addEventListener("click", function () {
      openSettingsModal("");
    });

    el.closeSettingsBtn.addEventListener("click", function () {
      closeSettingsModal();
    });

    el.settingsModal.addEventListener("click", function (event) {
      if (event.target === el.settingsModal) {
        closeSettingsModal();
      }
    });

    el.settingsForm.addEventListener("submit", function (event) {
      event.preventDefault();
      var normalized = Core.normalizeApiBaseUrl(el.apiUrlInput.value);
      if (!normalized) {
        el.settingsError.textContent = "Introduce una URL válida que empiece por http:// o https://.";
        el.settingsError.hidden = false;
        return;
      }

      var tokenValue = el.apiTokenInput.value.trim();
      state.apiUrl = normalized;
      state.apiToken = tokenValue;

      safeStorageSet(window.localStorage, STORAGE_API_URL_KEY, normalized);
      if (tokenValue) {
        safeStorageSet(window.sessionStorage, STORAGE_TOKEN_KEY, tokenValue);
      } else {
        safeStorageRemove(window.sessionStorage, STORAGE_TOKEN_KEY);
      }

      closeSettingsModal();
      clearAlert();
      renderMessages();
      checkHealth();
      startHealthPolling();
    });

    el.clearSettingsBtn.addEventListener("click", function () {
      state.apiUrl = null;
      state.apiToken = "";
      safeStorageRemove(window.localStorage, STORAGE_API_URL_KEY);
      safeStorageRemove(window.sessionStorage, STORAGE_TOKEN_KEY);
      el.apiUrlInput.value = "";
      el.apiTokenInput.value = "";
      stopHealthPolling();
      setHealthState(Core.classifyHealthState(null, false, false));
      renderMessages();
    });

    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        stopHealthPolling();
      } else if (state.apiUrl) {
        checkHealth();
        startHealthPolling();
      }
    });

    window.addEventListener("hashchange", function () {
      applyHashApiConfig(true);
    });
  }

  function init() {
    bootstrapConfigFromHashAndStorage();
    bindEvents();
    renderMessages();
    updateComposerState();

    if (state.apiUrl) {
      checkHealth();
      startHealthPolling();
    } else {
      setHealthState(Core.classifyHealthState(null, false, false));
      openSettingsModal("");
    }
  }

  init();
})(window);
