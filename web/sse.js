(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.LichCore = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var DEFAULT_MAX_HISTORY = 8;
  var DEFAULT_MAX_MESSAGE_LENGTH = 2000;

  function normalizeApiBaseUrl(rawUrl) {
    if (typeof rawUrl !== "string") {
      return null;
    }
    var trimmed = rawUrl.trim();
    if (!trimmed) {
      return null;
    }
    try {
      var parsed = new URL(trimmed);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        return null;
      }
      if (parsed.username || parsed.password) {
        return null;
      }
      var cleanPath = parsed.pathname.replace(/\/+$/, "");
      return parsed.origin + cleanPath;
    } catch (_err) {
      return null;
    }
  }

  function extractApiUrlFromHash(hash) {
    if (typeof hash !== "string" || !hash) {
      return { found: false, apiUrl: null, cleanedHash: "" };
    }
    var raw = hash.charAt(0) === "#" ? hash.slice(1) : hash;
    var params = new URLSearchParams(raw);
    if (!params.has("api")) {
      return {
        found: false,
        apiUrl: null,
        cleanedHash: hash.charAt(0) === "#" ? hash : "#" + hash,
      };
    }

    var rawApi = params.get("api") || "";
    var apiUrl = normalizeApiBaseUrl(rawApi);
    params.delete("api");
    var remaining = params.toString();

    return {
      found: true,
      apiUrl: apiUrl,
      cleanedHash: remaining ? "#" + remaining : "",
    };
  }

  function trimHistory(history, maxMessages) {
    var limit = typeof maxMessages === "number" && maxMessages >= 0
      ? Math.floor(maxMessages)
      : DEFAULT_MAX_HISTORY;

    if (!Array.isArray(history) || limit === 0) {
      return [];
    }

    var valid = [];
    for (var i = 0; i < history.length; i += 1) {
      var item = history[i];
      if (!item || (item.role !== "user" && item.role !== "assistant")) {
        continue;
      }
      if (typeof item.content !== "string" || !item.content.trim()) {
        continue;
      }
      valid.push({
        role: item.role,
        content: item.content.slice(0, DEFAULT_MAX_MESSAGE_LENGTH),
      });
    }

    if (valid.length <= limit) {
      return valid;
    }
    return valid.slice(valid.length - limit);
  }

  function parseRetryAfterSeconds(headerValue, fallbackSeconds) {
    var fallback = typeof fallbackSeconds === "number" && fallbackSeconds >= 1
      ? Math.ceil(fallbackSeconds)
      : 5;

    if (typeof headerValue !== "string" || !headerValue.trim()) {
      return fallback;
    }
    var trimmed = headerValue.trim();
    if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
      var numeric = Number(trimmed);
      if (Number.isFinite(numeric)) {
        return Math.max(1, Math.ceil(numeric));
      }
    }

    var targetTime = Date.parse(trimmed);
    if (Number.isFinite(targetTime)) {
      var diffSeconds = (targetTime - Date.now()) / 1000;
      return Math.max(1, Math.ceil(diffSeconds));
    }

    return fallback;
  }

  function classifyHealthState(healthPayload, hasApiUrl, networkError) {
    if (!hasApiUrl) {
      return {
        state: "unconfigured",
        label: "Sin configurar",
        detail: "Configura la URL del servidor",
        canSend: false,
      };
    }

    if (networkError || !healthPayload || healthPayload.status !== "ok") {
      return {
        state: "offline",
        label: "Desconectado",
        detail: "Portátil apagado o inaccesible",
        canSend: false,
      };
    }

    if (healthPayload.busy) {
      return {
        state: "busy",
        label: "Ocupado",
        detail: "Atendiendo otra petición",
        canSend: false,
      };
    }

    if (!healthPayload.ollama_ok) {
      return {
        state: "ollama_down",
        label: "Motor inactivo",
        detail: "Ollama no responde en el portátil",
        canSend: false,
      };
    }

    return {
      state: "online",
      label: "En línea",
      detail: healthPayload.model ? "Modelo: " + healthPayload.model : "Listo para chatear",
      canSend: true,
    };
  }

  function createSseParser() {
    var buffer = "";

    function parseFrame(rawFrame) {
      var lines = rawFrame.split("\n");
      var eventName = "message";
      var dataLines = [];

      for (var i = 0; i < lines.length; i += 1) {
        var line = lines[i];
        if (!line || line.charAt(0) === ":") {
          continue;
        }

        var colonIdx = line.indexOf(":");
        var field;
        var value;
        if (colonIdx === -1) {
          field = line;
          value = "";
        } else {
          field = line.slice(0, colonIdx);
          value = line.slice(colonIdx + 1);
          if (value.charAt(0) === " ") {
            value = value.slice(1);
          }
        }

        if (field === "event") {
          eventName = value || "message";
        } else if (field === "data") {
          dataLines.push(value);
        }
      }

      if (dataLines.length === 0) {
        return null;
      }

      var rawData = dataLines.join("\n");
      try {
        return {
          event: eventName,
          data: JSON.parse(rawData),
        };
      } catch (_err) {
        return {
          event: eventName,
          data: { raw: rawData },
        };
      }
    }

    function drainBuffer() {
      var events = [];
      var idx = buffer.indexOf("\n\n");
      while (idx !== -1) {
        var rawFrame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        var parsed = parseFrame(rawFrame);
        if (parsed) {
          events.push(parsed);
        }
        idx = buffer.indexOf("\n\n");
      }
      return events;
    }

    function feed(chunk) {
      if (chunk === null || chunk === undefined) {
        return [];
      }
      buffer = (buffer + String(chunk))
        .replace(/\r\n/g, "\n")
        .replace(/\r(?!$)/g, "\n");
      return drainBuffer();
    }

    function finish() {
      if (!buffer) {
        return [];
      }
      buffer = buffer.replace(/\r/g, "\n");
      var events = drainBuffer();
      if (buffer.trim()) {
        var tail = parseFrame(buffer);
        if (tail) {
          events.push(tail);
        }
      }
      buffer = "";
      return events;
    }

    return {
      feed: feed,
      finish: finish,
    };
  }

  return {
    DEFAULT_MAX_HISTORY: DEFAULT_MAX_HISTORY,
    DEFAULT_MAX_MESSAGE_LENGTH: DEFAULT_MAX_MESSAGE_LENGTH,
    normalizeApiBaseUrl: normalizeApiBaseUrl,
    extractApiUrlFromHash: extractApiUrlFromHash,
    trimHistory: trimHistory,
    parseRetryAfterSeconds: parseRetryAfterSeconds,
    classifyHealthState: classifyHealthState,
    createSseParser: createSseParser,
  };
});
