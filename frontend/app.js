/* Vega chat UI: conversation state, API calls and a small safe Markdown renderer. */

(() => {
  "use strict";

  const els = {
    thread: document.getElementById("thread"),
    empty: document.getElementById("empty"),
    form: document.getElementById("composer"),
    input: document.getElementById("input"),
    send: document.getElementById("send"),
    newChat: document.getElementById("new-chat"),
    status: document.getElementById("status"),
  };

  const state = {
    conversationId: readStoredId(),
    sending: false,
  };

  // ------------------------------------------------------------ utilities

  function readStoredId() {
    try {
      return sessionStorage.getItem("vega:conversation");
    } catch {
      return null;
    }
  }

  function storeId(id) {
    try {
      if (id) sessionStorage.setItem("vega:conversation", id);
      else sessionStorage.removeItem("vega:conversation");
    } catch {
      /* storage unavailable: conversation just won't survive a reload */
    }
  }

  function setConversationId(id) {
    state.conversationId = id;
    storeId(id);
  }

  function escapeHtml(value) {
    return value.replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[char]);
  }

  function capitalize(value) {
    return value ? value[0].toUpperCase() + value.slice(1) : value;
  }

  function hideEmptyState() {
    els.empty.hidden = true;
  }

  function showEmptyState() {
    els.empty.hidden = false;
  }

  function scrollToBottom() {
    els.thread.scrollTop = els.thread.scrollHeight;
  }

  // ---------------------------------------------------------------- API

  async function api(path, options = {}) {
    let response;
    try {
      response = await fetch(path, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
    } catch {
      const error = new Error("Cannot reach the server. Is the backend running?");
      error.status = 0;
      throw error;
    }

    let body = null;
    try {
      body = await response.json();
    } catch {
      /* empty or non-JSON body */
    }

    if (!response.ok) {
      const error = new Error(detailFrom(body) || `Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    return body;
  }

  function detailFrom(body) {
    if (!body || body.detail == null) return null;
    const { detail } = body;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg || JSON.stringify(item)).join(" ");
    }
    return JSON.stringify(detail);
  }

  // ------------------------------------------------------- Markdown render

  function renderMarkdown(raw) {
    const codeBlocks = [];
    const inlineCode = [];

    let text = escapeHtml(raw);

    // Fenced code blocks first, so their contents are never formatted.
    text = text.replace(/```([\w+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const index = codeBlocks.push(
        `<pre><code${lang ? ` class="lang-${lang}"` : ""}>${code.replace(/\n$/, "")}</code></pre>`
      ) - 1;
      return `\n\u0000${index}\u0000\n`;
    });

    // Inline code to placeholders.
    text = text.replace(/`([^`\n]+)`/g, (_, code) => {
      const index = inlineCode.push(`<code>${code}</code>`) - 1;
      return `\u0001${index}\u0001`;
    });

    text = text
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*\w])\*([^*\n]+)\*/g, "$1<em>$2</em>")
      .replace(/~~([^~\n]+)~~/g, "<del>$1</del>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

    text = text.replace(/\u0001(\d+)\u0001/g, (_, index) => inlineCode[Number(index)]);

    const lines = text.split("\n");
    const out = [];
    let listType = null;
    let paragraph = [];

    const flushParagraph = () => {
      if (paragraph.length) {
        out.push(`<p>${paragraph.join("<br>")}</p>`);
        paragraph = [];
      }
    };
    const closeList = () => {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const codeMatch = trimmed.match(/^\u0000(\d+)\u0000$/);

      if (codeMatch) {
        flushParagraph();
        closeList();
        out.push(codeBlocks[Number(codeMatch[1])]);
        continue;
      }
      if (!trimmed) {
        flushParagraph();
        closeList();
        continue;
      }

      const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        flushParagraph();
        closeList();
        const level = Math.min(heading[1].length + 2, 6);
        out.push(`<h${level}>${heading[2]}</h${level}>`);
        continue;
      }

      const quote = trimmed.match(/^&gt;\s?(.*)$/);
      if (quote) {
        flushParagraph();
        closeList();
        out.push(`<blockquote>${quote[1]}</blockquote>`);
        continue;
      }

      const unordered = trimmed.match(/^[-*]\s+(.*)$/);
      const ordered = trimmed.match(/^\d+[.)]\s+(.*)$/);
      if (unordered || ordered) {
        flushParagraph();
        const type = unordered ? "ul" : "ol";
        if (listType !== type) {
          closeList();
          out.push(`<${type}>`);
          listType = type;
        }
        out.push(`<li>${(unordered || ordered)[1]}</li>`);
        continue;
      }

      closeList();
      paragraph.push(trimmed);
    }

    flushParagraph();
    closeList();
    return out.join("\n");
  }

  // -------------------------------------------------------- Message views

  function addUserMessage(content) {
    const wrap = document.createElement("article");
    wrap.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = content;
    wrap.append(bubble);
    els.thread.append(wrap);
    scrollToBottom();
  }

  function addAssistantMessage(content) {
    const wrap = document.createElement("article");
    wrap.className = "msg assistant";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.textContent = "V";
    avatar.setAttribute("aria-hidden", "true");

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = renderMarkdown(content);

    wrap.append(avatar, bubble);
    els.thread.append(wrap);
    scrollToBottom();
  }

  function showTyping() {
    const wrap = document.createElement("article");
    wrap.className = "msg assistant typing";
    wrap.innerHTML =
      '<div class="msg-avatar" aria-hidden="true">V</div>' +
      '<div class="bubble" aria-label="Vega is typing">' +
      '<span class="dot"></span><span class="dot"></span><span class="dot"></span>' +
      "</div>";
    els.thread.append(wrap);
    scrollToBottom();
    return wrap;
  }

  function addContextNote(context) {
    let text = null;
    if (context.strategy === "summarize") {
      const count = context.messages_folded;
      text = `Context window: ${count} older message${count === 1 ? "" : "s"} folded into the running summary`;
    } else if (context.strategy === "truncate") {
      text = "Context window: oldest messages trimmed";
    }
    if (!text) return;

    const note = document.createElement("div");
    note.className = "context-note";
    note.textContent = text;
    els.thread.append(note);
  }

  function addErrorMessage(message, retry) {
    const wrap = document.createElement("article");
    wrap.className = "msg error";

    const card = document.createElement("div");
    card.className = "error-card";

    const text = document.createElement("span");
    text.textContent = message;

    const button = document.createElement("button");
    button.type = "button";
    button.className = "retry";
    button.textContent = "Retry";
    button.addEventListener("click", () => {
      wrap.remove();
      retry();
    });

    card.append(text, button);
    wrap.append(card);
    els.thread.append(wrap);
    scrollToBottom();
  }

  function clearThread() {
    els.thread.querySelectorAll(".msg, .context-note").forEach((node) => node.remove());
    showEmptyState();
  }

  // ------------------------------------------------------------ Chat flow

  async function sendMessage(text, { appendUser = true } = {}) {
    const content = text;
    if (!content.trim() || state.sending) return;

    state.sending = true;
    updateSendState();
    hideEmptyState();

    if (appendUser) addUserMessage(content);
    const typing = showTyping();

    try {
      let data;
      try {
        data = await postChat(content);
      } catch (error) {
        // The stored conversation may have expired (server restart / eviction).
        if (error.status === 404 && state.conversationId) {
          setConversationId(null);
          data = await postChat(content);
        } else {
          throw error;
        }
      }

      setConversationId(data.conversation_id);
      typing.remove();
      addAssistantMessage(data.reply);
      if (data.context) addContextNote(data.context);
    } catch (error) {
      typing.remove();
      addErrorMessage(error.message || "Something went wrong.", () =>
        sendMessage(content, { appendUser: false })
      );
    } finally {
      state.sending = false;
      updateSendState();
    }
  }

  function postChat(message) {
    return api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        conversation_id: state.conversationId,
      }),
    });
  }

  async function restoreConversation() {
    if (!state.conversationId) return;
    try {
      const conversation = await api(`/api/conversations/${state.conversationId}`);
      if (!conversation.messages.length) return;
      hideEmptyState();
      for (const message of conversation.messages) {
        if (message.role === "user") addUserMessage(message.content);
        else addAssistantMessage(message.content);
      }
    } catch (error) {
      if (error.status === 404) setConversationId(null);
    }
  }

  async function loadHealth() {
    try {
      const health = await api("/api/health");
      if (health.api_key_configured) {
        els.status.textContent = `${capitalize(health.provider)} · ${health.model}`;
        els.status.dataset.state = "ok";
      } else {
        els.status.textContent = "No API key configured";
        els.status.dataset.state = "warn";
      }
    } catch {
      els.status.textContent = "Backend offline";
      els.status.dataset.state = "warn";
    }
  }

  // ---------------------------------------------------------------- Input

  function updateSendState() {
    els.send.disabled = state.sending || !els.input.value.trim();
  }

  function autoResize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 180)}px`;
  }

  function submitFromInput() {
    const text = els.input.value;
    if (!text.trim() || state.sending) return;
    els.input.value = "";
    autoResize();
    updateSendState();
    sendMessage(text);
  }

  // --------------------------------------------------------------- Wiring

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitFromInput();
  });

  els.input.addEventListener("input", () => {
    autoResize();
    updateSendState();
  });

  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      submitFromInput();
    }
  });

  els.newChat.addEventListener("click", () => {
    setConversationId(null);
    clearThread();
    els.input.focus();
  });

  els.empty.addEventListener("click", (event) => {
    const chip = event.target.closest(".chip");
    if (!chip || state.sending) return;
    hideEmptyState();
    sendMessage(chip.dataset.prompt);
  });

  els.input.focus();
  updateSendState();
  loadHealth();
  restoreConversation();
})();
