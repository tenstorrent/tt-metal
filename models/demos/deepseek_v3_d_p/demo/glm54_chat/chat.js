// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
"use strict";
const $ = (id) => document.getElementById(id);
const main = document.querySelector("main");
const model = "glm-5.4-preview";
const messages = [];
let key = "",
  controller = null,
  pending = false;

// The small isometric illustration shows the 8 by 4 mesh, with one highlighted row.
for (let i = 0; i < 8; i++) {
  for (let j = 0; j < 4; j++) {
    const x = 174 + (i - j) * 23,
      y = 14 + (i + j) * 12.5;
    const top = i === 4 ? "#96efab" : ["#388477", "#2b786e", "#145c56", "#0d4f4b"][(i + j) % 4];
    $("chips").insertAdjacentHTML(
      "beforeend",
      '<g transform="translate(' +
        x +
        " " +
        y +
        ')">' +
        '<path d="M-20 0 0 10 20 0V8L0 18 -20 8Z" fill="#103b3a"/>' +
        '<path d="M-20 0 0 10V18L-20 8Z" fill="#21635c"/>' +
        '<path d="M-20 0 0 -10 20 0 0 10Z" fill="' +
        top +
        '" stroke="#9ec8b8" stroke-width=".7"/>' +
        '<path d="M-12 0 0 -6 12 0 0 6Z" fill="none" stroke="#d4fbe2" opacity=".58"/>' +
        '<path d="M-17 7 -12 9.5" stroke="#98ecbf" stroke-width="1.4"/></g>',
    );
  }
}

async function statusCheck() {
  let state = "offline";
  try {
    state = (await (await fetch("/health")).json()).status;
  } catch {}
  $("health").dataset.state = state;
  $("health").textContent = {
    ready: "Online",
    busy: controller ? "Generating" : "Busy",
    starting: "Warming up",
    offline: "Offline",
  }[state];
}
statusCheck();
setInterval(statusCheck, 12000);

$("sample").textContent = [
  "import os, ssl, httpx",
  "from openai import OpenAI",
  "",
  'tls = ssl.create_default_context(cafile="glm54.pem")',
  "client = OpenAI(",
  '    base_url="' + location.origin + '/v1",',
  '    api_key=os.environ["GLM54_KEY"],',
  "    http_client=httpx.Client(verify=tls),",
  ")",
  "response = client.chat.completions.create(",
  '    model="' + model + '",',
  '    messages=[{"role": "user", "content": "Hello!"}],',
  "    max_tokens=96, temperature=0,",
  ")",
  "print(response.choices[0].message.content)",
].join("\n");

$("api").onclick = () => $("docs").showModal();
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("sample").textContent);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Select text to copy";
  }
  setTimeout(() => ($("copy").textContent = "Copy Python"), 2000);
};
document.querySelectorAll("[data-close]").forEach((el) => (el.onclick = () => el.closest("dialog").close()));
function login(submit) {
  pending = submit;
  $("incorrect").textContent = "";
  $("login").showModal();
  $("key").focus();
}
$("login").onclose = () => ($("key").value = "");
$("access").onclick = () => login(false);
const auth = (value) => ({ Authorization: "Bearer " + value, "Content-Type": "application/json" });
$("unlock").onsubmit = async (e) => {
  e.preventDefault();
  const value = $("key").value.trim();
  try {
    const res = await fetch("/v1/models", { headers: auth(value) });
    if (!res.ok) {
      $("incorrect").textContent = "Check the key and try again.";
      return;
    }
    key = value;
    $("access").querySelector("span").textContent = "Connected";
    $("login").close();
    if (pending) $("composer").requestSubmit();
  } catch {
    $("incorrect").textContent = "Cannot connect to the server.";
  }
};

function bubble(role, text) {
  const el = document.createElement("article");
  el.className = role;
  el.textContent = text;
  $("history").append(el);
  main.scrollTop = main.scrollHeight;
  return el;
}
// Treat all generated text as data. Only create fixed tags for emphasis and inline code.
function showReply(el, text) {
  if (text.includes("```")) {
    el.textContent = text;
    return;
  }
  el.replaceChildren();
  let start = 0;
  for (const match of text.matchAll(/\*\*([^*\n]+)\*\*|`([^`\n]+)`/g)) {
    el.append(text.slice(start, match.index));
    const tag = document.createElement(match[1] ? "strong" : "code");
    tag.textContent = match[1] || match[2];
    el.append(tag);
    start = match.index + match[0].length;
  }
  el.append(text.slice(start));
}

function emptyState() {
  $("history").hidden = !messages.length;
  $("intro").hidden = !!messages.length;
}
$("reset").onclick = () => {
  messages.length = 0;
  $("history").replaceChildren();
  $("notice").textContent = $("prompt").value = "";
  emptyState();
  $("prompt").focus();
};
document.querySelectorAll("#examples button").forEach(
  (el) =>
    (el.onclick = () => {
      $("prompt").value = el.textContent;
      $("composer").requestSubmit();
    }),
);
$("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) $("composer").requestSubmit();
  }
};

function running(state) {
  $("send").classList.toggle("stop", state);
  $("send").ariaLabel = $("send").title = state ? "Stop" : "Send";
  $("reset").disabled = $("access").disabled = state;
  $("prompt").readOnly = state;
  if (state) $("health").textContent = "Generating";
  else statusCheck();
}

$("composer").onsubmit = async (e) => {
  e.preventDefault();
  if (controller) {
    controller.abort();
    return;
  }
  const prompt = $("prompt").value.trim();
  if (!prompt) {
    $("prompt").focus();
    return;
  }
  if (!key) {
    login(true);
    return;
  }
  controller = new AbortController();
  running(true);
  $("notice").textContent = $("prompt").value = "";
  messages.push({ role: "user", content: prompt });
  emptyState();
  const user = bubble("user", prompt);
  const reply = bubble("assistant", "");
  let result = "",
    finish = "",
    usage,
    done = false;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: auth(key),
      signal: controller.signal,
      body: JSON.stringify({
        model,
        messages,
        stream: true,
        stream_options: { include_usage: true },
        max_tokens: Number($("limit").value),
      }),
    });
    if (!response.ok) {
      if (response.status === 401) {
        key = "";
        $("access").querySelector("span").textContent = "Access key";
      }
      throw new Error((await response.json()).error.message);
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (!done) {
      const part = await reader.read();
      if (part.done) throw new Error("Server disconnected.");
      buffer += part.value;
      const lines = buffer.split("\n\n");
      buffer = lines.pop();
      for (const line of lines) {
        const payload = line.slice(6);
        if (payload === "[DONE]") {
          done = true;
          break;
        }
        const event = JSON.parse(payload);
        if (event.error) throw new Error(event.error.message);
        if (event.usage) usage = event.usage;
        const choice = event.choices[0];
        if (!choice) continue;
        const nearEnd = main.scrollHeight - main.scrollTop - main.clientHeight < 100;
        result += choice.delta.content || "";
        if (choice.delta.content) showReply(reply, result);
        if (choice.finish_reason) finish = choice.finish_reason;
        if (nearEnd) main.scrollTop = main.scrollHeight;
      }
    }
    if (!result.trim()) throw new Error("No text returned. Try a different prompt.");
  } catch (err) {
    if (err.name !== "AbortError") $("notice").textContent = err.message;
    finish = "stopped";
  } finally {
    if (result.trim()) {
      messages.push({ role: "assistant", content: result });
      const info = document.createElement("small");
      info.textContent =
        (usage ? usage.completion_tokens + " tokens · " : "") +
        ({ length: "Output limit reached", stop: "Complete", stopped: "Stopped" }[finish] || "");
      reply.append(info);
      if (main.scrollHeight - main.scrollTop - main.clientHeight < 100) main.scrollTop = main.scrollHeight;
    } else {
      user.remove();
      reply.remove();
      messages.pop();
      emptyState();
      $("prompt").value = prompt;
    }
    controller = null;
    running(false);
    $("prompt").focus();
  }
};
