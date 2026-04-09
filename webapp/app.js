const chatForm = document.getElementById("chat-form");
const imageForm = document.getElementById("image-form");
const chatModel = document.getElementById("chat-model");
const imageModel = document.getElementById("image-model");
const chatPrompt = document.getElementById("chat-prompt");
const chatSystem = document.getElementById("chat-system");
const chatLog = document.getElementById("chat-log");
const imagePrompt = document.getElementById("image-prompt");
const imageWidth = document.getElementById("image-width");
const imageHeight = document.getElementById("image-height");
const imageSteps = document.getElementById("image-steps");
const imageStatus = document.getElementById("image-status");
const imagePreview = document.getElementById("image-preview");
const sourceCard = document.getElementById("source-card");

function normalizeModelPath(value) {
  const v = (value || "").trim();
  if (v.toLowerCase().includes("your_model")) {
    return "";
  }
  return v;
}

function appendBubble(role, text) {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  div.textContent = text;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data.ok) {
    throw new Error(data.error || `Server error: ${response.status}`);
  }
  return data;
}

async function loadSourceInfo() {
  try {
    const response = await fetch("/api/info");
    const data = await response.json();
    if (!data.ok) {
      sourceCard.textContent = "Manba ma'lumoti olinmadi.";
      return;
    }

    const llmInfo = data.llm_model.configured
      ? `${data.llm_model.path} (${data.llm_model.exists ? "ok" : "yo'q"})`
      : "sozlanmagan";
    const imgInfo = data.image_model.configured
      ? `${data.image_model.path} (${data.image_model.exists ? "ok" : "yo'q"})`
      : "sozlanmagan";

    if (data.llm_model?.configured && !(data.llm_model.path || "").includes("your_model")) {
      chatModel.value = data.llm_model.path || "";
    }
    if (data.image_model?.configured && !(data.image_model.path || "").includes("your_model")) {
      imageModel.value = data.image_model.path || "";
    }
    if ((!chatModel.value || chatModel.value.includes("your_model")) && data.llm_candidates?.length) {
      chatModel.value = data.llm_candidates[0];
    }
    if ((!imageModel.value || imageModel.value.includes("your_model")) && data.image_candidates?.length) {
      imageModel.value = data.image_candidates[0];
    }

    sourceCard.textContent = [
      `Runner: ${data.runner_path}`,
      `Config: ${data.config_path}`,
      `LLM model: ${llmInfo}`,
      `Image model: ${imgInfo}`,
      `KB chunks: ${data.kb?.chunks ?? 0}, KB sources: ${data.kb?.sources ?? 0}`,
      `KB indexed bytes: ${data.kb?.indexed_bytes ?? 0}`,
      `KB total chars: ${data.kb?.total_chars ?? 0}`,
      `KB db: ${data.kb?.db_path || "-"}`,
      `LLM candidates: ${(data.llm_candidates || []).join(", ") || "yo'q"}`,
      `Image candidates: ${(data.image_candidates || []).join(", ") || "yo'q"}`,
      "",
      `Javob manbasi: ${data.answer_source || "-"}`,
      `Rasm manbasi: ${data.image_source || "-"}`,
      `Internet fallback: ${data.internet_fallback?.enabled ? "yoqilgan" : "o'chirilgan"}`,
      "",
      `Qoida: ${data.source_rule}`,
    ].join("\n");
  } catch (err) {
    sourceCard.textContent = `Xatolik: ${err.message}`;
  }
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = chatPrompt.value.trim();
  if (!prompt) {
    return;
  }

  appendBubble("user", prompt);
  chatPrompt.value = "";

  const button = chatForm.querySelector("button[type='submit']");
  button.disabled = true;
  button.textContent = "Yuborilmoqda...";

  try {
    const data = await postJson("/api/chat", {
      model: normalizeModelPath(chatModel.value),
      prompt,
      system: chatSystem.value.trim(),
    });
    const mode = data.mode ? `[${data.mode}] ` : "";
    const warning = data.warning ? `\n\nOgohlantirish: ${data.warning}` : "";
    appendBubble("ai", `${mode}${data.reply || "(bo'sh javob)"}${warning}`);
  } catch (err) {
    appendBubble("ai", `Xatolik: ${err.message}`);
  } finally {
    button.disabled = false;
    button.textContent = "Yuborish";
  }
});

imageForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = imagePrompt.value.trim();
  if (!prompt) {
    return;
  }

  const button = imageForm.querySelector("button[type='submit']");
  button.disabled = true;
  button.textContent = "Generatsiya...";
  imageStatus.textContent = "Model ishlayapti, kuting...";

  try {
    const data = await postJson("/api/image", {
      model: normalizeModelPath(imageModel.value),
      prompt,
      width: Number(imageWidth.value),
      height: Number(imageHeight.value),
      steps: Number(imageSteps.value),
    });
    if (data.image_url) {
      imagePreview.src = `${data.image_url}?t=${Date.now()}`;
      imagePreview.hidden = false;
      const mode = data.mode ? ` (${data.mode})` : "";
      const warn = data.warning ? ` - ${data.warning}` : "";
      imageStatus.innerHTML = `<span class="ok">Tayyor${mode}:</span> ${data.image_path}${warn}`;
    } else {
      imageStatus.textContent = "Rasm yaratildi, lekin URL topilmadi. Logni tekshiring.";
    }
  } catch (err) {
    imageStatus.textContent = `Xatolik: ${err.message}`;
  } finally {
    button.disabled = false;
    button.textContent = "Rasm Yaratish";
  }
});

loadSourceInfo();
