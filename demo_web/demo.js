"use strict";

const form = document.querySelector("#form");
const sms = document.querySelector("#sms");
const run = document.querySelector("#run");
const statusLine = document.querySelector("#status");
const sampleButtons = [...document.querySelectorAll("[data-sample]")];
const panels = {
  mixed_blend: document.querySelector(".final"),
  blend: document.querySelector(".original"),
};
let activeRequest = null;

function renderPrediction(panel, result) {
  panel.dataset.class = result ? (result.判断 === "垃圾短信" ? "spam" : "ham") : "";
  panel.querySelector(".verdict").textContent = result ? result.判断 : "待检测";
  panel.querySelector(".score").textContent = result ? result.垃圾类分数.toFixed(4) : "—";
  panel.querySelector(".threshold").textContent = result ? result.判定阈值.toFixed(2) : "—";
  panel.querySelector(".meter i").style.width = (result ? 100 * result.垃圾类分数 : 0) + "%";
  const marker = panel.querySelector(".meter b");
  marker.hidden = !result;
  if (result) marker.style.left = (100 * result.判定阈值) + "%";
}

function refreshInput() {
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  const length = Array.from(sms.value).length;
  const tooLong = length > 2000;
  document.querySelector("#count").textContent = length + " / 2000";
  run.disabled = !sms.value.trim() || tooLong;
  sms.setAttribute("aria-invalid", String(tooLong));
  statusLine.textContent = tooLong ? "短信最多可输入 2000 个字符。" : "";
  for (const button of sampleButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.sample === sms.value));
  }
  for (const panel of Object.values(panels)) renderPrediction(panel, null);
}

async function classify() {
  if (run.disabled) return;
  const request = new AbortController();
  activeRequest = request;
  run.disabled = true;
  statusLine.textContent = "两个模型正在检测…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: sms.value}),
      signal: request.signal,
    });
    const results = await response.json();
    if (request !== activeRequest) return;
    if (!response.ok) throw new Error(results.error || "服务暂时不可用。");
    for (const [name, panel] of Object.entries(panels)) renderPrediction(panel, results[name]);
    statusLine.textContent = "检测完成";
  } catch (error) {
    if (request === activeRequest) {
      for (const panel of Object.values(panels)) renderPrediction(panel, null);
      statusLine.textContent = error instanceof TypeError ? "无法连接本地服务，请检查服务后重试。" : error.message;
    }
  } finally {
    if (request === activeRequest) {
      activeRequest = null;
      run.disabled = false;
    }
  }
}

async function loadReport() {
  const population = document.querySelector("#population");
  try {
    const response = await fetch("/api/report");
    if (!response.ok) throw new Error();
    const report = await response.json();
    population.textContent = "第二份语料留测集 · 正常 " + report.normal + " 条 / 垃圾 " + report.spam + " 条";
    const body = document.querySelector("#metrics");
    for (const row of report.rows) {
      const tr = body.insertRow();
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = row.name;
      tr.appendChild(name);
      for (const value of [(100 * row.f1).toFixed(2) + "%", row.fp, row.fn]) {
        tr.insertCell().textContent = value;
      }
    }
    if (report.costs) {
      document.querySelector("#platform").textContent = report.cpu + " · 1 个逻辑 CPU · 单条本地推理 · 内存含 Python 运行时";
      const costs = document.querySelector("#cost-rows");
      for (const row of report.costs) {
        const tr = costs.insertRow();
        const name = document.createElement("th");
        name.scope = "row";
        name.textContent = row.name;
        tr.appendChild(name);
        for (const item of [(row.f1 * 100).toFixed(2) + "%", row.p50.toFixed(2), row.p95.toFixed(2),
                            row.rss.toFixed(1), row.size.toFixed(2)]) {
          tr.insertCell().textContent = item;
        }
      }
      document.querySelector("#costs").hidden = false;
    }
  } catch {
    population.textContent = "实验记录读取失败，请刷新页面重试。";
  }
}

sms.addEventListener("input", refreshInput);
form.addEventListener("submit", event => {
  event.preventDefault();
  classify();
});
document.querySelector("#clear").addEventListener("click", () => {
  sms.value = "";
  refreshInput();
  sms.focus();
});
for (const button of sampleButtons) {
  button.addEventListener("click", () => {
    sms.value = button.dataset.sample;
    refreshInput();
    classify();
  });
}
refreshInput();
loadReport();
classify();
