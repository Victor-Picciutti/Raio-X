const dropZone   = document.getElementById("dropZone");
const fileInput  = document.getElementById("fileInput");
const uploadArea = document.getElementById("uploadArea");
const resultArea = document.getElementById("resultArea");
const loadingArea= document.getElementById("loadingArea");
const modelBadge = document.getElementById("modelBadge");

// ── Clique na drop zone ──────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
});

// ── Drag & Drop ──────────────────────────────────────────
dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) handleFile(file);
});

// ── Retry ────────────────────────────────────────────────
document.getElementById("btnRetry").addEventListener("click", () => {
    resultArea.style.display = "none";
    uploadArea.style.display = "block";
    fileInput.value = "";
});

// ── Upload & Predict ─────────────────────────────────────
async function handleFile(file) {
    uploadArea.style.display  = "none";
    loadingArea.style.display = "block";
    resultArea.style.display  = "none";

    const formData = new FormData();
    formData.append("file", file);

    try {
        const res  = await fetch("/predict", { method: "POST", body: formData });
        const data = await res.json();

        if (data.error) throw new Error(data.error);

        showResult(data);
    } catch (err) {
        loadingArea.style.display = "none";
        uploadArea.style.display  = "block";
        alert("Erro ao processar: " + err.message);
    }
}

// ── Exibir resultado ─────────────────────────────────────
function showResult(data) {
    loadingArea.style.display = "none";
    resultArea.style.display  = "block";

    const isPneumonia = data.result === "PNEUMONIA";
    const cls = isPneumonia ? "pneumonia" : "normal";
    const emoji = isPneumonia ? "🦠" : "✅";

    // Imagem
    document.getElementById("previewImg").src = `data:image/jpeg;base64,${data.image_b64}`;

    // Badge na imagem
    const badge = document.getElementById("resultBadge");
    badge.textContent = isPneumonia ? "⚠ Pneumonia" : "✓ Normal";
    badge.className   = `result-badge ${cls}`;

    // Título
    const title = document.getElementById("resultTitle");
    title.textContent = `${emoji} ${data.result}`;
    title.className   = `result-title ${cls}`;

    // Barra de confiança
    const fill = document.getElementById("confidenceFill");
    fill.className = `confidence-fill ${cls}`;
    document.getElementById("confidenceVal").textContent = `${data.confidence}%`;
    // Anima após um tick
    setTimeout(() => { fill.style.width = `${data.confidence}%`; }, 50);

    // Meta info
    document.getElementById("resultMeta").innerHTML =
        `Score bruto: ${data.score}<br>Modelo TF carregado: ${data.model_loaded ? "Sim" : "Não (modo demo)"}`;

    // Atualiza badge do header de acordo com o model_loaded
    if (data.model_loaded) {
        modelBadge.className      = "header-badge loaded";
        modelBadge.querySelector(".badge-label").textContent = "Modelo ativo";
    } else {
        modelBadge.className      = "header-badge demo";
        modelBadge.querySelector(".badge-label").textContent = "Modo demo";
    }
}

// ── Badge inicial ─────────────────────────────────────────
(async () => {
    try {
        const r = await fetch("/predict", { method: "POST", body: new FormData() });
        // Apenas pra checar se a rota existe; ignora o erro de "no file"
    } catch {}
    // Checa se o modelo existe via ping simples
    const ping = await fetch("/").catch(() => null);
    if (ping) {
        modelBadge.querySelector(".badge-label").textContent = "Aguardando imagem";
    }
})();
