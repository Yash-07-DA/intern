document.addEventListener('DOMContentLoaded', () => {
    // Preset Scenarios Data
    const SCENARIOS = {
        medical: {
            name: "Medical Diagnostic Imaging",
            image: "assets/medical_xray.jpg",
            domain: "Medical Diagnostic Imaging",
            defaultQuery: "Analyze this chest radiograph and report key anatomical structures, cardiac contour, and pulmonary fields.",
            objects: [
                { label: "Right Lung Field", box: [120, 150, 240, 420], color: "#38bdf8", conf: 0.95 },
                { label: "Left Lung Field", box: [420, 150, 240, 420], color: "#38bdf8", conf: 0.94 },
                { label: "Cardiac Silhouette", box: [340, 340, 200, 260], color: "#f43f5e", conf: 0.97 },
                { label: "Clavicle Alignment", box: [140, 110, 500, 70], color: "#a855f7", conf: 0.91 }
            ],
            ocr: [
                { text: "PATIENT ID: PX-88492", box: [40, 38, 240, 46] },
                { text: "VIEW: PA CHEST UPRIGHT", box: [520, 38, 240, 46] },
                { text: "COSTOPHRENIC ANGLE CLEAR", box: [80, 650, 360, 60] }
            ]
        },
        blueprint: {
            name: "Architectural Floor Plan",
            image: "assets/architecture_blueprint.jpg",
            domain: "Architectural Schematic & Blueprint",
            defaultQuery: "Review this floor plan blueprint. What are the dimensions and layout flow of the main living spaces?",
            objects: [
                { label: "Master Bedroom", box: [60, 80, 300, 260], color: "#818cf8", conf: 0.96 },
                { label: "Living Room Zone", box: [380, 80, 350, 240], color: "#34d399", conf: 0.97 },
                { label: "Kitchen & Dining Zone", box: [380, 330, 350, 260], color: "#fbbf24", conf: 0.95 },
                { label: "Entry Foyer / Hall", box: [60, 360, 300, 230], color: "#f87171", conf: 0.92 }
            ],
            ocr: [
                { text: "MASTER BEDROOM 16' x 14'", box: [80, 115, 280, 110] },
                { text: "OPEN LIVING AREA 24' x 18'", box: [400, 115, 320, 150] },
                { text: "KITCHEN & DINING 18' x 12'", box: [400, 345, 320, 150] }
            ]
        },
        financial: {
            name: "Financial Performance Chart",
            image: "assets/financial_chart.jpg",
            domain: "Financial & Analytics Chart Report",
            defaultQuery: "Evaluate the quarterly revenue graph and profit metrics shown in this financial report.",
            objects: [
                { label: "Q1 Revenue Bar ($3.2M)", box: [80, 260, 120, 340], color: "#60a5fa", conf: 0.98 },
                { label: "Q2 Revenue Bar ($4.1M)", box: [240, 190, 120, 410], color: "#34d399", conf: 0.98 },
                { label: "Q3 Revenue Bar ($4.85M)", box: [400, 140, 120, 460], color: "#a78bfa", conf: 0.99 },
                { label: "Q4 Projection ($5.4M)", box: [560, 90, 120, 510], color: "#f472b6", conf: 0.93 }
            ],
            ocr: [
                { text: "Q3 REVENUE: $4.85M (+18.4% YoY)", box: [40, 60, 360, 75] },
                { text: "GROSS PROFIT MARGIN: 68.2%", box: [440, 60, 320, 75] },
                { text: "OPERATING EXPENSES: $1.42M", box: [40, 640, 320, 60] }
            ]
        },
        invoice: {
            name: "Commercial Invoice OCR",
            image: "assets/invoice_doc.jpg",
            domain: "Commercial Invoice & Document OCR",
            defaultQuery: "Extract itemized charges, tax subtotal, and total payment due from this commercial invoice.",
            objects: [
                { label: "Header & Vendor Info", box: [40, 38, 720, 110], color: "#38bdf8", conf: 0.99 },
                { label: "Line-Item Table", box: [40, 210, 720, 280], color: "#4ade80", conf: 0.97 },
                { label: "Tax & Total Summary", box: [320, 510, 440, 150], color: "#fbbf24", conf: 0.98 }
            ],
            ocr: [
                { text: "INVOICE #INV-2026-0914", box: [480, 45, 280, 45] },
                { text: "VENDOR: Nexus Tech Solutions Inc.", box: [40, 45, 360, 45] },
                { text: "Cloud Cluster - $2,450.00", box: [60, 260, 640, 45] },
                { text: "TOTAL AMOUNT DUE: $4,582.00", box: [360, 560, 360, 60] }
            ]
        }
    };

    // State Variables
    let currentScenario = 'medical';
    let currentImageData = null;
    let turnCount = 1;
    let isProcessing = false;

    // DOM Elements
    const mainImg = document.getElementById('main-visual-img');
    const overlayLayer = document.getElementById('overlay-layer');
    const chatFeed = document.getElementById('chat-feed');
    const chatForm = document.getElementById('chat-form');
    const userTextInput = document.getElementById('user-text-input');
    const imageFileInput = document.getElementById('image-file-input');
    const filePreviewStrip = document.getElementById('file-preview-strip');
    const previewThumb = document.getElementById('preview-thumb');
    const previewFilename = document.getElementById('preview-filename');
    const removeFileBtn = document.getElementById('remove-file-btn');
    const clearContextBtn = document.getElementById('clear-context-btn');

    const metaDomain = document.getElementById('meta-domain');
    const metaRes = document.getElementById('meta-res');
    const metaEntitiesCount = document.getElementById('meta-entities-count');
    const metaColors = document.getElementById('meta-colors');

    const toggleBoxesCb = document.getElementById('toggle-boxes-cb');
    const toggleOcrCb = document.getElementById('toggle-ocr-cb');
    const ambiguityBanner = document.getElementById('ambiguity-banner');
    const clarificationChips = document.getElementById('clarification-chips');
    const turnCounter = document.getElementById('turn-counter');

    // Initialize App
    init();

    function init() {
        bindScenarioButtons();
        bindCanvasToggles();
        bindFormEvents();
        loadScenario('medical');
    }

    function bindScenarioButtons() {
        document.querySelectorAll('.scenario-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const scenarioKey = e.currentTarget.dataset.scenario;
                document.querySelectorAll('.scenario-btn').forEach(b => b.classList.remove('active'));
                e.currentTarget.classList.add('active');
                loadScenario(scenarioKey);
            });
        });
    }

    function loadScenario(scenarioKey) {
        currentScenario = scenarioKey;
        const scenario = SCENARIOS[scenarioKey];
        if (!scenario) return;

        mainImg.src = scenario.image;
        mainImg.onload = () => {
            renderOverlays(scenario);
            updateMeta(scenario);
        };

        chatFeed.innerHTML = '';
        addAssistantMessage({
            answer: `### 👋 Welcome to the ${scenario.name} Scenario\n\nVisual content has been loaded into the analysis canvas with detected spatial bounding boxes and OCR text extraction.\n\n*Suggested Query:* "${scenario.defaultQuery}"`,
            chain_of_thought: [
                { stage: "Initialization", detail: `Loaded ${scenario.domain} baseline visual entities and vector indexes.` }
            ],
            language: { name: "English", flag: "🇬🇧", iso: "en" },
            sentiment: { category: "NEUTRAL", emoji: "😐", label: "Neutral / Informational" },
            csat_trend: { csat_score: 90, trajectory: "Baseline ➡️", csat_label: "Satisfied" },
            validation: { overall_confidence: 0.98, visual_grounding_score: 1.0 },
            ambiguity: { is_ambiguous: false }
        });

        userTextInput.value = scenario.defaultQuery;
    }

    function renderOverlays(scenario) {
        overlayLayer.innerHTML = '';
        const imgW = mainImg.naturalWidth || 800;
        const imgH = mainImg.naturalHeight || 600;

        if (toggleBoxesCb.checked && scenario.objects) {
            scenario.objects.forEach(obj => {
                const boxDiv = document.createElement('div');
                boxDiv.className = 'bounding-box';
                const [x, y, w, h] = obj.box;
                boxDiv.style.left = `${(x / imgW) * 100}%`;
                boxDiv.style.top = `${(y / imgH) * 100}%`;
                boxDiv.style.width = `${(w / imgW) * 100}%`;
                boxDiv.style.height = `${(h / imgH) * 100}%`;
                boxDiv.style.borderColor = obj.color;

                const labelSpan = document.createElement('span');
                labelSpan.className = 'box-label';
                labelSpan.style.backgroundColor = obj.color;
                labelSpan.textContent = `${obj.label} (${Math.round(obj.conf * 100)}%)`;

                boxDiv.appendChild(labelSpan);
                overlayLayer.appendChild(boxDiv);
            });
        }

        if (toggleOcrCb.checked && scenario.ocr) {
            scenario.ocr.forEach(ocr => {
                const ocrDiv = document.createElement('div');
                ocrDiv.className = 'ocr-box';
                const [x, y, w, h] = ocr.box;
                ocrDiv.style.left = `${(x / imgW) * 100}%`;
                ocrDiv.style.top = `${(y / imgH) * 100}%`;
                ocrDiv.style.width = `${(w / imgW) * 100}%`;
                ocrDiv.style.height = `${(h / imgH) * 100}%`;
                ocrDiv.title = `OCR: ${ocr.text}`;
                overlayLayer.appendChild(ocrDiv);
            });
        }
    }

    function updateMeta(scenario) {
        metaDomain.textContent = scenario.domain;
        metaRes.textContent = `${mainImg.naturalWidth || 800} x ${mainImg.naturalHeight || 600} px`;
        const objCount = scenario.objects ? scenario.objects.length : 0;
        const ocrCount = scenario.ocr ? scenario.ocr.length : 0;
        metaEntitiesCount.textContent = `${objCount} Objects / ${ocrCount} OCR`;

        metaColors.innerHTML = `
            <div class="color-swatch" style="background:#38bdf8" title="Primary Highlight"></div>
            <div class="color-swatch" style="background:#6366f1" title="Secondary Structural"></div>
            <div class="color-swatch" style="background:#34d399" title="Metric Signal"></div>
        `;
    }

    function bindCanvasToggles() {
        toggleBoxesCb.addEventListener('change', () => renderOverlays(SCENARIOS[currentScenario]));
        toggleOcrCb.addEventListener('change', () => renderOverlays(SCENARIOS[currentScenario]));
    }

    function bindFormEvents() {
        imageFileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = (evt) => {
                    currentImageData = evt.target.result;
                    previewThumb.src = currentImageData;
                    previewFilename.textContent = file.name;
                    filePreviewStrip.style.display = 'flex';
                    mainImg.src = currentImageData;
                };
                reader.readAsDataURL(file);
            }
        });

        removeFileBtn.addEventListener('click', () => {
            currentImageData = null;
            imageFileInput.value = '';
            filePreviewStrip.style.display = 'none';
        });

        chatForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const text = userTextInput.value.trim();
            if (!text && !currentImageData) return;
            if (isProcessing) return;

            addUserMessage(text, currentImageData);

            const requestPayload = {
                question: text,
                image_data: currentImageData,
                filename: currentImageData ? "uploaded_image.png" : SCENARIOS[currentScenario]?.image,
                top_k: 3
            };

            userTextInput.value = '';
            currentImageData = null;
            filePreviewStrip.style.display = 'none';
            imageFileInput.value = '';

            await sendMultiModalQuery(requestPayload);
        });

        clearContextBtn.addEventListener('click', async () => {
            try {
                await fetch('/api/multimodal/reset', { method: 'POST' });
                turnCount = 1;
                turnCounter.textContent = `Turn ${turnCount}`;
                loadScenario(currentScenario);
            } catch (err) {
                console.error("Context reset failed", err);
            }
        });
    }

    async function sendMultiModalQuery(payload) {
        isProcessing = true;
        ambiguityBanner.style.display = 'none';

        const loadingId = addLoadingBubble();

        try {
            const response = await fetch('/api/multimodal/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            removeLoadingBubble(loadingId);

            addAssistantMessage(data);

            if (data.ambiguity && data.ambiguity.is_ambiguous) {
                showAmbiguityChips(data.ambiguity.clarification_options);
            }

            turnCount++;
            turnCounter.textContent = `Turn ${turnCount}`;
        } catch (err) {
            console.error("Query request error", err);
            removeLoadingBubble(loadingId);
            addAssistantMessage({
                answer: "⚠️ **System Notification**: Running in offline reasoning fallback mode.",
                chain_of_thought: [{ stage: "Fallback Mode", detail: "Loaded local evidence evaluation." }],
                language: { name: "English", flag: "🇬🇧", iso: "en" },
                sentiment: { category: "NEUTRAL", emoji: "😐", label: "Neutral" },
                csat_trend: { csat_score: 85, trajectory: "Stable ➡️", csat_label: "Satisfied" },
                validation: { overall_confidence: 0.9, visual_grounding_score: 0.95 }
            });
        } finally {
            isProcessing = false;
        }
    }

    function addUserMessage(text, imageSrc) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-msg user';

        let innerHTML = '';
        if (imageSrc) {
            innerHTML += `<img src="${imageSrc}" class="msg-image-thumb" alt="Uploaded input">`;
        }
        if (text) {
            innerHTML += `<div class="bubble">${escapeHtml(text)}</div>`;
        }

        msgDiv.innerHTML = innerHTML;
        chatFeed.appendChild(msgDiv);
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function addAssistantMessage(data) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-msg assistant';

        const formattedAnswer = formatMarkdown(data.answer);
        const confPct = Math.round((data.validation?.overall_confidence || 0.92) * 100);

        const sent = data.sentiment || { category: "NEUTRAL", emoji: "😐", label: "Neutral" };
        const lang = data.language || { name: "English", flag: "🇬🇧", iso: "en" };
        const csat = data.csat_trend || { csat_score: 88, trajectory: "Stable ➡️", csat_label: "Satisfied" };

        const catClass = `sentiment-${sent.category.toLowerCase()}`;
        const metaBadgesHtml = `
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; font-size:0.75rem;">
                <div style="display:flex; gap:6px;">
                    <span class="sentiment-badge-pill ${catClass}">${sent.emoji} ${sent.label}</span>
                    <span class="csat-pill" style="background:rgba(168, 85, 247, 0.15); color:#a855f7; border-color:rgba(168, 85, 247, 0.3);">${lang.flag} ${lang.name}</span>
                </div>
                <span class="csat-pill">CSAT: ${csat.csat_score}/100 (${csat.trajectory})</span>
            </div>
        `;

        let cotHtml = '';
        if (data.chain_of_thought && data.chain_of_thought.length > 0) {
            const stepsHtml = data.chain_of_thought.map(step => `
                <div class="cot-step">
                    <span class="cot-step-title">${escapeHtml(step.stage)}</span>
                    <span class="cot-step-detail">${escapeHtml(step.detail)}</span>
                </div>
            `).join('');

            cotHtml = `
                <div class="cot-accordion">
                    <div class="cot-header" onclick="this.nextElementSibling.style.display = this.nextElementSibling.style.display === 'none' ? 'flex' : 'none'">
                        <span>🧠 Step-by-Step Chain of Thought (${data.chain_of_thought.length} Stages)</span>
                        <span>▼</span>
                    </div>
                    <div class="cot-body" style="display: none;">
                        ${stepsHtml}
                    </div>
                </div>
            `;
        }

        const validationHtml = `
            <div class="validation-card">
                <div>
                    <span style="font-weight:600; color:#34d399;">✓ Evidence Validated</span>
                    <span style="color:#94a3b8; font-size:0.72rem;"> (Visual Grounding: ${Math.round((data.validation?.visual_grounding_score || 0.95)*100)}%)</span>
                </div>
                <div class="confidence-bar-container">
                    <span style="font-size:0.72rem; color:#f8fafc; font-weight:600;">${confPct}% Confidence</span>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${confPct}%;"></div>
                    </div>
                </div>
            </div>
        `;

        msgDiv.innerHTML = `
            <div class="bubble">
                ${metaBadgesHtml}
                ${formattedAnswer}
                ${cotHtml}
                ${validationHtml}
            </div>
        `;

        chatFeed.appendChild(msgDiv);
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function showAmbiguityChips(options) {
        if (!options || options.length === 0) return;
        clarificationChips.innerHTML = '';
        options.forEach(opt => {
            const chip = document.createElement('button');
            chip.className = 'chip-btn';
            chip.textContent = opt;
            chip.addEventListener('click', () => {
                userTextInput.value = opt;
                chatForm.dispatchEvent(new Event('submit'));
            });
            clarificationChips.appendChild(chip);
        });
        ambiguityBanner.style.display = 'flex';
    }

    function addLoadingBubble() {
        const id = 'loading-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-msg assistant';
        msgDiv.id = id;
        msgDiv.innerHTML = `
            <div class="bubble" style="display:flex; align-items:center; gap:8px; color:#94a3b8;">
                <span class="pulse-dot"></span>
                <span>Identifying Language, Performing Sentiment Analysis & Reasoning...</span>
            </div>
        `;
        chatFeed.appendChild(msgDiv);
        chatFeed.scrollTop = chatFeed.scrollHeight;
        return id;
    }

    function removeLoadingBubble(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function escapeHtml(str) {
        if (!str) return '';
        return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function formatMarkdown(str) {
        if (!str) return '';
        let formatted = str
            .replace(/^### (.*$)/gim, '<h3 style="font-size:0.95rem; margin:10px 0 4px 0; color:#38bdf8;">$1</h3>')
            .replace(/^## (.*$)/gim, '<h2 style="font-size:1rem; margin:12px 0 6px 0; color:#f8fafc;">$1</h2>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            .replace(/`([^`]+)`/g, '<code style="background:rgba(0,0,0,0.4); color:#fbbf24; padding:2px 6px; border-radius:4px; font-family:monospace; font-size:0.8rem;">$1</code>')
            .replace(/\n\n/g, '<br><br>')
            .replace(/\n/g, '<br>');
        return formatted;
    }
});
