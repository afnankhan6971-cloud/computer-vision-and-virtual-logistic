/**
 * VisionLogix — Frontend Application Controller
 * Handles WebSocket telemetry, camera controls, snapshots gallery, and navigation.
 */

document.addEventListener("DOMContentLoaded", () => {
    // -------------------------------------------------------------------------
    // State & Cache
    // -------------------------------------------------------------------------
    const state = {
        activeTab: "dashboard",
        ws: null,
        wsConnected: false,
        cameraRunning: false,
        cameraSource: "macbook",
        confidence: 0.25,
        snapshots: [],
        streamConnected: false,
    };

    // DOM Elements - Topbar & Status
    const backendDot = document.getElementById("backendDot");
    const backendStatusText = document.getElementById("backendStatusText");
    const cameraDot = document.getElementById("cameraDot");
    const cameraSourceText = document.getElementById("cameraSourceText");
    const cameraStateText = document.getElementById("cameraStateText");
    const yoloDeviceBadge = document.getElementById("yoloDeviceBadge");
    const confBadge = document.getElementById("confBadge");
    const systemChipDot = document.getElementById("systemChipDot");
    const systemChipText = document.getElementById("systemChipText");

    // DOM Elements - Metrics Cards
    const cardFps = document.getElementById("cardFps");
    const cardResolution = document.getElementById("cardResolution");
    const cardDetCount = document.getElementById("cardDetCount");
    const cardBoundaryStatus = document.getElementById("cardBoundaryStatus");
    const cardScaleStatus = document.getElementById("cardScaleStatus");
    const cardScaleMeta = document.getElementById("cardScaleMeta");

    // DOM Elements - Stream & Toolbar
    const cameraStreamImg = document.getElementById("cameraStreamImg");
    const streamBadge = document.getElementById("streamBadge");
    const cameraSourceSelect = document.getElementById("cameraSourceSelect");
    const btnStartCamera = document.getElementById("btnStartCamera");
    const btnStopCamera = document.getElementById("btnStopCamera");
    const btnRestartCamera = document.getElementById("btnRestartCamera");
    const btnCaptureSnapshot = document.getElementById("btnCaptureSnapshot");
    const hudStatusTag = document.getElementById("hudStatusTag");
    const hudSourceTag = document.getElementById("hudSourceTag");
    const hudFpsTag = document.getElementById("hudFpsTag");
    const hudResTag = document.getElementById("hudResTag");
    const snapshotToast = document.getElementById("snapshotToast");
    const snapshotToastMsg = document.getElementById("snapshotToastMsg");
    const btnCloseToast = document.getElementById("btnCloseToast");

    // DOM Elements - Camera Error Banner
    const cameraErrorBanner = document.getElementById("cameraErrorBanner");
    const cameraErrorTitle = document.getElementById("cameraErrorTitle");
    const cameraErrorMessage = document.getElementById("cameraErrorMessage");
    const btnDismissCameraError = document.getElementById("btnDismissCameraError");

    // DOM Elements - Measurement Panel
    const measStatusBadge = document.getElementById("measStatusBadge");
    const measLengthPx = document.getElementById("measLengthPx");
    const measWidthPx = document.getElementById("measWidthPx");
    const measAspect = document.getElementById("measAspect");
    const measMetricCm = document.getElementById("measMetricCm");
    const measMarkerStatus = document.getElementById("measMarkerStatus");
    const measCoplanarStatus = document.getElementById("measCoplanarStatus");
    const measNoteText = document.getElementById("measNoteText");

    // DOM Elements - Detections Tables
    const tbodyDetections = document.getElementById("tbodyDetections");
    const tbodyFullDetections = document.getElementById("tbodyFullDetections");
    const activeDetCountBadge = document.getElementById("activeDetCountBadge");
    const navDetCount = document.getElementById("navDetCount");

    // DOM Elements - Snapshot Strip & Modal
    const snapshotGallery = document.getElementById("snapshotGallery");
    const snapCountText = document.getElementById("snapCountText");
    const btnRefreshSnapshots = document.getElementById("btnRefreshSnapshots");
    const snapshotModal = document.getElementById("snapshotModal");
    const modalSnapImg = document.getElementById("modalSnapImg");
    const modalSnapTitle = document.getElementById("modalSnapTitle");
    const modalSnapMeta = document.getElementById("modalSnapMeta");
    const btnModalClose = document.getElementById("btnModalClose");

    // DOM Elements - Settings & Reports
    const settingConfRange = document.getElementById("settingConfRange");
    const confDisplay = document.getElementById("confDisplay");
    const btnToggleHardware = document.getElementById("btnToggleHardware");
    const btnToggleCoplanar = document.getElementById("btnToggleCoplanar");
    const repTotalFrames = document.getElementById("repTotalFrames");
    const repTotalSnaps = document.getElementById("repTotalSnaps");

    // DOM Elements - Database Status & History
    const dbDot = document.getElementById("dbDot");
    const dbStatusText = document.getElementById("dbStatusText");
    const sidebarDbDot = document.getElementById("sidebarDbDot");
    const dbPanelBadge = document.getElementById("dbPanelBadge");
    const dbProviderValue = document.getElementById("dbProviderValue");
    const dbLastConnectedValue = document.getElementById("dbLastConnectedValue");
    const dbStatOrders = document.getElementById("dbStatOrders");
    const dbStatDetections = document.getElementById("dbStatDetections");
    const dbStatInventory = document.getElementById("dbStatInventory");
    const dbErrorNote = document.getElementById("dbErrorNote");
    const btnRefreshDbStatus = document.getElementById("btnRefreshDbStatus");
    const btnOpenDbHistory = document.getElementById("btnOpenDbHistory");
    const dbHistoryTabs = document.getElementById("dbHistoryTabs");
    const dbFilterInput = document.getElementById("dbFilterInput");
    const dbStatusFilter = document.getElementById("dbStatusFilter");
    const btnReloadDbHistory = document.getElementById("btnReloadDbHistory");
    const dbHistoryBanner = document.getElementById("dbHistoryBanner");
    const theadDbHistory = document.getElementById("theadDbHistory");
    const tbodyDbHistory = document.getElementById("tbodyDbHistory");

    state.dbEntity = "packing-orders";

    // -------------------------------------------------------------------------
    // Navigation Tabs
    // -------------------------------------------------------------------------
    const navItems = document.querySelectorAll(".nav-item");
    const contentViews = document.querySelectorAll(".content-view");
    const pageTitle = document.getElementById("pageTitle");

    const tabTitles = {
        dashboard: "Operations Dashboard",
        livefeed: "Live AI Vision Stream",
        detections: "Detections & Telemetry Registry",
        warehouse: "Virtual Logistics 3D Hub",
        reports: "System Audit & Verification Reports",
        database: "Database Status & History",
        settings: "Pipeline & Hardware Settings",
    };

    navItems.forEach((btn) => {
        btn.addEventListener("click", () => {
            const tab = btn.getAttribute("data-tab");
            if (!tab) return;

            navItems.forEach((b) => b.classList.remove("active"));
            contentViews.forEach((v) => v.classList.remove("active"));

            btn.classList.add("active");
            const targetView = document.getElementById(`view-${tab}`);
            if (targetView) targetView.classList.add("active");

            pageTitle.textContent = tabTitles[tab] || "VisionLogix";
            state.activeTab = tab;

            if (tab === "warehouse" && window.warehouse3D) {
                window.warehouse3D.handleResize();
            }
            if (tab === "database") {
                loadDatabaseHistory();
            }

            // Manage live video connections based on active tab
            const feedImg = document.getElementById("feedStreamImg");
            if (tab === "livefeed") {
                if (feedImg) feedImg.src = `/api/camera/stream?t=${Date.now()}`;
                if (cameraStreamImg) cameraStreamImg.src = "";
            } else if (tab === "dashboard") {
                if (feedImg && feedImg.src) feedImg.src = "";
                if (cameraStreamImg) cameraStreamImg.src = `/api/camera/stream?t=${Date.now()}`;
            } else {
                if (feedImg && feedImg.src) feedImg.src = "";
            }
        });
    });

    // -------------------------------------------------------------------------
    // WebSocket Telemetry Connection
    // -------------------------------------------------------------------------
    function connectWebSocket() {
        const protocol = location.protocol === "https:" ? "wss:" : "ws:";
        const wsUrl = `${protocol}//${location.host}/ws/telemetry`;

        state.ws = new WebSocket(wsUrl);

        state.ws.onopen = () => {
            state.wsConnected = true;
            backendDot.className = "status-indicator active";
            backendStatusText.textContent = "ONLINE";
            systemChipDot.className = "chip-dot online";
            systemChipText.textContent = "Backend: Connected (FastAPI)";
        };

        state.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                handleTelemetryUpdate(data);
            } catch (err) {
                console.error("Failed to parse telemetry JSON:", err);
            }
        };

        state.ws.onclose = () => {
            state.wsConnected = false;
            backendDot.className = "status-indicator";
            backendStatusText.textContent = "OFFLINE";
            systemChipDot.className = "chip-dot";
            systemChipText.textContent = "Backend: Disconnected (Reconnecting...)";
            setTimeout(connectWebSocket, 2000);
        };

        state.ws.onerror = () => {
            state.ws.close();
        };
    }

    // -------------------------------------------------------------------------
    // Real-Time Telemetry Dispatcher
    // -------------------------------------------------------------------------
    function handleTelemetryUpdate(data) {
        state.cameraRunning = data.is_running;
        state.cameraSource = data.active_source;

        // Sync camera stream connection state
        state.streamConnected = data.is_running;

        // Keep camera source dropdown synchronized with active device
        if (!state.isTransitioning && cameraSourceSelect && cameraSourceSelect.value !== data.active_source) {
            cameraSourceSelect.value = data.active_source;
        }

        // Topbar
        cameraSourceText.textContent = data.active_source.toUpperCase();
        yoloDeviceBadge.textContent = data.yolo_device;
        confBadge.textContent = data.confidence_threshold.toFixed(2);

        // Meaningful Camera State Mapping: 'Connecting', 'Camera On', 'Camera Off', 'Camera Error'
        if (
            state.isTransitioning
            || data.status_message === "CAMERA_INITIALIZING"
            || data.status_message === "CAMERA_RECOVERING"
        ) {
            setCameraUIState("Connecting");
        } else if (data.is_running && data.status_message === "CAMERA_ACTIVE") {
            setCameraUIState("Camera On");
        } else if (data.error_message || data.status_message === "CAMERA_UNAVAILABLE" || data.status_message === "CAMERA_DISCONNECTED") {
            const err = data.error_message || `Camera ${data.active_source} is unavailable.`;
            setCameraUIState("Camera Error", err);
        } else {
            setCameraUIState("Camera Off");
        }

        // Metric Cards
        cardFps.textContent = data.fps.toFixed(1);
        cardResolution.textContent = `${data.resolution.width} x ${data.resolution.height} px`;
        cardDetCount.textContent = data.active_detections_count;
        navDetCount.textContent = data.active_detections_count;
        activeDetCountBadge.textContent = data.active_detections_count;

        // Stream HUD Overlay
        hudFpsTag.textContent = `${data.fps.toFixed(1)} FPS`;
        hudResTag.textContent = `${data.resolution.width}x${data.resolution.height}`;
        hudStatusTag.textContent = `STATUS: ${data.status_message}`;
        hudSourceTag.textContent = `SRC: ${data.active_source.toUpperCase()} (${data.device_index})`;

        // Measurement & Scale
        const meas = data.measurement || {};
        cardBoundaryStatus.textContent = meas.validation_status || "STANDBY";
        measStatusBadge.textContent = meas.validation_status || "STANDBY";

        if (meas.detected) {
            measLengthPx.textContent = `${meas.length_px} px`;
            measWidthPx.textContent = `${meas.width_px} px`;
            measAspect.textContent = meas.aspect_ratio ? meas.aspect_ratio.toFixed(2) : "0.00";

            if (meas.estimated_length_cm && meas.estimated_width_cm) {
                measMetricCm.textContent = `${meas.estimated_length_cm} x ${meas.estimated_width_cm} cm`;
                cardScaleStatus.textContent = "CALIBRATED (COPLANAR)";
            } else {
                measMetricCm.textContent = "UNCALIBRATED";
                cardScaleStatus.textContent = "PIXEL ONLY";
            }
        } else {
            measLengthPx.textContent = "0.0 px";
            measWidthPx.textContent = "0.0 px";
            measAspect.textContent = "0.00";
            measMetricCm.textContent = "WAITING";
            cardScaleStatus.textContent = "UNCALIBRATED";
        }

        // Marker info
        const marker = data.marker || {};
        if (marker.detected) {
            measMarkerStatus.textContent = `ID #${marker.marker_id} (${marker.avg_side_px}px)`;
            cardScaleMeta.textContent = `Marker #${marker.marker_id} detected`;
        } else {
            measMarkerStatus.textContent = "NOT DETECTED";
            cardScaleMeta.textContent = "Reference marker required";
        }

        // Coplanarity status
        measCoplanarStatus.textContent = data.user_coplanar_confirmed ? "Confirmed (Table)" : "Unconfirmed (Warning)";
        measCoplanarStatus.className = data.user_coplanar_confirmed ? "meas-val text-cyan" : "meas-val";

        if (meas.validation_notes && meas.validation_notes.length > 0) {
            measNoteText.textContent = meas.validation_notes[0];
        }

        // Detections Table
        renderDetectionsTable(data.detections || []);

        // Reports stats
        if (repTotalFrames) repTotalFrames.textContent = data.total_frames || 0;

        // Lightweight cached DB status from WebSocket telemetry
        if (data.database) {
            applyDatabaseStatusIndicator(data.database);
        }
    }

    // -------------------------------------------------------------------------
    // Render Active Detections Table
    // -------------------------------------------------------------------------
    function renderDetectionsTable(detections) {
        if (!tbodyDetections) return;

        if (detections.length === 0) {
            tbodyDetections.innerHTML = `
                <tr class="empty-row">
                    <td colspan="4">No objects detected. Scanning scene...</td>
                </tr>
            `;
            if (tbodyFullDetections) {
                tbodyFullDetections.innerHTML = `
                    <tr class="empty-row">
                        <td colspan="5">No active detection events recorded.</td>
                    </tr>
                `;
            }
            return;
        }

        let html = "";
        let fullHtml = "";

        detections.forEach((d) => {
            const confPct = (d.confidence * 100).toFixed(1);
            const bboxStr = `[${d.bbox.join(", ")}]`;
            const isSelected = d.is_selected_laptop;
            const rowClass = isSelected ? 'style="background: rgba(0, 242, 254, 0.08); font-weight: 600;"' : "";

            html += `
                <tr ${rowClass}>
                    <td><strong class="${isSelected ? "text-cyan" : ""}">${d.class_name}</strong></td>
                    <td>${confPct}%</td>
                    <td>${bboxStr}</td>
                    <td>${d.timestamp}</td>
                </tr>
            `;

            fullHtml += `
                <tr ${rowClass}>
                    <td><strong class="${isSelected ? "text-cyan" : ""}">${d.class_name}</strong></td>
                    <td>${confPct}%</td>
                    <td>${bboxStr}</td>
                    <td><span class="badge-status">${d.measurement_status || "DETECTED"}</span></td>
                    <td>${d.timestamp}</td>
                </tr>
            `;
        });

        tbodyDetections.innerHTML = html;
        if (tbodyFullDetections) tbodyFullDetections.innerHTML = fullHtml;
    }

    // -------------------------------------------------------------------------
    // Camera State Controller & Actions (Start, Stop, Restart, Source Switch)
    // -------------------------------------------------------------------------
    function setCameraUIState(stateName, message = "") {
        // Supported states: 'Connecting', 'Camera On', 'Camera Off', 'Camera Error'
        if (stateName === "Connecting") {
            cameraStateText.textContent = "Connecting";
            cameraDot.className = "status-indicator amber";
            streamBadge.textContent = "Connecting";
            streamBadge.className = "badge-live connecting";
            btnStartCamera.disabled = true;
            btnStopCamera.disabled = true;
            btnRestartCamera.disabled = true;
            if (btnStartCameraFeed) btnStartCameraFeed.disabled = true;
            if (btnStopCameraFeed) btnStopCameraFeed.disabled = true;
        } else if (stateName === "Camera On") {
            cameraStateText.textContent = "Camera On";
            cameraDot.className = "status-indicator active";
            streamBadge.textContent = "Camera On";
            streamBadge.className = "badge-live camera-on";
            btnStartCamera.disabled = true;
            btnStopCamera.disabled = false;
            btnRestartCamera.disabled = false;
            if (btnStartCameraFeed) btnStartCameraFeed.disabled = true;
            if (btnStopCameraFeed) btnStopCameraFeed.disabled = false;
            hideCameraError();
        } else if (stateName === "Camera Off") {
            cameraStateText.textContent = "Camera Off";
            cameraDot.className = "status-indicator amber";
            streamBadge.textContent = "Camera Off";
            streamBadge.className = "badge-live camera-off";
            btnStartCamera.disabled = false;
            btnStopCamera.disabled = true;
            btnRestartCamera.disabled = true;
            if (btnStartCameraFeed) btnStartCameraFeed.disabled = false;
            if (btnStopCameraFeed) btnStopCameraFeed.disabled = true;
        } else if (stateName === "Camera Error") {
            cameraStateText.textContent = "Camera Error";
            cameraDot.className = "status-indicator rose";
            streamBadge.textContent = "Camera Error";
            streamBadge.className = "badge-live camera-error";
            btnStartCamera.disabled = false;
            btnStopCamera.disabled = true;
            btnRestartCamera.disabled = false;
            if (btnStartCameraFeed) btnStartCameraFeed.disabled = false;
            if (btnStopCameraFeed) btnStopCameraFeed.disabled = true;
            if (message) showCameraError("Camera Hardware / Permission Alert", message);
        }
    }

    function showCameraError(title, msg) {
        if (!cameraErrorBanner) return;
        cameraErrorTitle.textContent = title;
        cameraErrorMessage.textContent = msg;
        cameraErrorBanner.style.display = "flex";
    }

    function hideCameraError() {
        if (cameraErrorBanner) cameraErrorBanner.style.display = "none";
    }

    if (btnDismissCameraError) {
        btnDismissCameraError.addEventListener("click", hideCameraError);
    }

    async function apiStartCamera(source) {
        try {
            const selectedSource = source || state.cameraSource || "macbook";
            state.cameraSource = selectedSource;
            state.isTransitioning = true;
            setCameraUIState("Connecting");
            hudStatusTag.textContent = "STATUS: INITIALIZING SENSOR...";
            hideCameraError();

            const res = await fetch("/api/camera/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source: selectedSource }),
            });
            const data = await res.json();
            if (!res.ok) {
                throw new Error(data.detail || "Camera start failed.");
            }
            reloadStreamImg();
        } catch (err) {
            setCameraUIState("Camera Error", err.message);
        } finally {
            state.isTransitioning = false;
        }
    }

    async function apiStopCamera() {
        try {
            state.isTransitioning = true;
            hudStatusTag.textContent = "STATUS: RELEASING SENSOR...";
            const res = await fetch("/api/camera/stop", { method: "POST" });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Camera stop failed.");
            setCameraUIState("Camera Off");
            reloadStreamImg();
        } catch (err) {
            setCameraUIState("Camera Error", err.message);
        } finally {
            state.isTransitioning = false;
        }
    }

    async function apiRestartCamera(source) {
        try {
            state.isTransitioning = true;
            setCameraUIState("Connecting");
            hudStatusTag.textContent = "STATUS: RESTARTING SENSOR...";
            hideCameraError();

            const res = await fetch("/api/camera/restart", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source: source || state.cameraSource }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Camera restart failed.");
            reloadStreamImg();
        } catch (err) {
            setCameraUIState("Camera Error", err.message);
        } finally {
            state.isTransitioning = false;
        }
    }

    function reloadStreamImg() {
        const ts = Date.now();
        if (state.activeTab === "livefeed") {
            const feedImg = document.getElementById("feedStreamImg");
            if (feedImg) feedImg.src = `/api/camera/stream?t=${ts}`;
        } else {
            if (cameraStreamImg) cameraStreamImg.src = `/api/camera/stream?t=${ts}`;
        }
    }

    // Auto-reconnect stream safely if connection is dropped
    let streamRetryTimer = null;
    let streamRetryAttempts = 0;

    if (cameraStreamImg) {
        cameraStreamImg.onerror = () => {
            if (state.isTransitioning || streamRetryTimer) return;
            if (streamRetryAttempts >= 3) {
                console.warn("Live stream retry limit reached. Waiting for user interaction.");
                return;
            }
            streamRetryAttempts++;
            console.warn(`Live stream connection dropped. Retrying (${streamRetryAttempts}/3) in 3s...`);
            streamRetryTimer = setTimeout(() => {
                streamRetryTimer = null;
                if (state.cameraRunning && !state.isTransitioning) {
                    reloadStreamImg();
                }
            }, 3000);
        };

        cameraStreamImg.onload = () => {
            streamRetryAttempts = 0;
            if (streamRetryTimer) {
                clearTimeout(streamRetryTimer);
                streamRetryTimer = null;
            }
        };
    }

    btnStartCamera.addEventListener("click", () => apiStartCamera(cameraSourceSelect.value));
    btnStopCamera.addEventListener("click", apiStopCamera);
    btnRestartCamera.addEventListener("click", () => apiRestartCamera(cameraSourceSelect.value));

    // Secondary livefeed view buttons
    const btnStartCameraFeed = document.getElementById("btnStartCameraFeed");
    const btnStopCameraFeed = document.getElementById("btnStopCameraFeed");
    if (btnStartCameraFeed) btnStartCameraFeed.addEventListener("click", () => apiStartCamera(cameraSourceSelect.value));
    if (btnStopCameraFeed) btnStopCameraFeed.addEventListener("click", apiStopCamera);

    // Source selection change
    cameraSourceSelect.addEventListener("change", (e) => {
        state.cameraSource = e.target.value;
        if (state.cameraRunning) {
            apiRestartCamera(state.cameraSource);
        }
    });

    // -------------------------------------------------------------------------
    // Snapshot Handling
    // -------------------------------------------------------------------------
    async function captureSnapshot() {
        try {
            const res = await fetch("/api/snapshot", { method: "POST" });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Snapshot capture failed.");

            const snap = data.snapshot;
            showSnapshotToast(`Captured: ${snap.filename} (${(snap.size_bytes / 1024).toFixed(1)} KB)`);
            loadSnapshots();
        } catch (err) {
            alert(`Snapshot Error:\n${err.message}`);
        }
    }

    btnCaptureSnapshot.addEventListener("click", captureSnapshot);
    const btnCaptureFeed = document.getElementById("btnCaptureFeed");
    if (btnCaptureFeed) btnCaptureFeed.addEventListener("click", captureSnapshot);

    function showSnapshotToast(msg) {
        snapshotToastMsg.textContent = msg;
        snapshotToast.classList.remove("hidden");
        setTimeout(() => {
            snapshotToast.classList.add("hidden");
        }, 5000);
    }

    btnCloseToast.addEventListener("click", () => {
        snapshotToast.classList.add("hidden");
    });

    async function loadSnapshots() {
        try {
            const res = await fetch("/api/snapshots");
            const data = await res.json();
            const snaps = data.snapshots || [];
            state.snapshots = snaps;

            if (snapCountText) snapCountText.textContent = `(${snaps.length} captures)`;
            if (repTotalSnaps) repTotalSnaps.textContent = snaps.length;

            if (snaps.length === 0) {
                snapshotGallery.innerHTML = `<div class="empty-gallery">No snapshots captured yet. Click 'Snapshot' to capture.</div>`;
                return;
            }

            let html = "";
            snaps.slice(0, 10).forEach((s) => {
                const kb = (s.size_bytes / 1024).toFixed(1);
                html += `
                    <div class="snap-card" data-filename="${s.filename}">
                        <img src="/api/snapshots/${s.filename}" alt="${s.filename}" class="snap-thumb" loading="lazy">
                        <div class="snap-meta">
                            <span class="snap-title" title="${s.filename}">${s.filename}</span>
                            <span class="snap-size">${kb} KB</span>
                        </div>
                    </div>
                `;
            });

            snapshotGallery.innerHTML = html;

            // Attach click listeners to cards
            document.querySelectorAll(".snap-card").forEach((card) => {
                card.addEventListener("click", () => {
                    const fname = card.getAttribute("data-filename");
                    const found = snaps.find((x) => x.filename === fname);
                    if (found) openSnapshotModal(found);
                });
            });
        } catch (err) {
            console.error("Failed to load snapshots:", err);
        }
    }

    btnRefreshSnapshots.addEventListener("click", loadSnapshots);

    function openSnapshotModal(snap) {
        modalSnapTitle.textContent = snap.filename;
        modalSnapImg.src = `/api/snapshots/${snap.filename}`;
        modalSnapMeta.innerHTML = `
            <div><strong>Absolute Path:</strong> ${snap.absolute_path}</div>
            <div><strong>File Size:</strong> ${(snap.size_bytes / 1024).toFixed(2)} KB | <strong>Timestamp:</strong> ${snap.modified_time}</div>
        `;
        snapshotModal.classList.remove("hidden");
    }

    btnModalClose.addEventListener("click", () => {
        snapshotModal.classList.add("hidden");
    });

    snapshotModal.addEventListener("click", (e) => {
        if (e.target === snapshotModal) snapshotModal.classList.add("hidden");
    });

    // -------------------------------------------------------------------------
    // Settings Controls
    // -------------------------------------------------------------------------
    let confDebounceTimer = null;
    settingConfRange.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        confDisplay.textContent = val.toFixed(2);
        clearTimeout(confDebounceTimer);
        confDebounceTimer = setTimeout(async () => {
            try {
                await fetch("/api/settings/confidence", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ confidence: val }),
                });
            } catch (err) {
                console.error("Failed to update confidence:", err);
            }
        }, 200);
    });

    btnToggleHardware.addEventListener("click", async () => {
        try {
            const res = await fetch("/api/settings/device", { method: "POST" });
            const data = await res.json();
            alert(`Hardware Device Toggled:\n${data.message}`);
        } catch (err) {
            alert(`Device Toggle Error: ${err.message}`);
        }
    });

    btnToggleCoplanar.addEventListener("click", async () => {
        try {
            const res = await fetch("/api/settings/coplanar", { method: "POST" });
            const data = await res.json();
            const stateLabel = data.coplanar_confirmed ? "ENABLED (Flat Table Confirmed)" : "DISABLED (Warning Active)";
            alert(`Desk Coplanarity Toggle:\n${stateLabel}`);
        } catch (err) {
            alert(`Coplanar Toggle Error: ${err.message}`);
        }
    });

    // -------------------------------------------------------------------------
    // Camera Sources Discovery
    // -------------------------------------------------------------------------
    async function loadCameraSources() {
        if (!cameraSourceSelect) return;
        try {
            const res = await fetch("/api/camera/sources");
            if (!res.ok) return;
            const data = await res.json();
            const sources = data.sources || [];
            sources.forEach((src) => {
                const opt = cameraSourceSelect.querySelector(`option[value="${src.id}"]`);
                if (!opt) return;
                const statusTag = src.status && src.status !== "AVAILABLE" ? ` [${src.status}]` : "";
                opt.textContent = `${src.name} (Index ${src.device_index})${statusTag}`;
            });
        } catch (err) {
            console.warn("Unable to refresh camera sources:", err);
        }
    }

    // -------------------------------------------------------------------------
    // Supabase PostgreSQL Status & History
    // -------------------------------------------------------------------------
    const dbStatusFilterOptions = {
        "packing-orders": ["", "pending", "in_progress", "completed", "cancelled", "failed"],
        "packing-events": ["", "correct", "incorrect", "unexpected", "missing", "skipped", "completed"],
        "detections": [],
        "inventory": ["", "in_stock", "reserved", "allocated", "packed", "out_of_stock", "demo"],
        "routing-history": ["", "computed", "in_progress", "completed", "blocked", "failed"],
        "mistake-predictions": ["", "low", "medium", "high", "critical"],
        "snapshots": [],
    };

    function formatIsoShort(isoStr) {
        if (!isoStr) return "Never";
        const d = new Date(isoStr);
        return Number.isNaN(d.getTime()) ? isoStr : d.toLocaleString();
    }

    function applyDatabaseStatusIndicator(info) {
        const connected = Boolean(info && info.connected);
        const configured = info ? info.configured !== false : false;
        const label = connected ? "CONNECTED" : (configured ? "DISCONNECTED" : "UNCONFIGURED");

        if (dbDot) {
            dbDot.className = connected ? "status-indicator active" : "status-indicator";
        }
        if (dbStatusText) dbStatusText.textContent = label;
        if (sidebarDbDot) {
            sidebarDbDot.className = connected ? "live-dot" : "live-dot db-dot-off";
        }
        if (dbPanelBadge) {
            dbPanelBadge.textContent = label;
            dbPanelBadge.className = connected
                ? "badge-status db-badge-connected"
                : "badge-status db-badge-disconnected";
        }
        if (dbProviderValue && info.provider) {
            dbProviderValue.textContent = info.provider;
        }
        if (dbLastConnectedValue) {
            dbLastConnectedValue.textContent = formatIsoShort(info.last_connected_at);
        }
        if (dbErrorNote) {
            if (!connected && info.last_error) {
                dbErrorNote.textContent = info.last_error;
                dbErrorNote.style.display = "block";
            } else {
                dbErrorNote.style.display = "none";
            }
        }
    }

    async function loadDatabaseStatus(forceHealthCheck = false) {
        try {
            const [healthRes, statsRes] = await Promise.all([
                fetch(`/api/database/health?refresh=${forceHealthCheck ? "true" : "false"}`),
                fetch("/api/database/stats"),
            ]);
            if (healthRes.ok) {
                const health = await healthRes.json();
                applyDatabaseStatusIndicator(health);
            }
            if (statsRes.ok) {
                const stats = await statsRes.json();
                if (dbStatOrders) dbStatOrders.textContent = stats.packing_orders ?? 0;
                if (dbStatDetections) dbStatDetections.textContent = stats.detection_logs ?? 0;
                if (dbStatInventory) dbStatInventory.textContent = stats.inventory_items ?? 0;
                if (stats.last_connected_at && dbLastConnectedValue) {
                    dbLastConnectedValue.textContent = formatIsoShort(stats.last_connected_at);
                }
            }
        } catch (err) {
            applyDatabaseStatusIndicator({
                connected: false,
                configured: true,
                last_error: "Unable to query database health endpoint.",
            });
        }
    }

    function refreshDbFilterDropdown(entity) {
        if (!dbStatusFilter) return;
        const opts = dbStatusFilterOptions[entity] || [];
        dbStatusFilter.innerHTML = "";
        if (opts.length === 0) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.textContent = "No Status Filter";
            dbStatusFilter.appendChild(opt);
            dbStatusFilter.disabled = true;
            return;
        }
        dbStatusFilter.disabled = false;
        opts.forEach((val) => {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = val ? val.toUpperCase() : "All Statuses";
            dbStatusFilter.appendChild(opt);
        });
    }

    function escapeHtml(value) {
        return String(value ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function renderDbHistoryTable(entity, rows) {
        if (!theadDbHistory || !tbodyDbHistory) return;
        const schemas = {
            "packing-orders": {
                cols: ["ID", "Order Code", "Name", "Expected Items", "Status", "Created"],
                row: (r) => [r.id, r.order_code, r.order_name, (r.expected_items || []).join(", "), r.status, formatIsoShort(r.created_at)],
            },
            "packing-events": {
                cols: ["ID", "Order ID", "Detected", "Expected", "Type", "Confidence", "Created"],
                row: (r) => [r.id, r.order_id, r.detected_item, r.expected_item || "-", r.event_type, r.confidence != null ? `${(r.confidence * 100).toFixed(1)}%` : "-", formatIsoShort(r.created_at)],
            },
            "detections": {
                cols: ["ID", "Class", "Confidence", "BBox", "Model", "Created"],
                row: (r) => [r.id, r.object_class, `${(r.confidence * 100).toFixed(1)}%`, `[${(r.bounding_box || []).join(", ")}]`, r.model_name, formatIsoShort(r.created_at)],
            },
            "inventory": {
                cols: ["ID", "Name", "Class", "Qty", "Shelf ID", "Status", "Created"],
                row: (r) => [r.id, r.item_name, r.item_class, r.quantity, r.shelf_id ?? "-", r.status, formatIsoShort(r.created_at)],
            },
            "routing-history": {
                cols: ["ID", "Source", "Destination", "Distance", "Waypoints", "Status", "Created"],
                row: (r) => [r.id, r.source_location, r.destination_shelf, Number(r.route_distance).toFixed(2), (r.waypoints || []).length, r.route_status, formatIsoShort(r.created_at)],
            },
            "mistake-predictions": {
                cols: ["ID", "Predicted", "Expected", "Risk", "Confidence", "Status", "Created"],
                row: (r) => [r.id, r.predicted_item, r.expected_item || "-", r.risk_level, `${(r.confidence * 100).toFixed(1)}%`, r.prediction_status, formatIsoShort(r.created_at)],
            },
            "snapshots": {
                cols: ["ID", "Filename", "Path", "Source", "Created"],
                row: (r) => [r.id, r.filename, r.file_path, (r.metadata && r.metadata.source) || "-", formatIsoShort(r.created_at)],
            },
        };

        const schema = schemas[entity];
        if (!schema) return;

        theadDbHistory.innerHTML = `<tr>${schema.cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
        if (!rows || rows.length === 0) {
            tbodyDbHistory.innerHTML = `<tr class="empty-row"><td colspan="${schema.cols.length}">No records found in ${escapeHtml(entity)}.</td></tr>`;
            return;
        }

        tbodyDbHistory.innerHTML = rows
            .map((r) => `<tr>${schema.row(r).map((v) => `<td>${escapeHtml(v)}</td>`).join("")}</tr>`)
            .join("");
    }

    async function loadDatabaseHistory() {
        const entity = state.dbEntity || "packing-orders";
        const filterText = (dbFilterInput ? dbFilterInput.value.trim() : "");
        const statusVal = (dbStatusFilter ? dbStatusFilter.value : "");
        const params = new URLSearchParams({ limit: "100" });

        if (statusVal) {
            if (entity === "packing-orders" || entity === "inventory") params.set("status", statusVal);
            else if (entity === "packing-events") params.set("event_type", statusVal);
            else if (entity === "routing-history") params.set("route_status", statusVal);
            else if (entity === "mistake-predictions") params.set("risk_level", statusVal);
        }
        if (filterText) {
            if (entity === "detections") params.set("object_class", filterText);
            else if (entity === "inventory") params.set("item_class", filterText);
            else if (entity === "routing-history") params.set("destination_shelf", filterText);
        }

        try {
            const res = await fetch(`/api/database/${entity}?${params.toString()}`);
            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                if (dbHistoryBanner) {
                    dbHistoryBanner.textContent = err.detail || "Supabase PostgreSQL is disconnected.";
                    dbHistoryBanner.style.display = "block";
                }
                renderDbHistoryTable(entity, []);
                return;
            }
            if (dbHistoryBanner) dbHistoryBanner.style.display = "none";
            let rows = await res.json();
            if (filterText && !["detections", "inventory", "routing-history"].includes(entity)) {
                const needle = filterText.toLowerCase();
                rows = rows.filter((r) => JSON.stringify(r).toLowerCase().includes(needle));
            }
            renderDbHistoryTable(entity, rows);
        } catch (err) {
            if (dbHistoryBanner) {
                dbHistoryBanner.textContent = "Failed to load database history.";
                dbHistoryBanner.style.display = "block";
            }
            renderDbHistoryTable(entity, []);
        }
    }

    if (btnRefreshDbStatus) {
        btnRefreshDbStatus.addEventListener("click", () => loadDatabaseStatus(true));
    }
    if (btnOpenDbHistory) {
        btnOpenDbHistory.addEventListener("click", () => {
            const navBtn = document.getElementById("navDatabase");
            if (navBtn) navBtn.click();
        });
    }
    if (dbHistoryTabs) {
        dbHistoryTabs.querySelectorAll("button[data-entity]").forEach((btn) => {
            btn.addEventListener("click", () => {
                dbHistoryTabs.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
                btn.classList.add("active");
                state.dbEntity = btn.getAttribute("data-entity");
                refreshDbFilterDropdown(state.dbEntity);
                loadDatabaseHistory();
            });
        });
    }
    if (btnReloadDbHistory) {
        btnReloadDbHistory.addEventListener("click", loadDatabaseHistory);
    }
    if (dbStatusFilter) {
        dbStatusFilter.addEventListener("change", loadDatabaseHistory);
    }
    if (dbFilterInput) {
        let dbFilterTimer = null;
        dbFilterInput.addEventListener("input", () => {
            clearTimeout(dbFilterTimer);
            dbFilterTimer = setTimeout(loadDatabaseHistory, 250);
        });
    }

    // -------------------------------------------------------------------------
    // Bootstrap & Initialization
    // -------------------------------------------------------------------------
    refreshDbFilterDropdown(state.dbEntity);
    connectWebSocket();
    loadCameraSources();
    loadSnapshots();
    loadDatabaseStatus(true);
    setInterval(() => loadDatabaseStatus(false), 15000);
});
