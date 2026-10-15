/**
 * VisionLogix — Interactive 3D Virtual Warehouse
 * Built with Three.js. Visualizes multi-tier storage racks, interactive raycast selection,
 * capacity indicators, and real vs demo parcel staging.
 */

class Warehouse3D {
    constructor(containerId, canvasId) {
        this.container = document.getElementById(containerId);
        this.canvas = document.getElementById(canvasId);
        this.shelvesData = [];
        this.shelfMeshes = [];
        this.selectedShelfId = "B-201";

        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();

        this.init();
    }

    init() {
        if (!this.container || !this.canvas || typeof THREE === "undefined") {
            console.warn("Three.js or warehouse canvas container not available.");
            return;
        }

        const width = this.container.clientWidth || 800;
        const height = this.container.clientHeight || 500;

        // 1. Scene
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x060911);
        this.scene.fog = new THREE.FogExp2(0x060911, 0.04);

        // 2. Camera
        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
        this.camera.position.set(0, 5, 8);

        // 3. Renderer
        this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

        // 4. Controls
        if (typeof THREE.OrbitControls !== "undefined") {
            this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
            this.controls.enableDamping = true;
            this.controls.dampingFactor = 0.05;
            this.controls.maxPolarAngle = Math.PI / 2 - 0.05; // Do not go below floor
            this.controls.minDistance = 3;
            this.controls.maxDistance = 20;
        }

        // 5. Lighting
        this.setupLighting();

        // 6. Environment (Floor & Grid)
        this.setupEnvironment();

        // 7. Load Shelves Data from Backend API
        this.fetchShelvesData();

        // 8. Event Listeners
        window.addEventListener("resize", () => this.handleResize());
        this.canvas.addEventListener("click", (e) => this.onCanvasClick(e));

        // 9. Animation Loop
        this.animate = this.animate.bind(this);
        requestAnimationFrame(this.animate);
    }

    setupLighting() {
        // Ambient soft blue light
        const ambientLight = new THREE.AmbientLight(0x1e293b, 1.2);
        this.scene.add(ambientLight);

        // Main overhead directional light
        const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.5);
        dirLight.position.set(5, 12, 6);
        dirLight.castShadow = true;
        dirLight.shadow.mapSize.width = 1024;
        dirLight.shadow.mapSize.height = 1024;
        this.scene.add(dirLight);

        // Subtle electric cyan point light
        const pointLight = new THREE.PointLight(0x00f2fe, 1.8, 15);
        pointLight.position.set(0, 3, 2);
        this.scene.add(pointLight);
    }

    setupEnvironment() {
        // Warehouse Floor
        const floorGeo = new THREE.PlaneGeometry(30, 30);
        const floorMat = new THREE.MeshStandardMaterial({
            color: 0x090e1a,
            roughness: 0.8,
            metalness: 0.2,
        });
        const floor = new THREE.Mesh(floorGeo, floorMat);
        floor.rotation.x = -Math.PI / 2;
        floor.receiveShadow = true;
        this.scene.add(floor);

        // Electric cyan floor grid
        const gridHelper = new THREE.GridHelper(30, 30, 0x00f2fe, 0x1e293b);
        gridHelper.position.y = 0.01;
        this.scene.add(gridHelper);
    }

    async fetchShelvesData() {
        try {
            const res = await fetch("/api/warehouse/shelves");
            const data = await res.json();
            this.shelvesData = data.shelves || [];
            this.renderShelves();
            this.updateDetailsPanel(this.selectedShelfId, data.allocation_status);
        } catch (err) {
            console.error("Failed to fetch warehouse shelf inventory:", err);
        }
    }

    renderShelves() {
        // Clear previous meshes if any
        this.shelfMeshes.forEach((m) => this.scene.remove(m));
        this.shelfMeshes = [];

        this.shelvesData.forEach((shelf) => {
            const group = new THREE.Group();
            group.position.set(shelf.position[0], shelf.position[1], shelf.position[2]);
            group.userData = { shelfId: shelf.id };

            // Rack frame structure (uprights & beam)
            const rackMat = new THREE.MeshStandardMaterial({
                color: shelf.id === this.selectedShelfId ? 0x00f2fe : 0x1e3a8a,
                roughness: 0.4,
                metalness: 0.7,
                emissive: shelf.id === this.selectedShelfId ? 0x004466 : 0x000000,
            });

            // Shelf platform beam
            const beamGeo = new THREE.BoxGeometry(2.2, 0.08, 1.2);
            const beamMesh = new THREE.Mesh(beamGeo, rackMat);
            beamMesh.castShadow = true;
            beamMesh.receiveShadow = true;
            group.add(beamMesh);

            // Upright support legs
            const legMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.8 });
            const legGeo = new THREE.BoxGeometry(0.08, 2.4, 0.08);

            [-1.05, 1.05].forEach((lx) => {
                [-0.55, 0.55].forEach((lz) => {
                    const leg = new THREE.Mesh(legGeo, legMat);
                    leg.position.set(lx, 0.3 - shelf.position[1] + 1.2, lz);
                    leg.castShadow = true;
                    group.add(leg);
                });
            });

            // Parcels / Items on shelf
            if (shelf.items && shelf.items.length > 0) {
                shelf.items.forEach((item, idx) => {
                    const isRealPipeline = item.mode && item.mode.includes("REAL");
                    const boxMat = new THREE.MeshStandardMaterial({
                        color: isRealPipeline ? 0xf59e0b : 0x00f2fe,
                        roughness: 0.5,
                        metalness: 0.3,
                        emissive: isRealPipeline ? 0x78350f : 0x002b36,
                    });

                    const boxGeo = new THREE.BoxGeometry(0.7, 0.45, 0.6);
                    const boxMesh = new THREE.Mesh(boxGeo, boxMat);
                    boxMesh.position.set(idx * 0.8 - 0.4, 0.25, 0);
                    boxMesh.castShadow = true;
                    group.add(boxMesh);
                });
            }

            this.scene.add(group);
            this.shelfMeshes.push(group);
        });
    }

    onCanvasClick(event) {
        const rect = this.canvas.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        const intersects = this.raycaster.intersectObjects(this.scene.children, true);

        for (let i = 0; i < intersects.length; i++) {
            let obj = intersects[i].object;
            while (obj.parent && !obj.userData.shelfId && obj.parent !== this.scene) {
                obj = obj.parent;
            }
            if (obj.userData && obj.userData.shelfId) {
                this.selectedShelfId = obj.userData.shelfId;
                this.renderShelves();
                this.updateDetailsPanel(this.selectedShelfId);
                break;
            }
        }
    }

    updateDetailsPanel(shelfId, allocationMsg) {
        const shelf = this.shelvesData.find((s) => s.id === shelfId);
        if (!shelf) return;

        const titleEl = document.getElementById("shelfDetailTitle");
        const statusEl = document.getElementById("shelfDetailStatus");
        const sectionEl = document.getElementById("shelfSection");
        const tierEl = document.getElementById("shelfTier");
        const maxVolEl = document.getElementById("shelfMaxVol");
        const maxWeightEl = document.getElementById("shelfMaxWeight");
        const utilEl = document.getElementById("shelfUtil");
        const itemsListEl = document.getElementById("shelfItemsList");
        const allocTextEl = document.getElementById("shelfAllocationText");

        if (titleEl) titleEl.textContent = `Shelf: ${shelf.id}`;
        if (statusEl) {
            statusEl.textContent = shelf.status;
            statusEl.className = shelf.status === "AVAILABLE" ? "badge-status text-cyan" : "badge-status";
        }
        if (sectionEl) sectionEl.textContent = shelf.section;
        if (tierEl) tierEl.textContent = `Tier ${shelf.tier}`;
        if (maxVolEl) maxVolEl.textContent = `${shelf.max_volume_cm3.toLocaleString()} cm³`;
        if (maxWeightEl) maxWeightEl.textContent = `${shelf.max_weight_kg} kg`;
        if (utilEl) utilEl.textContent = `${shelf.current_utilization_pct}%`;

        if (itemsListEl) {
            if (!shelf.items || shelf.items.length === 0) {
                itemsListEl.innerHTML = `<div style="color: #64748b; font-style: italic;">No items currently placed on this shelf.</div>`;
            } else {
                let itemsHtml = "";
                shelf.items.forEach((item) => {
                    const isReal = item.mode && item.mode.includes("REAL");
                    itemsHtml += `
                        <div class="item-card">
                            <div class="item-card-header">
                                <strong>${item.name}</strong>
                                <span class="item-mode-badge ${isReal ? "real" : ""}">${item.mode || "DEMO DATA"}</span>
                            </div>
                            <div style="font-family: monospace; font-size: 11px; color: #94a3b8;">
                                ${item.dims_cm ? `Dimensions: ${JSON.stringify(item.dims_cm)} cm` : ""}
                                ${item.dims_px ? `Raw Pixels: ${JSON.stringify(item.dims_px)} px` : ""}
                            </div>
                        </div>
                    `;
                });
                itemsListEl.innerHTML = itemsHtml;
            }
        }

        if (allocTextEl && allocationMsg) {
            allocTextEl.textContent = allocationMsg;
        }
    }

    handleResize() {
        if (!this.container || !this.renderer || !this.camera) return;
        const width = this.container.clientWidth;
        const height = this.container.clientHeight || 500;
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
    }

    animate() {
        requestAnimationFrame(this.animate);
        if (this.controls) this.controls.update();
        if (this.renderer && this.scene && this.camera) {
            this.renderer.render(this.scene, this.camera);
        }
    }
}

// Global initialization
window.addEventListener("DOMContentLoaded", () => {
    window.warehouse3D = new Warehouse3D("warehouse3dContainer", "warehouseCanvas");
});
