window.addEventListener('load', () => {
    try {
        console.log("Initializing simulator...");

        const btnStart = document.getElementById('start-btn');
        const btnStop = document.getElementById('stop-btn');
        const uiConfidence = document.getElementById('confidence-val');
        const uiConfidenceBar = document.getElementById('confidence-bar');
        const uiPredClass = document.getElementById('pred-class-val');
        const uiTrueClass = document.getElementById('true-class-val');
        const statusBadge = document.querySelector('.badge');
        
        const GESTURE_NAMES = {
            0: "Rest", 1: "Index Ext", 2: "Peace", 3: "Middle Ext",
            4: "Ring Ext", 5: "Pinky Ext", 6: "Thumb Ext", 7: "Grasp"
        };
        
        let isPolling = false;
        let currentGesture = 0;
        let pollInterval;
        
        // --- THREE.JS SETUP ---
        const container = document.getElementById('three-container');
        let width = container.clientWidth || 400;
        let height = container.clientHeight || 400;
        
        console.log("Container size:", width, height);
        
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
        camera.position.set(0, 3, 8);
        camera.lookAt(0, 0, 0);
        
        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setSize(width, height);
        renderer.setPixelRatio(window.devicePixelRatio);
        container.appendChild(renderer.domElement);
        
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
        scene.add(ambientLight);
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
        dirLight.position.set(5, 5, 5);
        scene.add(dirLight);
        
        const material = new THREE.MeshStandardMaterial({ color: 0xcccccc, metalness: 0.3, roughness: 0.4 });
        const jointMat = new THREE.MeshStandardMaterial({ color: 0x3b82f6 });
        
        const palm = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.5, 0.5), material);
        scene.add(palm);
        
        const fingers = {};
        const TARGETS = { thumb: {t:0}, index: {t:0}, middle: {t:0}, ring: {t:0}, pinky: {t:0} };
        
        function createFinger(name, xOffset, yOffset, length, numJoints=3, isThumb=false) {
            const root = new THREE.Group();
            root.position.set(xOffset, yOffset, 0);
            
            const baseJoint = new THREE.Mesh(new THREE.SphereGeometry(0.3, 16, 16), jointMat);
            root.add(baseJoint);
        
            let currentRoot = root;
            const joints = [];
            const segLen = length / numJoints;
            
            for (let i = 0; i < numJoints; i++) {
                const segGroup = new THREE.Group();
                const seg = new THREE.Mesh(new THREE.BoxGeometry(0.35, segLen, 0.35), material);
                seg.position.y = segLen / 2;
                segGroup.add(seg);
                if (i < numJoints - 1) {
                    const nj = new THREE.Mesh(new THREE.SphereGeometry(0.25, 16, 16), jointMat);
                    nj.position.y = segLen;
                    segGroup.add(nj);
                }
                currentRoot.add(segGroup);
                joints.push(segGroup);
                
                const linkRoot = new THREE.Group();
                linkRoot.position.y = segLen;
                segGroup.add(linkRoot);
                currentRoot = linkRoot;
            }
            if (isThumb) {
                root.rotation.z = -Math.PI / 4;
                root.rotation.x = Math.PI / 4;
            }
            palm.add(root);
            fingers[name] = joints;
        }
        
        createFinger('thumb', -1.2, -0.5, 1.8, 2, true);
        createFinger('index', -0.8, 1.25, 2.2);
        createFinger('middle', -0.2, 1.25, 2.4);
        createFinger('ring', 0.4, 1.25, 2.2);
        createFinger('pinky', 0.9, 1.25, 1.7);
        
        palm.rotation.x = Math.PI / 6;
        
        function animate() {
            requestAnimationFrame(animate);
            palm.position.y = Math.sin(Date.now() * 0.002) * 0.1;
            for (const [name, joints] of Object.entries(fingers)) {
                joints.forEach(j => j.rotation.x += (TARGETS[name].t - j.rotation.x) * 0.15);
            }
            renderer.render(scene, camera);
        }
        animate();
        
        function applyGesture(g) {
            const R = Math.PI / 8, C = Math.PI / 2.2, O = 0;
            let t = { thumb: R, index: R, middle: R, ring: R, pinky: R };
            if (g===1) t = { thumb: C, index: O, middle: C, ring: C, pinky: C };
            if (g===2) t = { thumb: C, index: O, middle: O, ring: C, pinky: C };
            if (g===3) t = { thumb: C, index: C, middle: O, ring: C, pinky: C };
            if (g===4) t = { thumb: C, index: C, middle: C, ring: O, pinky: C };
            if (g===5) t = { thumb: C, index: C, middle: C, ring: C, pinky: O };
            if (g===6) t = { thumb: O, index: C, middle: C, ring: C, pinky: C };
            if (g===7) t = { thumb: C, index: C, middle: C, ring: C, pinky: C }; // Grasp
            for (let k in TARGETS) TARGETS[k].t = t[k];
        }
        
        // --- CHART SETUP ---
        const ctx = document.getElementById('signalChart').getContext('2d');
        const cData = {
            labels: Array(50).fill(''),
            datasets: [
                { data: Array(50).fill(0), borderColor: '#ff5722', tension: 0.4, pointRadius: 0 },
                { data: Array(50).fill(0), borderColor: '#4caf50', tension: 0.4, pointRadius: 0 },
                { data: Array(50).fill(0), borderColor: '#2196f3', tension: 0.4, pointRadius: 0 }
            ]
        };
        const chart = new Chart(ctx, {
            type: 'line',
            data: cData,
            options: {
                responsive: true, maintainAspectRatio: false, animation: false,
                scales: { x: { display: false }, y: { min: -1.5, max: 1.5 } },
                plugins: { legend: { display: false } }
            }
        });
        
        function updateChartPulse(g) {
            for(let i=0; i<3; i++) {
                let v = Math.sin(Date.now()*0.01 + i) * (g===0?0.3:1.2) + (Math.random()-0.5)*0.2;
                cData.datasets[i].data.push(v);
                cData.datasets[i].data.shift();
            }
            chart.update();
        }
        
        // --- LOGIC ---
        async function fetchPrediction() {
            if (!isPolling) return;
            try {
                // Ensure CORS does not block by specifying nothing specific
                const res = await fetch('http://127.0.0.1:5000/stream');
                const data = await res.json();
                
                currentGesture = data.predicted_gesture;
                applyGesture(currentGesture);
                updateChartPulse(currentGesture);
                
                uiConfidence.innerText = (data.confidence * 100).toFixed(1) + "%";
                uiConfidenceBar.style.width = (data.confidence * 100) + "%";
                uiPredClass.innerText = GESTURE_NAMES[currentGesture] || "G" + currentGesture;
                uiTrueClass.innerText = GESTURE_NAMES[data.true_gesture] || "G" + data.true_gesture;
                
            } catch (e) {
                console.error("Fetch error", e);
                statusBadge.textContent = "CONNECTION LOST";
                statusBadge.style.color = "#ef4444";
                stopPolling();
                alert("Connection lost to Python backend! Ensure serve_simulation.py is running on port 5000.");
            }
        }
        
        function startPolling() {
            isPolling = true;
            statusBadge.textContent = "SYSTEM NOMINAL";
            statusBadge.style.color = "#10b981";
            btnStart.style.display = 'none';
            btnStop.style.display = 'inline-block';
            pollInterval = setInterval(fetchPrediction, 250);
        }
        function stopPolling() {
            isPolling = false;
            clearInterval(pollInterval);
            statusBadge.textContent = "FEED PAUSED";
            statusBadge.style.color = "#f59e0b";
            btnStart.style.display = 'inline-block';
            btnStop.style.display = 'none';
        }
        
        btnStart.addEventListener('click', startPolling);
        btnStop.addEventListener('click', stopPolling);
        btnStop.style.display = 'none';
        
        applyGesture(0);
        console.log("Ready.");
    } catch(err) {
        alert("CRITICAL UI ERROR: " + err.message);
        console.error(err);
    }
});
