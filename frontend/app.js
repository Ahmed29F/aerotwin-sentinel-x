(function () {
  "use strict";

  var isHttp = window.location.protocol === "http:" || window.location.protocol === "https:";
  var isLocalBackend =
    isHttp &&
    (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost");
  var state = {
    mode: isLocalBackend ? "live" : "replay",
    playing: true,
    speed: 1,
    camMode: "follow",
    replayFrames: [],
    replayIndex: 0,
    lastStepMs: 0,
    history: [],
    maxHistory: 180,
    ws: null,
    lastFrame: null,
    ablationRuns: [],
  };

  var el = {
    btnLive: document.getElementById("btn-mode-live"),
    btnReplay: document.getElementById("btn-mode-replay"),
    btnTheme: document.getElementById("btn-theme-toggle"),
    btnPlayPause: document.getElementById("btn-play-pause"),
    btnReset: document.getElementById("btn-reset"),
    scrubber: document.getElementById("scrubber"),
    selectScenario: document.getElementById("select-scenario"),
    chkFailover: document.getElementById("chk-failover"),
    btnClearAttack: document.getElementById("btn-clear-attack"),
    btnExport: document.getElementById("btn-export-bundle"),
    btnOpenBench: document.getElementById("btn-open-benchmarks"),
    btnCloseBench: document.getElementById("btn-close-benchmarks"),
    modalBench: document.getElementById("benchmarks-modal"),
    benchTbody: document.getElementById("bench-tbody"),
    connBadge: document.getElementById("conn-badge"),
    safetyBadge: document.getElementById("safety-badge"),
    hudTime: document.getElementById("hud-time"),
    hudAlt: document.getElementById("hud-alt"),
    hudErr: document.getElementById("hud-err"),
    hudScore: document.getElementById("hud-score"),
    valAttack: document.getElementById("val-attack"),
    valChannel: document.getElementById("val-channel"),
    valGeofence: document.getElementById("val-geofence"),
    valScenario: document.getElementById("val-scenario"),
    barGps: document.getElementById("bar-trust-gps"),
    barImu: document.getElementById("bar-trust-imu"),
    barBaro: document.getElementById("bar-trust-baro"),
    pctGps: document.getElementById("val-trust-gps"),
    pctImu: document.getElementById("val-trust-imu"),
    pctBaro: document.getElementById("val-trust-baro"),
    xaiFactors: document.getElementById("xai-factors"),
    oscErrReadout: document.getElementById("osc-err-readout"),
    oscNisReadout: document.getElementById("osc-nis-readout"),
    canvasErr: document.getElementById("canvas-error"),
    canvasAnomaly: document.getElementById("canvas-anomaly"),
    threeContainer: document.getElementById("three-container"),
  };

  function nedToThree(ned) {
    // Map NED (N, E, D) to right-handed Three.js (East=+X, Up=-D=+Y, South=-N=+Z).
    return new THREE.Vector3(ned[1], -ned[2], -ned[0]);
  }

  function quatNedToThree(q) {
    // q = [w, x, y, z] in FRD/NED -> Three.js (qy, -qz, -qx, qw).
    return new THREE.Quaternion(q[2], -q[3], -q[1], q[0]);
  }

  // --- Three.js Scene ---
  var three = {
    ok: typeof THREE !== "undefined",
    scene: null,
    camera: null,
    renderer: null,
    truthGroup: null,
    twinGroup: null,
    twinMat: null,
    rotors: [],
    ellipsoid: null,
    gpsMarker: null,
    truthTrail: null,
    twinTrail: null,
    truthTrailPts: [],
    twinTrailPts: [],
    orbitYaw: 0.72,
    orbitPitch: 0.48,
    orbitDist: 22.0,
    dragging: false,
    lastPtrX: 0,
    lastPtrY: 0,
  };

  function buildQuadMesh(wireframe, colorHex) {
    var group = new THREE.Group();
    var mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      wireframe: wireframe,
      roughness: 0.45,
      metalness: 0.25,
    });
    var body = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.14, 0.65), mat);
    group.add(body);

    var armGeo = new THREE.BoxGeometry(1.15, 0.05, 0.06);
    var armA = new THREE.Mesh(armGeo, mat);
    armA.rotation.y = Math.PI / 4;
    group.add(armA);
    var armB = new THREE.Mesh(armGeo, mat);
    armB.rotation.y = -Math.PI / 4;
    group.add(armB);

    // Nose cone pointing Forward (-Z in local Three.js space).
    var nose = new THREE.Mesh(
      new THREE.ConeGeometry(0.11, 0.28, 8),
      new THREE.MeshBasicMaterial({ color: wireframe ? colorHex : 0x38bdf8, wireframe: wireframe })
    );
    nose.rotation.x = -Math.PI / 2;
    nose.position.set(0, 0.05, -0.42);
    group.add(nose);

    var rotorOffsets = [
      [0.42, 0.06, -0.42],
      [-0.42, 0.06, 0.42],
      [-0.42, 0.06, -0.42],
      [0.42, 0.06, 0.42],
    ];
    var rotorMeshes = [];
    var rotorGeo = new THREE.CylinderGeometry(0.24, 0.24, 0.02, 16);
    var rotorMat = new THREE.MeshBasicMaterial({
      color: wireframe ? colorHex : 0x94a3b8,
      wireframe: wireframe,
      transparent: true,
      opacity: wireframe ? 0.55 : 0.72,
    });
    for (var i = 0; i < rotorOffsets.length; i++) {
      var r = new THREE.Mesh(rotorGeo, rotorMat);
      r.position.set(rotorOffsets[i][0], rotorOffsets[i][1], rotorOffsets[i][2]);
      group.add(r);
      rotorMeshes.push(r);
    }

    return { group: group, mat: mat, rotors: rotorMeshes };
  }

  function initThree() {
    if (!three.ok) {
      return;
    }
    var w = el.threeContainer.clientWidth || 640;
    var h = el.threeContainer.clientHeight || 410;
    three.scene = new THREE.Scene();
    three.scene.background = new THREE.Color(0x0e1116);

    three.camera = new THREE.PerspectiveCamera(48, w / h, 0.1, 400);
    three.renderer = new THREE.WebGLRenderer({ antialias: true });
    three.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    three.renderer.setSize(w, h);
    el.threeContainer.appendChild(three.renderer.domElement);

    var hemi = new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 0.9);
    three.scene.add(hemi);
    var dir = new THREE.DirectionalLight(0xffffff, 0.7);
    dir.position.set(16, 28, 12);
    three.scene.add(dir);

    var grid = new THREE.GridHelper(60, 30, 0x334155, 0x1e293b);
    three.scene.add(grid);

    var axes = new THREE.AxesHelper(3.5);
    axes.position.set(0, 0.03, 0);
    three.scene.add(axes);

    var waypoints = [
      [0, 0, -10],
      [14, 0, -10],
      [14, 14, -12],
      [0, 14, -10],
    ];
    var ringGeo = new THREE.RingGeometry(0.55, 0.72, 24);
    var ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.45,
    });
    for (var i = 0; i < waypoints.length; i++) {
      var ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.copy(nedToThree(waypoints[i]));
      three.scene.add(ring);
    }

    var truthBuild = buildQuadMesh(false, 0xe2e8f0);
    three.truthGroup = truthBuild.group;
    three.rotors = truthBuild.rotors;
    three.scene.add(three.truthGroup);

    var twinBuild = buildQuadMesh(true, 0x38bdf8);
    three.twinGroup = twinBuild.group;
    three.twinMat = twinBuild.mat;
    three.scene.add(three.twinGroup);

    three.ellipsoid = new THREE.Mesh(
      new THREE.SphereGeometry(1.0, 16, 12),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        wireframe: true,
        transparent: true,
        opacity: 0.16,
      })
    );
    three.scene.add(three.ellipsoid);

    three.gpsMarker = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.32, 0),
      new THREE.MeshBasicMaterial({ color: 0xdc2626, wireframe: true })
    );
    three.gpsMarker.visible = false;
    three.scene.add(three.gpsMarker);

    three.truthTrail = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.7 })
    );
    three.scene.add(three.truthTrail);

    three.twinTrail = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
    );
    three.scene.add(three.twinTrail);

    var dom = three.renderer.domElement;
    dom.addEventListener("pointerdown", function (ev) {
      three.dragging = true;
      three.lastPtrX = ev.clientX;
      three.lastPtrY = ev.clientY;
    });
    window.addEventListener("pointerup", function () {
      three.dragging = false;
    });
    window.addEventListener("pointermove", function (ev) {
      if (!three.dragging) {
        return;
      }
      var dx = ev.clientX - three.lastPtrX;
      var dy = ev.clientY - three.lastPtrY;
      three.lastPtrX = ev.clientX;
      three.lastPtrY = ev.clientY;
      three.orbitYaw -= dx * 0.008;
      three.orbitPitch = Math.max(0.12, Math.min(1.45, three.orbitPitch + dy * 0.008));
    });
    dom.addEventListener(
      "wheel",
      function (ev) {
        ev.preventDefault();
        three.orbitDist = Math.max(6, Math.min(55, three.orbitDist + ev.deltaY * 0.015));
      },
      { passive: false }
    );
  }

  function resizeThree() {
    if (!three.ok || !three.renderer) {
      return;
    }
    var w = el.threeContainer.clientWidth || 640;
    var h = el.threeContainer.clientHeight || 410;
    three.camera.aspect = w / h;
    three.camera.updateProjectionMatrix();
    three.renderer.setSize(w, h);
  }

  function clearTrails() {
    three.truthTrailPts = [];
    three.twinTrailPts = [];
    if (three.truthTrail) {
      three.truthTrail.geometry.setFromPoints([]);
      three.twinTrail.geometry.setFromPoints([]);
    }
  }

  function updateThreeFromFrame(frame) {
    if (!three.ok || !three.truthGroup || !frame) {
      return;
    }
    var pTruth = nedToThree(frame.truth_pos);
    var pTwin = nedToThree(frame.twin_pos);

    three.truthGroup.position.copy(pTruth);
    if (frame.truth_quat) {
      three.truthGroup.quaternion.copy(quatNedToThree(frame.truth_quat));
    }
    three.twinGroup.position.copy(pTwin);
    if (frame.twin_euler) {
      var e = frame.twin_euler;
      three.twinGroup.rotation.set(e[1], -e[2], -e[0], "YXZ");
    }

    var twinColor = frame.is_anomalous ? 0xdc2626 : 0x38bdf8;
    three.twinMat.color.setHex(twinColor);
    three.ellipsoid.material.color.setHex(twinColor);
    three.ellipsoid.position.copy(pTwin);
    if (frame.pos_std) {
      three.ellipsoid.scale.set(
        Math.min(4.5, Math.max(0.25, 3.0 * frame.pos_std[1])),
        Math.min(4.5, Math.max(0.25, 3.0 * frame.pos_std[2])),
        Math.min(4.5, Math.max(0.25, 3.0 * frame.pos_std[0]))
      );
    }

    if (frame.gps_obs) {
      three.gpsMarker.visible = true;
      three.gpsMarker.position.copy(nedToThree(frame.gps_obs));
    } else {
      three.gpsMarker.visible = false;
    }

    three.truthTrailPts.push(pTruth.clone());
    three.twinTrailPts.push(pTwin.clone());
    if (three.truthTrailPts.length > 260) {
      three.truthTrailPts.shift();
      three.twinTrailPts.shift();
    }
    three.truthTrail.geometry.setFromPoints(three.truthTrailPts);
    three.twinTrail.geometry.setFromPoints(three.twinTrailPts);
  }

  function renderThreeLoop() {
    requestAnimationFrame(renderThreeLoop);
    if (state.mode === "replay" && state.playing && state.replayFrames.length > 0) {
      var now = performance.now();
      var stepInterval = 100 / state.speed;
      if (now - state.lastStepMs >= stepInterval) {
        state.lastStepMs = now;
        applyFrame(state.replayFrames[state.replayIndex]);
        el.scrubber.value = String(state.replayIndex);
        state.replayIndex = (state.replayIndex + 1) % state.replayFrames.length;
        if (state.replayIndex === 0) {
          clearTrails();
          state.history = [];
        }
      }
    }

    if (three.ok && three.renderer) {
      for (var i = 0; i < three.rotors.length; i++) {
        three.rotors[i].rotation.y += 0.42;
      }
      var target = new THREE.Vector3(7, 8, -7);
      if (state.camMode === "follow" && three.truthGroup) {
        target.copy(three.truthGroup.position);
      } else if (state.camMode === "top") {
        three.camera.position.set(7, 42, -7.01);
        three.camera.lookAt(7, 0, -7);
        three.renderer.render(three.scene, three.camera);
        return;
      }
      var dist = state.camMode === "overview" ? Math.max(26, three.orbitDist) : three.orbitDist;
      var cx = target.x + dist * Math.cos(three.orbitPitch) * Math.sin(three.orbitYaw);
      var cy = Math.max(1.5, target.y + dist * Math.sin(three.orbitPitch));
      var cz = target.z + dist * Math.cos(three.orbitPitch) * Math.cos(three.orbitYaw);
      three.camera.position.set(cx, cy, cz);
      three.camera.lookAt(target);
      three.renderer.render(three.scene, three.camera);
    }
  }

  // --- Oscilloscopes ---
  function drawOscilloscope(canvas, seriesList, yMax, thresholdVal) {
    var ctx = canvas.getContext("2d");
    var w = canvas.width;
    var h = canvas.height;
    var styles = getComputedStyle(document.documentElement);
    var bg = styles.getPropertyValue("--bg-panel").trim() || "#151a22";
    var grid = styles.getPropertyValue("--grid-line").trim() || "rgba(148,163,184,0.14)";
    var muted = styles.getPropertyValue("--text-muted").trim() || "#8b96a8";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    for (var g = 1; g < 4; g++) {
      var gy = (h * g) / 4;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    if (thresholdVal !== null && thresholdVal !== undefined) {
      var ty = h - (Math.min(thresholdVal, yMax) / yMax) * (h - 16) - 8;
      ctx.save();
      ctx.strokeStyle = "#d97706";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, ty);
      ctx.lineTo(w, ty);
      ctx.stroke();
      ctx.restore();
    }

    for (var s = 0; s < seriesList.length; s++) {
      var item = seriesList[s];
      var vals = item.values;
      if (vals.length < 2) {
        continue;
      }
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (var i = 0; i < vals.length; i++) {
        var px = (i / Math.max(1, state.maxHistory - 1)) * w;
        var norm = Math.min(Math.max(vals[i], 0), yMax) / yMax;
        var py = h - norm * (h - 16) - 8;
        if (i === 0) {
          ctx.moveTo(px, py);
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    }

    ctx.fillStyle = muted;
    ctx.font = "10px monospace";
    ctx.fillText("max " + yMax.toFixed(1), 6, 12);
  }

  function updateTrustBar(barEl, pctEl, val) {
    var pct = Math.round(Math.max(0, Math.min(1, val)) * 100);
    barEl.style.width = pct + "%";
    pctEl.textContent = pct + "%";
    if (pct >= 75) {
      barEl.style.backgroundColor = "var(--status-ok)";
    } else if (pct >= 40) {
      barEl.style.backgroundColor = "var(--status-warn)";
    } else {
      barEl.style.backgroundColor = "var(--status-crit)";
    }
  }

  function applyFrame(frame) {
    if (!frame) {
      return;
    }
    state.lastFrame = frame;
    var dx = frame.truth_pos[0] - frame.twin_pos[0];
    var dy = frame.truth_pos[1] - frame.twin_pos[1];
    var dz = frame.truth_pos[2] - frame.twin_pos[2];
    var twinErr = Math.sqrt(dx * dx + dy * dy + dz * dz);

    el.hudTime.textContent = frame.t.toFixed(2) + " s";
    el.hudAlt.textContent = (-frame.truth_pos[2]).toFixed(2) + " m";
    el.hudErr.textContent = twinErr.toFixed(2) + " m";
    el.hudScore.textContent = frame.anomaly_score.toFixed(3);

    el.valAttack.textContent = frame.attack_active ? "ACTIVE" : "CLEAR";
    el.valChannel.textContent = frame.channel || "none";
    el.valGeofence.textContent = frame.geofence_breached ? "BREACHED" : "SAFE";
    if (frame.scenario) {
      el.valScenario.textContent = frame.scenario;
    }

    el.safetyBadge.textContent = frame.safety_mode || "NOMINAL";
    el.safetyBadge.className =
      "status-pill " +
      (frame.safety_mode === "ISOLATED_RTH"
        ? "status-warn"
        : frame.is_anomalous
        ? "status-crit"
        : "status-ok");

    if (frame.trust) {
      updateTrustBar(el.barGps, el.pctGps, frame.trust.gps);
      updateTrustBar(el.barImu, el.pctImu, frame.trust.imu);
      updateTrustBar(el.barBaro, el.pctBaro, frame.trust.baro);
    }

    if (frame.factors && frame.factors.length > 0) {
      el.xaiFactors.innerHTML = frame.factors
        .map(function (f) {
          return "<li>" + f + "</li>";
        })
        .join("");
    }

    state.history.push({
      err: twinErr,
      gpsRes: frame.gps_res || 0,
      nis: frame.nis_gps || 0,
      score: frame.anomaly_score || 0,
    });
    if (state.history.length > state.maxHistory) {
      state.history.shift();
    }

    el.oscErrReadout.textContent =
      "err=" + twinErr.toFixed(2) + "m | gps=" + (frame.gps_res || 0).toFixed(2) + "m";
    el.oscNisReadout.textContent =
      "nis=" + (frame.nis_gps || 0).toFixed(1) + " | score=" + frame.anomaly_score.toFixed(3);

    drawOscilloscope(
      el.canvasErr,
      [
        {
          color: "#38bdf8",
          values: state.history.map(function (h) {
            return h.err;
          }),
        },
        {
          color: "#dc2626",
          values: state.history.map(function (h) {
            return h.gpsRes;
          }),
        },
      ],
      10.0,
      null
    );

    drawOscilloscope(
      el.canvasAnomaly,
      [
        {
          color: "#94a3b8",
          values: state.history.map(function (h) {
            return Math.min(h.nis / 30.0, 1.0);
          }),
        },
        {
          color: "#dc2626",
          values: state.history.map(function (h) {
            return h.score;
          }),
        },
      ],
      1.0,
      0.5
    );

    updateThreeFromFrame(frame);
  }

  function loadReplayScenario(scenarioKey) {
    var bundle = window.AEROTWIN_REPLAY_BUNDLE;
    if (!bundle || !bundle.scenarios) {
      el.connBadge.textContent = "NO REPLAY DATA";
      return;
    }
    var failoverKey = el.chkFailover.checked ? "failover_on" : "failover_off";
    var entry =
      (bundle.scenarios[scenarioKey] && bundle.scenarios[scenarioKey][failoverKey]) ||
      bundle.scenarios[scenarioKey];
    if (!entry || !entry.frames || entry.frames.length === 0) {
      return;
    }
    state.replayFrames = entry.frames;
    state.replayIndex = 0;
    state.history = [];
    clearTrails();
    el.scrubber.max = String(Math.max(0, state.replayFrames.length - 1));
    el.scrubber.value = "0";
    el.valScenario.textContent = scenarioKey;
    el.connBadge.textContent = "STATIC REPLAY";
    el.connBadge.className = "status-pill status-neutral";
    applyFrame(state.replayFrames[0]);
  }

  function connectLiveWs() {
    if (!isLocalBackend) {
      setMode("replay");
      return;
    }
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    var proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    var wsUrl = proto + "//" + window.location.host + "/ws/live";
    el.connBadge.textContent = "CONNECTING WS";
    var ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onopen = function () {
      el.connBadge.textContent = "LIVE WS 20Hz";
      el.connBadge.className = "status-pill status-ok";
      ws.send(
        JSON.stringify({
          cmd: "toggle_failover",
          enabled: el.chkFailover.checked,
        })
      );
    };

    ws.onmessage = function (ev) {
      if (state.mode !== "live") {
        return;
      }
      var frame = JSON.parse(ev.data);
      applyFrame(frame);
    };

    ws.onerror = function () {
      el.connBadge.textContent = "WS UNAVAILABLE";
      el.connBadge.className = "status-pill status-warn";
      setMode("replay");
    };

    ws.onclose = function () {
      if (state.mode === "live") {
        el.connBadge.textContent = "WS CLOSED";
        el.connBadge.className = "status-pill status-warn";
      }
    };
  }

  function setMode(nextMode) {
    state.mode = nextMode;
    el.btnLive.classList.toggle("active", nextMode === "live");
    el.btnReplay.classList.toggle("active", nextMode === "replay");
    clearTrails();
    state.history = [];
    if (nextMode === "live") {
      state.playing = true;
      el.btnPlayPause.textContent = "Pause";
      connectLiveWs();
    } else {
      if (state.ws) {
        state.ws.close();
        state.ws = null;
      }
      state.playing = true;
      el.btnPlayPause.textContent = "Pause";
      loadReplayScenario(el.selectScenario.value);
    }
  }

  function renderBenchmarksTable(runs) {
    if (!runs || runs.length === 0) {
      el.benchTbody.innerHTML = '<tr><td colspan="8">No benchmark records available.</td></tr>';
      return;
    }
    el.benchTbody.innerHTML = runs
      .map(function (r) {
        var lat = r.detection_latency_ms === null ? "n/a" : r.detection_latency_ms + " ms";
        return (
          "<tr>" +
          "<td>" + r.scenario + "</td>" +
          "<td>" + (r.failover_enabled ? "ON" : "OFF") + "</td>" +
          "<td>" + r.f1.toFixed(3) + "</td>" +
          "<td>" + r.fpr.toFixed(3) + "</td>" +
          "<td>" + lat + "</td>" +
          "<td>" + r.rmse_pos_m.toFixed(2) + " m</td>" +
          "<td>" + r.max_deviation_m.toFixed(2) + " m</td>" +
          "<td>" + (r.mission_safe ? "SAFE" : "BREACH") + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function loadBenchmarks() {
    var bundle = window.AEROTWIN_REPLAY_BUNDLE;
    if (bundle && bundle.ablation && bundle.ablation.length > 0) {
      renderBenchmarksTable(bundle.ablation);
    }
    if (isLocalBackend) {
      fetch("/api/benchmarks")
        .then(function (r) {
          return r.json();
        })
        .then(function (data) {
          if (data && data.runs && data.runs.length > 0) {
            renderBenchmarksTable(data.runs);
          }
        })
        .catch(function () {});
    }
  }

  function wireEvents() {
    el.btnLive.addEventListener("click", function () {
      setMode("live");
    });
    el.btnReplay.addEventListener("click", function () {
      setMode("replay");
    });

    el.btnTheme.addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme") || "dark";
      var next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      el.btnTheme.textContent = next === "dark" ? "Light" : "Dark";
      if (three.scene) {
        three.scene.background = new THREE.Color(next === "dark" ? 0x0e1116 : 0xf6f5f1);
      }
    });

    el.btnPlayPause.addEventListener("click", function () {
      state.playing = !state.playing;
      el.btnPlayPause.textContent = state.playing ? "Pause" : "Play";
      if (state.mode === "live" && state.ws && state.ws.readyState === 1) {
        state.ws.send(JSON.stringify({ cmd: state.playing ? "start" : "pause" }));
      }
    });

    el.btnReset.addEventListener("click", function () {
      clearTrails();
      state.history = [];
      if (state.mode === "live" && state.ws && state.ws.readyState === 1) {
        state.ws.send(JSON.stringify({ cmd: "reset" }));
      } else {
        state.replayIndex = 0;
        el.scrubber.value = "0";
        applyFrame(state.replayFrames[0]);
      }
    });

    el.scrubber.addEventListener("input", function () {
      if (state.mode !== "replay" || state.replayFrames.length === 0) {
        return;
      }
      state.replayIndex = Number(el.scrubber.value);
      applyFrame(state.replayFrames[state.replayIndex]);
    });

    document.querySelectorAll(".speed-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll(".speed-btn").forEach(function (b) {
          b.classList.remove("active");
        });
        btn.classList.add("active");
        state.speed = Number(btn.getAttribute("data-speed")) || 1;
      });
    });

    document.querySelectorAll(".cam-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll(".cam-btn").forEach(function (b) {
          b.classList.remove("active");
        });
        btn.classList.add("active");
        state.camMode = btn.getAttribute("data-cam") || "follow";
      });
    });

    el.selectScenario.addEventListener("change", function () {
      if (state.mode === "replay") {
        loadReplayScenario(el.selectScenario.value);
      }
    });

    el.chkFailover.addEventListener("change", function () {
      if (state.mode === "live" && state.ws && state.ws.readyState === 1) {
        state.ws.send(
          JSON.stringify({ cmd: "toggle_failover", enabled: el.chkFailover.checked })
        );
      } else if (state.mode === "replay") {
        loadReplayScenario(el.selectScenario.value);
      }
    });

    document.querySelectorAll(".btn-inject").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var scen = btn.getAttribute("data-inject");
        el.selectScenario.value = scen;
        if (state.mode === "live" && state.ws && state.ws.readyState === 1) {
          state.ws.send(JSON.stringify({ cmd: "inject", scenario: scen }));
        } else {
          setMode("replay");
          loadReplayScenario(scen);
        }
      });
    });

    el.btnClearAttack.addEventListener("click", function () {
      if (state.mode === "live" && state.ws && state.ws.readyState === 1) {
        state.ws.send(JSON.stringify({ cmd: "clear_attack" }));
      } else {
        el.selectScenario.value = "nominal";
        loadReplayScenario("nominal");
      }
    });

    el.btnExport.addEventListener("click", function () {
      var payload = {
        format: "aerotwin-flight-recorder-v1",
        exported_utc: new Date().toISOString(),
        mode: state.mode,
        scenario: el.selectScenario.value,
        frames: state.mode === "replay" ? state.replayFrames : [state.lastFrame],
      };
      var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "aerotwin_" + el.selectScenario.value + ".atsx.json";
      a.click();
      URL.revokeObjectURL(url);
    });

    el.btnOpenBench.addEventListener("click", function () {
      loadBenchmarks();
      el.modalBench.hidden = false;
    });
    el.btnCloseBench.addEventListener("click", function () {
      el.modalBench.hidden = true;
    });
    el.modalBench.addEventListener("click", function (ev) {
      if (ev.target === el.modalBench) {
        el.modalBench.hidden = true;
      }
    });
    window.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        el.modalBench.hidden = true;
      }
    });
    window.addEventListener("resize", resizeThree);
  }

  initThree();
  wireEvents();
  loadBenchmarks();
  if (isLocalBackend) {
    setMode("live");
  } else {
    setMode("replay");
  }
  renderThreeLoop();
})();
