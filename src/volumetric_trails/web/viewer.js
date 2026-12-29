(() => {
  "use strict";

  const canvas = document.getElementById("viewport");
  const rendererBadge = document.getElementById("renderer-badge");
  const statsBadge = document.getElementById("stats-badge");
  const frameSlider = document.getElementById("frame-slider");
  const frameLabel = document.getElementById("frame-label");
  const windowSlider = document.getElementById("window-slider");
  const windowLabel = document.getElementById("window-label");
  const sizeSlider = document.getElementById("size-slider");
  const sizeLabel = document.getElementById("size-label");
  const playBtn = document.getElementById("play-btn");
  const resetCamBtn = document.getElementById("reset-cam-btn");
  const bgToggle = document.getElementById("bg-toggle");
  const orbitToggle = document.getElementById("orbit-toggle");
  const previewVideo = document.getElementById("preview-video");
  const glbLink = document.getElementById("glb-download");
  const mp4Link = document.getElementById("mp4-download");
  const vtr4dLink = document.getElementById("vtr4d-download");
  const sceneMeta = document.getElementById("scene-meta");
  const uploadInput = document.getElementById("video-upload-input");
  const uploadBtn = document.getElementById("upload-run-btn");
  const demoBtn = document.getElementById("demo-run-btn");
  const maxFramesSlider = document.getElementById("max-frames-slider");
  const maxFramesLabel = document.getElementById("max-frames-label");
  const smoothSlider = document.getElementById("smooth-slider");
  const smoothLabel = document.getElementById("smooth-label");
  const pipelineLogs = document.getElementById("pipeline-logs");

  const prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = {
    playing: !prefersReduced,
    frame: 0,
    frameCount: 1,
    trailWindow: 18,
    pointSize: 3.5,
    showBg: true,
    autoOrbit: false,
    yaw: 0.35,
    pitch: 0.18,
    dist: 2.6,
    dragging: false,
    lastX: 0,
    lastY: 0,
    rafId: 0,
    lastTick: performance.now(),
    fps: 24,
    webgpuAvail: false,
    dispose: () => {},
  };
  playBtn.textContent = state.playing ? "Pause" : "Play";

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`panel-${btn.dataset.tab}`).classList.add("active");
    });
  });

  function parseVtr4d(buffer) {
    const dv = new DataView(buffer);
    const magic = String.fromCharCode(
      dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)
    );
    if (magic !== "VTR4") throw new Error("Invalid VTR4D header");
    const stride = dv.getUint16(6, true);
    const bgCount = dv.getUint32(8, true);
    const trailCount = dv.getUint32(12, true);
    const bmin = [dv.getFloat32(16, true), dv.getFloat32(20, true), dv.getFloat32(24, true)];
    const span = [dv.getFloat32(28, true), dv.getFloat32(32, true), dv.getFloat32(36, true)];
    const total = bgCount + trailCount;
    const positions = new Float32Array(total * 3);
    const colors = new Float32Array(total * 3);
    const frames = new Float32Array(total);
    const cx = bmin[0] + span[0] * 0.5;
    const cy = bmin[1] + span[1] * 0.5;
    const cz = bmin[2] + span[2] * 0.5;
    const scale = Math.max(span[0], span[1], span[2], 1e-4);

    let off = 40;
    for (let i = 0; i < total; i++, off += stride) {
      const qx = (dv.getInt16(off, true) + 32768) / 65535;
      const qy = (dv.getInt16(off + 2, true) + 32768) / 65535;
      const qz = (dv.getInt16(off + 4, true) + 32768) / 65535;
      positions[i * 3] = (bmin[0] + qx * span[0] - cx) / scale;
      positions[i * 3 + 1] = (bmin[1] + qy * span[1] - cy) / scale;
      positions[i * 3 + 2] = (bmin[2] + qz * span[2] - cz) / scale;
      colors[i * 3] = dv.getUint8(off + 6) / 255;
      colors[i * 3 + 1] = dv.getUint8(off + 7) / 255;
      colors[i * 3 + 2] = dv.getUint8(off + 8) / 255;
      frames[i] = dv.getUint16(off + 10, true);
    }
    return { positions, colors, frames, total, bgCount, trailCount };
  }

  function makeMVP(aspect) {
    const fov = 0.9, near = 0.05, far = 40.0;
    const f = 1.0 / Math.tan(fov * 0.5);
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const r00 = cy, r01 = 0, r02 = -sy;
    const r10 = sy * sp, r11 = cp, r12 = cy * sp;
    const r20 = sy * cp, r21 = -sp, r22 = cy * cp;
    const tz = -state.dist;
    const nf = 1 / (near - far);
    return new Float32Array([
      (f / aspect) * r00, f * r10, (far + near) * nf * r20, -r20,
      (f / aspect) * r01, f * r11, (far + near) * nf * r21, -r21,
      (f / aspect) * r02, f * r12, (far + near) * nf * r22, -r22,
      0, 0, (far + near) * nf * tz + 2 * far * near * nf, -tz,
    ]);
  }

  function initWebGL2(cloud, webgpuAvail) {
    const gl = canvas.getContext("webgl2", { antialias: true, powerPreference: "high-performance" });
    if (!gl) return null;
    rendererBadge.textContent = webgpuAvail ? "WebGPU Ready · WebGL2 Active" : "WebGL2 Active";

    const vsSrc = `#version 300 es
      in vec3 aPos; in vec3 aCol; in float aFrame;
      uniform mat4 uMVP; uniform float uFrame; uniform float uWin;
      uniform float uSize; uniform float uShowBg;
      out vec4 vCol;
      void main() {
        bool isBg = aFrame > 65000.0;
        float alpha = 0.0;
        if (isBg) { alpha = uShowBg * 0.35; }
        else {
          float age = uFrame - aFrame;
          if (age >= 0.0 && age <= uWin) alpha = 0.2 + 0.8 * (1.0 - age / max(uWin, 1.0));
        }
        vCol = vec4(aCol, alpha);
        gl_Position = alpha > 0.01 ? (uMVP * vec4(aPos, 1.0)) : vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = isBg ? max(1.5, uSize * 0.6) : uSize;
      }`;
    const fsSrc = `#version 300 es
      precision mediump float;
      in vec4 vCol; out vec4 frag;
      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        if (dot(c, c) > 0.25 || vCol.a < 0.01) discard;
        frag = vCol;
      }`;
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const mkBuf = (data, loc, size) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
      return b;
    };
    const bufs = [
      mkBuf(cloud.positions, gl.getAttribLocation(prog, "aPos"), 3),
      mkBuf(cloud.colors, gl.getAttribLocation(prog, "aCol"), 3),
      mkBuf(cloud.frames, gl.getAttribLocation(prog, "aFrame"), 1),
    ];
    const uMVP = gl.getUniformLocation(prog, "uMVP");
    const uFrame = gl.getUniformLocation(prog, "uFrame");
    const uWin = gl.getUniformLocation(prog, "uWin");
    const uSize = gl.getUniformLocation(prog, "uSize");
    const uShowBg = gl.getUniformLocation(prog, "uShowBg");
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.043, 0.063, 0.106, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);
      gl.uniformMatrix4fv(uMVP, false, makeMVP(w / h));
      gl.uniform1f(uFrame, state.frame);
      gl.uniform1f(uWin, state.trailWindow);
      gl.uniform1f(uSize, state.pointSize * dpr);
      gl.uniform1f(uShowBg, state.showBg ? 1.0 : 0.0);
      gl.drawArrays(gl.POINTS, 0, cloud.total);
    };

    const dispose = () => {
      bufs.forEach((b) => gl.deleteBuffer(b));
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
    return { draw, dispose };
  }

  function init2DFallback(cloud) {
    const ctx = canvas.getContext("2d");
    rendererBadge.textContent = "2D Canvas Fallback";
    const draw = () => {
      const w = (canvas.width = Math.max(1, canvas.clientWidth));
      const h = (canvas.height = Math.max(1, canvas.clientHeight));
      ctx.fillStyle = "#0b101b";
      ctx.fillRect(0, 0, w, h);
      const f = Math.min(w, h) * 0.65;
      for (let i = 0; i < cloud.total; i++) {
        const fr = cloud.frames[i];
        const isBg = fr > 65000;
        if (isBg && !state.showBg) continue;
        if (!isBg && (state.frame - fr < 0 || state.frame - fr > state.trailWindow)) continue;
        const x = cloud.positions[i * 3];
        const y = cloud.positions[i * 3 + 1];
        const z = cloud.positions[i * 3 + 2] + state.dist;
        if (z <= 0.1) continue;
        const sx = w * 0.5 + (x / z) * f;
        const sy = h * 0.5 - (y / z) * f;
        ctx.fillStyle = `rgb(${(cloud.colors[i * 3] * 255) | 0},${
          (cloud.colors[i * 3 + 1] * 255) | 0
        },${(cloud.colors[i * 3 + 2] * 255) | 0})`;
        ctx.fillRect(sx, sy, isBg ? 1.5 : state.pointSize, isBg ? 1.5 : state.pointSize);
      }
    };
    return { draw, dispose: () => {} };
  }

  async function loadScene() {
    cancelAnimationFrame(state.rafId);
    state.dispose();
    const res = await fetch(`/api/manifest?t=${Date.now()}`);
    if (!res.ok) {
      statsBadge.textContent = "No scene yet";
      sceneMeta.textContent = "Open Pipeline Studio to upload a video or generate a demo.";
      return;
    }
    const manifest = await res.json();
    const binBuf = await fetch(`/artifacts/${manifest.vtr4d.file}?t=${Date.now()}`).then((r) =>
      r.arrayBuffer()
    );
    const cloud = parseVtr4d(binBuf);

    state.frame = 0;
    state.frameCount = Math.max(1, manifest.vtr4d.frame_count);
    state.fps = manifest.fps || 24;
    state.trailWindow = manifest.trail_window_frames || 18;
    frameSlider.max = String(state.frameCount - 1);
    windowSlider.value = String(state.trailWindow);
    windowLabel.textContent = String(state.trailWindow);
    statsBadge.textContent = `${cloud.total.toLocaleString()} pts · ${(
      manifest.vtr4d.bytes / 1024
    ).toFixed(1)} KB`;
    sceneMeta.textContent = `Backend: ${manifest.backend.kind} (${manifest.backend.device}) · ${state.frameCount} frames · Drag to orbit, scroll to zoom.`;

    vtr4dLink.href = `/artifacts/${manifest.vtr4d.file}`;
    if (manifest.video_file) {
      previewVideo.src = `/artifacts/${manifest.video_file}?t=${Date.now()}`;
      mp4Link.href = `/artifacts/${manifest.video_file}`;
    }
    if (manifest.glb_file) glbLink.href = `/artifacts/${manifest.glb_file}`;
    else glbLink.style.display = "none";

    const renderer = initWebGL2(cloud, state.webgpuAvail) || init2DFallback(cloud);
    state.dispose = renderer.dispose;

    const loop = (now) => {
      const dt = (now - state.lastTick) / 1000;
      state.lastTick = now;
      if (state.playing) {
        state.frame = (state.frame + dt * state.fps) % state.frameCount;
        frameSlider.value = String(Math.floor(state.frame));
        frameLabel.textContent = String(Math.floor(state.frame));
      }
      if (state.autoOrbit && !prefersReduced) state.yaw += dt * 0.45;
      renderer.draw();
      state.rafId = requestAnimationFrame(loop);
    };
    state.lastTick = performance.now();
    state.rafId = requestAnimationFrame(loop);
  }

  async function boot() {
    state.webgpuAvail = Boolean(
      navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null))
    );
    await loadScene();
  }

  demoBtn.addEventListener("click", async () => {
    pipelineLogs.textContent = "Starting synthetic 4D demo pipeline...";
    const r = await fetch(
      `/api/demo?frames=${encodeURIComponent(maxFramesSlider.value)}&smooth_window=${encodeURIComponent(smoothSlider.value)}`,
      { method: "POST" }
    );
    const data = await r.json();
    pipelineLogs.textContent = (data.logs || [JSON.stringify(data)]).join("\n");
    if (r.ok) await loadScene();
  });

  uploadBtn.addEventListener("click", async () => {
    const file = uploadInput.files && uploadInput.files[0];
    if (!file) {
      pipelineLogs.textContent = "Please choose a video file first.";
      return;
    }
    pipelineLogs.textContent = `Uploading ${file.name} (${(file.size / 1048576).toFixed(2)} MB)...`;
    const r = await fetch(
      `/api/upload?filename=${encodeURIComponent(file.name)}&max_frames=${encodeURIComponent(maxFramesSlider.value)}&smooth_window=${encodeURIComponent(smoothSlider.value)}`,
      { method: "POST", body: file }
    );
    const data = await r.json();
    pipelineLogs.textContent = (data.logs || [JSON.stringify(data)]).join("\n");
    if (r.ok) await loadScene();
  });

  maxFramesSlider.addEventListener("input", () => {
    maxFramesLabel.textContent = maxFramesSlider.value;
  });
  smoothSlider.addEventListener("input", () => {
    smoothLabel.textContent = smoothSlider.value;
  });

  canvas.addEventListener("pointerdown", (e) => {
    state.dragging = true;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
  });
  window.addEventListener("pointerup", () => {
    state.dragging = false;
  });
  window.addEventListener("pointermove", (e) => {
    if (!state.dragging) return;
    state.yaw += (e.clientX - state.lastX) * 0.008;
    state.pitch = Math.max(-1.4, Math.min(1.4, state.pitch + (e.clientY - state.lastY) * 0.008));
    state.lastX = e.clientX;
    state.lastY = e.clientY;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      state.dist = Math.max(0.6, Math.min(10, state.dist * (1 + e.deltaY * 0.001)));
    },
    { passive: false }
  );
  playBtn.addEventListener("click", () => {
    state.playing = !state.playing;
    playBtn.textContent = state.playing ? "Pause" : "Play";
  });
  resetCamBtn.addEventListener("click", () => {
    state.yaw = 0.35;
    state.pitch = 0.18;
    state.dist = 2.6;
  });
  frameSlider.addEventListener("input", () => {
    state.playing = false;
    playBtn.textContent = "Play";
    state.frame = Number(frameSlider.value);
    frameLabel.textContent = frameSlider.value;
  });
  windowSlider.addEventListener("input", () => {
    state.trailWindow = Number(windowSlider.value);
    windowLabel.textContent = windowSlider.value;
  });
  sizeSlider.addEventListener("input", () => {
    state.pointSize = Number(sizeSlider.value);
    sizeLabel.textContent = sizeSlider.value;
  });
  bgToggle.addEventListener("change", () => {
    state.showBg = bgToggle.checked;
  });
  orbitToggle.addEventListener("change", () => {
    state.autoOrbit = orbitToggle.checked;
  });
  window.addEventListener("beforeunload", () => {
    cancelAnimationFrame(state.rafId);
    state.dispose();
  });

  boot().catch((err) => {
    rendererBadge.textContent = "Load Error";
    sceneMeta.textContent = String(err);
  });
})();
