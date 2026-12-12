/* EARTH ONLINE · 裸眼 3D (head-coupled perspective)
   The screen becomes a window onto the city: the eye position (from the front camera, the gyroscope, or the
   mouse for testing) drives an off-axis projection, so the city shifts in depth as you move your head.

   Load after three.min.js + OrbitControls.js and before the deferred engine script. It touches no engine code:
   - it wraps THREE.OrbitControls to learn the main camera and its orbit target;
   - it wraps WebGLRenderer.render so that, whenever the main camera is rendered, its projection matrix is
     replaced by the off-axis one (left in place, so picking, labels and reflections follow what is on screen).

   Geometry (units of the screen's half-height): screen spans x in [-aspect, aspect], y in [-1, 1] at z = 0;
   the neutral eye sits at distance Z0 = 1/tan(fov/2) (what the normal camera assumes). The orbit target lies on
   the screen plane, so nearer buildings come out of the glass and farther ones recede. */
(function(){
  'use strict';
  if (!window.THREE || !THREE.WebGLRenderer) return;

  const S = { mode:'off', gain:1.6, cam:null, ctl:null, head:{x:0, y:0, z:1}, raw:null, zero:null,
              status:'', face:null, video:null, gyro0:null, mouse:{x:0, y:0} };
  window.EO3D = S;

  // --- learn the main camera through OrbitControls ---------------------------------------------------------
  if (THREE.OrbitControls){
    const OC = THREE.OrbitControls;
    const Wrapped = function(camera, el){ const c = new OC(camera, el); if (!S.ctl){ S.ctl = c; S.cam = camera; } return c; };
    Wrapped.prototype = OC.prototype; THREE.OrbitControls = Wrapped;
  }

  // --- off-axis projection ----------------------------------------------------------------------------------
  const F = new THREE.Matrix4(), T = new THREE.Matrix4();
  function applyOffAxis(cam){
    const n = cam.near, f = cam.far, a = cam.aspect, Z0 = 1/Math.tan(cam.fov*Math.PI/360);
    const h = S.head, hx = h.x, hy = h.y, hz = Math.max(0.35*Z0, Math.min(2.5*Z0, h.z*Z0));
    // asymmetric frustum through the screen rectangle as seen from the eye
    F.makePerspective(n*(-a - hx)/hz, n*(a - hx)/hz, n*(1 - hy)/hz, n*(-1 - hy)/hz, n, f);
    // move the eye inside view space: screen half-height in world units = target distance / Z0
    const d = S.ctl ? cam.position.distanceTo(S.ctl.target) : 400, s = d/Z0;
    T.makeTranslation(-hx*s, -hy*s, -(hz - Z0)*s);
    cam.projectionMatrix.multiplyMatrices(F, T);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  }
  // r128 defines render() on each renderer instance (inside the constructor), so wrap it per instance
  const WR = THREE.WebGLRenderer;
  const WrappedR = function(opts){
    const r = new WR(opts), render0 = r.render;
    r.render = function(scene, camera){
      if (S.mode !== 'off' && camera === S.cam && camera.isPerspectiveCamera) applyOffAxis(camera);
      return render0.apply(this, arguments);
    };
    return r;
  };
  WrappedR.prototype = WR.prototype; THREE.WebGLRenderer = WrappedR;

  // --- smoothing: eye position eases toward the latest measurement ------------------------------------------
  function feed(x, y, z){
    const g = S.gain, k = 0.35, h = S.head;
    h.x += (x*g - h.x)*k; h.y += (y*g - h.y)*k; h.z += (z - h.z)*k;
  }

  // --- source 1: front camera + MediaPipe Face Landmarker (iris centres 468 / 473) --------------------------
  const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
  const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
  async function startCamera(){
    setStatus('正在打开摄像头… Opening camera…');
    const stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'user', width:{ideal:640}, height:{ideal:480}}, audio:false});
    const v = S.video = document.createElement('video'); v.playsInline = true; v.muted = true; v.srcObject = stream; await v.play();
    if (!S.face){
      setStatus('正在加载人脸模型… Loading face model…');
      const vision = await import(MP + '/vision_bundle.mjs');
      const files = await vision.FilesetResolver.forVisionTasks(MP + '/wasm');
      S.face = await vision.FaceLandmarker.createFromOptions(files, {baseOptions:{modelAssetPath:MODEL, delegate:'GPU'}, runningMode:'VIDEO', numFaces:1});
    }
    setStatus('看着屏幕，左右上下移动头 · Look at the screen and move your head'); S.zero = null;
    let last = -1;
    const tick = () => {
      if (S.mode !== 'camera') return;
      if (v.readyState >= 2 && v.currentTime !== last){
        last = v.currentTime;
        const r = S.face.detectForVideo(v, performance.now()), L = r.faceLandmarks && r.faceLandmarks[0];
        if (L && L[473]){
          const A = L[468], B = L[473], mx = (A.x + B.x)/2, my = (A.y + B.y)/2, ipd = Math.hypot(A.x - B.x, (A.y - B.y)*v.videoHeight/v.videoWidth);
          if (!S.zero) S.zero = {mx, my, ipd};
          const z = S.zero.ipd/ipd;                                  // relative distance: 1 = where you were at recentre
          const tH = Math.tan(30*Math.PI/180), tV = tH*v.videoHeight/v.videoWidth, Z0 = 1/Math.tan((S.cam ? S.cam.fov : 38)*Math.PI/360);
          // image x is not mirrored: moving right moves the face left in the image
          feed((S.zero.mx - mx)*2*tH*z*Z0, (S.zero.my - my)*2*tV*z*Z0, z);
        }
      }
      (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick));
    };
    tick();
  }
  function stopCamera(){ if (S.video && S.video.srcObject){ S.video.srcObject.getTracks().forEach(t => t.stop()); S.video.srcObject = null; } }

  // --- source 2: gyroscope (tilting the phone = the head moving the other way) ------------------------------
  function onOrient(e){
    if (S.mode !== 'gyro' || e.beta == null) return;
    if (!S.gyro0) S.gyro0 = {b:e.beta, g:e.gamma};
    const d = Math.PI/180, Z0 = 1/Math.tan((S.cam ? S.cam.fov : 38)*Math.PI/360);
    const portrait = (screen.orientation ? screen.orientation.angle : (window.orientation || 0)) % 180 === 0;
    let gx = (e.gamma - S.gyro0.g)*d, gy = (e.beta - S.gyro0.b)*d; if (!portrait){ const t = gx; gx = gy; gy = -t; }
    feed(Math.sin(gx)*Z0*0.9, -Math.sin(gy)*Z0*0.9, 1);
  }
  async function startGyro(){
    if (window.DeviceOrientationEvent && DeviceOrientationEvent.requestPermission){
      const p = await DeviceOrientationEvent.requestPermission(); if (p !== 'granted') throw new Error('motion permission denied');
    }
    S.gyro0 = null; addEventListener('deviceorientation', onOrient);
    setStatus('倾斜手机看效果 · Tilt the phone');
  }

  // --- source 3: mouse (desktop preview: the pointer stands in for the head) --------------------------------
  function onMouse(e){
    if (S.mode !== 'mouse') return;
    const Z0 = 1/Math.tan((S.cam ? S.cam.fov : 38)*Math.PI/360);
    feed(((e.clientX/innerWidth)*2 - 1)*0.6*Z0, -((e.clientY/innerHeight)*2 - 1)*0.6*Z0, 1);
  }
  addEventListener('pointermove', onMouse, {passive:true});

  // --- modes -----------------------------------------------------------------------------------------------
  async function setMode(m){
    if (m === S.mode) m = 'off';
    if (S.mode === 'camera') stopCamera();
    if (S.mode === 'gyro') removeEventListener('deviceorientation', onOrient);
    S.mode = m; S.head.x = S.head.y = 0; S.head.z = 1;
    if (m === 'off'){ if (S.cam) S.cam.updateProjectionMatrix(); setStatus(''); }
    try {
      if (m === 'camera') await startCamera();
      if (m === 'gyro') await startGyro();
      if (m === 'mouse') setStatus('移动鼠标看效果 · Move the mouse');
    } catch (err){ console.warn('[EO3D]', err); setStatus('无法启动：' + (err && err.message || err)); S.mode = 'off'; if (S.cam) S.cam.updateProjectionMatrix(); }
    paint();
  }
  S.setMode = setMode;
  S.recentre = () => { S.zero = null; S.gyro0 = null; };

  // --- UI --------------------------------------------------------------------------------------------------
  let ui, stat;
  function setStatus(t){ S.status = t; if (stat) stat.textContent = t; }
  function paint(){
    if (!ui) return;
    ui.querySelectorAll('[data-m]').forEach(b => b.setAttribute('aria-pressed', b.dataset.m === S.mode));
    ui.querySelector('.eo3d-main').setAttribute('aria-pressed', S.mode !== 'off');
  }
  function buildUI(){
    const css = document.createElement('style');
    css.textContent = `
.eo3d{position:fixed;right:12px;bottom:calc(96px + env(safe-area-inset-bottom));z-index:60;font:13px/1.35 system-ui,-apple-system,sans-serif;color:#0f1720;display:flex;flex-direction:column;align-items:flex-end;gap:6px}
.eo3d button{font:inherit;border:1px solid rgba(15,23,32,.14);background:rgba(255,255,255,.88);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-radius:10px;padding:7px 11px;cursor:pointer;color:inherit}
.eo3d button[aria-pressed="true"]{background:#0f1720;color:#fff;border-color:#0f1720}
.eo3d-panel{display:none;background:rgba(255,255,255,.92);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border:1px solid rgba(15,23,32,.12);border-radius:12px;padding:10px;width:230px;box-shadow:0 6px 24px rgba(0,0,0,.18)}
.eo3d.open .eo3d-panel{display:block}
.eo3d-row{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.eo3d-panel label{display:flex;align-items:center;gap:8px;font-size:12px;margin-bottom:6px}
.eo3d-panel input[type=range]{flex:1}
.eo3d-stat{font-size:11.5px;color:#475569;min-height:1.3em}`;
    document.head.appendChild(css);
    ui = document.createElement('div'); ui.className = 'eo3d';
    ui.innerHTML = `
<div class="eo3d-panel" role="group" aria-label="裸眼 3D">
  <div class="eo3d-row">
    <button data-m="camera" aria-pressed="false">摄像头 Camera</button>
    <button data-m="gyro" aria-pressed="false">陀螺仪 Tilt</button>
    <button data-m="mouse" aria-pressed="false">鼠标 Mouse</button>
  </div>
  <label>强度 Strength <input type="range" min="0.5" max="3" step="0.1" value="${S.gain}"></label>
  <div class="eo3d-row"><button class="eo3d-rc">重新居中 Recentre</button><button class="eo3d-x">关闭 Off</button></div>
  <div class="eo3d-stat" aria-live="polite"></div>
</div>
<button class="eo3d-main" aria-pressed="false" title="裸眼 3D · Glasses-free 3D">裸眼 3D</button>`;
    document.body.appendChild(ui);
    stat = ui.querySelector('.eo3d-stat');
    ui.querySelector('.eo3d-main').onclick = () => ui.classList.toggle('open');
    ui.querySelectorAll('[data-m]').forEach(b => b.onclick = () => setMode(b.dataset.m));
    ui.querySelector('input').oninput = e => { S.gain = +e.target.value; };
    ui.querySelector('.eo3d-rc').onclick = S.recentre;
    ui.querySelector('.eo3d-x').onclick = () => setMode('off');
    paint();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', buildUI); else buildUI();
})();
