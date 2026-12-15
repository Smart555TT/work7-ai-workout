import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const $ = (id) => document.getElementById(id);
const cam = $("camVideo"), camCanvas = $("camCanvas"), camCtx = camCanvas.getContext("2d");
const avCanvas = $("avatarCanvas"), avCtx = avCanvas.getContext("2d");
const clip = $("clipVideo");
const el = {
  status: $("status"), timer: $("timerEl"), score: $("scoreEl"), acc: $("accEl"), combo: $("comboEl"),
  move: $("moveBar"), msg: $("msg"), overlay: $("overlay"), clipBox: $("clipBox"),
  start: $("btnStart"), pause: $("btnPause"), reset: $("btnReset"), rec: $("btnRec"),
  dance: $("selDance"), dur: $("selDuration"), file: $("fileClip"), speed: $("rngSpeed"),
  beat: $("chkBeat"), skel: $("chkSkel"),
  face: $("btnFace"), faceClear: $("btnFaceClear"), live: $("chkLive"),
};

/* ---------------------------------------------------------------
   Pose = 8 segment angles (degrees, screen space: 0 = right, 90 = down)
   order: [L upper arm, L forearm, R upper arm, R forearm,
           L thigh,     L shin,    R thigh,    R shin]
   L / R are on the screen (mirror view), same as the person's left / right.
---------------------------------------------------------------- */
const SEG_LM = [[11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28]];
const mirror = (p) => [180 - p[2], 180 - p[3], 180 - p[0], 180 - p[1], 180 - p[6], 180 - p[7], 180 - p[4], 180 - p[5]];

const P = {
  rest:   [100, 100, 80, 80, 98, 95, 82, 85],
  tPose:  [180, 180, 0, 0, 98, 95, 82, 85],
  vUp:    [-125, -115, -55, -65, 98, 95, 82, 85],
  jack:   [-125, -115, -55, -65, 118, 115, 62, 65],
  clapUp: [-100, -70, -80, -110, 98, 95, 82, 85],
  discoR: [120, 40, -50, -50, 105, 100, 75, 80],
  pump:   [135, -70, 45, -110, 98, 95, 82, 85],
  squat:  [120, 10, 60, 170, 128, 85, 52, 95],
};
P.discoL = mirror(P.discoR);

const DANCES = {
  warm:   { bpm: 100, per: 2, poses: [P.rest, P.tPose, P.vUp, P.tPose, P.clapUp, P.vUp, P.pump, P.rest] },
  disco:  { bpm: 112, per: 2, poses: [P.discoR, P.discoL, P.discoR, P.discoL, P.pump, P.clapUp, P.discoR, P.discoL] },
  cardio: { bpm: 120, per: 1, poses: [P.rest, P.jack, P.rest, P.jack, P.squat, P.jack, P.squat, P.pump] },
};

/* ---------------- helpers ---------------- */
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const angDiff = (a, b) => ((b - a + 540) % 360) - 180;
const lerpAng = (a, b, t) => a + angDiff(a, b) * t;
const ease = (t) => t * t * (3 - 2 * t);
const fmt = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function danceTarget(beat, d) {
  const t = beat / d.per, i = Math.floor(t), u = t - i;
  const a = d.poses[i % d.poses.length], b = d.poses[(i + 1) % d.poses.length];
  const e = ease(clamp((u - 0.4) / 0.6));
  return a.map((v, k) => lerpAng(v, b[k], e));
}

function anglesFromLm(lm, W, H, minVis = 0.4) {
  return SEG_LM.map(([i, j]) => {
    const a = lm[i], b = lm[j];
    if ((a.visibility ?? 1) < minVis || (b.visibility ?? 1) < minVis) return null;
    const dx = (b.x - a.x) * W, dy = (b.y - a.y) * H;
    return (Math.atan2(dy, -dx) * 180) / Math.PI; // -dx = mirror view
  });
}

/* ---------------- state ---------------- */
const S = {
  phase: "idle", paused: false, cd: 0, duration: 180, timeLeft: 180,
  score: 0, combo: 0, bestCombo: 0, accSum: 0, accN: 0, activeSec: 0, idleSec: 0,
  beat: 0, lastBeatInt: -1, acc: 0,
};
let mode = "dance";
let camLm = null, clipLm = null, camReady = false, clipReady = false;
let userLm = null, lastCamT = -1, lastClipT = -1;
let clipAng = new Array(8).fill(null);
let avatarAng = P.rest.slice();
let segOk = new Array(8).fill(false);
let moveSpeed = 0, prevPts = null, prevT = 0;
let audioCtx = null;

const MOVE_IDS = [0, 13, 14, 15, 16, 25, 26, 27, 28];

/* ---------------- setup: camera + models ---------------- */
let fileset = null;
async function makeLandmarker() {
  fileset ??= await FilesetResolver.forVisionTasks(WASM);
  const opts = (delegate) => ({ baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: "VIDEO", numPoses: 1 });
  try { return await PoseLandmarker.createFromOptions(fileset, opts("GPU")); }
  catch { return await PoseLandmarker.createFromOptions(fileset, opts("CPU")); }
}

async function init() {
  try {
    camLm = await makeLandmarker();
    el.status.textContent = "ขอสิทธิ์ใช้กล้อง…";
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 }, audio: false });
    cam.srcObject = stream;
    await cam.play();
    camReady = true;
    el.status.textContent = "พร้อมแล้ว ยืนให้เห็นทั้งตัวแล้วกดเริ่ม";
    el.start.disabled = false;
  } catch (err) {
    console.error(err);
    el.status.textContent = "เปิดกล้องหรือโหลดโมเดลไม่ได้: " + err.message + " (ต้องเปิดผ่าน localhost หรือ https และต้องต่ออินเทอร์เน็ต)";
  }
}

/* ---------------- detection ---------------- */
function detect(now) {
  if (camLm && camReady && cam.readyState >= 2 && cam.currentTime !== lastCamT) {
    lastCamT = cam.currentTime;
    const r = camLm.detectForVideo(cam, now);
    const lm = (r.landmarks && r.landmarks[0]) || null;
    trackMotion(lm, now);
    userLm = lm;
  }
  if (mode === "clip" && clipLm && clipReady && !clip.paused && clip.readyState >= 2 && clip.currentTime !== lastClipT) {
    lastClipT = clip.currentTime;
    const r = clipLm.detectForVideo(clip, now);
    const lm = r.landmarks && r.landmarks[0];
    if (lm) anglesFromLm(lm, clip.videoWidth, clip.videoHeight).forEach((a, i) => { if (a !== null) clipAng[i] = a; });
  }
}

/* motion detection: average landmark speed in torso-lengths per second */
function trackMotion(lm, now) {
  if (!lm) { prevPts = null; return; }
  const aspect = cam.videoWidth / cam.videoHeight;
  const pts = MOVE_IDS.map((i) => ({ x: lm[i].x, y: lm[i].y, v: lm[i].visibility ?? 1 }));
  if (prevPts && prevT) {
    const dt = (now - prevT) / 1000;
    const mid = (a, b) => ({ x: (lm[a].x + lm[b].x) / 2, y: (lm[a].y + lm[b].y) / 2 });
    const s = mid(11, 12), h = mid(23, 24);
    const torso = clamp(Math.hypot((s.x - h.x) * aspect, s.y - h.y), 0.1, 1);
    let sum = 0, n = 0;
    pts.forEach((p, k) => {
      const q = prevPts[k];
      if (p.v > 0.4 && q.v > 0.4) { sum += Math.hypot((p.x - q.x) * aspect, p.y - q.y); n++; }
    });
    if (n && dt > 0) moveSpeed += ((sum / n / torso / dt) - moveSpeed) * 0.2;
  }
  prevPts = pts;
  prevT = now;
}

/* ---------------- game logic ---------------- */
function currentDance() { return DANCES[el.dance.value] || DANCES.warm; }

function resetStats() {
  Object.assign(S, { score: 0, combo: 0, bestCombo: 0, accSum: 0, accN: 0, activeSec: 0, idleSec: 0, beat: 0, lastBeatInt: -1, acc: 0 });
  S.duration = +el.dur.value;
  S.timeLeft = S.duration;
}

function setOverlay(html) {
  el.overlay.hidden = !html;
  el.overlay.innerHTML = html || "";
}

function startCountdown() {
  if (mode === "clip" && !clipReady) { el.msg.textContent = "ยังไม่มีคลิป กดอัปโหลดคลิปก่อน"; return; }
  audioCtx ??= new (window.AudioContext || window.webkitAudioContext)();
  audioCtx.resume();
  resetStats();
  S.phase = "countdown";
  S.paused = false;
  S.cd = 3.99;
  clipAng = new Array(8).fill(null);
  el.start.disabled = true;
  el.pause.disabled = false;
}

function beginPlay() {
  S.phase = "play";
  setOverlay("");
  if (mode === "clip") {
    clip.currentTime = 0;
    clip.playbackRate = +el.speed.value;
    clip.play();
  }
}

function togglePause() {
  if (S.phase !== "play") return;
  S.paused = !S.paused;
  el.pause.textContent = S.paused ? "เล่นต่อ" : "หยุดชั่วคราว";
  if (mode === "clip") S.paused ? clip.pause() : clip.play();
}

function resetAll() {
  S.phase = "idle";
  S.paused = false;
  resetStats();
  clip.pause();
  setOverlay("");
  el.pause.disabled = true;
  el.pause.textContent = "หยุดชั่วคราว";
  el.start.disabled = !camReady;
  el.msg.textContent = "เลือกท่าเต้น แล้วกดเริ่ม";
}

function finish() {
  S.phase = "done";
  clip.pause();
  el.start.disabled = false;
  el.pause.disabled = true;
  const avg = S.accN ? Math.round((S.accSum / S.accN) * 100) : 0;
  const kcal = Math.round(S.activeSec * 0.1); // ค่าประมาณคร่าว ๆ ไม่ใช่ค่าจริง
  setOverlay(`
    <h3>จบเซสชัน</h3>
    <dl>
      <dt>คะแนน</dt><dd>${Math.round(S.score)}</dd>
      <dt>ความแม่นเฉลี่ย</dt><dd>${avg}%</dd>
      <dt>คอมโบนานสุด</dt><dd>${S.bestCombo.toFixed(1)} วิ</dd>
      <dt>เวลาที่ขยับตัวจริง</dt><dd>${fmt(S.activeSec)}</dd>
      <dt>พลังงานโดยประมาณ</dt><dd>~${kcal} kcal</dd>
    </dl>
    <button id="again">เล่นอีกครั้ง</button>`);
  $("again").onclick = () => { setOverlay(""); startCountdown(); };
}

function click(strong) {
  if (!audioCtx) return;
  const o = audioCtx.createOscillator(), g = audioCtx.createGain();
  o.frequency.value = strong ? 1200 : 800;
  g.gain.setValueAtTime(0.12, audioCtx.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.07);
  o.connect(g).connect(audioCtx.destination);
  o.start();
  o.stop(audioCtx.currentTime + 0.08);
}

function update(dt) {
  const playing = S.phase === "play" && !S.paused;
  const d = currentDance();
  const speed = +el.speed.value;

  if (S.phase === "countdown") {
    S.cd -= dt;
    const n = Math.ceil(S.cd);
    if (n <= 0) beginPlay(); else setOverlay(`<div class="count">${n}</div><div>เตรียมตัว</div>`);
  }

  if (playing && mode === "dance") {
    S.beat += (dt * d.bpm / 60) * speed;
    const bi = Math.floor(S.beat);
    if (bi !== S.lastBeatInt) {
      S.lastBeatInt = bi;
      if (el.beat.checked) click(bi % 4 === 0);
    }
  }

  // target pose for the avatar
  let target = P.rest;
  if (mode === "dance" && (S.phase === "play" || S.phase === "countdown")) target = danceTarget(S.beat, d);
  if (mode === "clip" && S.phase !== "idle") target = clipAng.map((a, i) => (a === null ? avatarAng[i] : a));
  const k = 1 - Math.exp(-dt * (mode === "clip" ? 18 : 14));
  avatarAng = avatarAng.map((a, i) => a + angDiff(a, target[i]) * k);

  // scoring: compare the user's segment angles to what the avatar shows
  if (playing) {
    S.timeLeft -= dt;
    let acc = 0, msg = "";
    const ua = userLm ? anglesFromLm(userLm, cam.videoWidth, cam.videoHeight) : [];
    const valid = ua.filter((a) => a !== null).length;
    if (valid < 5) {
      segOk = segOk.map(() => false);
      S.combo = 0;
      msg = "มองไม่เห็นตัวคุณ ถอยให้เห็นทั้งตัว";
      moveSpeed *= 0.95;
    } else {
      let sum = 0;
      ua.forEach((a, i) => {
        if (a === null) { segOk[i] = false; return; }
        const s = clamp(1 - Math.abs(angDiff(a, avatarAng[i])) / 55);
        segOk[i] = s > 0.6;
        sum += s;
      });
      acc = sum / valid;
      S.acc += (acc - S.acc) * 0.25;
      S.accSum += S.acc; S.accN++;
      if (S.acc > 0.7) {
        S.combo += dt;
        S.bestCombo = Math.max(S.bestCombo, S.combo);
        S.score += S.acc * dt * 100 * (1 + Math.min(S.combo, 10) / 10);
      } else S.combo = 0;
      msg = S.acc > 0.85 ? "สุดยอด!" : S.acc > 0.7 ? "เยี่ยม ไปต่อ" : S.acc > 0.5 ? "ใกล้แล้ว ทำตามอวาตาร์" : "ดูท่าอวาตาร์แล้วทำตาม";
    }

    // activity from motion detection
    if (moveSpeed > 0.25) { S.activeSec += dt; S.idleSec = 0; } else S.idleSec += dt;
    if (S.idleSec > 4) msg = "ขยับตัวหน่อย!";
    el.msg.textContent = msg;

    if (S.timeLeft <= 0) { S.timeLeft = 0; finish(); }
  }
}

/* ---------------- face capture: crop the user's face onto the avatar head ---------------- */
const faceCanvas = Object.assign(document.createElement("canvas"), { width: 160, height: 160 });
const faceCtx = faceCanvas.getContext("2d");
let faceReady = false;

// returns true if a face was found in the current camera frame and copied
function grabFace() {
  if (!userLm || cam.readyState < 2) return false;
  const W = cam.videoWidth, H = cam.videoHeight;
  const nose = userLm[0], eyeL = userLm[2], eyeR = userLm[5], earL = userLm[7], earR = userLm[8];
  if ([nose, eyeL, eyeR].some((p) => (p.visibility ?? 1) < 0.5)) return false;

  const eyeDist = Math.hypot((eyeL.x - eyeR.x) * W, (eyeL.y - eyeR.y) * H);
  const earVisible = (earL.visibility ?? 1) > 0.4 && (earR.visibility ?? 1) > 0.4;
  const earDist = Math.hypot((earL.x - earR.x) * W, (earL.y - earR.y) * H);
  const size = earVisible ? earDist * 1.9 : eyeDist * 4.2; // crop square in source pixels
  if (size < 30) return false;

  const cx = nose.x * W;
  const cy = ((eyeL.y + eyeR.y) / 2 * 0.5 + nose.y * 0.5) * H; // between eyes and nose
  const sx = clamp(cx - size / 2, 0, W - size), sy = clamp(cy - size * 0.5, 0, H - size);

  faceCtx.save();
  faceCtx.translate(faceCanvas.width, 0);
  faceCtx.scale(-1, 1); // mirror view, same as the camera panel
  faceCtx.drawImage(cam, sx, sy, size, size, 0, 0, faceCanvas.width, faceCanvas.height);
  faceCtx.restore();
  faceReady = true;
  return true;
}

function drawFacePhoto(c, hd) {
  const r = 36;
  c.save();
  c.beginPath(); c.arc(hd[0], hd[1], r, 0, 7); c.clip();
  c.drawImage(faceCanvas, hd[0] - r, hd[1] - r, r * 2, r * 2);
  c.restore();
  c.strokeStyle = COL.shirt; c.lineWidth = 4;
  c.beginPath(); c.arc(hd[0], hd[1], r, 0, 7); c.stroke();
}

/* ---------------- drawing: avatar ---------------- */
const LEN = { ua: 88, fa: 82, th: 108, sh: 104 };
const COL = { skin: "#f2b48e", shirt: "#ff4d8d", sleeve: "#ff4d8d", pants: "#3b2f8f", shoe: "#f4f1ff", hair: "#1c1236" };
const rad = (d) => (d * Math.PI) / 180;
const pt = (p, len, deg) => [p[0] + Math.cos(rad(deg)) * len, p[1] + Math.sin(rad(deg)) * len];

function limb(c, a, b, r1, r2, color) {
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2;
  const dx = Math.cos(ang), dy = Math.sin(ang);
  c.fillStyle = color;
  c.beginPath();
  c.moveTo(a[0] + dx * r1, a[1] + dy * r1);
  c.lineTo(b[0] + dx * r2, b[1] + dy * r2);
  c.lineTo(b[0] - dx * r2, b[1] - dy * r2);
  c.lineTo(a[0] - dx * r1, a[1] - dy * r1);
  c.closePath();
  c.fill();
  c.beginPath(); c.arc(a[0], a[1], r1, 0, 7); c.fill();
  c.beginPath(); c.arc(b[0], b[1], r2, 0, 7); c.fill();
}

function drawAvatar(pulse, bounce) {
  const c = avCtx, a = avatarAng;
  c.clearRect(0, 0, 400, 600);

  // stage glow on the beat
  const g = c.createRadialGradient(200, 330, 20, 200, 330, 300);
  g.addColorStop(0, `rgba(255,77,141,${0.12 + pulse * 0.22})`);
  g.addColorStop(1, "rgba(255,77,141,0)");
  c.fillStyle = g; c.fillRect(0, 0, 400, 600);
  c.fillStyle = "rgba(0,0,0,.35)";
  c.beginPath(); c.ellipse(200, 560, 120, 14, 0, 0, 7); c.fill();

  const SC = [200, 190 + bounce], HC = [200, 335 + bounce];
  const shL = [SC[0] - 46, SC[1]], shR = [SC[0] + 46, SC[1]];
  const hpL = [HC[0] - 28, HC[1]], hpR = [HC[0] + 28, HC[1]];
  const elL = pt(shL, LEN.ua, a[0]), wrL = pt(elL, LEN.fa, a[1]);
  const elR = pt(shR, LEN.ua, a[2]), wrR = pt(elR, LEN.fa, a[3]);
  const knL = pt(hpL, LEN.th, a[4]), anL = pt(knL, LEN.sh, a[5]);
  const knR = pt(hpR, LEN.th, a[6]), anR = pt(knR, LEN.sh, a[7]);

  // legs
  limb(c, hpL, knL, 17, 13, COL.pants); limb(c, knL, anL, 13, 9, COL.pants);
  limb(c, hpR, knR, 17, 13, COL.pants); limb(c, knR, anR, 13, 9, COL.pants);
  c.fillStyle = COL.shoe;
  [[anL, -1], [anR, 1]].forEach(([p, s]) => { c.beginPath(); c.ellipse(p[0] + s * 7, p[1] + 8, 17, 9, 0, 0, 7); c.fill(); });

  // pelvis + torso
  c.lineJoin = "round";
  c.fillStyle = c.strokeStyle = COL.pants;
  c.lineWidth = 20;
  c.beginPath(); c.moveTo(hpL[0], hpL[1]); c.lineTo(hpR[0], hpR[1]); c.lineTo(hpR[0], hpR[1] + 14); c.lineTo(hpL[0], hpL[1] + 14); c.closePath(); c.fill(); c.stroke();
  c.fillStyle = c.strokeStyle = COL.shirt;
  c.lineWidth = 24;
  c.beginPath(); c.moveTo(shL[0], shL[1]); c.lineTo(shR[0], shR[1]); c.lineTo(hpR[0], hpR[1] - 6); c.lineTo(hpL[0], hpL[1] - 6); c.closePath(); c.fill(); c.stroke();

  // arms: sleeve to the elbow, skin below
  limb(c, shL, elL, 13, 11, COL.sleeve); limb(c, elL, wrL, 10, 7, COL.skin);
  limb(c, shR, elR, 13, 11, COL.sleeve); limb(c, elR, wrR, 10, 7, COL.skin);
  c.fillStyle = COL.skin;
  [wrL, wrR].forEach((p) => { c.beginPath(); c.arc(p[0], p[1], 9, 0, 7); c.fill(); });

  // neck + head
  const hd = [200, SC[1] - 64];
  limb(c, [200, SC[1] - 6], [200, hd[1] + 18], 9, 9, COL.skin);
  if (faceReady) { drawFacePhoto(c, hd); return; }
  c.fillStyle = COL.skin; c.beginPath(); c.arc(hd[0], hd[1], 31, 0, 7); c.fill();
  c.fillStyle = COL.hair; c.beginPath(); c.arc(hd[0], hd[1] - 2, 33, Math.PI * 1.02, Math.PI * 1.98); c.lineTo(hd[0] + 26, hd[1] - 16); c.quadraticCurveTo(hd[0], hd[1] - 30, hd[0] - 26, hd[1] - 16); c.closePath(); c.fill();
  c.fillStyle = "#1c1236";
  c.beginPath(); c.arc(hd[0] - 11, hd[1] + 2, 3.2, 0, 7); c.arc(hd[0] + 11, hd[1] + 2, 3.2, 0, 7); c.fill();
  c.strokeStyle = "#1c1236"; c.lineWidth = 2.5; c.lineCap = "round";
  c.beginPath(); c.arc(hd[0], hd[1] + 9, 10, 0.15 * Math.PI, 0.85 * Math.PI); c.stroke();
}

/* ---------------- drawing: camera + user skeleton ---------------- */
const BONES = [[11, 12], [11, 23], [12, 24], [23, 24]];
function drawCam() {
  if (cam.readyState < 2) return;
  const w = cam.videoWidth, h = cam.videoHeight;
  if (camCanvas.width !== w) { camCanvas.width = w; camCanvas.height = h; }
  camCtx.save(); camCtx.translate(w, 0); camCtx.scale(-1, 1); camCtx.drawImage(cam, 0, 0, w, h); camCtx.restore();
  if (!el.skel.checked || !userLm) return;
  const X = (p) => (1 - p.x) * w, Y = (p) => p.y * h;
  camCtx.lineCap = "round";
  camCtx.lineWidth = Math.max(4, w / 170);
  camCtx.strokeStyle = "rgba(244,241,255,.8)";
  BONES.forEach(([i, j]) => { camCtx.beginPath(); camCtx.moveTo(X(userLm[i]), Y(userLm[i])); camCtx.lineTo(X(userLm[j]), Y(userLm[j])); camCtx.stroke(); });
  SEG_LM.forEach(([i, j], k) => {
    camCtx.strokeStyle = S.phase === "play" ? (segOk[k] ? "#3de0d0" : "#ff5a6a") : "#ffc857";
    camCtx.beginPath(); camCtx.moveTo(X(userLm[i]), Y(userLm[i])); camCtx.lineTo(X(userLm[j]), Y(userLm[j])); camCtx.stroke();
  });
  camCtx.fillStyle = "#fff";
  [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28].forEach((i) => { camCtx.beginPath(); camCtx.arc(X(userLm[i]), Y(userLm[i]), camCtx.lineWidth * 0.8, 0, 7); camCtx.fill(); });
}

/* ---------------- recording (camera + avatar side by side) ---------------- */
const recCanvas = Object.assign(document.createElement("canvas"), { width: 1280, height: 720 });
const recCtx = recCanvas.getContext("2d");
let rec = null, chunks = [];

function drawRecFrame() {
  recCtx.fillStyle = "#17113a"; recCtx.fillRect(0, 0, 1280, 720);
  const cw = 800, ch = Math.min(720, cw * (camCanvas.height / camCanvas.width));
  recCtx.drawImage(camCanvas, 0, (720 - ch) / 2, cw, ch);
  recCtx.drawImage(avCanvas, 820, 0, 460, 690);
  recCtx.fillStyle = "#ffc857"; recCtx.font = "bold 36px sans-serif";
  recCtx.fillText(fmt(S.timeLeft), 20, 56);
  recCtx.fillStyle = "#fff"; recCtx.fillText("Score " + Math.round(S.score), 20, 102);
}

function toggleRec() {
  if (rec) { rec.stop(); return; }
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
  chunks = [];
  rec = new MediaRecorder(recCanvas.captureStream(30), mime ? { mimeType: mime } : undefined);
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
    a.download = `dance-workout-${Date.now()}.webm`;
    a.click();
    rec = null;
    el.rec.textContent = "บันทึกคลิป";
    el.rec.classList.remove("rec");
  };
  rec.start();
  el.rec.textContent = "หยุดบันทึก";
  el.rec.classList.add("rec");
}

/* ---------------- main loop ---------------- */
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  detect(now);
  update(dt);

  const pulse = mode === "dance" && S.phase === "play" ? 1 - (S.beat % 1) : 0;
  const bounce = S.phase === "play" && !S.paused && mode === "dance" ? Math.abs(Math.sin(S.beat * Math.PI)) * 10 : 0;
  if (el.live.checked) grabFace();
  drawCam();
  drawAvatar(pulse, bounce);
  if (rec) drawRecFrame();

  el.timer.textContent = fmt(S.phase === "idle" ? +el.dur.value : S.timeLeft);
  el.score.textContent = Math.round(S.score);
  el.acc.textContent = Math.round(S.acc * 100) + "%";
  el.combo.textContent = S.combo.toFixed(1);
  el.move.style.width = Math.round(clamp(moveSpeed / 1.2) * 100) + "%";
  requestAnimationFrame(frame);
}

/* ---------------- UI wiring ---------------- */
el.start.onclick = startCountdown;
el.pause.onclick = togglePause;
el.reset.onclick = resetAll;
el.rec.onclick = toggleRec;
el.face.onclick = () => {
  if (!camReady) { el.msg.textContent = "กล้องยังไม่พร้อม"; return; }
  if (grabFace()) {
    el.msg.textContent = "ใส่หน้าของคุณบนอวตารแล้ว";
  } else {
    el.msg.textContent = "ไม่เห็นใบหน้าชัด หันหน้าเข้ากล้องแล้วลองอีกครั้ง";
  }
};
el.faceClear.onclick = () => {
  faceReady = false;
  el.live.checked = false;
  el.msg.textContent = "กลับมาใช้หน้าการ์ตูนแล้ว";
};
el.live.onchange = () => {
  if (!el.live.checked) return;
  if (!grabFace()) el.msg.textContent = "ยังไม่เห็นใบหน้า หันหน้าเข้ากล้อง";
};
el.dur.onchange = () => { if (S.phase === "idle") resetStats(); };
el.speed.oninput = () => { if (mode === "clip") clip.playbackRate = +el.speed.value; };

el.dance.onchange = () => {
  mode = el.dance.value === "clip" ? "clip" : "dance";
  el.clipBox.hidden = mode !== "clip";
  if (mode === "clip" && !clipReady) el.msg.textContent = "อัปโหลดคลิปวิดีโอที่มีคนเต้นเห็นทั้งตัว";
  resetAll();
};

el.file.onchange = async () => {
  const f = el.file.files[0];
  if (!f) return;
  el.status.textContent = "กำลังโหลดคลิป…";
  clip.src = URL.createObjectURL(f);
  clipLm ??= await makeLandmarker();
  clipReady = true;
  el.dance.value = "clip";
  el.dance.onchange();
  el.status.textContent = "โหลดคลิปแล้ว: " + f.name;
};

init();
requestAnimationFrame(frame);
