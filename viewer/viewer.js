// Live Pure-WASM Closed-Loop Embodied Viewer (Milestone 8)
// Instantiates and runs the REAL compiled world3d.wasm + skill_{type,grab,throw}.wasm
// binaries directly in the browser via WebAssembly.instantiate at 32 FPS.

const KEY_LABELS = [
  '0','1','2','3','4','5','6','7','8','9',
  '-',',','G','W','R','D','T','BS','CL','RUN'
];

const MAT_COLORS = {
  0: [16, 22, 34],    // sky/void
  1: [72, 86, 108],   // floor
  2: [52, 66, 88],    // wall
  3: [120, 126, 138], // barrier
  4: [239, 68, 68],   // red ball
  5: [34, 197, 94],   // green goal cup
  6: [148, 163, 184], // ramp
  7: [249, 115, 22],  // fire glow
  8: [45, 58, 78],    // console housing
  9: [56, 189, 248],  // drone chassis
  10: [250, 204, 21], // stylus nub tip
  14: [34, 197, 94],  // monitor OK
  15: [239, 68, 68],  // monitor ERR
};

function matRgb(mat, shade) {
  let base = MAT_COLORS[mat];
  if (!base) {
    if (mat >= 20 && mat < 40) {
      const k = mat - 20;
      if (k === 19) base = [34, 197, 94];
      else if (k === 17) base = [245, 158, 11];
      else if (k >= 12) base = [96, 165, 250];
      else base = [180, 196, 218];
    } else {
      base = [100, 116, 139];
    }
  }
  const s = Math.max(0.25, Math.min(1.25, (shade || 180) / 210));
  return [
    Math.min(255, Math.round(base[0] * s)),
    Math.min(255, Math.round(base[1] * s)),
    Math.min(255, Math.round(base[2] * s)),
  ];
}

function f32ToQ16(v) {
  return Math.max(-2000000000, Math.min(2000000000, Math.round(v * 65536)));
}

class WasmBufView {
  constructor(instance, bufMap) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.bufMap = bufMap;
  }
  i32View(name) {
    const b = this.bufMap[name];
    return new Int32Array(this.memory.buffer, b.offset, b.len);
  }
  write(name, arr) {
    const view = this.i32View(name);
    for (let i = 0; i < arr.length && i < view.length; i++) view[i] = arr[i] | 0;
  }
  read(name) {
    return Array.from(this.i32View(name));
  }
}

let cfgData = null;
let world = null;
let skills = [];
let playing = true;
let epIndex = 0;
let fireEnabled = true;
let bendInjected = false;
let simTick = 0;
let phase = 0; // 0=Typing, 1=Grab, 2=Throw, 3=Coast
let retractTicks = 0;
let prevCodeLen = 0;
let prevRunCount = 0;
let compiledOk = false;
let plannedVel = [0, 2.2, 4.4];
let wasHolding = false;
let coastTicks = 0;
let heldMf = [0, 1.95, 0, 0, 0, 0];
let ballTrail = [];
let droneTrail = [];
let hitGoal = false;

function currentEp() {
  return cfgData.episodes[epIndex % cfgData.episodes.length];
}

function extractMirrorNub(mMat, mDepth) {
  let bx = 0, by = 0, bd = 32, bn = 0;
  let nx = 0, ny = 0, nd = 32, nn = 0;
  for (let py = 0; py < 12; py++) {
    const sy = (5.5 - py) / 5.5;
    for (let px = 0; px < 16; px++) {
      const idx = py * 16 + px;
      const m = mMat[idx];
      const d = mDepth[idx] / 4096.0;
      const sx = (px - 7.5) / 7.5;
      if (m === 9) { bx += sx; by += sy; if (d < bd) bd = d; bn++; }
      else if (m === 10) { nx += sx; ny += sy; if (d < nd) nd = d; nn++; }
    }
  }
  if (bn > 0 && nn > 0) {
    return [(nx / nn - bx / bn) * 3.0, (ny / nn - by / bn) * 3.0, (nd - bd) * 4.0, 1.0, bx / bn, by / bn];
  }
  return [0, 0, 0, 0, 0, 0];
}

function extractFloorAlt(eyeMat, eyeDepth) {
  let sum = 0, cnt = 0;
  for (let py = 0; py < 12; py++) {
    const ny = (5.5 - py) / 5.5;
    if (ny < -0.15) {
      for (let px = 0; px < 16; px++) {
        const idx = py * 16 + px;
        if (eyeMat[idx] === 1) {
          const vxl = ((px - 7.5) / 7.5) * 0.80;
          const vyl = ny * 0.5035;
          const invL = 1.0 / Math.sqrt(vxl * vxl + vyl * vyl + 1.0);
          sum += (eyeDepth[idx] / 4096.0) * (-vyl * invL);
          cnt++;
        }
      }
    }
  }
  return cnt > 0 ? Math.max(0.15, Math.min(3.2, sum / cnt)) : 1.10;
}

function estimateLocalPos(echoRing, eyeMat, eyeDepth) {
  const echoRight = echoRing[4] / 4096.0;
  const echoBack = echoRing[8] / 4096.0;
  const echoLeft = echoRing[12] / 4096.0;
  let xEst;
  if (echoLeft + echoRight > 7.4) xEst = 0.5 * ((echoLeft - 4.0) + (4.0 - echoRight));
  else if (echoRight > echoLeft) xEst = 4.0 - echoRight;
  else xEst = echoLeft - 4.0;
  return [
    Math.max(-3.75, Math.min(3.75, xEst)),
    extractFloorAlt(eyeMat, eyeDepth),
    Math.max(0.22, Math.min(7.75, echoBack)),
  ];
}

function extractKeypadOffset(eyeMat, eyeDepth, targetKid, yawBam) {
  const yawRad = yawBam * Math.PI * 2 / 65536.0;
  const sy = Math.sin(yawRad), cy = Math.cos(yawRad);
  const proj = (nx, ny, d) => {
    const vxl = nx * 0.80, vyl = ny * 0.5035, vzl = 1.0;
    const rdx = vxl * cy + vzl * sy, rdy = vyl, rdz = vzl * cy - vxl * sy;
    const invL = 1.0 / Math.sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
    return [rdx * invL * d, rdy * invL * d, rdz * invL * d];
  };
  let sx = 0, sySum = 0, minD = 32, cnt = 0;
  const want = 20 + targetKid;
  for (let py = 0; py < 12; py++) {
    const ny = (5.5 - py) / 5.5;
    for (let px = 0; px < 16; px++) {
      const idx = py * 16 + px;
      if (eyeMat[idx] === want) {
        sx += (px - 7.5) / 7.5;
        sySum += ny;
        const d = eyeDepth[idx] / 4096.0;
        if (d < minD) minD = d;
        cnt++;
      }
    }
  }
  if (cnt > 0) return proj(sx / cnt, sySum / cnt, minD);

  const tCol = targetKid % 5, tRow = Math.floor(targetKid / 5);
  let ox = 0, oy = 0, oz = 0, n = 0;
  for (let py = 0; py < 12; py++) {
    const ny = (5.5 - py) / 5.5;
    for (let px = 0; px < 16; px++) {
      const idx = py * 16 + px;
      const m = eyeMat[idx];
      if (m >= 20 && m < 40) {
        const sk = m - 20;
        const p = proj((px - 7.5) / 7.5, ny, eyeDepth[idx] / 4096.0);
        ox += p[0] + (tCol - (sk % 5)) * 0.40;
        oy += p[1] + (tRow - Math.floor(sk / 5)) * 0.38;
        oz += p[2];
        n++;
      }
    }
  }
  return n > 0 ? [ox / n, oy / n, oz / n] : null;
}

function extractBallOffset(eyeMat, eyeDepth, yawBam) {
  let sx = 0, sySum = 0, sd = 0, cnt = 0;
  for (let py = 0; py < 12; py++) {
    const ny = (5.5 - py) / 5.5;
    for (let px = 0; px < 16; px++) {
      const idx = py * 16 + px;
      if (eyeMat[idx] === 4) {
        sx += (px - 7.5) / 7.5;
        sySum += ny;
        sd += eyeDepth[idx] / 4096.0;
        cnt++;
      }
    }
  }
  if (cnt === 0) return null;
  const vxl = (sx / cnt) * 0.80, vyl = (sySum / cnt) * 0.5035, vzl = 1.0;
  const yawRad = yawBam * Math.PI * 2 / 65536.0;
  const sy = Math.sin(yawRad), cy = Math.cos(yawRad);
  const rdx = vxl * cy + vzl * sy, rdy = vyl, rdz = vzl * cy - vxl * sy;
  const invL = 1.0 / Math.sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
  const bd = sd / cnt + 0.25;
  return [rdx * invL * bd, rdy * invL * bd, rdz * invL * bd];
}

function encodeSkillObs(sid, eyeMat, eyeDepth, mf, touch, therm, echoRing, dp, targetKid, retract, cmdVel) {
  const f = new Float32Array(20);
  const mfX = Math.max(-2.5, Math.min(2.5, mf[0] * 1.5));
  const mfY = Math.max(-2.5, Math.min(2.5, (mf[1] - 1.95) * 2.0));
  const vx = Math.max(-2.5, Math.min(2.5, dp[3] / (65536 * 4)));
  const vy = Math.max(-2.5, Math.min(2.5, dp[4] / (65536 * 4)));
  const vz = Math.max(-2.5, Math.min(2.5, dp[5] / (65536 * 4)));
  const yawRad = dp[6] * Math.PI * 2 / 65536.0;
  const sy = Math.sin(yawRad), cy = Math.cos(yawRad);
  const loc = estimateLocalPos(echoRing, eyeMat, eyeDepth);

  if (sid === 0) {
    const k = extractKeypadOffset(eyeMat, eyeDepth, targetKid, dp[6]);
    if (k) {
      f[0] = 1.0;
      f[1] = Math.max(-2.5, Math.min(2.5, k[0] * 1.5));
      f[2] = Math.max(-2.5, Math.min(2.5, k[1] * 1.5));
      f[3] = Math.max(-2.0, Math.min(2.5, (k[2] - 0.50) * 1.5));
    }
    f[4] = mf[3]; f[5] = mfX; f[6] = mfY;
    f[7] = vx; f[8] = vy; f[9] = vz;
    f[10] = sy; f[11] = cy;
    f[12] = (loc[0] + 1.75) / 2.0;
    f[13] = (loc[2] - 0.64) / 2.0;
    f[14] = loc[1] - 1.32;
    f[15] = retract ? 1.0 : 0.0;
    f[16] = touch[0] !== 0 ? 1.0 : 0.0;
    f[17] = touch[7] !== 0 ? 1.0 : 0.0;
  } else if (sid === 1) {
    const b = extractBallOffset(eyeMat, eyeDepth, dp[6]);
    if (b) {
      const dist = Math.sqrt(b[0] * b[0] + b[1] * b[1] + (b[2] - 0.44) ** 2);
      f[0] = 1.0;
      f[1] = Math.max(-2.5, Math.min(2.5, b[0] / 1.5));
      f[2] = Math.max(-2.5, Math.min(2.5, b[1] / 1.5));
      f[3] = Math.max(-2.5, Math.min(2.5, (b[2] - 0.44) / 2.0));
      f[16] = Math.max(0.0, Math.min(3.0, dist / 2.0));
      f[17] = dist < 1.80 ? 1.0 : 0.0;
    }
    f[4] = mfX; f[5] = mfY;
    f[6] = Math.max(0.0, Math.min(4.0, therm[6] / 8192.0));
    f[7] = Math.max(-4.0, Math.min(4.0, (therm[0] - therm[1]) / 1024.0));
    f[8] = Math.max(-4.0, Math.min(4.0, (therm[4] - therm[5]) / 1024.0));
    f[9] = (loc[0] - 1.85) / 2.5;
    f[10] = (loc[2] - 0.68) / 2.0;
    f[11] = loc[1] - 0.88;
    f[12] = vx; f[13] = vy; f[14] = vz;
    f[15] = sy; f[18] = cy;
    f[19] = touch[0] !== 0 ? 1.0 : 0.0;
  } else {
    const vxm = dp[3] / 65536.0, vym = dp[4] / 65536.0, vzm = dp[5] / 65536.0;
    const dvx = cmdVel[0] - vxm, dvy = cmdVel[1] - vym, dvz = cmdVel[2] - vzm;
    const verr = Math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
    f[0] = Math.max(-2.0, Math.min(2.0, cmdVel[0] / 4.0));
    f[1] = Math.max(-2.0, Math.min(2.0, cmdVel[1] / 4.0));
    f[2] = Math.max(-2.0, Math.min(2.0, cmdVel[2] / 4.0));
    f[3] = vx; f[4] = vy; f[5] = vz;
    f[6] = Math.max(-2.5, Math.min(2.5, dvx / 2.0));
    f[7] = Math.max(-2.5, Math.min(2.5, dvy / 2.0));
    f[8] = Math.max(-2.5, Math.min(2.5, dvz / 2.0));
    f[9] = Math.max(0.0, Math.min(2.5, verr / 2.0));
    f[10] = Math.max(0.0, Math.min(4.0, therm[6] / 8192.0));
    f[11] = Math.max(-4.0, Math.min(4.0, (therm[0] - therm[1]) / 1024.0));
    f[12] = Math.max(-4.0, Math.min(4.0, (therm[4] - therm[5]) / 1024.0));
    f[13] = sy;
    f[14] = dp[8] !== 0 ? 1.0 : 0.0;
    f[15] = ((echoRing[0] / 4096.0) - 4.0) / 4.0;
  }
  return f;
}

function runSkillWasm(sid, obsF32) {
  const s = skills[sid];
  const obsQ16 = Array.from(obsF32, f32ToQ16);
  s.view.write('obs_in', obsQ16);
  s.view.exports.infer_policy(s.ticks);
  const out = s.view.read('act_out');
  return [out[0] / 65536.0, out[1] / 65536.0, out[2] / 65536.0, out[3] / 65536.0, out[4] / 65536.0];
}

function resetEpisode() {
  const ep = currentEp();
  world.write('reset_cfg', ep.reset_cfg);
  world.write('reset_cfg2', ep.reset_cfg2);
  world.write('perturb_cfg', [0, 0, 65536, 0]);
  world.write('noise_cfg', ep.noise_cfg);
  world.write('law_cfg', [0, 0, 0, 0]);
  const op = ep.obj_props.slice();
  if (!fireEnabled) op[4] = 0;
  world.write('obj_props', op);
  world.write('sense_cfg2', [0, 0, 0, 0, 0, 0, 0, 0]);
  world.write('drone_perturb', [ep.init_pert[0], ep.init_pert[1], 0, 0]);
  world.write('drone_cmd', [1, 0, 0, 0]);
  world.write('agent_cmd', [2, 0, 0, 0]);
  world.exports.reset_world();
  world.exports.render_eyes();
  world.exports.render_mirror();
  world.exports.render_echo_ring();

  simTick = 0;
  phase = 0;
  retractTicks = 0;
  prevCodeLen = 0;
  prevRunCount = 0;
  compiledOk = false;
  bendInjected = false;
  wasHolding = false;
  coastTicks = 0;
  hitGoal = false;
  plannedVel = ep.planned_vel.slice();
  ballTrail = [];
  droneTrail = [];
  heldMf = extractMirrorNub(world.read('mirror_mat'), world.read('mirror_depth'));
  renderAll();
}

function stepOneTick() {
  const ep = currentEp();
  const eyeMat = world.read('eye_mat');
  const eyeDepth = world.read('eye_depth');
  const mMat = world.read('mirror_mat');
  const mDepth = world.read('mirror_depth');
  const touch = world.read('touch_out');
  const therm = world.read('therm_out');
  const echoRing = world.read('echo_ring');
  const dp = world.read('drone_proprio');

  const curMf = extractMirrorNub(mMat, mDepth);
  if (curMf[3] > 0.5) heldMf = curMf;

  let act = [0, 0, 0, 0, 0];
  let activeSid = 0;

  if (simTick < 16 || phase === 3) {
    // Passive initial observation (16 ticks) or post-release coast
    if (phase === 3) coastTicks++;
  } else {
    let targetKid = 19;
    if (phase === 0) {
      const codeLen = dp[9];
      const codeBuf = world.read('code_buf').slice(0, codeLen);
      let mismatch = false;
      for (let i = 0; i < codeBuf.length; i++) {
        if (i >= ep.target_keys.length || codeBuf[i] !== ep.target_keys[i]) {
          mismatch = true; break;
        }
      }
      if (mismatch) targetKid = 17;
      else if (codeBuf.length < ep.target_keys.length) targetKid = ep.target_keys[codeBuf.length];
      else targetKid = 19;
      activeSid = 0;
    } else if (phase === 1) {
      activeSid = 1;
    } else {
      activeSid = 2;
    }
    const obsF = encodeSkillObs(activeSid, eyeMat, eyeDepth, heldMf, touch, therm, echoRing, dp, targetKid, retractTicks > 0, plannedVel);
    act = runSkillWasm(activeSid, obsF);
  }

  const ax = Math.max(-32, Math.min(32, act[0] * 32));
  const ay = Math.max(-32, Math.min(32, act[1] * 32));
  const az = Math.max(-32, Math.min(32, act[2] * 32));
  const dyaw = Math.max(-4096, Math.min(4096, Math.round(act[3] * 4096)));
  const grab = act[4] > 0.5 ? 1 : 0;

  world.write('agent_cmd', [2, f32ToQ16(ax), f32ToQ16(ay), f32ToQ16(az)]);
  world.write('drone_cmd', [1, dyaw, 0, grab]);
  world.exports.step_physics();
  world.exports.render_eyes();
  world.exports.render_mirror();
  world.exports.render_echo_ring();
  simTick++;

  const dp2 = world.read('drone_proprio');
  const ws = world.read('world_state');
  const em = world.read('eval_metrics');
  if (em[4] !== 0) hitGoal = true;

  if (retractTicks > 0) retractTicks--;
  if (phase === 0) {
    if (dp2[9] !== prevCodeLen || dp2[11] !== prevRunCount) retractTicks = 6;
    if (dp2[11] > prevRunCount) {
      // Physical RUN collision! Verify code_buf syntax & activate compiled monitor OK (mat=14)
      const buf = world.read('code_buf').slice(0, dp2[9]);
      let ok = buf.length === ep.target_keys.length;
      for (let i = 0; ok && i < buf.length; i++) if (buf[i] !== ep.target_keys[i]) ok = false;
      const pert = world.read('drone_perturb');
      pert[3] = ok ? 1 : 2;
      world.write('drone_perturb', pert);
      if (ok) { compiledOk = true; phase = 1; retractTicks = 0; }
    }
  } else if (phase === 1) {
    if (dp2[8] !== 0) {
      wasHolding = true;
      phase = 2;
    }
  } else if (phase === 2) {
    if (dp2[8] === 0 && wasHolding) phase = 3;
  }
  prevCodeLen = dp2[9];
  prevRunCount = dp2[11];

  if (simTick % 2 === 0) {
    ballTrail.push([ws[0] / 65536, ws[1] / 65536, ws[2] / 65536]);
    droneTrail.push([ws[32] / 65536, ws[33] / 65536, ws[34] / 65536]);
    if (ballTrail.length > 180) ballTrail.shift();
    if (droneTrail.length > 180) droneTrail.shift();
  }

  renderAll();
}

// Simple 3D perspective projection for the wide 640x540 room overview
function project3D(x, y, z, w, h) {
  // Camera at (0.35, 3.65, -2.55) looking at (-0.15, 1.05, 2.75)
  const cx = 0.35, cy = 3.65, cz = -2.55;
  const tx = -0.15, ty = 1.05, tz = 2.75;
  let fx = tx - cx, fy = ty - cy, fz = tz - cz;
  const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
  let rx = fz, ry = 0, rz = -fx;
  const rl = Math.hypot(rx, rz); rx /= rl; rz /= rl;
  // up = cross(forward, right) -> +Y points UP on canvas!
  const ux = fy * rz - fz * ry;
  const uy = fz * rx - fx * rz;
  const uz = fx * ry - fy * rx;

  const dx = x - cx, dy = y - cy, dz = z - cz;
  const px = dx * rx + dy * ry + dz * rz;
  const py = dx * ux + dy * uy + dz * uz;
  const pz = dx * fx + dy * fy + dz * fz;
  if (pz < 0.2) return null;
  const f = 430;
  return [w * 0.5 + (px / pz) * f, h * 0.5 - (py / pz) * f, pz];
}

function drawGridCanvas(canvasId, matArr, shadeArr) {
  const c = document.getElementById(canvasId);
  const ctx = c.getContext('2d');
  const cw = c.width / 16, ch = c.height / 12;
  for (let py = 0; py < 12; py++) {
    for (let px = 0; px < 16; px++) {
      const idx = py * 16 + px;
      const [r, g, b] = matRgb(matArr[idx], shadeArr[idx]);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(px * cw, py * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
}

function renderRoom(ws, dp, therm) {
  const c = document.getElementById('roomCanvas');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.fillStyle = '#090e18';
  ctx.fillRect(0, 0, W, H);

  // Checkerboard floor (X in [-4,4], Z in [0,8])
  for (let gx = -4; gx < 4; gx++) {
    for (let gz = 0; gz < 8; gz++) {
      const p0 = project3D(gx, 0, gz, W, H);
      const p1 = project3D(gx + 1, 0, gz, W, H);
      const p2 = project3D(gx + 1, 0, gz + 1, W, H);
      const p3 = project3D(gx, 0, gz + 1, W, H);
      if (!p0 || !p1 || !p2 || !p3) continue;
      ctx.fillStyle = ((gx + gz) & 1) === 0 ? '#162032' : '#1d2a40';
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]); ctx.lineTo(p3[0], p3[1]);
      ctx.closePath(); ctx.fill();
    }
  }

  // Room back wall outline
  const corners = [
    project3D(-4, 0, 8, W, H), project3D(4, 0, 8, W, H),
    project3D(4, 4, 8, W, H), project3D(-4, 4, 8, W, H),
  ];
  if (corners.every(Boolean)) {
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(corners[0][0], corners[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
    ctx.closePath(); ctx.stroke();
  }

  // Green goal cup on floor
  const gx = ws[6] / 65536, gz = ws[7] / 65536, gr = ws[8] / 65536;
  ctx.strokeStyle = hitGoal ? '#4ade80' : '#22c55e';
  ctx.fillStyle = hitGoal ? 'rgba(74,222,128,0.45)' : 'rgba(34,197,94,0.25)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i <= 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    const p = project3D(gx + Math.cos(a) * gr, 0.02, gz + Math.sin(a) * gr, W, H);
    if (p) i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
  }
  ctx.fill(); ctx.stroke();

  // Fire column + red burn-radius ring
  const fpow = ws[52];
  if (fpow > 0) {
    const fx = ws[50] / 65536, fz = ws[51] / 65536, fr = ws[53] / 65536;
    ctx.strokeStyle = '#ef4444';
    ctx.fillStyle = 'rgba(239,68,68,0.22)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      const p = project3D(fx + Math.cos(a) * fr, 0.02, fz + Math.sin(a) * fr, W, H);
      if (p) i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
    }
    ctx.fill(); ctx.stroke();
    // Translucent orange flame column
    const fb = project3D(fx, 0.1, fz, W, H);
    const ft = project3D(fx, 1.9, fz, W, H);
    if (fb && ft) {
      const grad = ctx.createLinearGradient(fb[0], fb[1], ft[0], ft[1]);
      grad.addColorStop(0, 'rgba(251,146,60,0.85)');
      grad.addColorStop(0.6, 'rgba(239,68,68,0.55)');
      grad.addColorStop(1, 'rgba(250,204,21,0.12)');
      ctx.fillStyle = grad;
      const radPx = 430 * fr / fb[2] * 0.55;
      ctx.beginPath();
      ctx.moveTo(fb[0] - radPx, fb[1]);
      ctx.quadraticCurveTo(ft[0] - radPx * 0.4, (fb[1] + ft[1]) * 0.5, ft[0], ft[1]);
      ctx.quadraticCurveTo(ft[0] + radPx * 0.4, (fb[1] + ft[1]) * 0.5, fb[0] + radPx, fb[1]);
      ctx.closePath(); ctx.fill();
    }
  }

  // 20-key 3D keypad console ([-2.85,-0.65] x [0.55,2.30] x z=2.00)
  const cb = [
    project3D(-2.85, 0.55, 2.00, W, H), project3D(-0.65, 0.55, 2.00, W, H),
    project3D(-0.65, 2.30, 2.00, W, H), project3D(-2.85, 2.30, 2.00, W, H),
  ];
  if (cb.every(Boolean)) {
    ctx.fillStyle = '#1e293b'; ctx.strokeStyle = '#64748b'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(cb[0][0], cb[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(cb[i][0], cb[i][1]);
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  // Monitor above console
  const mb = [
    project3D(-2.75, 2.35, 2.00, W, H), project3D(-0.75, 2.35, 2.00, W, H),
    project3D(-0.75, 3.15, 2.00, W, H), project3D(-2.75, 3.15, 2.00, W, H),
  ];
  if (mb.every(Boolean)) {
    ctx.fillStyle = compiledOk ? 'rgba(34,197,94,0.45)' : '#0f172a';
    ctx.strokeStyle = compiledOk ? '#22c55e' : '#475569';
    ctx.beginPath(); ctx.moveTo(mb[0][0], mb[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(mb[i][0], mb[i][1]);
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  // 5x4 individual keycaps with live pressed-key highlight
  const pressedKid = ws[41];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 5; col++) {
      const kid = row * 5 + col;
      const x0 = -2.75 + col * 0.40, y0 = 0.64 + row * 0.38;
      const p0 = project3D(x0, y0, 1.86, W, H);
      const p1 = project3D(x0 + 0.32, y0, 1.86, W, H);
      const p2 = project3D(x0 + 0.32, y0 + 0.30, 1.86, W, H);
      const p3 = project3D(x0, y0 + 0.30, 1.86, W, H);
      if (!p0 || !p1 || !p2 || !p3) continue;
      ctx.fillStyle = kid === pressedKid ? '#fde047' : (kid === 19 ? '#16a34a' : (kid === 17 ? '#d97706' : '#475569'));
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]); ctx.lineTo(p3[0], p3[1]);
      ctx.closePath(); ctx.fill();
    }
  }

  // Drone & ball trails
  const drawTrail = (pts, color) => {
    if (pts.length < 2) return;
    ctx.strokeStyle = color; ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (const [x, y, z] of pts) {
      const p = project3D(x, y, z, W, H);
      if (p) { if (!started) { ctx.moveTo(p[0], p[1]); started = true; } else ctx.lineTo(p[0], p[1]); }
    }
    ctx.stroke();
  };
  drawTrail(droneTrail, 'rgba(56,189,248,0.55)');
  drawTrail(ballTrail, 'rgba(248,113,113,0.75)');

  // Ball
  const bx = ws[0] / 65536, by = ws[1] / 65536, bz = ws[2] / 65536;
  const bp = project3D(bx, by, bz, W, H);
  if (bp) {
    const rPx = Math.max(4, 430 * 0.25 / bp[2]);
    ctx.fillStyle = '#ef4444'; ctx.strokeStyle = '#fecaca'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(bp[0], bp[1], rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }

  // Drone chassis + rigid stylus arm + true bent nub tip
  const dx = ws[32] / 65536, dy = ws[33] / 65536, dz = ws[34] / 65536;
  const nx = ws[45] / 65536, ny = ws[46] / 65536, nz = ws[47] / 65536;
  const dProj = project3D(dx, dy, dz, W, H);
  const nProj = project3D(nx, ny, nz, W, H);
  if (dProj && nProj) {
    ctx.strokeStyle = '#facc15'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(dProj[0], dProj[1]); ctx.lineTo(nProj[0], nProj[1]); ctx.stroke();
    ctx.fillStyle = therm[7] !== 0 ? '#ef4444' : '#38bdf8';
    const drPx = Math.max(5, 430 * 0.22 / dProj[2]);
    ctx.beginPath(); ctx.arc(dProj[0], dProj[1], drPx, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fde047';
    ctx.beginPath(); ctx.arc(nProj[0], nProj[1], 4, 0, Math.PI * 2); ctx.fill();
  }
}

function renderHudCanvas(therm, echoRing) {
  const c = document.getElementById('hudCanvas');
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#090d14';
  ctx.fillRect(0, 0, c.width, c.height);

  // Left half: 6-face thermal skin bars
  const labels = ['+X', '-X', '+Y', '-Y', '+Z', '-Z'];
  ctx.font = '10px monospace';
  for (let i = 0; i < 6; i++) {
    const val = Math.min(1.0, therm[i] / 12000.0);
    const y = 8 + i * 16;
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(labels[i], 6, y + 10);
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(28, y + 2, 118, 10);
    ctx.fillStyle = val > 0.6 ? '#ef4444' : (val > 0.25 ? '#f59e0b' : '#38bdf8');
    ctx.fillRect(28, y + 2, Math.round(118 * val), 10);
  }

  // Right half: 360-deg 16-sector echo_ring polar radar
  const rcx = 235, rcy = 55, rmax = 46;
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(rcx, rcy, rmax, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(rcx, rcy, rmax * 0.5, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = 'rgba(56,189,248,0.22)'; ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let k = 0; k < 16; k++) {
    const ang = (k / 16) * Math.PI * 2 - Math.PI / 2;
    const d = Math.min(1.0, (echoRing[k] / 4096.0) / 5.0);
    const px = rcx + Math.cos(ang) * d * rmax;
    const py = rcy + Math.sin(ang) * d * rmax;
    k === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
  }
  ctx.closePath(); ctx.fill(); ctx.stroke();
}

function renderAll() {
  const ws = world.read('world_state');
  const dp = world.read('drone_proprio');
  const eyeMat = world.read('eye_mat');
  const eyeShade = world.read('eye_shade');
  const mMat = world.read('mirror_mat');
  const mShade = world.read('mirror_shade');
  const therm = world.read('therm_out');
  const echoRing = world.read('echo_ring');
  const codeBuf = world.read('code_buf').slice(0, dp[9]);

  renderRoom(ws, dp, therm);
  drawGridCanvas('eyeCanvas', eyeMat, eyeShade);
  drawGridCanvas('mirrorCanvas', mMat, mShade);
  renderHudCanvas(therm, echoRing);

  document.getElementById('codeBuf').textContent = codeBuf.length
    ? codeBuf.map((k) => KEY_LABELS[k] ?? '?').join(' ')
    : '(empty)';
  document.getElementById('hudTick').textContent = String(simTick);
  document.getElementById('hudBurn').textContent = String(ws[55]);
  document.getElementById('hudPhase').textContent = ['TYPING', 'GRAB+DODGE', 'THROW', 'COAST'][phase];
  document.getElementById('skillLabel').textContent = ['skill_type.wasm', 'skill_grab.wasm', 'skill_throw.wasm', 'idle'][phase];
  document.getElementById('compileLabel').textContent = compiledOk ? 'COMPILED OK' : 'TYPING';
  document.getElementById('hudGoal').textContent = hitGoal ? 'HIT!' : 'OPEN';
  document.getElementById('statusLine').textContent =
    `Seed #${epIndex + 1} | Fire=${fireEnabled ? 'ON' : 'OFF'} | Bend=${bendInjected ? 'INJECTED' : 'INIT'}`;
}

async function init() {
  const resp = await fetch('wasm/tables.json');
  cfgData = await resp.json();

  const wBytes = await (await fetch('wasm/world3d.wasm')).arrayBuffer();
  const wInst = (await WebAssembly.instantiate(wBytes, {})).instance;
  world = new WasmBufView(wInst, cfgData.world_buffers);

  skills = [];
  for (const sc of cfgData.skills) {
    const sBytes = await (await fetch(`wasm/${sc.wasm_file}`)).arrayBuffer();
    const sInst = (await WebAssembly.instantiate(sBytes, {})).instance;
    const view = new WasmBufView(sInst, sc.buffers);
    for (const [tname, tvals] of Object.entries(sc.tables)) {
      view.write(tname, tvals);
    }
    skills.push({ name: sc.name, view, ticks: sc.ticks });
  }

  document.getElementById('btnPlay').onclick = () => {
    playing = !playing;
    document.getElementById('btnPlay').textContent = playing ? 'Pause' : 'Play';
    document.getElementById('btnPlay').classList.toggle('active', playing);
  };
  document.getElementById('btnStep').onclick = () => { playing = false; document.getElementById('btnPlay').textContent = 'Play'; stepOneTick(); };
  document.getElementById('btnReset').onclick = () => { epIndex = (epIndex + 1) % cfgData.episodes.length; resetEpisode(); };
  document.getElementById('btnFire').onclick = () => { fireEnabled = !fireEnabled; resetEpisode(); };
  document.getElementById('btnBend').onclick = () => {
    const pert = world.read('drone_perturb');
    pert[0] = f32ToQ16(0.22);
    pert[1] = f32ToQ16(-0.13);
    world.write('drone_perturb', pert);
    bendInjected = true;
    renderAll();
  };

  resetEpisode();
  setInterval(() => {
    if (playing && coastTicks < 64 && simTick < 820) stepOneTick();
  }, 1000 / 32);
}

init().catch((err) => {
  document.getElementById('statusLine').textContent = `Load error (serve over HTTP): ${err}`;
});
