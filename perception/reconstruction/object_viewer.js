"use strict";

function displaySharp(status) {
  return status?.geometry_sufficient === true &&
    (status.usable_reference === true || status.confident_identity === true);
}

function frame(scene, width, height, camera, blur = true) {
  const {points, rgb, ids, evidence} = scene;
  const colors = new Uint8ClampedArray(width * height * 4);
  const owner = new Int32Array(width * height).fill(-1);
  const zbuf = new Float64Array(width * height).fill(Infinity);
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const scale = Math.min(width, height) * camera.zoom;
  for (let i = 0; i < owner.length; i++) {
    colors.set([16, 23, 35, 255], i * 4);
  }
  for (let j = 0; j < ids.length; j++) {
    const [x, y, z] = points[j], h = cy * x - sy * z, d = sy * x + cy * z;
    const px = Math.round(width / 2 + h * scale);
    const py = Math.round(height / 2 - (cp * y - sp * d) * scale);
    const depth = sp * y + cp * d;
    for (let v = Math.max(0, py - 2); v <= Math.min(height - 1, py + 2); v++) {
      for (let u = Math.max(0, px - 2); u <= Math.min(width - 1, px + 2); u++) {
        const idx = v * width + u;
        if (depth >= zbuf[idx]) continue;
        zbuf[idx] = depth;
        owner[idx] = ids[j];
        colors.set(rgb[j], idx * 4);
      }
    }
  }
  if (!blur) return {colors, owner};
  const boxes = new Map();
  for (let i = 0; i < owner.length; i++) {
    const id = owner[i], status = evidence[id];
    if (id <= 0 || displaySharp(status)) continue;
    const x = i % width, y = Math.floor(i / width);
    const b = boxes.get(id);
    if (!b) boxes.set(id, [x, y, x, y]);
    else {
      b[0] = Math.min(x, b[0]); b[1] = Math.min(y, b[1]);
      b[2] = Math.max(x, b[2]); b[3] = Math.max(y, b[3]);
    }
  }
  const radius = 8;
  for (const [id, [left, top, right, bottom]] of boxes) {
    const w = right - left + 1, h = bottom - top + 1, stride = w + 1;
    const sums = Array.from({length: 4}, () => new Int32Array(stride * (h + 1)));
    for (let v = 0; v < h; v++) {
      for (let u = 0; u < w; u++) {
        const i = (top + v) * width + left + u, j = (v + 1) * stride + u + 1;
        const yes = owner[i] === id;
        for (let k = 0; k < 4; k++) {
          const t = sums[k];
          t[j] = t[j - 1] + t[j - stride] - t[j - stride - 1]
            + (yes ? (k === 3 ? 1 : colors[i * 4 + k]) : 0);
        }
      }
    }
    for (let v = 0; v < h; v++) {
      for (let u = 0; u < w; u++) {
        const i = (top + v) * width + left + u;
        if (owner[i] !== id) continue;
        const x0 = Math.max(0, u - radius), x1 = Math.min(w, u + radius + 1);
        const y0 = Math.max(0, v - radius), y1 = Math.min(h, v + radius + 1);
        const sum = t => t[y1 * stride + x1] - t[y0 * stride + x1]
          - t[y1 * stride + x0] + t[y0 * stride + x0];
        const count = sum(sums[3]);
        if (count) for (let k = 0; k < 3; k++) colors[i * 4 + k] = sum(sums[k]) / count;
      }
    }
  }
  return {colors, owner};
}

function start(doc) {
  const scene = JSON.parse(doc.getElementById("scene-data").textContent);
  const canvas = doc.getElementById("viewport");
  const ctx = canvas.getContext("2d");
  const status = doc.getElementById("scene-status");
  const initial = {yaw: -.24, pitch: -.20, zoom: .82};
  const camera = {...initial};
  let scheduled = false, last = null;
  const draw = () => {
    scheduled = false;
    const {colors, owner} = frame(scene, canvas.width, canvas.height, camera);
    ctx.putImageData(new ImageData(colors, canvas.width, canvas.height), 0, 0);
    const uncertain = new Set();
    for (const id of owner) if (id > 0 && !displaySharp(scene.evidence[id])) uncertain.add(id);
    status.textContent = uncertain.size + " visible unresolved object" + (uncertain.size === 1 ? "" : "s");
  };
  const redraw = () => {
    if (!scheduled) { scheduled = true; requestAnimationFrame(draw); }
  };
  canvas.addEventListener("pointerdown", e => {
    if (last) return;
    canvas.setPointerCapture(e.pointerId);
    last = {id:e.pointerId, x:e.clientX, y:e.clientY};
  });
  canvas.addEventListener("pointermove", e => {
    if (last?.id !== e.pointerId) return;
    camera.yaw += (e.clientX - last.x) * .012;
    camera.pitch = Math.max(-1.5, Math.min(1.5, camera.pitch + (e.clientY - last.y) * .012));
    last = {id:e.pointerId, x:e.clientX, y:e.clientY};
    redraw();
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"])
    canvas.addEventListener(name, e => { if (last?.id === e.pointerId) last = null; });
  const zoomBy = factor => {
    camera.zoom = Math.max(.25, Math.min(3, camera.zoom * factor));
    redraw();
  };
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoomBy(e.deltaY > 0 ? .9 : 1.1); }, {passive:false});
  canvas.addEventListener("keydown", e => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    if (e.key === "ArrowLeft") camera.yaw -= .14;
    if (e.key === "ArrowRight") camera.yaw += .14;
    if (e.key === "ArrowUp") camera.pitch = Math.max(-1.5, camera.pitch - .14);
    if (e.key === "ArrowDown") camera.pitch = Math.min(1.5, camera.pitch + .14);
    redraw();
  });
  doc.getElementById("zoom-in").onclick = () => zoomBy(1.16);
  doc.getElementById("zoom-out").onclick = () => zoomBy(.86);
  doc.getElementById("reset").onclick = () => { Object.assign(camera, initial); redraw(); };
  doc.addEventListener("scene-evidence", e => {
    const d = e.detail;
    if (!Number.isInteger(d?.id) || d.id <= 0 || !scene.ids.includes(d.id)) return;
    if ([d.usable_reference, d.confident_identity, d.geometry_sufficient]
        .some(v => typeof v !== "boolean")) return;
    scene.evidence[d.id] = {usable_reference:d.usable_reference,
      confident_identity:d.confident_identity, geometry_sufficient:d.geometry_sufficient};
    redraw();
  });
  draw();
}
if (typeof module !== "undefined") module.exports = {frame, start};
if (typeof document !== "undefined") start(document);
