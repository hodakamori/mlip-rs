import { MoleculeRenderer, type Snapshot } from "megane-viewer/lib";
import wasmUrl from "../wasm/mlip.wasm?url";
import type { FromWorker, Mode, Params, Stats, ToWorker } from "./protocol";
import { bonds, formula, fromJson, parseXYZ, wrapForDisplay, type Structure } from "./structure";
import "./style.css";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (m: ToWorker) => worker.postMessage(m);

const renderer = new MoleculeRenderer();
renderer.mount($("viewer"));

let structure: Structure | null = null;
let ready = false;
let running: Mode | null = null;
let loadedSnapshot = false;
let latest: { positions: Float64Array; stats: Stats } | null = null;
let drawnBonds: Uint32Array = new Uint32Array(0);
const history: { epot: number; etot: number; md: boolean }[] = [];

/** Test hook (the browser e2e reads it). */
const hook = { ready: false, frames: 0, last: null as Stats | null, error: null as string | null };
(window as unknown as { __demo: typeof hook }).__demo = hook;

function showError(msg: string | null) {
  const el = $("error");
  el.hidden = msg === null;
  el.textContent = msg ?? "";
  hook.error = msg;
}

function params(): Params {
  const f32 = (document.querySelector('input[name="precision"]:checked') as HTMLInputElement).value === "f32";
  return {
    dt: Number($<HTMLInputElement>("dt").value) || 0.5,
    temperatureK: Number($<HTMLInputElement>("temperature").value) || 300,
    thermostat: $<HTMLInputElement>("thermostat").checked,
    f32,
  };
}

function setButtons() {
  const ok = ready && structure !== null;
  $<HTMLButtonElement>("md").disabled = !ok || running === "md";
  $<HTMLButtonElement>("relax").disabled = !ok || running === "relax";
  $<HTMLButtonElement>("pause").disabled = !ok || running === null;
  $<HTMLButtonElement>("single").disabled = !ok || running !== null;
}

function loadStructure(s: Structure) {
  structure = s;
  running = null;
  loadedSnapshot = false;
  latest = null;
  history.length = 0;
  showError(null);
  if (s.timestep_fs) $<HTMLInputElement>("dt").value = String(s.timestep_fs);
  if (s.temperature) $<HTMLInputElement>("temperature").value = String(s.temperature);
  const periodic = s.pbc.some(Boolean) ? `periodic (${s.pbc.map((p) => (p ? "T" : "F")).join(" ")})` : "no cell";
  $("structure-info").textContent = `${s.title}: ${formula(s.numbers)}, ${s.numbers.length} atoms, ${periodic}${s.note ? ` — ${s.note}` : ""}`;
  if (s.numbers.length > 600) showError(`${s.numbers.length} atoms: each step will take a while in the browser.`);
  setButtons();
  if (!ready) return;
  send({ type: "params", params: params() });
  send({
    type: "system",
    system: { numbers: s.numbers, positions: s.positions, cell: s.cell, pbc: s.pbc, temperatureK: params().temperatureK },
  });
}

async function loadPreset(name: string) {
  const res = await fetch(`${import.meta.env.BASE_URL}structures/${name}.json`);
  if (!res.ok) throw new Error(`structure ${name}: HTTP ${res.status}`);
  loadStructure(fromJson(await res.json()));
}

function snapshot(s: Structure, positions: Float32Array, b: Uint32Array): Snapshot {
  // a cell is drawn (and framed) only for periodic structures
  const hasCell = s.pbc.some(Boolean) && s.cell.some((x) => x !== 0);
  return {
    nAtoms: s.numbers.length,
    nBonds: b.length / 2,
    nFileBonds: b.length / 2,
    positions,
    elements: Uint8Array.from(s.numbers),
    bonds: b,
    bondOrders: null,
    box: hasCell ? Float32Array.from(s.cell) : null,
    boxOrigin: null,
    atomChainIds: null,
    atomBFactors: null,
  };
}

const sameBonds = (a: Uint32Array, b: Uint32Array) => a.length === b.length && a.every((v, i) => v === b[i]);

function fmt(x: number, digits: number) {
  return Number.isFinite(x) ? x.toFixed(digits) : "–";
}

function drawChart() {
  const c = $<HTMLCanvasElement>("chart");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth * dpr;
  const h = c.clientHeight * dpr;
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
  const g = c.getContext("2d")!;
  g.clearRect(0, 0, w, h);
  if (history.length < 2 || !structure) return;
  const n = structure.numbers.length;
  const e0 = history[0].epot;
  const series = [
    { key: "epot" as const, color: getComputedStyle(document.documentElement).getPropertyValue("--pot") },
    { key: "etot" as const, color: getComputedStyle(document.documentElement).getPropertyValue("--tot") },
  ];
  let lo = Infinity;
  let hi = -Infinity;
  for (const p of history) {
    for (const s of series) {
      if (s.key === "etot" && !p.md) continue;
      const v = (p[s.key] - e0) / n;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  }
  if (hi - lo < 1e-6) {
    hi += 5e-7;
    lo -= 5e-7;
  }
  const pad = 6 * dpr;
  const x = (i: number) => pad + ((w - 2 * pad) * i) / (history.length - 1);
  const y = (v: number) => h - pad - ((h - 2 * pad) * (v - lo)) / (hi - lo);
  g.lineWidth = 1.5 * dpr;
  for (const s of series) {
    g.strokeStyle = s.color.trim();
    g.beginPath();
    let started = false;
    history.forEach((p, i) => {
      if (s.key === "etot" && !p.md) return;
      const v = (p[s.key] - e0) / n;
      if (started) g.lineTo(x(i), y(v));
      else g.moveTo(x(i), y(v));
      started = true;
    });
    g.stroke();
  }
  g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim();
  g.font = `${11 * dpr}px system-ui, sans-serif`;
  const label = (v: number) => `${(Math.abs(v) < 5e-6 ? 0 : v * 1000).toFixed(2)} meV/atom`;
  g.fillText(label(hi), pad, pad + 10 * dpr);
  g.fillText(label(lo), pad, h - pad - 2 * dpr);
}

let dirty = false;
function render() {
  requestAnimationFrame(render);
  if (!dirty || !latest || !structure) return;
  dirty = false;
  const { positions, stats } = latest;
  const s = structure;
  // bonds on the continuous coordinates, so molecules stay whole when wrapped
  const b = bonds(s.numbers, positions);
  const shown = wrapForDisplay(positions, b, s.cell, s.pbc);
  if (!loadedSnapshot) {
    renderer.loadSnapshot(snapshot(s, shown, b), { fit: true });
    // bonds are drawn only once told about them, after the snapshot (as in livemd)
    renderer.setBondsVisible(b.length > 0);
    renderer.updateBonds(b, null);
    renderer.setAtomScale(b.length > 0 ? 0.55 : 0.8);
    renderer.setCellVisible(s.pbc.some(Boolean) && s.cell.some((x) => x !== 0));
    renderer.setPivotMarkerVisible(false);
    renderer.setCellAxesVisible(false);
    drawnBonds = b;
    loadedSnapshot = true;
  } else {
    if (!sameBonds(b, drawnBonds)) {
      renderer.updateBonds(b, null);
      renderer.setBondsVisible(b.length > 0);
      drawnBonds = b;
    }
    renderer.updateFrame({ frameId: stats.step, nAtoms: s.numbers.length, positions: shown });
  }
  const n = s.numbers.length;
  const md = stats.mode === "md";
  $("epot").textContent = fmt(stats.epot, 4);
  $("epot").dataset.value = String(stats.epot);
  $("epot-atom").textContent = fmt(stats.epot / n, 5);
  $("ekin").textContent = md ? fmt(stats.ekin, 4) : "–";
  $("etot").textContent = md ? fmt(stats.epot + stats.ekin, 4) : "–";
  $("temp").textContent = md ? fmt(stats.temperature, 0) : "–";
  $("fmax").textContent = fmt(stats.fmax, 4);
  $("step").textContent = String(stats.step);
  $("time").textContent = stats.timeFs > 0 ? fmt(stats.timeFs / 1000, 3) : "–";
  $("ms").textContent = fmt(stats.msCompute, 1);
  $("sps").textContent = stats.stepsPerSecond > 0 ? fmt(stats.stepsPerSecond, 1) : "–";
  drawChart();
}
requestAnimationFrame(render);

worker.onmessage = (ev: MessageEvent<FromWorker>) => {
  const m = ev.data;
  switch (m.type) {
    case "progress": {
      const total = m.total || 33e6;
      $("bar-fill").style.width = `${Math.min(100, (100 * m.loaded) / total).toFixed(1)}%`;
      $("loading-text").textContent = `Downloading the WebAssembly module… ${(m.loaded / 1e6).toFixed(1)} MB`;
      break;
    }
    case "ready": {
      ready = true;
      hook.ready = true;
      $("loading").hidden = true;
      $("model-info").textContent = `Module: ${m.models.join(", ")}; SIMD128 ${m.simd128 ? "on" : "off"}.`;
      if (structure) loadStructure(structure);
      setButtons();
      break;
    }
    case "frame": {
      latest = { positions: m.positions, stats: m.stats };
      hook.frames += 1;
      hook.last = m.stats;
      history.push({ epot: m.stats.epot, etot: m.stats.epot + m.stats.ekin, md: m.stats.mode === "md" });
      if (history.length > 600) history.splice(0, history.length - 600);
      dirty = true;
      break;
    }
    case "stopped": {
      running = null;
      setButtons();
      break;
    }
    case "error": {
      running = null;
      setButtons();
      showError(m.message);
      break;
    }
  }
};

function run(mode: Mode) {
  if (!structure) return;
  if (history.length && history[history.length - 1].md !== (mode === "md")) history.length = 0;
  running = mode;
  showError(null);
  setButtons();
  send({ type: "params", params: params() });
  send({ type: "run", mode });
}

$("md").addEventListener("click", () => run("md"));
$("relax").addEventListener("click", () => run("relax"));
$("pause").addEventListener("click", () => send({ type: "pause" }));
$("single").addEventListener("click", () => send({ type: "single" }));
for (const id of ["dt", "temperature", "thermostat"]) $(id).addEventListener("change", () => send({ type: "params", params: params() }));
for (const el of document.querySelectorAll('input[name="precision"]'))
  el.addEventListener("change", () => send({ type: "params", params: params() }));
$<HTMLSelectElement>("preset").addEventListener("change", (e) => {
  loadPreset((e.target as HTMLSelectElement).value).catch((err) => showError(String(err)));
});
$<HTMLInputElement>("file").addEventListener("change", async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    loadStructure(parseXYZ(await f.text(), f.name));
  } catch (err) {
    showError(`${f.name}: ${err instanceof Error ? err.message : String(err)}`);
  }
});

send({ type: "init", wasmUrl: new URL(wasmUrl, location.href).href });
loadPreset($<HTMLSelectElement>("preset").value).catch((err) => showError(String(err)));
setButtons();
