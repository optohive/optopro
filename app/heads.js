// The heads of app.py (beside it) in 3D (plotly.js, from the installed plotly
// package), shown only: no hover, no clicks (they made the page lag). Every head looks at what
// is chosen in the top panel, a channel (blue) or a region (outlined green, its channels blue),
// and turns smoothly to the next. A long channel is a line between its two optodes, a short one a
// dot on its optode (head_data in heads.py).
const DISTANCE = 1.5; // where the camera stands, outside the head (orthographic: no channel drawn larger for being near)
const ZOOM = 1.9; // how large the head is drawn (orthographic: the scene's scale, not the distance)
const TURN_MS = 700;
const CONFIG = { displayModeBar: false, scrollZoom: false, doubleClick: false, responsive: true };

function loadPlotly(url) {
  window.__plotly ||= new Promise((ok, fail) => {
    if (window.Plotly) return ok();
    const script = document.createElement("script");
    script.src = url;
    script.onload = ok;
    script.onerror = fail;
    document.head.appendChild(script);
  });
  return window.__plotly;
}

const unit = (v) => v.map((x) => x / (Math.hypot(...v) || 1));
const xyz = (v, r = 1) => ({ x: v[0] * r, y: v[1] * r, z: v[2] * r });
const camera = (view) => ({
  eye: xyz(view.eye, DISTANCE),
  up: xyz(view.up),
  center: xyz([0, 0, 0]),
  projection: { type: "orthographic" },
});

const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

function slerp(a, b, s) {
  // along the sphere, so the camera keeps its distance; straight across: over the top
  if (dot(a, b) < -0.999) b = unit([b[0], b[1], b[2] + 0.1]);
  const angle = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  if (angle < 1e-4) return b;
  const p = Math.sin((1 - s) * angle) / Math.sin(angle), q = Math.sin(s * angle) / Math.sin(angle);
  return unit(a.map((x, i) => p * x + q * b[i]));
}

function look(state, view) {
  state.view = view;
  for (const gd of state.plots) Plotly.relayout(gd, { "scene.camera": camera(view) });
}

function turn(state, target) {
  const from = state.view;
  cancelAnimationFrame(state.frame);
  const start = performance.now();
  const step = (now) => {
    const s = Math.min(1, (now - start) / TURN_MS);
    const e = s < 0.5 ? 2 * s * s : 1 - (2 - 2 * s) ** 2 / 2; // ease in and out
    look(state, { eye: slerp(from.eye, target.eye, e), up: slerp(from.up, target.up, e) });
    if (s < 1) state.frame = requestAnimationFrame(step);
  };
  state.frame = requestAnimationFrame(step);
}

function traces(data, head) {
  const c = data.colours;
  const mesh = (m, more) => ({
    type: "mesh3d",
    ...m,
    hoverinfo: "skip",
    lighting: { ambient: 0.7 },
    ...more,
  });
  const painted = { intensity: head.paint, colorscale: data.colorscale, cmin: -data.scale, cmax: data.scale, showscale: false };
  return [
    mesh(data.brain, head.paint ? painted : { color: c.brain }),
    mesh(data.scalp, { color: c.scalp, opacity: 0.12 }),
    ...Object.entries(data.lines).map(([name, points]) => ({
      type: "scatter3d",
      name,
      mode: points.length === 1 ? "markers" : "lines", // a short channel: a dot on its optode
      x: points.map((p) => p[0]),
      y: points.map((p) => p[1]),
      z: points.map((p) => p[2]),
      hoverinfo: "skip",
    })),
    // the region chosen, outlined (last, so the channels keep their places): set by paint()
    { type: "scatter3d", mode: "lines", x: [], y: [], z: [], line: { color: c.active, width: 5 }, hoverinfo: "skip" },
  ];
}

function layout(data, view) {
  const axis = (i) => ({ visible: false, range: [data.centre[i] - data.half, data.centre[i] + data.half] });
  return {
    height: data.height,
    margin: { l: 0, r: 0, t: 0, b: 0 },
    paper_bgcolor: data.colours.background,
    showlegend: false,
    hovermode: false,
    scene: { xaxis: axis(0), yaxis: axis(1), zaxis: axis(2), aspectmode: "manual", aspectratio: xyz([ZOOM, ZOOM, ZOOM]), dragmode: false, camera: camera(view) },
  };
}

function paint(state) {
  // the chosen channel, or a chosen region's channels, blue (a region's outline is the green);
  // the others grey, thin, so the activation shows through
  const { data } = state, c = data.colours, chosen = new Set(data.chosen);
  const style = state.names.map((name) => (chosen.has(name) ? [c.point, 6, 6] : [c.channel, 2.5, 4]));
  const update = {
    "line.color": style.map((s) => s[0]),
    "marker.color": style.map((s) => s[0]),
    "line.width": style.map((s) => s[1]),
    "marker.size": style.map((s) => s[2]),
  };
  // the same path measured the other way lies under a chosen line: hidden, so none of it shows
  const path = (name) => data.lines[name].map(String).sort().join(" ");
  const under = new Set(data.chosen.map(path));
  update.visible = state.names.map((name) => chosen.has(name) || !under.has(path(name)));
  // the region's border: its segments joined into one line, broken (null) between them
  const border = (i) => data.outline.flatMap(([a, b]) => [a[i], b[i], null]);
  for (const gd of state.plots) {
    Plotly.restyle(gd, update, state.names.map((_, i) => i + 2));
    Plotly.restyle(gd, { x: [border(0)], y: [border(1)], z: [border(2)] }, [state.names.length + 2]);
  }
}

function build(state, data, root) {
  // the new heads drawn in a hidden row over the old ones, shown in their place once drawn (by
  // show()): the old ones stay until then, no blank while WebGL draws
  state.names = Object.keys(data.lines);
  root.style.position = "relative";
  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:12px;position:absolute;top:0;left:0;right:0;visibility:hidden";
  root.appendChild(row);
  const plots = data.heads.map((head) => {
    const cell = document.createElement("div");
    cell.style.cssText = "flex:1 1 0;min-width:0";
    if (head.name) {
      const caption = cell.appendChild(document.createElement("div"));
      caption.textContent = head.name;
      caption.style.cssText = `color:${data.colours.label};font-size:0.875rem`;
    }
    row.appendChild(cell);
    const gd = cell.appendChild(document.createElement("div"));
    gd.style.pointerEvents = "none"; // shown only: the mouse passes through
    return gd;
  });
  // plotted once every cell is in the row: a plot takes the width its cell has then
  const drawn = data.heads.map((head, i) =>
    Plotly.newPlot(plots[i], traces(data, head), layout(data, state.view), CONFIG)
  );
  return Promise.all(drawn).then(() => ({ row, plots }));
}

function show(state, root, built) {
  for (const gd of state.plots) Plotly.purge(gd);
  for (const old of [...root.children]) if (old !== built.row) old.remove();
  built.row.style.cssText = "display:flex;gap:12px";
  state.plots = built.plots;
}

export default function ({ data, parentElement }) {
  const state = (parentElement.__heads ||= { plots: [] });
  state.data = data;
  loadPlotly(data.plotly).then(async () => {
    // drawn again only when something changed, not on every rerun of the app
    const rebuilt = state.version !== data.version, turned = state.choice !== data.choice;
    state.choice = data.choice;
    if (rebuilt) {
      state.version = data.version;
      state.view ||= data.view;
      const built = await build(state, data, parentElement);
      if (state.version !== data.version) return built.plots.forEach((gd) => Plotly.purge(gd)); // overtaken
      const shown = state.plots;
      state.plots = built.plots; // painted and turned while still hidden, then shown
      turn(state, data.view);
      paint(state);
      state.plots = shown;
      show(state, parentElement, built);
    } else if (turned) {
      turn(state, data.view);
      paint(state);
    }
  });
}
