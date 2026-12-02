// The sidebar's steps (sidebar.steps: a dropdown each, in a container keyed "steprow-..."): drag a
// step on amp or od by its header to move it among those (data.movable; amp follows od exactly),
// conc's steps stay where they are, last. While dragging, the other steps slide aside to open the place it
// will land, decided by the pointer against each step's middle; the step itself waits there, faint.
// On the drop the new order goes to Python (setTriggerValue "order"), which keeps it or refuses
// it (conc's steps come last) and draws the steps again; the steps hold their places until they
// are drawn in the new order, so nothing jumps back. The listeners sit once on the sidebar, so
// they hold while Streamlit redraws the steps; a drag starts only from a header, so the sliders
// inside stay usable.
const SLIDE = "transform 150ms ease";

export default function ({ data, setTriggerValue }) {
  const sidebar = document.querySelector("[data-testid=stSidebar]");
  if (!sidebar) return;
  const state = (sidebar.__steps ||= {});
  state.data = data;
  state.send = setTriggerValue;
  if (state.ready) return;
  state.ready = true;

  const rows = () => [...sidebar.querySelectorAll("[class*='st-key-steprow-']")];
  const movable = (row) => state.data.movable.includes(keyOf(row));
  const rowOf = (el) => el?.closest?.("[class*='st-key-steprow-']");
  const keyOf = (row) =>
    [...row.classList].find((c) => c.startsWith("st-key-steprow-")).slice("st-key-".length);
  const nameOf = (row) => state.data.rows[keyOf(row)];
  function settle(animate) {
    state.dropped = null;
    clearTimeout(state.wait);
    for (const row of rows()) {
      row.style.transition = animate ? SLIDE : "none";
      row.style.transform = "";
      row.style.opacity = "";
    }
  }
  let drag = null; // {row, list, rest, boxes, gap, at}: the step dragged, the steps it moves
  // among (rest: conc's, staying last) and their places

  sidebar.addEventListener("mousedown", (e) => {
    const head = e.target.closest?.("summary");
    if (head && rowOf(head)) head.draggable = movable(rowOf(head));
  });
  sidebar.addEventListener("dragstart", (e) => {
    const row = rowOf(e.target);
    if (!row || !e.target.closest("summary") || !movable(row)) return;
    const all = rows();
    const list = all.filter(movable); // amp's and od's steps: first, before conc's
    const boxes = list.map((r) => r.getBoundingClientRect());
    const gap = boxes.length > 1 ? boxes[1].top - boxes[0].bottom : 0;
    const rest = all.filter((r) => !movable(r)).map(nameOf);
    drag = { row, list, rest, boxes, gap, at: list.indexOf(row) };
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("text/plain", nameOf(row)); // Firefox and Safari drag only with data
    for (const r of list) r.style.transition = SLIDE;
    requestAnimationFrame(() => (row.style.opacity = "0.35")); // the drag image keeps its look
  });
  sidebar.addEventListener("dragover", (e) => {
    if (!drag) return;
    const { list, boxes, gap, row } = drag;
    const first = boxes[0].top, last = boxes[boxes.length - 1].bottom;
    if (e.clientY < first - 40 || e.clientY > last + 40) return; // well outside the steps
    e.preventDefault();
    e.dataTransfer.dropEffect = "move"; // a move, as dragstart allows: else no drop
    // the place: after every other step whose middle lies above the pointer
    const others = list.filter((r) => r !== row);
    const at = others.filter((r) => {
      const box = boxes[list.indexOf(r)];
      return box.top + box.height / 2 < e.clientY;
    }).length;
    drag.at = at;
    const order = [...others];
    order.splice(at, 0, row);
    let top = first;
    for (const r of order) {
      const box = boxes[list.indexOf(r)];
      r.style.transform = `translateY(${top - box.top}px)`;
      top += box.height + gap;
    }
  });
  sidebar.addEventListener("drop", (e) => {
    if (!drag) return;
    e.preventDefault();
    const { list, rest, row, at } = drag;
    const order = list.filter((r) => r !== row).map(nameOf);
    order.splice(at, 0, nameOf(row));
    order.push(...rest);
    const before = [...list.map(nameOf), ...rest];
    drag = null;
    if (order.join("|") === before.join("|")) return settle(true);
    // held where they slid until the page draws them in their new order; refused (drawn as
    // before), they slide back
    state.dropped = order.join("|");
    state.wait = setTimeout(() => settle(true), 3000);
    row.style.opacity = "";
    state.send("order", order);
  });
  new MutationObserver(() => {
    if (state.dropped && rows().map(nameOf).join("|") === state.dropped) settle(false);
  }).observe(sidebar, { childList: true, subtree: true });
  sidebar.addEventListener("dragend", () => {
    if (drag) {
      drag = null;
      settle(true); // let go outside the steps: back to their places
    }
  });
}
