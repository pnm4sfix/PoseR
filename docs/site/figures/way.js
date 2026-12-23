// The way through PoseR as connected points, like the body points of an animal. All words
// and pictures come from the table and the list below the figure.

import { make, makeGroup, makeSvg, makeToggle } from "../elements.js";

/**
 * Show one step of the way at a time, and which steps a reader can leave out.
 *
 * @param {HTMLElement} box Stands before the table with a picture and a text for each step.
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export async function draw(box, signal) {
  const table = box.nextElementSibling;
  const list = findList(table);
  const steps = [...table.querySelectorAll("tr")].map(makeStep);
  const choices = [...list.children].map(readChoice);

  const line = makeSvg("path");
  const drawing = makeSvg("svg", { "aria-hidden": true }, line);
  const points = make(
    "div",
    { className: "points", role: "tablist", ariaLabel: "The steps" },
    drawing,
    ...steps.map(({ point }) => point),
  );
  const note = make("p", { role: "status" });
  const update = () => {
    const left = markLeftOut(steps, choices);
    line.setAttribute("d", connect(left, drawing.getBoundingClientRect()));
    const notes = choices
      .filter(({ isChosen }) => isChosen)
      .map((choice) => choice.note);
    const count = `${left.length} of ${steps.length} steps are left.`;
    const hint = "Press what you have, and see which steps you can leave out.";
    note.textContent = notes.length ? [count, ...notes].join(" ") : hint;
  };
  const toggles = choices.map((choice) =>
    makeToggle(choice.words, false, (isChosen) => {
      choice.isChosen = isChosen;
      update();
    }),
  );
  const panels = steps.map(({ panel }) => panel);
  box.append(
    points,
    make("div", { className: "panels" }, ...panels),
    makeGroup("I have", ...toggles),
    note,
  );
  listenToPoints(steps);
  choose(steps, 0);

  // The figure says all of this, so nothing stands twice.
  const caption = table.nextElementSibling;
  const lead = list.previousElementSibling;
  for (const part of [table, caption, lead, list]) part.hidden = true;
  const watcher = new ResizeObserver(update);
  watcher.observe(points);
  signal.addEventListener("abort", () => watcher.disconnect());
}

/** Find the list that says which steps can be left out. */
function findList(table) {
  let next = table;
  while (next.localName !== "ul") next = next.nextElementSibling;
  return next;
}

/** Read a sentence such as "With a trained decoder, leave out steps 3 to 5." */
function readChoice(item) {
  const [, words, first, last = first, note] = item.textContent
    .replace(/\s+/g, " ")
    .match(/^With (.+), leave out steps? (\d)(?: to (\d))?\. ?(.*)$/);
  return { words, first, last, note, isChosen: false };
}

/** Make the point and the panel of a step. The link to its guide gives the short name. */
function makeStep(row, place) {
  const [picture, text] = row.cells;
  const dot = make("span", { className: "dot" }, place + 1);
  const name = make("span", { className: "name" }, text.querySelector("a").textContent);
  const point = make("button", { id: `way-point-${place}`, role: "tab" }, dot, name);
  point.setAttribute("aria-controls", `way-panel-${place}`);

  const image = picture.querySelector("img").cloneNode();
  const words = [...text.childNodes].map((node) => node.cloneNode(true));
  const panel = make(
    "div",
    { className: "panel", id: `way-panel-${place}`, role: "tabpanel" },
    image,
    make("div", { className: "text" }, ...words),
  );
  panel.setAttribute("aria-labelledby", point.id);
  panel.querySelector("a").textContent = "Open the guide"; // the point has its name
  return { number: place + 1, point, dot, panel };
}

/** Let a click, the arrow keys, Home and End choose a step. */
function listenToPoints(steps) {
  const last = steps.length - 1;
  steps.forEach(({ point }, place) => {
    const before = Math.max(place - 1, 0);
    const next = Math.min(place + 1, last);
    const targets = {
      ArrowLeft: before,
      ArrowUp: before,
      ArrowRight: next,
      ArrowDown: next,
      Home: 0,
      End: last,
    };
    point.addEventListener("click", () => choose(steps, place));
    point.addEventListener("keydown", (event) => {
      if (!(event.key in targets)) return;
      event.preventDefault();
      choose(steps, targets[event.key]);
      steps[targets[event.key]].point.focus();
    });
  });
}

/** Show the panel of one step and hide the others. */
function choose(steps, chosen) {
  steps.forEach(({ point, panel }, place) => {
    point.ariaSelected = place === chosen;
    point.tabIndex = place === chosen ? 0 : -1;
    panel.hidden = place !== chosen;
  });
}

/** Mark the points that the choices leave out, and return the other steps. */
function markLeftOut(steps, choices) {
  const isLeftOut = ({ number }) =>
    choices.some(
      ({ first, last, isChosen }) => isChosen && number >= first && number <= last,
    );
  for (const step of steps) {
    step.point.classList.toggle("left-out", isLeftOut(step));
    step.point.ariaDescription = isLeftOut(step) ? "left out" : null;
  }
  return steps.filter((step) => !isLeftOut(step));
}

/** Write the line through the points. In a narrow window it goes on in a second row. */
function connect(steps, area) {
  const parts = [];
  let rowBefore;
  for (const { point, dot } of steps) {
    const place = dot.getBoundingClientRect();
    const x = place.x + place.width / 2 - area.x;
    const y = place.y + place.height / 2 - area.y;
    const row = point.offsetTop;
    if (parts.length && row !== rowBefore) parts.push(`H ${area.width} M 0 ${y}`);
    parts.push(`${parts.length ? "L" : "M"} ${x} ${y}`);
    rowBefore = row;
  }
  return parts.join(" ");
}
