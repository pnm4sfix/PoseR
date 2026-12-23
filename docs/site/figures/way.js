// The way through PoseR as connected points, like the body points of an animal. All words
// and pictures come from the table and the sentences below the figure.

const SVG = "http://www.w3.org/2000/svg";

/**
 * Show one step of the way at a time, and which steps a reader can leave out.
 *
 * @param {HTMLElement} box Stands before the table with a picture and a text for each step.
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export async function draw(box, signal) {
  const table = box.nextElementSibling;
  const steps = [...table.querySelectorAll("tr")].map(makeStep);
  const choices = findChoices(table).map(makeButton);

  const line = document.createElementNS(SVG, "path");
  const drawing = document.createElementNS(SVG, "svg");
  drawing.setAttribute("aria-hidden", "true");
  drawing.append(line);
  const points = makeBox("points", ...steps.map((step) => step.point));
  points.setAttribute("role", "tablist");
  points.setAttribute("aria-label", findTitle(box));
  points.prepend(drawing);
  const count = document.createElement("p");
  count.setAttribute("role", "status");
  box.append(
    points,
    makeBox("panels", ...steps.map((step) => step.panel)),
    makeBox("choices", ...choices.map((choice) => choice.button), count),
  );

  const update = () => {
    const left = markLeftOut(steps, choices);
    line.setAttribute("d", connect(left, drawing.getBoundingClientRect()));
    count.textContent = `${left.length} of ${steps.length} steps`;
  };
  for (const { button } of choices) {
    button.addEventListener("click", () => {
      button.setAttribute("aria-pressed", button.ariaPressed !== "true");
      update();
    });
  }
  listenToPoints(steps);
  choose(steps, 0);
  table.hidden = true;
  const watcher = new ResizeObserver(update);
  watcher.observe(points);
  signal.addEventListener("abort", () => watcher.disconnect());
}

function makeBox(name, ...content) {
  const element = document.createElement("div");
  element.className = name;
  element.append(...content);
  return element;
}

/** Return the words of the heading above the figure. */
function findTitle(box) {
  let before = box;
  while (before.localName !== "h2") before = before.previousElementSibling;
  return before.textContent;
}

/** Make the point and the panel of a step. The link to its guide gives the short name. */
function makeStep(row, place) {
  const [picture, text] = row.cells;
  const point = document.createElement("button");
  point.id = `way-point-${place}`;
  point.setAttribute("role", "tab");
  point.setAttribute("aria-controls", `way-panel-${place}`);
  point.style.setProperty("--place", place);
  const dot = document.createElement("span");
  dot.className = "dot";
  dot.textContent = place + 1;
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = text.querySelector("a").textContent;
  point.append(dot, " ", name);

  const words = [...text.childNodes].map((node) => node.cloneNode(true));
  const image = picture.querySelector("img").cloneNode();
  const panel = makeBox("panel", image, makeBox("text", ...words));
  panel.id = `way-panel-${place}`;
  panel.setAttribute("role", "tabpanel");
  panel.setAttribute("aria-labelledby", point.id);
  return { number: place + 1, point, dot, panel };
}

/** Let a click, the arrow keys, Home and End choose a step. */
function listenToPoints(steps) {
  for (const [place, { point }] of steps.entries()) {
    point.addEventListener("click", () => choose(steps, place));
    point.addEventListener("keydown", (event) => {
      const last = steps.length - 1;
      const targets = {
        ArrowLeft: Math.max(place - 1, 0),
        ArrowUp: Math.max(place - 1, 0),
        ArrowRight: Math.min(place + 1, last),
        ArrowDown: Math.min(place + 1, last),
        Home: 0,
        End: last,
      };
      if (!(event.key in targets)) return;
      event.preventDefault();
      choose(steps, targets[event.key]);
      steps[targets[event.key]].point.focus();
    });
  }
}

/** Show the panel of one step and hide the others. */
function choose(steps, chosen) {
  for (const [place, { point, panel }] of steps.entries()) {
    point.setAttribute("aria-selected", place === chosen);
    point.tabIndex = place === chosen ? 0 : -1;
    panel.hidden = place !== chosen;
  }
}

/**
 * Find the sentences below the table that say who can leave out a step.
 *
 * @returns {{words: string, first: number, last: number, isNeeded: boolean}[]} What a
 *   reader can have, and the steps that go with it: they are needed only with it, or
 *   only without it.
 */
function findChoices(table) {
  const choices = [];
  let next = table.nextElementSibling;
  for (; next && next.localName !== "h2"; next = next.nextElementSibling) {
    for (const item of next.querySelectorAll("li")) {
      const [, words, first, last = first] =
        item.textContent.match(/^(.+), leave out steps? (\d)(?: to (\d))?/) ?? [];
      if (words) choices.push({ words, first, last, isNeeded: false });
    }
    const [, step, group] = next.textContent.match(/Step (\d) is for ([^.]+)\./) ?? [];
    if (!step) continue;
    const words = group[0].toUpperCase() + group.slice(1);
    choices.push({ words, first: step, last: step, isNeeded: true });
  }
  return choices;
}

/** Make the button of a choice. At the start, no step is left out. */
function makeButton(choice) {
  const button = document.createElement("button");
  button.textContent = choice.words;
  button.setAttribute("aria-pressed", choice.isNeeded);
  return { ...choice, button };
}

/** Mark the points that the choices leave out, and return the other steps. */
function markLeftOut(steps, choices) {
  const isLeftOut = ({ number }) =>
    choices.some(({ first, last, isNeeded, button }) => {
      const isPressed = button.ariaPressed === "true";
      return number >= first && number <= last && isPressed !== isNeeded;
    });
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
