// Draws a table as lines. The first column holds the steps from left to right, every
// other column is a line. The numbers beside the names belong to the chosen step.

import { make, makeSvg } from "../elements.js";
import { foldTable, readNumber, readTable } from "../tables.js";

const NAME_HEIGHT = 10; // of a name at the end of a line, in percent of the picture
const FULL = 100; // the highest possible number
const LEVELS = [0, 25, 50, 75, 100];
const COLOURS = ["#d55e00", "#e69f00", "#cc79a7", "#0072b2", "#56b4e9"];

/** Draw the table that follows. The first chosen step is the last one with all numbers. */
export async function draw(box) {
  const { head, rows } = readTable(box);
  const steps = rows.map(([step]) => step);
  const lines = head.slice(1).map((name, i) => ({
    name,
    colour: COLOURS[i],
    numbers: rows.map((row) => readNumber(row[i + 1])),
  }));
  placeNames(lines);

  const plot = drawPlot(lines, steps.length);
  const properties = { className: "steps", role: "radiogroup", ariaLabel: head[0] };
  const scale = make("div", properties);
  const inputs = steps.map((step, i) => addStep(scale, step, i / (steps.length - 1)));

  const choose = (chosen) => {
    inputs[chosen].checked = true;
    for (const line of lines) {
      line.points.forEach((point, i) =>
        point?.classList.toggle("chosen", i === chosen),
      );
      line.value.textContent = line.numbers[chosen] ?? "";
    }
  };
  inputs.forEach((input, i) => {
    const seen = lines.filter(({ numbers }) => numbers[i] !== null);
    const words = seen.map(({ name, numbers }) => `${name} ${numbers[i]}`);
    input.ariaLabel = `${steps[i]}. ${words.join(", ")}`;
    input.addEventListener("change", () => choose(i));
  });
  const chooseNearest = (event) => {
    const { left, width } = plot.getBoundingClientRect();
    const nearest = Math.round(((event.clientX - left) / width) * (steps.length - 1));
    choose(Math.min(Math.max(nearest, 0), steps.length - 1));
  };
  plot.addEventListener("pointermove", chooseNearest);
  plot.addEventListener("pointerdown", chooseNearest);
  const complete = rows.findLastIndex((row) => row.every(Boolean));
  choose(Math.max(complete, 0));

  const [height, width] = ["Correct names, of 100", head[0]].map((words) =>
    make("p", { className: "axis" }, words),
  );
  box.append(make("div", { className: "curves" }, height, plot, scale, width));
  foldTable(box);
}

/** How far below the upper edge a number stands, in percent of the picture. */
const placeNumber = (number) => 100 * (1 - number / FULL);

/** Give every line the place of its name: beside its end, but never on another name. */
function placeNames(lines) {
  for (const line of lines) {
    line.last = line.numbers.findLastIndex((number) => number !== null);
    line.end = placeNumber(line.numbers[line.last]);
  }
  let free = 0;
  for (const line of lines.toSorted((a, b) => a.end - b.end)) {
    line.nameAt = Math.max(line.end, free);
    free = line.nameAt + NAME_HEIGHT;
  }
}

function drawPlot(lines, stepCount) {
  const levels = LEVELS.map(drawLevel);
  const plot = make(
    "div",
    { className: "plot" },
    ...levels,
    drawLines(lines, stepCount),
  );
  for (const line of lines) plot.append(...drawPoints(line), writeName(line));
  return plot;
}

function drawLevel(level) {
  const line = make("div", { className: "level" }, level);
  line.style.top = `${placeNumber(level)}%`;
  return line;
}

/** Draw all lines, each with a thin one that leads to its name. */
function drawLines(lines, stepCount) {
  const picture = makeSvg("svg", {
    viewBox: "0 0 100 100",
    preserveAspectRatio: "none",
    "aria-hidden": "true",
  });
  for (const { numbers, colour, last, end, nameAt } of lines) {
    const place = (i) => (i / (stepCount - 1)) * 100;
    const corners = numbers.flatMap((number, i) =>
      number === null ? [] : [`${place(i)},${placeNumber(number)}`],
    );
    picture.append(
      makeSvg("polyline", {
        points: `${place(last)},${end} 100,${end} 107,${nameAt}`,
      }),
      makeSvg("polyline", { points: corners.join(" "), stroke: colour }),
    );
  }
  return picture;
}

/** Make the points of a line. Where a number is missing, there is no point. */
function drawPoints(line) {
  line.points = line.numbers.map((number, i) => {
    if (number === null) return null;
    const point = make("div", { className: "point" });
    point.style.left = `${(i / (line.numbers.length - 1)) * 100}%`;
    point.style.top = `${placeNumber(number)}%`;
    point.style.background = line.colour;
    return point;
  });
  return line.points.filter(Boolean);
}

function writeName(line) {
  line.value = make("b");
  const name = make("div", { className: "line-name" }, line.name, line.value);
  name.style.top = `${line.nameAt}%`;
  name.style.setProperty("--colour", line.colour);
  return name;
}

/** Add a step to the scale below the picture. It can be chosen there with the keys. */
function addStep(scale, step, share) {
  const input = make("input", { type: "radio", name: "curves-step" });
  const label = make("label", {}, input, step);
  label.style.left = `${share * 100}%`;
  scale.append(label);
  return input;
}
