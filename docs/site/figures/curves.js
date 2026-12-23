// Draws a table as lines. The first column holds the steps from left to right, every
// other column is a line. The numbers beside the names belong to the chosen step.

import { readNumber, readTable } from "../tables.js";

const HEIGHT = 340; // of the picture, in pixels
const NAME_HEIGHT = 24; // of a name at the end of a line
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
  const scale = document.createElement("div");
  scale.className = "steps";
  scale.setAttribute("role", "radiogroup");
  scale.setAttribute("aria-label", head[0]);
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
    input.setAttribute("aria-label", `${steps[i]}. ${words.join(", ")}`);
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

  const picture = document.createElement("div");
  picture.className = "curves";
  const [height, width] = ["Correct names, of 100", head[0]].map(writeAxis);
  picture.append(height, plot, scale, width);
  box.append(picture);
}

const placeNumber = (number) => HEIGHT * (1 - number / FULL);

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
  const plot = document.createElement("div");
  plot.className = "plot";
  plot.style.height = `${HEIGHT}px`;
  plot.append(...LEVELS.map(drawLevel), drawLines(lines, stepCount));
  for (const line of lines) plot.append(...drawPoints(line), writeName(line));
  return plot;
}

function drawLevel(level) {
  const line = document.createElement("div");
  line.className = "level";
  line.style.top = `${placeNumber(level)}px`;
  line.textContent = level;
  return line;
}

/** Draw all lines, each with a thin one that leads to its name. */
function drawLines(lines, stepCount) {
  const picture = makeShape("svg", {
    viewBox: `0 0 100 ${HEIGHT}`,
    preserveAspectRatio: "none",
    "aria-hidden": "true",
  });
  for (const { numbers, colour, last, end, nameAt } of lines) {
    const place = (i) => (i / (stepCount - 1)) * 100;
    const corners = numbers.flatMap((number, i) =>
      number === null ? [] : [`${place(i)},${placeNumber(number)}`],
    );
    picture.append(
      makeShape("polyline", {
        points: `${place(last)},${end} 100,${end} 107,${nameAt}`,
      }),
      makeShape("polyline", { points: corners.join(" "), stroke: colour }),
    );
  }
  return picture;
}

function makeShape(kind, attributes) {
  const shape = document.createElementNS("http://www.w3.org/2000/svg", kind);
  for (const [name, value] of Object.entries(attributes))
    shape.setAttribute(name, value);
  return shape;
}

/** Make the points of a line. Where a number is missing, there is no point. */
function drawPoints(line) {
  line.points = line.numbers.map((number, i) => {
    if (number === null) return null;
    const point = document.createElement("div");
    point.className = "point";
    point.style.left = `${(i / (line.numbers.length - 1)) * 100}%`;
    point.style.top = `${placeNumber(number)}px`;
    point.style.background = line.colour;
    return point;
  });
  return line.points.filter(Boolean);
}

function writeName(line) {
  const name = document.createElement("div");
  name.className = "line-name";
  name.style.top = `${line.nameAt}px`;
  name.style.setProperty("--colour", line.colour);
  line.value = document.createElement("b");
  name.append(line.value, line.name);
  return name;
}

/** Add a step to the scale below the picture. It can be chosen there with the keys. */
function addStep(scale, step, share) {
  const label = document.createElement("label");
  const input = document.createElement("input");
  input.type = "radio";
  input.name = "curves-step";
  label.style.left = `${share * 100}%`;
  label.append(input, step);
  scale.append(label);
  return input;
}

function writeAxis(text) {
  const name = document.createElement("p");
  name.className = "axis";
  name.textContent = text;
  return name;
}
