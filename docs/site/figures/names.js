// The chance of every name for eight calves that are in the video at one moment.

import { CALVES, makeCutOut, readData } from "../calves.js";
import { make, makeChoice } from "../elements.js";

const SHEET = { file: "names.webp", columns: 4, rows: 2 };

export const title = "How likely is every name for these eight calves?";

/** Draw the table, and mark the names that are chosen one by one or all together. */
export async function draw(box) {
  const calves = await readData("names");
  const rows = calves.map((calf, place) => ({
    ...calf,
    cells: calf.chances.map((chance, name) => makeCell(chance, name)),
    head: makeRowHead(calf, place),
  }));
  const counts = CALVES.map(() => make("td"));
  const line = make("p", { className: "says", ariaLive: "polite" });
  const show = (isTogether) => {
    const names = rows.map(({ name, chances }) =>
      isTogether ? name : chances.indexOf(Math.max(...chances)),
    );
    rows.forEach(({ cells }, row) => markCell(cells, names[row]));
    showCounts(counts, names);
    line.textContent = describe(rows, names);
  };
  const question = "Choose the names";
  const choice = makeChoice(question, ["one by one", "all together"], show);
  const controls = make(
    "div",
    { className: "group" },
    make("span", {}, question),
    choice,
  );
  box.append(controls, makeTable(rows, counts), line);
  show(false);
}

function makeRowHead({ outline }, place) {
  const picture = make("div", { className: "picture", role: "img", ariaLabel: "Calf" });
  picture.append(makeCutOut(SHEET, place, outline));
  return make("th", { scope: "row" }, make("div", {}, picture, String(place + 1)));
}

function makeCell(chance, name) {
  const cell = make("td", {}, chance.toFixed(2));
  cell.style.setProperty("--colour", CALVES[name].colour);
  cell.style.setProperty("--chance", chance);
  return cell;
}

function makeTable(rows, counts) {
  const names = CALVES.map(({ name }) =>
    make("th", { scope: "col" }, make("span", {}, name)),
  );
  return make(
    "table",
    {},
    make("thead", {}, make("tr", {}, make("th", { scope: "col" }, "Calf"), ...names)),
    make("tbody", {}, ...rows.map(({ head, cells }) => make("tr", {}, head, ...cells))),
    make(
      "tfoot",
      {},
      make("tr", {}, make("th", { scope: "row" }, "Chosen"), ...counts),
    ),
  );
}

function markCell(cells, chosen) {
  cells.forEach((cell, name) => {
    cell.classList.toggle("chosen", name === chosen);
    cell.ariaLabel = name === chosen ? `${cell.textContent}, chosen` : null;
  });
}

/** Write how many calves got every name. */
function showCounts(counts, names) {
  counts.forEach((cell, name) => {
    const count = names.filter((other) => other === name).length;
    cell.textContent = `${count}×`;
    cell.classList.toggle("impossible", count !== 1);
  });
}

function describe(rows, names) {
  const correct = rows.filter(({ calf }, row) => calf === names[row]).length;
  const sentences = [`${correct} of ${rows.length} names are correct.`];
  CALVES.forEach(({ name }, place) => {
    const count = names.filter((other) => other === place).length;
    if (count === 0) sentences.push(`${name} is missing.`);
    if (count > 1) sentences.push(`${name} is there ${count} times.`);
  });
  rows.forEach(({ chances }, row) => {
    const chance = chances[names[row]];
    if (chance === Math.max(...chances)) return;
    const { name } = CALVES[names[row]];
    sentences.push(`Calf ${row + 1} is ${name}, with only ${chance.toFixed(2)}.`);
  });
  return sentences.join(" ");
}
