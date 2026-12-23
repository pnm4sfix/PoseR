// What the figures about the eight calves share.

/** The calves in the order of the data files, in the colours that PoseR gives to animals. */
export const CALVES = [
  { name: "Belt", colour: "#e69f00" },
  { name: "Ring", colour: "#56b4e9" },
  { name: "Spots", colour: "#009e73" },
  { name: "Star", colour: "#f0e442" },
  { name: "Rear", colour: "#0072b2" },
  { name: "Patches", colour: "#d55e00" },
  { name: "Stripes", colour: "#cc79a7" },
  { name: "Black", colour: "#9b72cf" },
];

/** Read a list of records from site/data. */
export async function readData(name) {
  const answer = await fetch(new URL(`data/${name}.json`, import.meta.url));
  if (!answer.ok) throw new Error(`${name}.json cannot be read (${answer.status}).`);
  return answer.json();
}

/** Make an element with its properties and what stands in it. */
export function make(tag, properties = {}, ...content) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...content);
  return element;
}

/**
 * Make a row of buttons of which one is always pressed.
 *
 * @param {string} label What the buttons choose, for screen readers.
 * @param {string[]} words One for every button. The first one starts pressed.
 * @param {(place: number) => void} choose Gets the place of the pressed button.
 */
export function makeChoice(label, words, choose) {
  const row = make("div", { className: "choice", role: "group", ariaLabel: label });
  words.forEach((word, place) => {
    const button = make("button", { ariaPressed: place === 0 }, word);
    button.addEventListener("click", () => {
      for (const other of row.children) other.ariaPressed = other === button;
      choose(place);
    });
    row.append(button);
  });
  return row;
}

/**
 * Show one tile of a picture that holds many tiles of one size.
 *
 * @param {HTMLElement} element
 * @param {{file: string, columns: number, rows: number}} sheet
 * @param {number} place Counted from 0, row by row.
 */
export function showTile(element, sheet, place) {
  const column = place % sheet.columns;
  const row = Math.floor(place / sheet.columns);
  const file = new URL(`data/${sheet.file}`, import.meta.url);
  element.style.backgroundImage = `url("${file}")`;
  element.style.backgroundSize = `${sheet.columns * 100}% ${sheet.rows * 100}%`;
  element.style.backgroundPosition = [
    `${(column / (sheet.columns - 1)) * 100}%`,
    `${(row / (sheet.rows - 1)) * 100}%`,
  ].join(" ");
}

/**
 * Show a calf twice: with what is around it, and above that only what its outline holds.
 *
 * @param {object} sheet As for showTile.
 * @param {number} place
 * @param {number[][]} outline Points in percent of the tile.
 */
export function makeCutOut(sheet, place, outline) {
  const surroundings = make("div", { className: "surroundings" });
  const body = make("div");
  const corners = outline.map(([x, y]) => `${x}% ${y}%`);
  body.style.clipPath = `polygon(${corners.join(",")})`;
  for (const layer of [surroundings, body]) showTile(layer, sheet, place);
  return make("div", { className: "cut-out" }, surroundings, body);
}
