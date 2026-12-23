// Draws a table of right and wrong answers as squares: a row for each true behaviour, a
// column for each answer. The table is written so that its cells make a sentence:
// "Clips of" + "right" + "called forward".

import { readTable } from "../tables.js";

let drawn = 0; // tells the squares of several figures on one page apart

/** Draw the table that follows. The first chosen square is the most frequent mistake. */
export async function draw(box) {
  const { head, rows } = readTable(box);
  const squares = readSquares(head, rows);
  const [unit] = head[0].split(" ");
  const grid = document.createElement("div");
  const seen = document.createElement("p");
  grid.className = "matrix";
  grid.setAttribute("role", "radiogroup");
  grid.setAttribute("aria-label", head.join(", "));
  grid.style.setProperty("--columns", rows.length);
  seen.className = "seen";
  drawn += 1;

  let inPercent = false;
  let chosen = squares
    .filter((square) => !square.isCorrect)
    .reduce((most, square) => (square.count > most.count ? square : most));

  for (const square of squares) drawSquare(square, `matrix-${drawn}`);
  const show = () => {
    for (const square of squares) {
      square.words.textContent = inPercent ? writePercent(square) : square.count;
      square.input.checked = square === chosen;
      square.input.setAttribute("aria-label", describe(square, unit, inPercent));
    }
    seen.textContent = describe(chosen, unit, inPercent);
  };
  for (const square of squares) {
    const choose = () => {
      chosen = square;
      show();
    };
    square.input.addEventListener("change", choose);
    square.label.addEventListener("pointerenter", choose);
  }

  grid.append(...writeNames("answer", ["", ...head.slice(1)]));
  rows.forEach(([name], i) => {
    const labels = squares
      .filter((square) => square.row === i)
      .map(({ label }) => label);
    grid.append(...writeNames("truth", [name]), ...labels);
  });
  const switches = writeSwitch([unit, "Percent"], (word) => {
    inPercent = word === "Percent";
    show();
  });
  show();
  box.append(switches, grid, seen);
}

/** Make one record of every number in the table. */
function readSquares(head, rows) {
  return rows.flatMap(([name, ...cells], row) => {
    const counts = cells.map(Number);
    const total = counts.reduce((sum, count) => sum + count, 0);
    return counts.map((count, column) => ({
      row,
      name,
      answer: head[column + 1],
      count,
      total,
      isCorrect: row === column,
    }));
  });
}

/** Give a square its element. The more of its row it holds, the darker it is. */
function drawSquare(square, group) {
  const share = square.total ? square.count / square.total : 0;
  square.label = document.createElement("label");
  square.input = document.createElement("input");
  square.words = document.createElement("span");
  square.input.type = "radio";
  square.input.name = group;
  square.label.style.setProperty("--share", `${share * 100}%`);
  square.label.append(square.input, square.words);
}

function writePercent({ count, total }) {
  return total ? `${Math.round((count / total) * 100)}%` : "";
}

/** Say what a square means, such as "13 clips of right were called forward." */
function describe(square, unit, inPercent) {
  const { name, answer, count, total, isCorrect } = square;
  const things = unit.toLowerCase();
  if (!total) return `There are no ${things} of ${name}.`;
  let subject = `${count} ${things} of ${name} were`;
  if (count === 1) subject = `1 ${things.replace(/s$/, "")} of ${name} was`;
  if (inPercent) subject = `${writePercent(square)} of the ${things} of ${name} were`;
  return `${subject} ${answer}.${isCorrect ? " This is correct." : ""}`;
}

function writeNames(kind, names) {
  return names.map((name) => {
    const words = document.createElement("span");
    words.className = kind;
    words.textContent = name;
    return words;
  });
}

/** Write one button for each word. Exactly one of them is pressed. */
function writeSwitch(words, choose) {
  const row = document.createElement("div");
  row.className = "switch";
  for (const word of words) {
    const button = document.createElement("button");
    button.textContent = word;
    button.setAttribute("aria-pressed", word === words[0]);
    button.addEventListener("click", () => {
      for (const other of row.children) {
        other.setAttribute("aria-pressed", other === button);
      }
      choose(word);
    });
    row.append(button);
  }
  return row;
}
