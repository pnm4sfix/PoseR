// Draws a table as bars. The first column names the rows, the second one is the length of
// the bar, and every other column is a mark on it, for example what chance would reach.

import { make } from "../elements.js";
import { foldTable, readNumber, readTable } from "../tables.js";

/** Draw one bar for every row of the table that follows. */
export async function draw(box) {
  const { head, rows } = readTable(box);
  const [, measure, ...marks] = head;
  const numbers = rows.map((row) => row.slice(1).map(readNumber));
  const full = Math.max(...numbers.flat()) > 1 ? 100 : 1;
  const words = rows.map(([name, number]) => `${name}: ${number}`);
  const picture = make(
    "div",
    { className: "bars", role: "img", ariaLabel: `${measure}. ${words.join(". ")}` },
    writeKey(measure, marks),
  );
  rows.forEach(([name, number], i) => {
    const [value, ...others] = numbers[i];
    const parts = others.map((other, k) => drawPart(`mark-${k + 1}`, other / full));
    picture.append(
      make("span", { className: "name" }, name),
      make("div", { className: "track" }, drawPart("bar", value / full), ...parts),
      make("span", { className: "value" }, number),
    );
  });
  box.append(picture);
  foldTable(box);
}

/** Say what the bar and the marks are, with the words of the header. */
function writeKey(measure, marks) {
  const names = marks.map((mark, k) =>
    make("span", { className: `mark-${k + 1}` }, mark),
  );
  const first = make("span", { className: "bar" }, measure);
  return make("div", { className: "key" }, first, ...names);
}

function drawPart(kind, share) {
  const part = make("div", { className: kind });
  part.style.setProperty("--share", `${share * 100}%`);
  return part;
}
