// Draws a table as bars. The first column names the rows, the second one is the length of
// the bar, and every other column is a mark on it, for example what chance would reach.

import { readNumber, readTable } from "../tables.js";

/** Draw one bar for every row of the table that follows. */
export async function draw(box) {
  const { head, rows } = readTable(box);
  const [, measure, ...marks] = head;
  const numbers = rows.map((row) => row.slice(1).map(readNumber));
  const full = Math.max(...numbers.flat()) > 1 ? 100 : 1;

  const picture = document.createElement("div");
  picture.className = "bars";
  picture.setAttribute("role", "img");
  picture.setAttribute(
    "aria-label",
    `${measure}. ${rows.map(([name, number]) => `${name}: ${number}`).join(". ")}`,
  );
  picture.append(writeKey(measure, marks));
  rows.forEach(([name, number], i) => {
    const [value, ...others] = numbers[i];
    const track = document.createElement("div");
    track.className = "track";
    track.append(drawPart("bar", value / full));
    others.forEach((other, k) => track.append(drawPart(`mark-${k + 1}`, other / full)));
    picture.append(writeWords("name", name), track, writeWords("value", number));
  });
  box.append(picture);
}

/** Say what the bar and the marks are, with the words of the header. */
function writeKey(measure, marks) {
  const key = document.createElement("div");
  key.className = "key";
  key.append(writeWords("bar", measure));
  marks.forEach((mark, k) => key.append(writeWords(`mark-${k + 1}`, mark)));
  return key;
}

function drawPart(kind, share) {
  const part = document.createElement("div");
  part.className = kind;
  part.style.setProperty("--share", `${share * 100}%`);
  return part;
}

function writeWords(kind, text) {
  const words = document.createElement("span");
  words.className = kind;
  words.textContent = text;
  return words;
}
