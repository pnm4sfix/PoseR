// The tables of a page hold its numbers. A figure reads them from there, so that no
// number is written twice.

import { make } from "./elements.js";

/**
 * Read the table that follows a figure.
 *
 * @param {HTMLElement} box The place of the figure.
 * @returns {{head: string[], rows: string[][]}} The words of all cells.
 */
export function readTable(box) {
  const table = box.nextElementSibling.querySelector("table");
  const [head, ...rows] = [...table.rows].map((row) =>
    [...row.cells].map((cell) => cell.textContent.trim()),
  );
  return { head, rows };
}

/** Read a cell. An empty one holds a number that was not measured, and gives null. */
export function readNumber(cell) {
  return cell === "" ? null : Number(cell);
}

/** Put the table that a figure shows into the figure, closed until a reader wants it. */
export function foldTable(box) {
  const title = make("summary", {}, "The numbers as a table");
  box.append(make("details", {}, title, box.nextElementSibling));
}
