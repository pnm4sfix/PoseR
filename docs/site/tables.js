// Reads the numbers of a table on the page, so that a figure never needs a copy of them.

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
