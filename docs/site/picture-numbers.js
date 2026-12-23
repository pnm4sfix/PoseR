// Connects the pink numbers in a picture of a panel with the rows of the table below it.
// Where the numbers are is stored nowhere: they are found by their colour.

/** The pink of the circles, and how far a pixel may be from it. */
const PINK = [217, 139, 230];
const TOLERANCE = 16;

/** One of so many pixels is looked at, to the right and down. */
const STRIDE = 4;

/** A circle is wider than this, in pixels of the picture. */
const SMALLEST_CIRCLE = 24;

/**
 * Connect a picture with the table after it. Does nothing if there is no table with
 * numbers, or if the picture has not one circle for every row.
 *
 * @param {HTMLImageElement} image
 * @param {HTMLElement} frame Lies around the picture and has its size.
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export async function connectNumbers(image, frame, signal) {
  const rows = findRows(frame);
  if (!rows.length) return;
  rows[0].closest("table").classList.add("numbered");
  await image.decode(); // waits until the picture, which loads late, is there
  const circles = sortCircles(findCircles(image));
  if (signal.aborted || circles.length !== rows.length) return;
  const words = document.createElement("div");
  words.className = "words";
  words.ariaHidden = "true"; // every button has the same words as its name
  const buttons = circles.map((circle, index) =>
    makeButton(circle, rows[index], image),
  );
  frame.append(...buttons, words);
  markTogether(buttons, rows, words, signal);
}

/** @returns {HTMLElement[]} The rows, if their first cells say 1, 2, 3 and so on. */
function findRows(frame) {
  const next = frame.closest("figure")?.nextElementSibling;
  const rows = [...(next?.querySelectorAll("tbody tr") ?? [])];
  const isCounted = rows.every((row, index) => {
    return row.cells[0].textContent.trim() === String(index + 1);
  });
  return isCounted ? rows : [];
}

/**
 * Find the circles. The frames around the buttons of the panel have the same pink, but
 * their lines are thin. Only inside a circle, everything around a pixel is pink, too.
 *
 * @returns {{x: number, y: number, size: number}[]} Middles and widths, in pixels.
 */
function findCircles(image) {
  const { width, height, isPink } = readPink(image);
  const around = [-1, 0, 1];
  const isInside = (x, y) =>
    isPink(x, y) &&
    around.every((down) => around.every((right) => isPink(x + right, y + down)));
  const circles = [];
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      if (!isInside(x, y)) continue;
      const circle = circles.find((known) => isBeside(known, x, y));
      if (circle) grow(circle, x, y);
      else circles.push({ left: x, right: x, top: y, bottom: y });
    }
  }
  return circles.map(measure).filter((circle) => circle.size > SMALLEST_CIRCLE);
}

/** Look at one of so many pixels, and tell which ones are pink. */
function readPink(image) {
  const canvas = new OffscreenCanvas(image.naturalWidth, image.naturalHeight);
  const brush = canvas.getContext("2d", { willReadFrequently: true });
  brush.drawImage(image, 0, 0);
  const { data } = brush.getImageData(0, 0, canvas.width, canvas.height);
  const isPink = (x, y) => {
    const start = (y * canvas.width + x) * STRIDE * 4;
    return PINK.every(
      (value, index) => Math.abs(data[start + index] - value) < TOLERANCE,
    );
  };
  return {
    width: Math.floor(canvas.width / STRIDE),
    height: Math.floor(canvas.height / STRIDE),
    isPink,
  };
}

/** The dark number leaves gaps in a circle, so two steps away is still beside it. */
function isBeside({ left, right, top, bottom }, x, y) {
  return x >= left - 2 && x <= right + 2 && y >= top - 2 && y <= bottom + 2;
}

function grow(circle, x, y) {
  circle.left = Math.min(circle.left, x);
  circle.right = Math.max(circle.right, x);
  circle.top = Math.min(circle.top, y);
  circle.bottom = Math.max(circle.bottom, y);
}

function measure({ left, right, top, bottom }) {
  return {
    x: ((left + right) / 2) * STRIDE,
    y: ((top + bottom) / 2) * STRIDE,
    size: (Math.max(right - left, bottom - top) + 3) * STRIDE, // with the edge
  };
}

/** The numbers count from top to bottom, and at the same height from left to right. */
function sortCircles(circles) {
  return circles.sort((a, b) => {
    const areSideBySide = Math.abs(a.y - b.y) < (a.size + b.size) / 2;
    return areSideBySide ? a.x - b.x : a.y - b.y;
  });
}

/** Lay a button over a circle. Its name is the row of the table. */
function makeButton(circle, row, image) {
  const button = document.createElement("button");
  button.className = "number";
  button.ariaLabel = [...row.cells].map((cell) => cell.textContent.trim()).join(", ");
  button.style.left = `${(circle.x / image.naturalWidth) * 100}%`;
  button.style.top = `${(circle.y / image.naturalHeight) * 100}%`;
  button.style.width = `${(circle.size / image.naturalWidth) * 100}%`;
  return button;
}

/** Mark a number and its row together, whichever of them the reader points at. */
function markTogether(buttons, rows, words, signal) {
  let marked = -1;
  const mark = (index, showsWords = false) => {
    buttons[marked]?.classList.remove("marked");
    rows[marked]?.classList.remove("marked");
    marked = index;
    buttons[marked]?.classList.add("marked");
    rows[marked]?.classList.add("marked");
    words.hidden = !showsWords;
    if (showsWords) placeWords(words, buttons[index], rows[index]);
  };
  mark(-1);
  const connect = (element, index, showsWords) => {
    const listen = (event, act) => element.addEventListener(event, act, { signal });
    // A finger is not above a thing before it taps it, so only a mouse can point.
    listen(
      "pointerenter",
      (event) => event.pointerType === "mouse" && mark(index, showsWords),
    );
    listen("pointerleave", (event) => event.pointerType === "mouse" && mark(-1));
    listen("focus", () => mark(index, showsWords));
    listen("blur", () => mark(-1));
    listen("click", () => mark(index, showsWords));
  };
  buttons.forEach((button, index) => connect(button, index, true));
  rows.forEach((row, index) => connect(row, index, false));
  const isOutside = ({ target }) =>
    ![...buttons, ...rows].some((part) => part.contains(target));
  addEventListener("pointerdown", (event) => isOutside(event) && mark(-1), { signal });
  addEventListener("keydown", (event) => event.key === "Escape" && mark(-1), {
    signal,
  });
}

/** Write what the row says below its number, on the side where there is more room. */
function placeWords(words, button, row) {
  const [, name, ...rest] = [...row.cells].map((cell) => cell.textContent.trim());
  const title = document.createElement("strong");
  title.textContent = name;
  words.replaceChildren(title, ` ${rest.join(" ")}`);
  const isLeft = button.offsetLeft < words.offsetParent.clientWidth / 2;
  const edge = button.offsetLeft - button.offsetWidth / 2;
  words.style.left = isLeft ? `${edge}px` : "auto";
  words.style.right = isLeft
    ? "auto"
    : `${words.offsetParent.clientWidth - edge - button.offsetWidth}px`;
  words.style.top = `${button.offsetTop + button.offsetHeight / 2 + 8}px`;
}
