// Lets a reader see a picture large, and connects the numbers in it with their table.

import { make } from "./elements.js";
import { connectNumbers } from "./picture-numbers.js";

/** If the window makes a picture less than so many times wider than the page does, it is
 * shown in its full size instead, and can be moved. */
const WORTH_IT = 1.4;

/**
 * Attach both to the pictures of a page, but not to the logo and the films.
 *
 * @param {HTMLElement} article
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export function attachPictures(article, signal) {
  const dialog = makeDialog(signal);
  article.append(dialog);
  for (const image of article.querySelectorAll("img")) {
    if (/logo\.png$|\.gif$/.test(image.src) || image.closest("a, dialog")) continue;
    const frame = framePicture(image);
    connectNumbers(image, frame, signal).catch(console.error);
  }
  article.addEventListener(
    "click",
    (event) => {
      const image = event.target.closest(".enlarge")?.querySelector("img");
      if (image) enlarge(image, event, dialog);
    },
    { signal },
  );
}

/** Put a picture into a button, and both into a box that has room for its numbers. */
function framePicture(image) {
  const button = make("button", { className: "enlarge", ariaHasPopup: "dialog" });
  const frame = make("span", { className: "framed" }, button);
  image.replaceWith(frame);
  button.append(image);
  return frame;
}

/** Make the window for one large picture. Escape and a click close it. */
function makeDialog(signal) {
  const properties = { className: "large", ariaLabel: "Large picture", tabIndex: -1 };
  const dialog = make("dialog", properties, make("button", {}, "Close"), new Image());
  dialog.addEventListener("click", () => dialog.close(), { signal });
  return dialog;
}

/** Show a picture as large as the window allows, or in full size to move it. */
async function enlarge(image, click, dialog) {
  const large = dialog.querySelector("img");
  large.src = image.src;
  large.alt = image.alt;
  const shown = image.getBoundingClientRect();
  const fitting = Math.min(innerWidth / shown.width, innerHeight / shown.height);
  dialog.classList.toggle("full", fitting < WORTH_IT);
  dialog.showModal();
  dialog.focus(); // and not its button, so that the arrow keys move the picture
  await large.decode(); // only then does it have a size
  // The place that was clicked comes to the middle. A key has no place.
  const isKey = click.detail === 0;
  const right = isKey ? 0 : (click.clientX - shown.left) / shown.width;
  const down = isKey ? 0 : (click.clientY - shown.top) / shown.height;
  dialog.scrollTo(
    large.offsetLeft + right * large.offsetWidth - innerWidth / 2,
    large.offsetTop + down * large.offsetHeight - innerHeight / 2,
  );
}
