// Films in a browser that cannot take a GIF apart, such as Safari. It shows the plain GIF,
// which never ends, so a button stops it.

import { make, makeToggle } from "./elements.js";

/**
 * Put a button below a GIF that changes it for a still picture and back. For people who
 * want less motion, it is pressed at the start.
 *
 * @param {HTMLImageElement} image
 */
export function addStopButton(image) {
  const film = image.src;
  const button = makeToggle("Stop the film", false, async (isStopped) => {
    await image.decode();
    image.src = isStopped ? takePicture(image) : film;
  });
  image.after(button);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) button.click();
}

/** Copy what a GIF shows now. */
function takePicture(image) {
  const canvas = make("canvas", {
    width: image.naturalWidth,
    height: image.naturalHeight,
  });
  canvas.getContext("2d").drawImage(image, 0, 0);
  return canvas.toDataURL();
}
