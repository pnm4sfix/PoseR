// The band over the full width of the window, with which the start page begins.

/** The body points of the fish in assets/logo.png: x, y and size, in pixels of the logo. */
const FISH = [
  [120, 52, 2],
  [94, 55, 4],
  [152, 57, 4],
  [186, 76, 3],
  [63, 82, 2],
  [106, 84, 2],
  [268, 93, 3],
  [220, 99, 3],
  [150, 15, 2],
  [69, 103, 4],
  [122, 106, 4],
  [174, 115, 2],
  [87, 127, 4],
  [246, 129, 2],
  [146, 138, 3],
  [114, 150, 2],
  [167, 171, 4],
  [22, 170, 2],
  [104, 182, 4],
  [143, 191, 7],
  [190, 202, 2],
  [228, 207, 3],
];
const REACH = 66; // points that are closer than this are connected
const DETAIL = 5; // pixels of the drawing for each pixel of the logo

/**
 * Move everything before the first heading into a band above the menu and the page.
 *
 * @param {HTMLElement} article The start page.
 * @param {AbortSignal} signal Fires when the reader leaves the page: the band goes too.
 */
export function placeStart(article, signal) {
  const words = document.createElement("div");
  words.className = "words";
  const film = document.createElement("div");
  film.className = "film";
  while (article.firstElementChild.localName !== "h2") {
    const next = article.firstElementChild;
    const isFilm = next.localName === "figure" || film.hasChildNodes();
    (isFilm ? film : words).append(next);
  }

  const band = document.createElement("section");
  band.id = "start";
  band.setAttribute("aria-labelledby", words.querySelector("h1").id);
  band.append(drawFish(), words, film);
  document.querySelector("body > header").after(band);
  signal.addEventListener("abort", () => band.remove());
}

/** Draw the fish of the logo as a net of points. It only decorates the band. */
function drawFish() {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.width = 290 * DETAIL;
  canvas.height = 230 * DETAIL;
  const pen = canvas.getContext("2d");
  pen.scale(DETAIL, DETAIL);
  pen.strokeStyle = pen.fillStyle = "#cc79a7";
  pen.lineWidth = 0.5;
  for (const [place, [x, y, size]] of FISH.entries()) {
    for (const [otherX, otherY] of FISH.slice(place + 1)) {
      if (Math.hypot(otherX - x, otherY - y) > REACH) continue;
      pen.beginPath();
      pen.moveTo(x, y);
      pen.lineTo(otherX, otherY);
      pen.stroke();
    }
    pen.beginPath();
    pen.arc(x, y, size, 0, 2 * Math.PI);
    pen.fill();
  }
  return canvas;
}
