// The band over the full width of the window, with which the start page begins.

/**
 * Move everything before the first heading into a band above the menu and the page.
 *
 * @param {HTMLElement} article The start page.
 * @param {AbortSignal} signal Fires when the reader leaves the page: the band goes too.
 */
export function placeStart(article, signal) {
  const text = document.createElement("div");
  text.className = "text";
  const tour = document.createElement("div");
  tour.className = "tour";
  while (article.firstElementChild.localName !== "h2") {
    const next = article.firstElementChild;
    const isTour = next.localName === "figure" || tour.hasChildNodes();
    (isTour ? tour : text).append(next);
  }

  const band = document.createElement("section");
  band.id = "start";
  band.setAttribute("aria-labelledby", text.querySelector("h1").id);
  band.append(text, tour);
  document.querySelector("body > header").after(band);
  signal.addEventListener("abort", () => band.remove());
}
