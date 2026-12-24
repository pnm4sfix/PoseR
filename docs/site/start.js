// The band over the full width of the window, with which the start page begins.

import { make } from "./elements.js";

/**
 * Move everything before the first heading into a band above the menu and the page.
 *
 * @param {HTMLElement} article The start page.
 * @param {AbortSignal} signal Fires when the reader leaves the page: the band goes too.
 */
export function placeStart(article, signal) {
  const text = make("div", { className: "text" });
  const tour = make("div", { className: "tour" });
  while (article.firstElementChild.localName !== "h2") {
    const next = article.firstElementChild;
    const isTour = next.localName === "figure" || tour.hasChildNodes();
    (isTour ? tour : text).append(next);
  }

  const band = make("section", { id: "start" }, text, tour);
  band.setAttribute("aria-labelledby", text.querySelector("h1").id);
  document.querySelector("body > header").after(band);
  signal.addEventListener("abort", () => band.remove());
}
