// Shows the pages of the docs, one at a time, and what can be tried out on them.

import { make } from "./elements.js";
import { attachFilms } from "./films.js";
import { attachMenuButton, attachThemeButton } from "./header.js";
import { writePage } from "./markdown.js";
import { markInMenu, writeContents, writeMenu, writeNeighbours } from "./menu.js";
import { loadPages, readAddress } from "./pages.js";
import { attachPictures } from "./pictures.js";
import { attachSearch } from "./search.js";
import { placeStart } from "./start.js";
import { VIEWS } from "./views.js";
import { explainWords } from "./words.js";

const main = document.querySelector("main");
let pages = [];
let present = new AbortController(); // ends everything that runs on the present page

/** Follow the address to a page and a heading, and let the keyboard go on from there. */
function followAddress() {
  const target = showPage();
  target.tabIndex = -1;
  target.focus({ preventScroll: true });
}

/**
 * Show the page that the address names, at its heading.
 *
 * @returns {HTMLElement} Where a person reads now.
 */
function showPage() {
  const { page, heading } = readAddress(location.hash, pages);
  if (main.firstElementChild?.dataset.page !== page.name) {
    present.abort();
    present = new AbortController();
    writeWithAll(page, present.signal);
  }
  const target = heading && document.getElementById(heading);
  if (target) keepInView(target, present.signal);
  else scrollTo({ top: 0, behavior: "instant" });
  return target || main;
}

/** Write a page, and attach everything that a reader can do on it. */
function writeWithAll(page, signal) {
  const article = page.write ? page.write(pages) : writePage(page, pages);
  if (page.text) article.append(writeNeighbours(page, pages));
  main.replaceChildren(article);
  document.title = page === pages[0] ? "PoseR" : `${page.label} | PoseR`;
  markInMenu(page);
  writeContents(page, article, signal);
  attachFilms(article, signal);
  attachPictures(article, signal);
  if (page.text) explainWords(article, pages, signal);
  article.querySelectorAll(".figure").forEach((box) => drawFigure(box, signal));
  if (page === pages[0]) placeStart(article, signal);
}

/** Go to a heading, again and again while pictures load above it, until a person acts. */
function keepInView(target, signal) {
  const watcher = new ResizeObserver(() =>
    target.scrollIntoView({ behavior: "instant" }),
  );
  watcher.observe(main);
  const stop = () => watcher.disconnect();
  signal.addEventListener("abort", stop);
  for (const act of ["wheel", "touchstart", "pointerdown", "keydown"]) {
    addEventListener(act, stop, { once: true, passive: true });
  }
}

/** Start an interactive figure. */
async function drawFigure(box, signal) {
  try {
    const { draw, title } = await import(`./figures/${box.dataset.name}.js`);
    if (title) box.append(make("p", { className: "title" }, title));
    await draw(box, signal);
  } catch (error) {
    console.error(error);
    box.remove(); // the text and the pictures beside it say the same
  }
}

try {
  pages = await loadPages(VIEWS);
  attachThemeButton();
  attachMenuButton();
  writeMenu(pages);
  showPage();
  addEventListener("hashchange", followAddress);
  // A link to the present address changes nothing, but the reader has moved away from it.
  addEventListener("click", ({ target }) => {
    if (target.closest("a[href^='#']")?.hash === location.hash) followAddress();
  });
  attachSearch(pages);
} catch (error) {
  console.error(error);
  main.innerHTML =
    location.protocol === "file:"
      ? "<p>A browser does not load the pages from a folder. Open a terminal in <code>docs</code>, type <code>python -m http.server</code> and go to <a href='http://localhost:8000'>localhost:8000</a>.</p>"
      : "<p>The pages could not be loaded. Read them <a href='https://github.com/pnm4sfix/PoseR/blob/main/docs/index.md'>on GitHub</a>.</p>";
}
