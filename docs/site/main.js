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

/** After a jump, a heading lies so far below the top, as scroll-padding-top says. */
const HEADING_TOP = 80;

const main = document.querySelector("main");
let pages = [];
let present = new AbortController(); // ends everything that runs on the present page
let jump = new AbortController(); // ends the last jump to a heading

/** Follow the address to a page and a heading, and let the keyboard go on from there. */
function followAddress() {
  const target = showPage();
  target.tabIndex = -1;
  target.focus({ preventScroll: true });
}

/**
 * Show the page that the address names, at its heading. Who comes back to it with the
 * button of the browser gets to the place that was left.
 *
 * @returns {HTMLElement} Where a person reads now.
 */
function showPage() {
  const { page, heading } = readAddress(location.hash, pages);
  jump.abort();
  jump = new AbortController();
  if (main.firstElementChild?.dataset.page !== page.name) {
    present.abort();
    present = new AbortController();
    writeWithAll(page, present.signal);
  }
  const left = history.state; // written by rememberPlace, and empty after a link
  const target = document.getElementById(left?.heading ?? heading);
  if (target) keepInView(target, left?.below ?? 0);
  else scrollTo({ top: 0, behavior: "instant" });
  return target || document.querySelector("h1");
}

/** Write into the history which heading a reader has passed last, and how far. */
function rememberPlace() {
  const measure = (heading) => HEADING_TOP - heading.getBoundingClientRect().top;
  const headings = [...main.querySelectorAll("h1, h2, h3")];
  const passed = headings.findLast((heading) => measure(heading) > -1);
  const place = passed && { heading: passed.id, below: measure(passed) };
  history.replaceState(place ?? { heading: "" }, "");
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

/**
 * Go to a place so far below a heading, again and again while pictures load above it,
 * until a person acts.
 */
function keepInView(target, below) {
  const { signal } = jump;
  const stop = () => jump.abort();
  const watcher = new ResizeObserver(() => {
    target.scrollIntoView({ behavior: "instant" });
    scrollBy({ top: below, behavior: "instant" });
  });
  watcher.observe(main);
  signal.addEventListener("abort", () => watcher.disconnect());
  for (const act of ["wheel", "touchstart", "pointerdown", "keydown"]) {
    addEventListener(act, stop, { passive: true, signal });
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
  history.scrollRestoration = "manual";
  let resting;
  addEventListener("scroll", () => {
    clearTimeout(resting);
    resting = setTimeout(rememberPlace, 150); // browsers allow only some changes a second
  });
  // A link to the present address changes nothing, but the reader has moved away from it.
  addEventListener("click", ({ target }) => {
    if (target.closest("a[href^='#']")?.hash !== location.hash) return;
    history.replaceState(null, "");
    followAddress();
  });
  // The address names the page, so this link must not change it.
  document.querySelector(".skip").addEventListener("click", (event) => {
    event.preventDefault();
    main.focus();
  });
  attachSearch(pages);
} catch (error) {
  console.error(error);
  main.innerHTML =
    "<p>The pages could not be loaded. Read them <a href='https://github.com/pnm4sfix/PoseR/blob/main/docs/index.md'>on GitHub</a>.</p>";
}
