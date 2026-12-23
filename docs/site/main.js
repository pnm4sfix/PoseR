// Shows the pages of the docs, one at a time, and what can be tried out on them.

import { attachFilms } from "./films.js";
import { attachMenuButton, attachThemeButton } from "./header.js";
import { writePage } from "./markdown.js";
import { writeContents, writeMenu, writeNeighbours } from "./menu.js";
import { loadPages, readAddress } from "./pages.js";
import { attachPictures } from "./pictures.js";
import { attachSearch } from "./search.js";
import { placeStart } from "./start.js";
import { VIEWS } from "./views.js";
import { explainWords } from "./words.js";

const main = document.querySelector("main");
let pages = [];
let present = new AbortController(); // ends everything that runs on the present page

/** Show the page that the address names, at its heading. */
function showPage() {
  const { page, heading } = readAddress(location.hash, pages);
  if (main.firstElementChild?.dataset.page !== page.name) {
    present.abort();
    present = new AbortController();
    const article = page.write ? page.write(pages) : writePage(page, pages);
    if (page.text) article.append(writeNeighbours(page, pages));
    main.replaceChildren(article);
    document.title = page === pages[0] ? "PoseR" : `${page.label} | PoseR`;
    writeMenu(page, pages);
    writeContents(page, article, present.signal);
    attachFilms(article, present.signal);
    attachPictures(article, present.signal);
    if (page.text) explainWords(article, pages, present.signal);
    drawFigures(article, present.signal);
    if (page === pages[0]) placeStart(article, present.signal);
  }
  const target = heading && document.getElementById(heading);
  if (target) keepInView(target, present.signal);
  else scrollTo({ top: 0, behavior: "instant" });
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

/** Start the interactive figures of a page. */
async function drawFigures(article, signal) {
  for (const box of article.querySelectorAll(".figure")) {
    try {
      const { draw } = await import(`./figures/${box.dataset.name}.js`);
      await draw(box, signal);
    } catch (error) {
      console.error(error);
      box.remove(); // the text and the pictures beside it say the same
    }
  }
}

try {
  pages = await loadPages(VIEWS);
  attachThemeButton();
  attachMenuButton();
  addEventListener("hashchange", showPage);
  showPage();
  attachSearch(pages);
} catch (error) {
  console.error(error);
  main.innerHTML =
    location.protocol === "file:"
      ? "<p>A browser does not load the pages from a folder. Open a terminal in <code>docs</code>, type <code>python -m http.server</code> and go to <a href='http://localhost:8000'>localhost:8000</a>.</p>"
      : "<p>The pages could not be loaded. Read them <a href='https://github.com/pnm4sfix/PoseR/blob/main/docs/index.md'>on GitHub</a>.</p>";
}
