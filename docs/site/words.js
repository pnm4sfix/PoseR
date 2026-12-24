// Explains the words of PoseR where they stand. The meanings come from the table at the
// end of index.md.

import { make } from "./elements.js";
import { writePage } from "./markdown.js";

const TABLE = "#words-on-these-pages + .table";
/** Text in which a word is not explained. */
const LEFT_OUT = "a, button, code, strong, table, figure, .figure, .neighbours, .kind";
/** Pages on which a word means something else than in the table. */
const OTHER_MEANING = {
  label: ["name-animals"], // a kind of layer in napari
  layer: ["architecture"], // a part of the code
  network: ["roadmap"], // the cables between computers
  piece: ["extract-bouts", "bout-detection", "configuration", "reproduce-the-paper"],
};
/** How far the box stays away from the edges and from the word, in pixels. */
const EDGE = 12;
const GAP = 8;

let meanings; // the table is read once, for all pages

/**
 * Underline the first place of each explained word, and show its meaning there.
 *
 * @param {HTMLElement} article The page, which is in the document already.
 * @param {Page[]} pages
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export function explainWords(article, pages, signal) {
  if (article.dataset.page === pages[0].name) return; // the table itself stands there
  meanings ??= readMeanings(pages);
  if (!meanings.size) return;
  markWords(article);
  attachBox(article, signal);
}

/** @returns {Map<string, HTMLElement>} The cell with the meaning of every word. */
function readMeanings(pages) {
  const rows = writePage(pages[0], pages).querySelectorAll(`${TABLE} tbody tr`);
  return new Map(
    Array.from(rows, ({ cells: [word, meaning] }) => [
      word.textContent.trim().toLowerCase(),
      meaning,
    ]),
  );
}

function markWords(article) {
  const wanted = new Set(meanings.keys());
  for (const [word, names] of Object.entries(OTHER_MEANING)) {
    if (names.includes(article.dataset.page)) wanted.delete(word);
  }
  // A word in bold is explained by the page itself.
  for (const bold of article.querySelectorAll(":is(p, li) strong")) {
    wanted.delete(bold.textContent.toLowerCase().replace(/s$/, ""));
  }
  const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT);
  const texts = [];
  while (walker.nextNode()) {
    const parent = walker.currentNode.parentElement;
    if (parent.closest("p, li") && !parent.closest(LEFT_OUT)) {
      texts.push(walker.currentNode);
    }
  }
  for (let text of texts) {
    while (text && wanted.size) text = markFirst(text, wanted);
  }
}

/** Mark the first wanted word of a text, and give back the text behind it. */
function markFirst(text, wanted) {
  const find = text.data.match(writePattern(wanted));
  if (!find) return null;
  const word = find[1].toLowerCase().replace(/\s+/g, " ");
  wanted.delete(word);
  const mark = make("span", { className: "word", role: "button", tabIndex: 0 });
  mark.dataset.word = word;
  const found = text.splitText(find.index);
  const rest = found.splitText(find[0].length);
  found.replaceWith(mark);
  mark.append(found);
  return rest;
}

/** The longest words come first, so that a "pose model" is not taken for something else. */
function writePattern(words) {
  const longest = [...words].sort((a, b) => b.length - a.length);
  const any = longest.map((word) => word.replaceAll(" ", "\\s+")).join("|");
  return new RegExp(`(?<![\\p{L}\\p{N}_-])(${any})s?(?![\\p{L}\\p{N}_-])`, "iu");
}

/** Show one meaning at a time, by pointing, by focus or by a tap. */
function attachBox(article, signal) {
  const box = make("div", { id: "meaning", role: "tooltip", hidden: true });
  document.body.append(box);
  let leaving; // time to move the mouse from the word into the box

  const show = (event) => {
    const word = event.target.closest(".word");
    if (!word) return;
    hide();
    box.replaceChildren(...meanings.get(word.dataset.word).cloneNode(true).childNodes);
    box.hidden = false;
    word.setAttribute("aria-describedby", box.id);
    placeBox(box, word);
  };
  const hide = () => {
    clearTimeout(leaving);
    box.hidden = true;
    // The box soon holds the meaning of another word.
    const word = article.querySelector(".word[aria-describedby]");
    word?.removeAttribute("aria-describedby");
  };
  const hideSoon = () => {
    clearTimeout(leaving);
    leaving = setTimeout(hide, 200);
  };

  for (const act of ["pointerover", "focusin", "click"]) {
    article.addEventListener(act, show, { signal });
  }
  article.addEventListener("pointerout", hideSoon, { signal });
  article.addEventListener("focusout", hide, { signal });
  box.addEventListener("pointerenter", () => clearTimeout(leaving));
  box.addEventListener("pointerleave", hideSoon);
  addEventListener("resize", hide, { signal });
  const pressKey = (event) => {
    if (event.key === "Escape") hide();
    if (!["Enter", " "].includes(event.key) || !event.target.closest(".word")) return;
    event.preventDefault(); // or else the space bar moves the page
    show(event);
  };
  addEventListener("keydown", pressKey, { signal });
  signal.addEventListener("abort", () => box.remove());
}

/** Put the box below the word, or above it if there is no room, and never over an edge. */
function placeBox(box, word) {
  const { left, top, bottom } = word.getClientRects()[0];
  const { width, height } = box.getBoundingClientRect();
  const x = Math.min(left, document.documentElement.clientWidth - width - EDGE);
  const isRoomBelow = bottom + GAP + height < innerHeight;
  const y = isRoomBelow ? bottom + GAP : top - GAP - height;
  box.style.left = `${Math.max(x, EDGE) + scrollX}px`;
  box.style.top = `${y + scrollY}px`;
}
