// Turns the Markdown of a page into the document that the browser shows, by the rules
// of GitHub, where the same files are read as they are.

import { make, makeCopyButton } from "./elements.js";
import { makeAddress } from "./pages.js";

const REPOSITORY = "https://github.com/pnm4sfix/PoseR/blob/main/docs/";
/** At the end of every caption. */
const VERSION = /\s*PoseR \d\S*$/;

// The library does not know PowerShell. The rules for Bash fit its comments and texts.
hljs.registerAliases("powershell", { languageName: "bash" });

/** Code in a table with more letters than this can go on in the next line. */
const LONGEST_NAME = 24;

/**
 * Write one page.
 *
 * @param {Page} page
 * @param {Page[]} pages All pages, so that links between them stay on this site.
 * @returns {HTMLElement} An article. In it, every comment such as <!-- figure: pieces -->
 *   has become an empty <div class="figure" data-name="pieces">.
 */
export function writePage(page, pages) {
  // In a document that is never shown. In this one, the browser would load the pictures
  // of all pages while the search reads them.
  const article = document.implementation.createHTMLDocument().createElement("article");
  article.innerHTML = marked.parse(page.text);
  article.dataset.page = page.name;
  nameHeadings(article);
  article.querySelectorAll("a[href]").forEach((link) => pointLink(link, page, pages));
  article.querySelectorAll("img").forEach((image) => framePicture(image, page));
  article.querySelectorAll("blockquote").forEach(markNote);
  article.querySelectorAll("table").forEach(wrapTable);
  article.querySelectorAll("p > em:only-child").forEach(markCaption);
  article.querySelectorAll("pre > code").forEach(colourCode);
  placeFigures(article);
  return article;
}

/** Give every heading the name that a link to it uses on GitHub. */
function nameHeadings(article) {
  const seen = new Map();
  for (const heading of article.querySelectorAll("h1, h2, h3, h4")) {
    const name = nameHeading(heading.textContent);
    const count = seen.get(name) ?? 0;
    seen.set(name, count + 1);
    heading.id = count ? `${name}-${count}` : name;
  }
}

export function nameHeading(text) {
  return text
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\- ]/gu, "")
    .replaceAll(" ", "-");
}

/** Let a link to a page of the docs stay on this site, and all others open a new tab. */
function pointLink(link, page, pages) {
  const target = new URL(link.getAttribute("href"), REPOSITORY + page.path);
  const path = target.href.replace(target.hash, "");
  const ours = pages.find((other) => REPOSITORY + other.path === path);
  if (ours) {
    link.href = makeAddress(ours, decodeURIComponent(target.hash.slice(1)));
  } else {
    link.href = target.href;
    link.target = "_blank";
    link.rel = "noopener";
  }
}

/** Load a picture from the folder of the page, and keep it together with its caption. */
function framePicture(image, page) {
  const folder = new URL(page.path, document.baseURI);
  image.loading = "lazy";
  image.src = new URL(image.getAttribute("src"), folder);
  const paragraph = image.closest("p");
  const caption = paragraph?.querySelector(":scope > em:last-child");
  if (!caption) return;
  const words = make("figcaption", {}, ...caption.childNodes);
  // The version tells who changes the docs which pictures are old. Readers find it once,
  // on the start page.
  words.lastChild.textContent = words.lastChild.textContent.replace(VERSION, "");
  paragraph.replaceWith(make("figure", {}, image, words));
}

/** Turn > [!NOTE] into a box, as GitHub does. */
function markNote(quote) {
  const [, kind] = quote.textContent.trim().match(/^\[!(\w+)\]/) ?? [];
  if (!kind) return;
  const first = quote.querySelector("p");
  first.innerHTML = first.innerHTML.replace(/^\[!\w+\]\s*/, "");
  if (!first.textContent) first.remove(); // the note begins with a list
  const title = make("p", { className: "kind" }, kind[0] + kind.slice(1).toLowerCase());
  quote.replaceWith(make("aside", { className: "note" }, title, ...quote.childNodes));
}

/**
 * Let a wide table scroll by itself, and leave out a header without words. Every cell gets
 * the word above its column, which a phone shows beside it.
 */
function wrapTable(table) {
  if (table.tHead && !table.tHead.textContent.trim()) table.tHead.remove();
  const heads = [...(table.tHead?.rows[0].cells ?? [])];
  for (const cell of table.querySelectorAll("tbody td")) {
    cell.dataset.head = heads[cell.cellIndex]?.textContent ?? "";
  }
  for (const code of table.querySelectorAll("code")) {
    code.classList.toggle("long", code.textContent.length > LONGEST_NAME);
  }
  const box = make("div", { className: "table" });
  table.replaceWith(box);
  box.append(table);
}

/** A paragraph in italics is the caption of the table above it. */
function markCaption({ parentElement, textContent }) {
  if (parentElement.textContent === textContent) parentElement.className = "caption";
}

function colourCode(code) {
  hljs.highlightElement(code);
  const button = makeCopyButton(() => code.textContent);
  button.className = "copy";
  code.parentElement.append(button);
}

/** Make room for the interactive figures. On GitHub, their comments are not visible. */
function placeFigures(article) {
  const walker = document.createTreeWalker(article, NodeFilter.SHOW_COMMENT);
  const comments = [];
  while (walker.nextNode()) comments.push(walker.currentNode);
  for (const comment of comments) {
    const [, name] = comment.data.match(/^\s*figure:\s*([\w-]+)\s*$/) ?? [];
    if (!name) continue;
    const box = make("div", { className: "figure" });
    box.dataset.name = name;
    comment.replaceWith(box);
  }
}
