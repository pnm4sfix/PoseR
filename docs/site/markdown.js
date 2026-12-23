// Turns the Markdown of a page into the document that the browser shows, by the rules
// of GitHub, where the same files are read as they are.

import { makeAddress } from "./pages.js";

const REPOSITORY = "https://github.com/pnm4sfix/PoseR/blob/main/docs/";

/**
 * Write one page.
 *
 * @param {Page} page
 * @param {Page[]} pages All pages, so that links between them stay on this site.
 * @returns {HTMLElement} An article. In it, every comment such as <!-- figure: pieces -->
 *   has become an empty <div class="figure" data-name="pieces">.
 */
export function writePage(page, pages) {
  const article = document.createElement("article");
  article.dataset.page = page.name;
  article.innerHTML = marked.parse(page.text);
  nameHeadings(article);
  article.querySelectorAll("a[href]").forEach((link) => pointLink(link, page, pages));
  article.querySelectorAll("img").forEach((image) => framePicture(image, page));
  article.querySelectorAll("blockquote").forEach(markNote);
  article.querySelectorAll("table").forEach(wrapTable);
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
  const other = pages.find((other) => REPOSITORY + other.path === path);
  if (other) {
    link.href = makeAddress(other, decodeURIComponent(target.hash.slice(1)));
  } else {
    link.href = target.href;
    link.target = "_blank";
    link.rel = "noopener";
  }
}

/** Load a picture from the folder of the page, and keep it together with its caption. */
function framePicture(image, page) {
  const folder = new URL(page.path, document.baseURI);
  image.src = new URL(image.getAttribute("src"), folder);
  image.loading = "lazy";
  const paragraph = image.closest("p");
  const caption = paragraph?.querySelector(":scope > em:last-child");
  if (!caption) return;
  const figure = document.createElement("figure");
  const words = document.createElement("figcaption");
  words.append(...caption.childNodes);
  figure.append(image, words);
  paragraph.replaceWith(figure);
}

/** Turn > [!NOTE] into a box, as GitHub does. */
function markNote(quote) {
  const [, kind] = quote.textContent.trim().match(/^\[!(\w+)\]/) ?? [];
  if (!kind) return;
  const note = document.createElement("aside");
  note.className = `note ${kind.toLowerCase()}`;
  note.append(...quote.childNodes);
  const first = note.querySelector("p");
  first.innerHTML = first.innerHTML.replace(/^\[!\w+\]\s*/, "");
  const title = document.createElement("p");
  title.className = "kind";
  title.textContent = kind[0] + kind.slice(1).toLowerCase();
  note.prepend(title);
  quote.replaceWith(note);
}

/** Let a wide table scroll by itself, and leave out a header without words. */
function wrapTable(table) {
  if (table.tHead && !table.tHead.textContent.trim()) table.tHead.remove();
  const box = document.createElement("div");
  box.className = "table";
  table.replaceWith(box);
  box.append(table);
}

function colourCode(code) {
  hljs.highlightElement(code);
  const button = document.createElement("button");
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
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
    const box = document.createElement("div");
    box.className = "figure";
    box.dataset.name = name;
    comment.replaceWith(box);
  }
}
