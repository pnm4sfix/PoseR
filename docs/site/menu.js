// The menu of all pages, the headings of the present one, and the way to the next.

import { make } from "./elements.js";
import { makeAddress } from "./pages.js";

/** People read in the upper part of the window, down to this part of its height. */
const READING_LINE = 0.4;

/** Write the menu of all pages. */
export function writeMenu(pages) {
  const menu = document.getElementById("menu");
  for (const group of new Set(pages.map((page) => page.group))) {
    const links = pages.filter((page) => page.group === group).map(writeLink);
    const list = make("ul", {}, ...links.map((link) => make("li", {}, link)));
    menu.append(make("h2", {}, group), list);
  }
}

/** Mark the present page in the menu, and move its link into sight. */
export function markInMenu(present) {
  for (const link of document.querySelectorAll("#menu a")) {
    link.ariaCurrent = link.hash === makeAddress(present) ? "page" : null;
  }
  showPresentLink();
}

/** Scroll the menu to the link of the present page, if it is out of sight. */
export function showPresentLink() {
  const menu = document.getElementById("menu");
  const { offsetTop, offsetHeight } = menu.querySelector("[aria-current]");
  const end = offsetTop + offsetHeight - menu.clientHeight;
  // After scrollIntoView, the first press of Tab in Chrome would start from this link.
  if (menu.scrollTop > offsetTop || menu.scrollTop < end) {
    menu.scrollTop = offsetTop - menu.clientHeight / 2;
  }
}

/** Write the headings of a page beside it, and mark the one that is being read. */
export function writeContents(page, article, signal) {
  const headings = [...article.querySelectorAll("h2, h3")];
  const links = headings.map(({ id, localName, textContent }) =>
    make("a", { href: makeAddress(page, id), className: localName }, textContent),
  );
  document.getElementById("contents").replaceChildren(...links);

  const mark = () => {
    const end = document.documentElement.scrollHeight;
    const isAtEnd = scrollY > 0 && scrollY + innerHeight > end - 2;
    // A reader is in the part whose heading went above this line last.
    const line = innerHeight * READING_LINE;
    const present = isAtEnd
      ? headings.length - 1
      : headings.findLastIndex((heading) => heading.getBoundingClientRect().top < line);
    links.forEach((link, i) => (link.ariaCurrent = i === present ? "true" : null));
  };
  addEventListener("scroll", mark, { passive: true, signal });
}

/**
 * Link to the page before this one and to the next, without the overviews. A guide that
 * says itself what comes next has no second link to the next page.
 */
export function writeNeighbours(page, pages) {
  const texts = pages.filter(({ text }) => text);
  const place = texts.indexOf(page);
  const saysNext = /^## Next$/m.test(page.text);
  const before = writeNeighbour(texts[place - 1], "before", "Previous page");
  const next = saysNext ? "" : writeNeighbour(texts[place + 1], "next", "Next page");
  return make(
    "nav",
    { className: "neighbours", ariaLabel: "Previous and next page" },
    before,
    next,
  );
}

function writeNeighbour(page, side, words) {
  if (!page) return "";
  const link = writeLink(page);
  link.className = side;
  link.prepend(make("small", {}, words));
  return link;
}

function writeLink(page) {
  return make("a", { href: makeAddress(page) }, page.label);
}
