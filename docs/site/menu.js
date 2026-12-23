// The menu of all pages, the headings of the present one, and the way to the next.

import { makeAddress } from "./pages.js";

/** Write the menu of all pages and mark the present one. */
export function writeMenu(present, pages) {
  const menu = document.getElementById("menu");
  menu.replaceChildren();
  for (const group of new Set(pages.map((page) => page.group))) {
    const title = document.createElement("h2");
    title.textContent = group;
    const list = document.createElement("ul");
    for (const page of pages.filter((page) => page.group === group)) {
      const link = writeLink(page);
      if (page === present) link.setAttribute("aria-current", "page");
      list.append(putIn("li", link));
    }
    menu.append(title, list);
  }
}

/** Write the headings of a page beside it, and mark the one that is being read. */
export function writeContents(page, article, signal) {
  const contents = document.getElementById("contents");
  const links = new Map();
  for (const heading of article.querySelectorAll("h2, h3")) {
    const link = document.createElement("a");
    link.href = makeAddress(page, heading.id);
    link.textContent = heading.textContent;
    link.className = heading.localName;
    links.set(heading, link);
  }
  contents.replaceChildren(...links.values());
  const watcher = new IntersectionObserver(
    (entries) => {
      const visible = entries.find((entry) => entry.isIntersecting);
      if (!visible) return;
      for (const [heading, link] of links) {
        link.toggleAttribute("aria-current", heading === visible.target);
      }
    },
    { rootMargin: "-70px 0px -70% 0px" },
  );
  links.forEach((_, heading) => watcher.observe(heading));
  signal.addEventListener("abort", () => watcher.disconnect());
}

/** Link to the page before this one and to the next, without the overviews. */
export function writeNeighbours(page, pages) {
  const texts = pages.filter(({ text }) => text);
  const place = texts.indexOf(page);
  const box = document.createElement("nav");
  box.className = "neighbours";
  box.setAttribute("aria-label", "Before and next");
  for (const [other, word] of [
    [texts[place - 1], "Before"],
    [texts[place + 1], "Next"],
  ]) {
    if (!other) continue;
    const link = writeLink(other);
    link.className = word.toLowerCase();
    link.prepend(putIn("small", word));
    box.append(link);
  }
  return box;
}

function writeLink(page) {
  const link = document.createElement("a");
  link.href = makeAddress(page);
  link.textContent = page.label;
  return link;
}

function putIn(tag, content) {
  const element = document.createElement(tag);
  element.append(content);
  return element;
}
