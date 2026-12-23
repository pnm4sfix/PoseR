// Overviews that are put together from all other pages while the site runs, so that
// nothing is written twice.

import { writePage } from "./markdown.js";
import { makeAddress } from "./pages.js";

/**
 * The overviews stand in the menu like pages. Instead of a text they have a function that
 * writes their article.
 */
export const VIEWS = [
  { name: "films", label: "All films", group: "At a glance", write: writeFilms },
  {
    name: "examples",
    label: "All examples",
    group: "At a glance",
    write: writeExamples,
  },
];

/** What the languages of the code blocks are for a reader. All others are output. */
const KINDS = new Map([
  ["bash", "Terminal"],
  ["console", "Terminal"],
  ["powershell", "Terminal"],
  ["python", "Python"],
  ["yaml", "Settings"],
  ["toml", "Settings"],
  ["ini", "Settings"],
]);
const OUTPUT = "Output of a command";
const ALL = "All";

/** Stays while the site is open: who comes back from a page finds the same examples. */
const filter = { kind: ALL, words: "" };

/** Write the page with every film of the docs, each one once. */
function writeFilms(pages) {
  const films = new Map();
  for (const find of collect("img[src$='.gif']", pages)) {
    const { src } = find.element;
    films.set(src, [...(films.get(src) ?? []), find]);
  }
  const article = startArticle("films", `All ${films.size} films`);
  let page;
  for (const finds of films.values()) {
    if (finds[0].page !== page) {
      ({ page } = finds[0]);
      article.append(writeTitle("h2", page.label, `films-of-${page.name}`));
    }
    article.append(...takeFilm(finds[0].element), writePlaces(finds));
  }
  return article;
}

/** Take a film with its caption, and with the names of its makers if they stand below. */
function takeFilm(image) {
  const film = image.closest("figure") ?? image;
  const below = film.nextElementSibling;
  const isLicensed = below?.querySelector(":scope > a[href*='creativecommons.org']");
  return isLicensed ? [film, below] : [film];
}

/** Write the page with every code block of the docs, and what chooses among them. */
function writeExamples(pages) {
  const examples = collect("pre", pages).map((find) => {
    const box = document.createElement("section");
    box.className = "example";
    box.append(writePlaces([find]), find.element);
    const [, language] =
      find.element.firstElementChild.className.match(/language-(\w+)/);
    return {
      box,
      kind: KINDS.get(language) ?? OUTPUT,
      text: box.textContent.toLowerCase(),
    };
  });
  const article = startArticle("examples", `All ${examples.length} examples`);
  article.append(writeFilter(examples), ...examples.map(({ box }) => box));
  return article;
}

function writeFilter(examples) {
  const form = document.createElement("div");
  form.className = "filter";
  form.innerHTML = `
    <div role="group" aria-label="Kind of example"></div>
    <label>With the words <input type="search" autocapitalize="none" spellcheck="false"></label>
    <p role="status"></p>`;
  const [kinds, , status] = form.children;
  const field = form.querySelector("input");
  field.value = filter.words;

  const update = () => {
    const words = filter.words.toLowerCase().split(/\s+/);
    let shown = 0;
    for (const { box, kind, text } of examples) {
      const isKind = filter.kind === ALL || filter.kind === kind;
      box.hidden = !isKind || !words.every((word) => text.includes(word));
      if (!box.hidden) shown += 1;
    }
    status.textContent = `${shown} of ${examples.length}`;
    for (const button of kinds.children) {
      button.ariaPressed = button.textContent === filter.kind;
    }
  };

  for (const kind of [ALL, ...new Set(KINDS.values()), OUTPUT]) {
    const button = document.createElement("button");
    button.textContent = kind;
    button.addEventListener("click", () => {
      filter.kind = kind;
      update();
    });
    kinds.append(button);
  }
  field.addEventListener("input", () => {
    filter.words = field.value;
    update();
  });
  update();
  return form;
}

/** Find something on all pages, each with its page and the heading above it. */
function collect(selector, pages) {
  const finds = [];
  for (const page of pages.filter(({ text }) => text)) {
    let heading;
    const article = writePage(page, pages);
    for (const element of article.querySelectorAll(`h1, h2, h3, h4, ${selector}`)) {
      if (element.matches(selector)) finds.push({ element, page, heading });
      else heading = element;
    }
  }
  return finds;
}

/** Link to every place where something stands. */
function writePlaces(finds) {
  const box = document.createElement("p");
  box.className = "places";
  for (const { page, heading } of finds) {
    const isTop = heading.localName === "h1";
    const link = document.createElement("a");
    link.href = makeAddress(page, isTop ? "" : heading.id);
    link.textContent = isTop ? page.label : `${page.label}: ${heading.textContent}`;
    box.append(link);
  }
  return box;
}

function startArticle(name, title) {
  const article = document.createElement("article");
  article.dataset.page = name;
  article.append(writeTitle("h1", title, `all-${name}`));
  return article;
}

function writeTitle(tag, text, id) {
  const title = document.createElement(tag);
  title.id = id;
  title.textContent = text;
  return title;
}
