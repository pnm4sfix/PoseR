// Overviews that are put together from all other pages while the site runs, so that
// nothing is written twice.

import { make, makeButton } from "./elements.js";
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
    label: "All code examples",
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
      const link = make("a", { href: makeAddress(page) }, page.label);
      article.append(make("h2", { id: `films-of-${page.name}` }, link));
    }
    // The heading links to the page already.
    const others = finds.filter(
      (find) => find.page !== page || find.heading.localName !== "h1",
    );
    article.append(...takeFilm(finds[0].element));
    if (others.length) article.append(writePlaces(others));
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
  const finds = collect("pre", pages).filter(({ element }) => !isUsage(element));
  const examples = finds.map((find) => {
    const box = make(
      "section",
      { className: "example" },
      writePlaces([find]),
      find.element,
    );
    const [, language] =
      find.element.firstElementChild.className.match(/language-(\w+)/);
    return {
      box,
      kind: KINDS.get(language) ?? OUTPUT,
      text: box.textContent.toLowerCase(),
    };
  });
  const article = startArticle("examples", `All ${examples.length} code examples`);
  article.append(writeFilter(examples), ...examples.map(({ box }) => box));
  return article;
}

/** Lines such as "poser train [OPTIONS]" say what is allowed. Nobody can run them. */
function isUsage(element) {
  return element.textContent.includes("[OPTIONS]");
}

function writeFilter(examples) {
  const form = make("div", { className: "filter" });
  form.innerHTML = `
    <div role="group" aria-label="Kind of example"></div>
    <label>Show only examples with these words <input type="search" autocapitalize="none" spellcheck="false"></label>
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
    const choose = () => {
      filter.kind = kind;
      update();
    };
    kinds.append(makeButton(kind, choose));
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
  const links = finds.map(({ page, heading }) => {
    const isTop = heading.localName === "h1";
    const words = isTop ? page.label : `${page.label}: ${heading.textContent}`;
    return make("a", { href: makeAddress(page, isTop ? "" : heading.id) }, words);
  });
  return make("p", { className: "places" }, ...links);
}

function startArticle(name, title) {
  const article = make("article", {}, make("h1", { id: `all-${name}` }, title));
  article.dataset.page = name;
  return article;
}
