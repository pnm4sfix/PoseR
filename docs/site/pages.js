// The pages are the Markdown files of the docs. Nothing is written twice: which pages
// there are, their order and their short names come from the links in index.md.

/** What the menu calls the folders of the docs, in its order. */
const GROUPS = {
  tutorials: "Start",
  views: "At a glance",
  guides: "Guides",
  explanation: "How it works",
  reference: "Look something up",
  "": "More",
};

/** Who begins needs this guide before the quick start. */
const MOVED = { "guides/install.md": GROUPS.tutorials };

/**
 * @typedef {object} Page
 * @property {string} path Where the file is, below docs.
 * @property {string} name What the address calls it.
 * @property {string} label What the menu calls it.
 * @property {string} group The part of the menu.
 * @property {string} text The Markdown.
 */

/**
 * Load index.md and every page that it links to.
 *
 * @param {Page[]} views Pages that write themselves from all others, see views.js.
 * @returns {Promise<Page[]>} In the order of the menu.
 */
export async function loadPages(views = []) {
  const start = await loadPage("index.md", "What PoseR can do");
  start.group = GROUPS.tutorials;
  const labels = new Map();
  for (const [, label, path] of start.text.matchAll(/\[([^\]]+)\]\(([\w/-]+\.md)/g)) {
    if (!labels.has(path)) labels.set(path, label[0].toUpperCase() + label.slice(1));
  }
  const pages = await Promise.all(
    [...labels].map(([path, label]) => loadPage(path, label)),
  );
  pages.push(...views);
  const groups = Object.values(GROUPS);
  pages.sort((a, b) => groups.indexOf(a.group) - groups.indexOf(b.group));
  return [start, ...pages];
}

/** @returns {Promise<Page>} */
async function loadPage(path, label) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path} cannot be read (${answer.status}).`);
  const [folder] = path.includes("/") ? path.split("/") : [""];
  const name = path.replace(/^.*\/|\.md$/g, "");
  const group = MOVED[path] ?? GROUPS[folder];
  return { path, name, label, group, text: await answer.text() };
}

/** Make the address of a page, #name, or of a heading on it, #name--heading. */
export function makeAddress(page, heading = "") {
  return `#${page.name}${heading && `--${heading}`}`;
}

/** Read signs such as %C3%A9. An address with half of one, cut off in a mail, stays as it is. */
function decode(address) {
  try {
    return decodeURIComponent(address);
  } catch {
    return address;
  }
}

/** Find the page and the heading of an address. The start page answers for all others. */
export function readAddress(address, pages) {
  const [name, ...heading] = decode(address).replace(/^#/, "").split("--");
  const named = pages.find((page) => page.name === name);
  if (!named) return { page: pages[0], heading: "" };
  return { page: named, heading: heading.join("--") };
}
