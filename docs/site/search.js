// The search: a field in a dialog, and the best places of all pages below it.

import {
  chooseExcerpt,
  cutAtFinds,
  findNearestPages,
  findPlaces,
  readPlaces,
} from "./places.js";
import { makeAddress } from "./pages.js";

/** How many places are listed. */
const MOST = 20;

/**
 * Let the button in the header, the key / and Ctrl or Command and K open the search.
 *
 * @param {Page[]} pages
 */
export async function attachSearch(pages) {
  const button = document.getElementById("search-button");
  const parts = writeDialog(button.firstElementChild.textContent);
  const places = [];
  const update = () => showResults(parts, pages, places);

  button.addEventListener("click", () => openDialog(parts, update));
  addEventListener("keydown", (event) => {
    if (!isShortcut(event)) return;
    event.preventDefault();
    openDialog(parts, update);
  });
  parts.field.addEventListener("input", update);
  parts.field.addEventListener("keydown", (event) => moveByKey(event, parts.list));
  parts.list.addEventListener("click", (event) => {
    const option = event.target.closest("a");
    if (option) leaveTo(option, event, parts.dialog);
  });

  for await (const more of readPlaces(pages)) places.push(...more);
  if (parts.dialog.open) update(); // somebody typed before all pages were read
}

function writeDialog(name) {
  const dialog = document.createElement("dialog");
  dialog.id = "search";
  dialog.setAttribute("aria-label", name);
  dialog.innerHTML = `
    <div class="field">
      <input role="combobox" aria-expanded="true" aria-controls="found"
        aria-autocomplete="list" autocomplete="off" autocapitalize="none"
        spellcheck="false" enterkeyhint="go" placeholder="For example center_node">
      <button>Close</button>
    </div>
    <p role="status"></p>
    <div id="found" role="listbox"></div>`;
  const field = dialog.querySelector("input");
  const list = dialog.querySelector("#found");
  field.setAttribute("aria-label", name);
  list.setAttribute("aria-label", name);
  dialog.querySelector("button").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close(); // beside the box
  });
  document.body.append(dialog);
  return { dialog, field, list, status: dialog.querySelector("p") };
}

function openDialog({ dialog, field }, update) {
  if (dialog.open) return;
  update();
  dialog.showModal();
  field.select();
}

function isShortcut(event) {
  if (event.key.toLowerCase() === "k") return event.ctrlKey || event.metaKey;
  const isTyping = event.target.closest?.("input:not([type=range]), textarea, select");
  return event.key === "/" && !isTyping;
}

/** List the places that fit, or the nearest pages. Before a person types, list all pages. */
function showResults({ field, list, status }, pages, places) {
  const typed = field.value.trim();
  const found = findPlaces(typed, places);
  if (found.length) {
    const all = found.length === 1 ? "1 place" : `${found.length} places`;
    status.textContent = found.length > MOST ? `${all}, the best ${MOST} first` : all;
    list.replaceChildren(
      ...found.slice(0, MOST).map((place) => writePlace(place, typed)),
    );
  } else {
    const near = typed ? findNearestPages(typed, pages) : pages;
    status.textContent = typed
      ? "No place has all these words. These pages are the nearest:"
      : `${pages.length} pages`;
    list.replaceChildren(...near.map(writePageOption));
  }
  Array.from(list.children, (option, place) => (option.id = `found-${place}`));
  choose(list, list.firstElementChild);
  list.scrollTop = 0;
}

function writePlace(place, typed) {
  const option = writeOption(place.address, place.page.label);
  const title = document.createElement("b");
  title.append(...markFinds(place.title, typed));
  const excerpt = document.createElement("span");
  excerpt.append(...markFinds(chooseExcerpt(place.text, typed), typed));
  option.append(title, excerpt);
  return option;
}

function writePageOption(page) {
  const option = writeOption(makeAddress(page), page.group);
  const title = document.createElement("b");
  title.textContent = page.label;
  option.append(title);
  return option;
}

/** Write one line of the list. The words above its title say where it belongs. */
function writeOption(address, above) {
  const option = document.createElement("a");
  option.role = "option";
  option.href = address;
  option.tabIndex = -1; // the field keeps the focus, the arrow keys move through the list
  const small = document.createElement("small");
  small.textContent = above;
  option.append(small);
  return option;
}

function markFinds(text, typed) {
  return cutAtFinds(text, typed).map((piece, place) => {
    if (place % 2 === 0) return piece;
    const mark = document.createElement("mark");
    mark.textContent = piece;
    return mark;
  });
}

function moveByKey(event, list) {
  if (event.isComposing) return; // Enter ends a word in Japanese or Chinese
  const present = list.querySelector("[aria-selected=true]");
  const next = {
    ArrowDown: present?.nextElementSibling ?? list.firstElementChild,
    ArrowUp: present?.previousElementSibling ?? list.lastElementChild,
  }[event.key];
  if (next) {
    event.preventDefault();
    choose(list, next);
  } else if (event.key === "Enter") {
    present?.click();
  }
}

function choose(list, option) {
  for (const other of list.children) other.ariaSelected = other === option;
  const field = document.querySelector("[aria-controls=found]");
  field.setAttribute("aria-activedescendant", option.id);
  option.scrollIntoView({ block: "nearest" });
}

/** Close the search and go on reading at the chosen place, also with the keyboard. */
function leaveTo(option, event, dialog) {
  if (event.ctrlKey || event.metaKey || event.shiftKey) return; // opens a new tab
  dialog.close();
  const focusTarget = () => {
    const [, heading] = decodeURIComponent(option.hash).split(/--(.*)/);
    const target = document.getElementById(heading) ?? document.querySelector("main");
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
  };
  addEventListener("hashchange", focusTarget, { once: true });
  if (option.hash === location.hash) {
    // The browser reports no change then, but the reader may have scrolled away. The key
    // that chose the place has to be over first, because keys end the way to a heading.
    setTimeout(() => dispatchEvent(new Event("hashchange")));
  }
}
