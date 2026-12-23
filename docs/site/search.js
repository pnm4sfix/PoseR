// The search: a field in a dialog, and the best places of all pages below it.

import { make, say } from "./elements.js";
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
    const isNewTab = event.ctrlKey || event.metaKey || event.shiftKey;
    if (event.target.closest("a") && !isNewTab) parts.dialog.close();
  });

  for await (const more of readPlaces(pages)) places.push(...more);
  if (parts.dialog.open) update(); // somebody typed before all pages were read
}

function writeDialog(name) {
  const dialog = make("dialog", { id: "search", ariaLabel: name });
  dialog.innerHTML = `
    <div class="field">
      <input role="combobox" aria-expanded="true" aria-controls="found"
        aria-autocomplete="list" autocomplete="off" autocapitalize="none"
        spellcheck="false" enterkeyhint="go" placeholder="For example threshold">
      <button>Close</button>
    </div>
    <p role="status"></p>
    <div id="found" role="listbox" tabindex="-1"></div>`;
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
  dialog.showModal();
  update(); // after it is shown, because a closed list cannot go back to its start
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
    say(status, found.length > MOST ? `${all}, the best ${MOST} first` : all);
    list.replaceChildren(
      ...found.slice(0, MOST).map((place) => writePlace(place, typed)),
    );
  } else {
    const near = typed ? findNearestPages(typed, pages) : pages;
    const none = "No place has all these words. These pages are the nearest:";
    say(status, typed ? none : `${pages.length} pages`);
    list.replaceChildren(...near.map(writePageOption));
  }
  Array.from(list.children, (option, place) => (option.id = `found-${place}`));
  choose(list, list.firstElementChild);
  list.scrollTop = 0;
}

function writePlace(place, typed) {
  const { label, group } = place.page;
  const option = writeOption(place.address, place.title === label ? group : label);
  const excerpt = chooseExcerpt(place.text, typed);
  option.append(
    make("b", {}, ...markFinds(place.title, typed)),
    make("span", {}, ...markFinds(excerpt, typed)),
  );
  return option;
}

function writePageOption(page) {
  const option = writeOption(makeAddress(page), page.group);
  option.append(make("b", {}, page.label));
  return option;
}

/** Write one line of the list. The words above its title say where it belongs. */
function writeOption(address, above) {
  // The field keeps the focus, and the arrow keys move through the list.
  const properties = { role: "option", href: address, tabIndex: -1 };
  return make("a", properties, make("small", {}, above));
}

function markFinds(text, typed) {
  return cutAtFinds(text, typed).map((piece, place) =>
    place % 2 ? make("mark", {}, piece) : piece,
  );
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
    // The button that opened the search gets the focus back, and would open it again.
    event.preventDefault();
    present?.click();
  }
}

function choose(list, option) {
  for (const other of list.children) other.ariaSelected = other === option;
  const field = document.querySelector("[aria-controls=found]");
  field.setAttribute("aria-activedescendant", option.id);
  option.scrollIntoView({ block: "nearest" });
}
