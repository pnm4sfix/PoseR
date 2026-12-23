// The buttons in the header that belong to no page.

import { showPresentLink } from "./menu.js";

/** Let the button switch between light and dark, and remember the choice. */
export function attachThemeButton() {
  const root = document.documentElement;
  const kept = tryStorage(() => localStorage.getItem("theme"));
  if (kept) root.dataset.theme = kept;
  document.getElementById("theme-button").addEventListener("click", () => {
    const isDark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = isDark ? "light" : "dark";
    tryStorage(() => localStorage.setItem("theme", root.dataset.theme));
  });
}

/** Some browsers forbid a page to remember anything. Then only the choice is lost. */
function tryStorage(act) {
  try {
    return act();
  } catch {
    return null;
  }
}

/** On a phone, let the button open the menu, and close it after a choice. */
export function attachMenuButton() {
  const button = document.getElementById("menu-button");
  const menu = document.getElementById("menu");
  const open = (isOpen) => {
    menu.classList.toggle("open", isOpen);
    button.setAttribute("aria-expanded", isOpen);
    button.textContent = isOpen ? "Close" : "Menu";
    if (isOpen) showPresentLink();
  };
  button.addEventListener("click", () => open(!menu.classList.contains("open")));
  // Every way to another page closes it: its links, the name in the header, the search, Back.
  addEventListener("click", (event) => event.target.closest("a") && open(false));
  addEventListener("hashchange", () => open(false));
  addEventListener("keydown", (event) => event.key === "Escape" && open(false));
}
