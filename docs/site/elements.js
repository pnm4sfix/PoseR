// Small helpers that make elements. All parts of the site use them.

/**
 * Make an HTML element.
 *
 * @param {string} tag
 * @param {object} properties As a script sets them: className, ariaLabel, textContent.
 * @param {...(Node | string)} content
 */
export function make(tag, properties = {}, ...content) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...content);
  return element;
}

/** Make an SVG element with its attributes and content. */
export function makeSvg(tag, attributes = {}, ...content) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  element.append(...content);
  return element;
}

/** Write a text that is read aloud after every change, but only if it did change. */
export function say(element, words) {
  if (element.textContent !== words) element.textContent = words;
}

export function makeButton(words, onClick, properties = {}) {
  const button = make("button", properties, words);
  button.addEventListener("click", onClick);
  return button;
}

/**
 * Make a row of buttons of which one is always pressed.
 *
 * @param {string} label What the buttons choose, for screen readers.
 * @param {string[]} words One for every button. The first one starts pressed.
 * @param {(place: number) => void} choose Gets the place of the pressed button.
 */
export function makeChoice(label, words, choose) {
  const buttons = words.map((word, place) =>
    makeButton(
      word,
      () => {
        buttons.forEach((button, other) => (button.ariaPressed = other === place));
        choose(place);
      },
      { ariaPressed: place === 0 },
    ),
  );
  return make(
    "div",
    { className: "choice", role: "group", ariaLabel: label },
    ...buttons,
  );
}

/** Make a button that stays pressed until the next click. */
export function makeToggle(words, startsPressed, onChange) {
  const button = makeButton(
    words,
    () => {
      button.ariaPressed = button.ariaPressed !== "true";
      onChange(button.ariaPressed === "true");
    },
    { ariaPressed: startsPressed },
  );
  return button;
}

/** Make a row of buttons with their name in front of them. */
export function makeGroup(name, ...buttons) {
  const properties = { className: "group", role: "group", ariaLabel: name };
  return make("div", properties, make("span", {}, name), ...buttons);
}

/** Make a button that copies a text and says for a moment that it did. */
export function makeCopyButton(readText) {
  const button = makeButton("Copy", async () => {
    const copying = navigator.clipboard.writeText(readText());
    button.textContent = await copying.then(
      () => "Copied",
      () => "Not allowed here",
    );
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
  return button;
}
