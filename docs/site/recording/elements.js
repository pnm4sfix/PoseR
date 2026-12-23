// Small helpers for the elements of the recording explorer.

/** Make an HTML element with its properties and content. */
export function make(tag, properties = {}, ...content) {
  const element = document.createElement(tag);
  Object.assign(element, properties);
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

/** Make a button. */
export function makeButton(words, onClick) {
  const button = make("button", { type: "button", textContent: words });
  button.addEventListener("click", onClick);
  return button;
}

/** Make a row of buttons with a name in front of it. */
export function makeButtons(name, buttons) {
  const title = make("span", { textContent: name });
  const group = make(
    "div",
    { className: "buttons", ariaLabel: name },
    title,
    ...buttons,
  );
  group.setAttribute("role", "group");
  return group;
}

/** Write the number of a frame as the pages do: 12,951. */
export function writeFrame(frame) {
  return Math.round(frame).toLocaleString("en");
}
