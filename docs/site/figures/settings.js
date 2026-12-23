// Finds the settings of a training and writes a decoder_config.yml with those that a
// reader changes. All settings come from the tables of the page.

import { make, makeButton, makeCopyButton } from "../elements.js";
import { makeField } from "../fields.js";
import { REFUSED, writeFile } from "../values.js";

/**
 * @typedef {object} Setting
 * @property {string} section The part of the file, "" for its start.
 * @property {string} name
 * @property {unknown} usual The default value.
 * @property {string} allowed The words of the table for the allowed values.
 * @property {string} meaning
 * @property {unknown} value What the reader has chosen, undefined for the default.
 */

export const title = "Write your own decoder_config.yml";

/** Let the reader find settings, change them and copy the file. */
export async function draw(box) {
  const settings = readSettings(box.parentElement);
  const words = "Find a setting";
  const properties = { type: "search", placeholder: words, ariaLabel: words };
  const search = make("input", { ...properties, autocapitalize: "off" });
  const count = make("p", { role: "status" });
  const file = makeFile();

  const update = () => {
    for (const row of rows) row.showProblem(findProblem(row.setting, settings));
    find(search.value.trim(), rows, count);
    file.show(settings, rows);
  };
  const rows = settings.map((setting) => makeRow(setting, update));
  const sections = new Set(settings.map((setting) => setting.section));
  const groups = [...sections].map((section) => makeSection(section, rows));
  const list = make("div", { className: "list" }, ...groups);
  search.addEventListener("input", () => {
    find(search.value.trim(), rows, count);
    list.classList.toggle("searched", search.value.trim() !== "");
  });
  box.append(search, count, list, file.element);
  update();
}

/** Put the settings of a section below its name. Those at the start of the file have none. */
function makeSection(section, rows) {
  const name = section && make("p", { className: "section" }, section);
  const members = rows.filter((row) => row.setting.section === section);
  return make("section", {}, name, ...members.map((row) => row.element));
}

/** Read the tables. A section has the name that stands in the file as its heading. */
function readSettings(article) {
  const settings = [];
  for (const table of article.querySelectorAll("table")) {
    let heading = table.parentElement;
    while (heading.localName !== "h2") heading = heading.previousElementSibling;
    const isSection = /^\w+$/.test(heading.textContent);
    for (const row of table.tBodies[0].rows) {
      const [name, usual, allowed, meaning] = [...row.cells].map((c) => c.textContent);
      settings.push({
        section: isSection ? heading.textContent : "",
        name,
        usual: JSON.parse(usual),
        allowed,
        meaning,
        value: undefined,
      });
    }
  }
  return settings;
}

/** Say what is wrong with the value of a setting, in the words of its table. */
function findProblem(setting, settings) {
  if (setting.value === REFUSED) return setting.allowed;
  const read = (name) => {
    const { value, usual } = settings.find((other) => other.name === name);
    return value ?? usual;
  };
  // Such as: Used by T_method "window" only. Not larger than fps
  const [, user, method] = setting.meaning.match(/Used by (\w+) "(\w+)" only/) ?? [];
  const [words, limit] = setting.meaning.match(/Not larger than (\w+)/) ?? [];
  // A limit that is not allowed itself has a problem of its own, and no size.
  if (!limit || read(limit) === REFUSED) return "";
  const isTooLarge = read(setting.name) > read(limit);
  return isTooLarge && read(user) === method ? words : "";
}

/** Make the part of the list with the name, the meaning and the field of a setting. */
function makeRow(setting, update) {
  const id = `setting-${setting.name}`;
  const name = make("label", { htmlFor: id }, setting.name);
  const properties = { id: `${id}-meaning`, className: "meaning" };
  const meaning = make("p", properties, setting.meaning);
  const problem = make("p", { id: `${id}-problem`, className: "problem" });
  const field = makeField(setting);
  field.input.id = id;
  field.input.setAttribute("aria-describedby", `${meaning.id} ${problem.id}`);
  field.show(setting.usual);
  field.input.addEventListener("input", () => {
    setting.value = field.read();
    update();
  });
  field.input.addEventListener("change", () => {
    if (setting.value === undefined) field.show(setting.usual);
  });
  const reset = makeButton("Default", () => {
    setting.value = undefined;
    field.show(setting.usual);
    field.input.focus();
    update();
  });
  reset.ariaLabel = `Default for ${setting.name}`;

  const parts = [name, field.input, reset, meaning, problem];
  const element = make("div", { className: "setting" }, ...parts);
  const showProblem = (words) => {
    problem.textContent = words;
    field.input.ariaInvalid = Boolean(words);
    element.classList.toggle("changed", setting.value !== undefined);
    reset.hidden = setting.value === undefined;
  };
  return { setting, element, problem, showProblem };
}

/** Show the settings whose names have the text, or else all in which its words stand. */
function find(text, rows, count) {
  const name = text.replaceAll(" ", "_");
  const words = text.toLowerCase().split(/\s+/);
  const isNamed = rows.some((row) => row.setting.name.includes(name));
  let shown = 0;
  for (const { setting, element, problem } of rows) {
    const all = `${setting.section} ${setting.name} ${setting.meaning}`.toLowerCase();
    const isFound = isNamed
      ? setting.name.includes(name)
      : words.every((word) => all.includes(word));
    // What has to be corrected stays in sight.
    element.hidden = !isFound && !problem.textContent;
    shown += !element.hidden;
  }
  count.textContent = `${shown} of ${rows.length} settings`;
}

/** Make the view of the file with its button. */
function makeFile() {
  const code = make("code", { className: "language-yaml" });
  const copy = makeCopyButton(() => code.textContent);
  const problems = make("p", { className: "problem", role: "status" });
  const element = make(
    "div",
    { className: "file" },
    make("p", { className: "section" }, "decoder_config.yml"),
    copy,
    problems,
    make("pre", { tabIndex: 0 }, code),
  );
  const show = (settings, rows) => {
    const isGood = ({ value }) => value !== undefined && value !== REFUSED;
    const changed = settings.filter(isGood);
    code.textContent = changed.length
      ? writeFile(changed)
      : "# Nothing is changed yet\n";
    delete code.dataset.highlighted;
    hljs.highlightElement(code);
    const wrong = rows.filter((row) => row.problem.textContent);
    problems.textContent = wrong
      .map((row) => `${row.setting.name}: ${row.problem.textContent}`)
      .join("\n");
    copy.disabled = wrong.length > 0;
  };
  return { element, show };
}
