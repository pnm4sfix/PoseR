// Finds the settings of a training and writes a decoder_config.yml with those that a
// reader changes. All settings come from the tables of the page.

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

/** Let the reader find settings, change them and copy the file. */
export async function draw(box) {
  const settings = readSettings(box.parentElement);
  const search = document.createElement("input");
  search.type = "search";
  search.placeholder = "Find a setting";
  search.autocapitalize = "off";
  search.setAttribute("aria-label", search.placeholder);
  const count = document.createElement("p");
  count.setAttribute("role", "status");
  const file = makeFile();

  const update = () => {
    for (const row of rows) row.showProblem(findProblem(row.setting, settings));
    find(search.value.trim(), rows, count);
    file.show(settings, rows);
  };
  const rows = settings.map((setting) => makeRow(setting, update));
  search.addEventListener("input", () => find(search.value.trim(), rows, count));

  const list = document.createElement("div");
  list.className = "list";
  for (const section of new Set(settings.map((setting) => setting.section))) {
    const group = document.createElement("section");
    const title = document.createElement("p");
    title.className = "section";
    title.textContent = section;
    const members = rows.filter((row) => row.setting.section === section);
    group.append(...(section ? [title] : []), ...members.map((row) => row.element));
    list.append(group);
  }
  box.append(search, count, list, file.element);
  update();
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
  const isTooLarge = limit && read(setting.name) > read(limit);
  return isTooLarge && read(user) === method ? words : "";
}

/** Make the part of the list with the name, the meaning and the field of a setting. */
function makeRow(setting, update) {
  const element = document.createElement("div");
  element.className = "setting";
  const id = `setting-${setting.name}`;
  const name = document.createElement("label");
  name.htmlFor = id;
  name.textContent = setting.name;
  const meaning = document.createElement("p");
  meaning.id = `${id}-meaning`;
  meaning.textContent = setting.meaning;
  const problem = document.createElement("p");
  problem.id = `${id}-problem`;
  problem.className = "problem";
  const reset = document.createElement("button");
  reset.textContent = "Default";
  reset.setAttribute("aria-label", `Default for ${setting.name}`);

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
  reset.addEventListener("click", () => {
    setting.value = undefined;
    field.show(setting.usual);
    field.input.focus();
    update();
  });

  element.append(name, meaning, field.input, reset, problem);
  const showProblem = (words) => {
    problem.textContent = words;
    field.input.setAttribute("aria-invalid", Boolean(words));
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
  const element = document.createElement("div");
  element.className = "file";
  const name = document.createElement("p");
  name.className = "section";
  name.textContent = "decoder_config.yml";
  const copy = document.createElement("button");
  copy.textContent = "Copy";
  const code = document.createElement("code");
  code.className = "language-yaml";
  const page = document.createElement("pre");
  page.tabIndex = 0;
  page.append(code);
  const problems = document.createElement("p");
  problems.className = "problem";
  problems.setAttribute("role", "status");
  element.append(name, copy, problems, page);

  copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = "Copied";
    setTimeout(() => (copy.textContent = "Copy"), 1500);
  });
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
