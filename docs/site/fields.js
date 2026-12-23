// The fields in which a reader changes a setting.

import { REFUSED, readValue, writeText } from "./values.js";

/**
 * Make the field that fits the allowed values.
 *
 * @returns {{input: HTMLElement, show: Function, read: Function}} read returns undefined
 *   for the default value and REFUSED for a value that is not allowed.
 */
export function makeField(setting) {
  if (typeof setting.usual === "boolean") return makeSwitch(setting);
  if (setting.allowed.startsWith('"')) return makeChoice(setting);
  return makeTextField(setting);
}

function makeSwitch({ usual }) {
  const input = document.createElement("input");
  input.type = "checkbox";
  input.setAttribute("role", "switch");
  return {
    input,
    show: (value) => (input.checked = value),
    read: () => (input.checked === usual ? undefined : input.checked),
  };
}

function makeChoice({ usual, allowed }) {
  const input = document.createElement("select");
  const values = JSON.parse(`[${allowed}]`);
  input.append(...values.map((value) => new Option(value)));
  return {
    input,
    show: (value) => (input.value = value),
    read: () => (input.value === usual ? undefined : input.value),
  };
}

/**
 * Make a field to type in. A typed value counts as changed even if it is the default,
 * because PoseR may take another value from the skeleton when the file has none.
 */
function makeTextField({ usual, allowed }) {
  const hasLines = allowed.endsWith("lines");
  const input = document.createElement(hasLines ? "textarea" : "input");
  input.placeholder = allowed;
  input.spellcheck = false;
  input.autocapitalize = "off";
  if (/^(whole )?number(?!:)/.test(allowed) && !allowed.includes("text")) {
    input.type = "number";
    input.min = allowed.match(/(?:at least|above) (\S+?)(?:,|$)/)?.[1] ?? "";
    input.max = allowed.match(/(?:at most|below) (\S+?)(?:,|$)/)?.[1] ?? "";
    input.step = allowed.startsWith("whole") ? 1 : findStep(usual);
  }
  return {
    input,
    show: (value) => (input.value = writeText(value)),
    read: () => {
      if (input.validity.badInput) return REFUSED;
      return input.value.trim() ? readValue(input.value, allowed) : undefined;
    },
  };
}

/** Find a step for the arrows of a number: 0.001 for 0.001, 0.1 for 0.5 and 1 for 30. */
function findStep(usual) {
  if (usual > 1) return 1;
  const digits = String(usual).split(".")[1]?.length ?? 1;
  return 10 ** -digits;
}
