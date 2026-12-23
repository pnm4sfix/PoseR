// Values of settings: read by the words of the column "Allowed values" in
// reference/configuration.md, and written as they stand in a YAML file.

/** What readValue returns for a text that is not allowed. */
export const REFUSED = Symbol("refused");

const LIMITS = {
  "at least": (value, limit) => value >= limit,
  above: (value, limit) => value > limit,
  "at most": (value, limit) => value <= limit,
  below: (value, limit) => value < limit,
};

/** How each kind of value is read. The first kind that fits the words counts. */
const KINDS = [
  [/^null$/, (text) => (text === "null" ? null : REFUSED)],
  [/^(whole )?number\b(?!:)/, readNumber],
  [/^number: name/, readNames],
  [/^list of pairs/, readPairs],
  [/^list of numbers/, (text, words) => readList(text, words, readNumber)],
  [/^list of texts/, (text, words) => readList(text, words, readText)],
  [/^pair of numbers/, readPair],
  [/^text/, readText],
];

/**
 * Read what a person has typed.
 *
 * @param {string} text
 * @param {string} words What is allowed, such as "whole number at least 1 or null".
 * @returns {unknown} The value, or REFUSED.
 */
export function readValue(text, words) {
  const kinds = words.split(" or ");
  // Nearly everything is a text, so this kind is tried last. But where a list is
  // allowed, a text with a bracket is a list with a mistake.
  const isBrokenList = text.trim().startsWith("[") && words.includes("list of");
  kinds.sort((a, b) => (a === "text") - (b === "text"));
  for (const kind of kinds) {
    if (kind === "text" && isBrokenList) continue;
    const [, read] = KINDS.find(([pattern]) => pattern.test(kind));
    const value = read(text.trim(), kind);
    if (value !== REFUSED) return value;
  }
  return REFUSED;
}

function readNumber(text, words) {
  const value = Number(text);
  const isWhole = words.startsWith("whole");
  const isNumber = isWhole ? Number.isSafeInteger(value) : Number.isFinite(value);
  if (!text || !isNumber) return REFUSED;
  const limits = words.matchAll(/(at least|above|at most|below) ([^\s,]+)/g);
  const fits = [...limits].every(([, word, limit]) =>
    LIMITS[word](value, Number(limit)),
  );
  return fits ? value : REFUSED;
}

function readText(text) {
  return text || REFUSED;
}

/** Read parts between commas, with or without brackets and quotation marks. */
function readList(text, words, readPart) {
  const inside = text.replace(/^\[(.*)\]$/, "$1").trim();
  if (!inside) return [];
  const parts = inside.split(",").map((part) => {
    const bare = part.trim().replace(/^"(.*)"$/, "$1");
    return readPart(bare, words);
  });
  return parts.includes(REFUSED) ? REFUSED : parts;
}

function readPair(text, words) {
  const numbers = readList(text, words, readNumber);
  return numbers.length === 2 ? numbers : REFUSED;
}

/** Read pairs of body points, such as [[0, 1], [1, 2]]. */
function readPairs(text) {
  const isPair = (pair) =>
    Array.isArray(pair) && pair.length === 2 && pair.every(Number.isSafeInteger);
  try {
    const pairs = JSON.parse(text);
    return pairs.length && pairs.every(isPair) ? pairs : REFUSED;
  } catch {
    return REFUSED;
  }
}

/** Read lines such as "1: swim" into a Map from number to name. */
function readNames(text) {
  const names = new Map();
  for (const line of text.split("\n").filter((each) => each.trim())) {
    const [, number, name] = line.match(/^\s*(\d+)\s*:\s*(.*\S)\s*$/) ?? [];
    if (!name || names.has(Number(number))) return REFUSED;
    names.set(Number(number), name);
  }
  return names;
}

/** Write a value of the column "Default" as a person would type it. */
export function writeText(value) {
  if (Array.isArray(value)) return value.join(", ");
  const isNothing = value === null || typeof value === "object"; // null or {}
  return isNothing ? "" : String(value);
}

/**
 * Write a decoder_config.yml.
 *
 * @param {{section: string, name: string, value: unknown}[]} settings Without a section,
 *   a setting stands at the start of the file.
 */
export function writeFile(settings) {
  const lines = [];
  let present = "";
  for (const { section, name, value } of settings) {
    if (section !== present) lines.push("", `${section}:`);
    present = section;
    const indent = section ? "  " : "";
    if (value instanceof Map) {
      lines.push(`${indent}${name}:`);
      value.forEach((text, number) =>
        lines.push(`${indent}  ${number}: ${writeValue(text)}`),
      );
    } else {
      lines.push(`${indent}${name}: ${writeValue(value)}`);
    }
  }
  return `${lines.join("\n").trimStart()}\n`;
}

function writeValue(value) {
  if (Array.isArray(value)) return `[${value.map(writeValue).join(", ")}]`;
  // To YAML, 1e-7 is a text and 1.0e-7 a number.
  if (typeof value === "number") return String(value).replace(/^(-?\d)e/, "$1.0e");
  return JSON.stringify(value);
}
