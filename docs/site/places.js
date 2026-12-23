// The places in the docs that the search can find. A place is a heading and the text
// below it, until the next heading.

import { writePage } from "./markdown.js";
import { makeAddress } from "./pages.js";

/** How far around the first find the words are shown, in letters. */
const BEFORE = 50;
const SHOWN = 170;

/**
 * @typedef {object} Place
 * @property {Page} page
 * @property {string} address The link to this place.
 * @property {string} title The heading.
 * @property {string} text Everything below the heading, code and tables too.
 */

/**
 * Read all pages, one after the other. Between them the browser has time for the reader.
 *
 * @param {Page[]} pages
 * @yields {Place[]} The places of the next page.
 */
export async function* readPlaces(pages) {
  for (const page of pages) {
    await new Promise((done) => setTimeout(done));
    yield readPage(page, pages);
  }
}

function readPage(page, pages) {
  const places = [{ page, address: makeAddress(page), title: page.label, text: "" }];
  if (!page.text) return places; // an overview shows only what other pages say
  const article = writePage(page, pages);
  article.querySelectorAll(".copy").forEach((button) => button.remove());
  for (const block of article.children) {
    const text = block.textContent.replace(/\s+/g, " ").trim();
    if (block.localName === "h1") {
      places[0].title = text;
    } else if (/^h\d$/.test(block.localName)) {
      places.push({
        page,
        address: makeAddress(page, block.id),
        title: text,
        text: "",
      });
    } else {
      places.at(-1).text += `${text} `;
    }
  }
  return places;
}

/**
 * Find the places that hold all typed words, or words that begin like them.
 *
 * @param {string} typed
 * @param {Place[]} places
 * @returns {Place[]} The best ones first.
 */
export function findPlaces(typed, places) {
  const words = splitWords(typed);
  if (!words.length) return [];
  const patterns = words.map((word) => ({
    begin: new RegExp(beginLike(word), "giu"),
    whole: new RegExp(`${beginLike(word)}(?![\\p{L}\\p{N}])`, "iu"),
  }));
  const phrase = new RegExp(words.map(beginLike).join("\\s+"), "iu");
  return places
    .map((place) => ({ place, score: scorePlace(place, patterns, phrase) }))
    .filter(({ score }) => score > 0)
    .sort((a, b) => b.score - a.score)
    .map(({ place }) => place);
}

/** Add up what the words count, or give 0 if one of them is missing. */
function scorePlace(place, patterns, phrase) {
  // The name of the page alone would find all places on it.
  const isHere = patterns.some(
    ({ begin }) => place.title.search(begin) >= 0 || place.text.search(begin) >= 0,
  );
  if (!isHere) return 0;
  let score = 0;
  for (const pattern of patterns) {
    const more = scoreWord(place, pattern);
    if (!more) return 0;
    score += more;
  }
  if (phrase.test(place.title)) return score + 10;
  return phrase.test(place.text) ? score + 5 : score;
}

/** Headings count more than text, and most of all those that say little else. */
function scoreWord({ page, title, text }, { begin, whole }) {
  let score = Math.min(text.match(begin)?.length ?? 0, 3);
  if (page.label.search(begin) >= 0) score += 5;
  if (title.search(begin) >= 0) score += 10 + 10 / splitWords(title).length;
  if (whole.test(title)) score += 5;
  return score;
}

/** Take the part of a text in which most of the typed words stand together. */
export function chooseExcerpt(text, typed) {
  const words = splitWords(typed);
  let best = { start: 0, count: 0 };
  for (const { index } of text.matchAll(anyOf(words))) {
    const part = text.slice(index, index + SHOWN - BEFORE);
    const count = words.filter((word) => part.search(anyOf([word])) >= 0).length;
    if (count > best.count) best = { start: index, count };
    if (count === words.length) break;
  }
  const from = best.start > BEFORE ? text.indexOf(" ", best.start - BEFORE) + 1 : 0;
  const isLong = text.length > from + SHOWN;
  const to = isLong ? text.lastIndexOf(" ", from + SHOWN) : text.length;
  return `${from ? "… " : ""}${text.slice(from, to)}${isLong ? " …" : ""}`;
}

/** Cut a text at the typed words, so that every second piece is a find. */
export function cutAtFinds(text, typed) {
  return text.split(anyOf(splitWords(typed)));
}

/**
 * Name the three pages that are nearest to a search that found nothing: those that say
 * most often one of the words, or a word that is written nearly like it.
 *
 * @param {string} typed
 * @param {Page[]} pages
 * @returns {Page[]}
 */
export function findNearestPages(typed, pages) {
  const texts = pages.filter(({ text }) => text);
  const scores = new Map(texts.map((page) => [page, 0]));
  const words = splitWords(typed).filter((word) => word.length > 2); // not "is" or "my"
  for (const word of words) {
    const counts = texts.map((page) => Math.sqrt(countAlike(word, page)));
    // A word that stands on nearly every page says little about the need.
    const all = counts.reduce((sum, count) => sum + count, 0) || 1;
    texts.forEach((page, i) => scores.set(page, scores.get(page) + counts[i] / all));
  }
  return texts.sort((a, b) => scores.get(b) - scores.get(a)).slice(0, 3);
}

/** Count the words of a page that are like this one. Only the same first letter counts. */
function countAlike(word, page) {
  const pattern = new RegExp(`${beginLike(word[0])}[\\p{L}\\p{N}_]*`, "giu");
  const others = `${page.label} ${page.text}`.toLowerCase().match(pattern) ?? [];
  const known = new Map();
  let count = 0;
  for (const other of others) {
    if (!known.has(other)) known.set(other, compareWords(word.toLowerCase(), other));
    count += known.get(other);
  }
  return count;
}

/** Say how alike two words are, from 0 to 1. */
function compareWords(word, other) {
  if (other.startsWith(word)) return 1;
  const pairs = cutInPairs(other);
  const shared = cutInPairs(word).filter((pair) => pairs.includes(pair)).length;
  const likeness = shared / Math.max(word.length, other.length);
  return likeness > 0.5 ? likeness : 0; // below that, only an ending is the same
}

/** Cut "bout" into " b", "bo", "ou" and "ut". */
function cutInPairs(word) {
  const letters = ` ${word}`;
  return Array.from(word, (_, place) => letters.slice(place, place + 2));
}

function splitWords(text) {
  return text.trim().split(/\s+/).filter(Boolean);
}

/** Write the pattern of a word, which can go on after the typed letters. */
function beginLike(word) {
  const typed = word.replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&");
  return /^[\p{L}\p{N}]/u.test(word) ? `(?<![\\p{L}\\p{N}])${typed}` : typed;
}

/** Write the pattern that finds each of the words, the longest one first. */
function anyOf(words) {
  const patterns = words.toSorted((a, b) => b.length - a.length).map(beginLike);
  return new RegExp(`(${patterns.join("|")})`, "giu");
}
