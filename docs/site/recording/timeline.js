// Two strips: the whole recording, and below it the part around the present frame.
// Both can be dragged with a mouse or a finger and moved with the arrow keys.

import { make } from "../elements.js";
import { writeFrame } from "./recording.js";

const STEP_IN_ALL = 40; // frames that an arrow key moves on the whole recording
const STEP_IN_PART = 4;
const SIDEWAYS = 8; // pixels after which a finger does not scroll but drags

/**
 * @typedef {object} Picture What a strip shows.
 * @property {Element} element
 * @property {(from: number, to: number, frame?: number) => void} show Shows what lies
 *   between two frames. The large part also gets the present frame.
 */

/**
 * Make both strips.
 *
 * @param {Recording} recording
 * @param {Moment} moment
 * @param {() => Picture} makePicture Makes what a strip shows.
 */
export function makeTimeline(recording, moment, makePicture) {
  const last = recording.frames - 1;
  const all = makeStrip(makePicture(), last, (frame) => moment.centerOn(frame));
  all.slider.ariaLabel = "The whole recording";
  all.slider.step = STEP_IN_ALL;
  const part = makeStrip(makePicture(), last, (frame) => moment.goTo(frame));
  part.slider.ariaLabel = "The part around the present frame";
  part.slider.step = STEP_IN_PART;
  const opening = make("div", { className: "opening" }); // where the part is
  all.surface.append(opening);
  return {
    element: make("div", { className: "timeline" }, all.element, part.element),
    /** Show the whole recording again, after a change of what the strips hold. */
    redraw() {
      all.picture.show(0, last);
    },
    /**
     * Show the present frame.
     *
     * @param {string} words What a screen reader says about it.
     */
    show(words) {
      const { frame, from, length } = moment;
      opening.style.left = `${(from / last) * 100}%`;
      opening.style.width = `${(length / last) * 100}%`;
      part.picture.show(from, from + length, frame);
      all.mark(frame, 0, last, words);
      part.mark(frame, from, from + length, words);
    },
  };
}

function makeStrip(picture, lastFrame, onMove) {
  picture.element.ariaHidden = true; // the slider says what is seen in it
  const cursor = make("div", { className: "cursor" });
  const slider = make("input", { type: "range", max: lastFrame });
  slider.addEventListener("input", () => onMove(slider.valueAsNumber));
  const surface = make(
    "div",
    { className: "surface" },
    picture.element,
    cursor,
    slider,
  );
  const first = make("span");
  const last = make("span");
  const ends = make("div", { className: "ends" }, first, last);
  let range = [0, lastFrame];
  letDrag(surface, slider, (share) => onMove(range[0] + share * (range[1] - range[0])));

  const mark = (frame, from, to, words) => {
    range = [from, to];
    cursor.style.left = `${((frame - from) / (to - from)) * 100}%`;
    slider.value = frame;
    slider.ariaValueText = words;
    first.textContent = `Frame ${writeFrame(from)}`;
    last.textContent = writeFrame(to);
  };
  const element = make("div", { className: "strip" }, surface, ends);
  return { element, surface, slider, picture, mark };
}

/**
 * Let a mouse or a finger choose a place, as a share of the width. A finger may want to
 * scroll the page, so it counts only when it moves sideways or when it is lifted.
 */
function letDrag(surface, slider, onMove) {
  let start = null; // where the finger came down, until it has moved sideways
  const choose = ({ clientX }) => {
    const { left, width } = surface.getBoundingClientRect();
    onMove(Math.min(Math.max((clientX - left) / width, 0), 1));
    start = null;
  };
  surface.addEventListener("pointerdown", (event) => {
    surface.setPointerCapture(event.pointerId);
    if (event.pointerType === "mouse") choose(event);
    else start = event.clientX;
  });
  surface.addEventListener("pointermove", (event) => {
    const isStill = start !== null && Math.abs(event.clientX - start) < SIDEWAYS;
    if (event.buttons && !isStill) choose(event);
  });
  surface.addEventListener("pointerup", (event) => start !== null && choose(event));
  // A press takes the focus away. Give it to the slider, so that the arrow keys go on.
  surface.addEventListener("mousedown", (event) => {
    event.preventDefault();
    slider.focus({ preventScroll: true });
  });
}

/**
 * Make a row that shows stretches as blocks with their labels.
 *
 * @param {string} name What the row is called for CSS.
 */
export function makeRow(name) {
  const element = make("div", { className: `row ${name}` });
  return {
    element,
    /** Show the stretches, or what lies of them between the frames from and to. */
    show(stretches, from, to) {
      const blocks = stretches
        .filter(({ start, stop }) => start < to && from < stop)
        .map((stretch) => makeBlock(stretch, from, to));
      element.replaceChildren(...blocks);
    },
  };
}

function makeBlock({ start, stop, label }, from, to) {
  const left = Math.max(start, from);
  const right = Math.min(stop, to);
  const block = make("div", {}, make("span", { textContent: label }));
  block.dataset.label = label;
  block.style.left = `${((left - from) / (to - from)) * 100}%`;
  block.style.width = `${((right - left) / (to - from)) * 100}%`;
  return block;
}
