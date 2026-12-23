// What a person and the decoder say about the test recording, frame by frame, and what
// the decoder gets of the fish.

import { make, makeButton, makeButtons, writeFrame } from "../recording/elements.js";
import { Explorer } from "../recording/explorer.js";
import {
  listClip,
  placeAsInVideo,
  placeBetween,
  placeForDecoder,
  placeInMiddle,
} from "../recording/places.js";
import { findStretch, loadRecording } from "../recording/recording.js";
import { makeRow } from "../recording/timeline.js";

const FIRST_FRAME = 6408; // the fish turns, as in the picture on the page
const VIDEO_SIZE = { width: 230, height: 210 };
const FRAMES_BETWEEN_SHADOWS = 50; // of the poses in a clip
const CHANGE_TIME = 700; // milliseconds from one way to show the fish to another

const moveToMiddle = () => placeInMiddle(VIDEO_SIZE);
const showForDecoder = (recording, frame) =>
  placeForDecoder(recording, frame, VIDEO_SIZE);

/** The ways to show the fish, by the words on their buttons. */
const PLACES = {
  "As in the video": placeAsInVideo,
  "Moved to the middle": moveToMiddle,
  "As the decoder gets it": showForDecoder,
};

/** Let the reader compare the answers and see the fish as the decoder does. */
export async function draw(box, signal) {
  const recording = await loadRecording();
  const bouts = compareAnswers(recording);
  const view = new View(recording, () => explorer.show(), signal);
  const explorer = new Explorer(
    recording,
    {
      framesInPart: 900,
      margin: 80,
      fishSize: VIDEO_SIZE,
      listBouts: () => bouts,
      makePicture: () => makeAnswers(recording, bouts),
      placeFish: (frame) => view.place(frame),
      describe: (frame) => describeAnswers(recording, bouts, frame),
    },
    signal,
  );
  explorer.side.append(view.element);
  const jumps = bouts
    .filter((bout) => bout.differs)
    .map((bout) => makeButton(writeFrame(bout.start), () => explorer.play(bout)));
  explorer.controls.append(makeButtons("The answers differ at frame", jumps));
  explorer.redraw();
  explorer.goTo(FIRST_FRAME);
  box.classList.add("recording");
  box.append(writeScore(bouts), explorer.element);
}

/**
 * Compare the person and the decoder in every bout.
 *
 * The answer of the decoder is the label that comes most often in the frames of a bout.
 */
function compareAnswers({ person, decoder, ignored }) {
  return person.map((bout) => {
    const counts = new Map();
    for (const { start, stop, label } of decoder) {
      const frames = Math.min(stop, bout.stop) - Math.max(start, bout.start);
      if (frames > 0) counts.set(label, (counts.get(label) ?? 0) + frames);
    }
    const [[answer, frames]] = [...counts].sort((a, b) => b[1] - a[1]);
    const isCounted = !ignored.includes(bout.label);
    return {
      ...bout,
      answer,
      frames,
      isCounted,
      differs: isCounted && answer !== bout.label,
    };
  });
}

/** Make the rows of both answers, and of the clip that the decoder gets. */
function makeAnswers(recording, bouts) {
  const clip = makeRow("clip");
  const person = makeRow("answer");
  const decoder = makeRow("answer");
  const differences = makeRow("difference");
  const wrongBouts = bouts
    .filter((bout) => bout.differs)
    .map(({ start, stop }) => ({ start, stop, label: "differs" }));
  const element = make(
    "div",
    { className: "answers" },
    clip.element,
    make("small", { textContent: "Person" }),
    person.element,
    make("small", { textContent: "Decoder" }),
    decoder.element,
    differences.element,
  );
  const show = (from, to, frame) => {
    const half = recording.clip / 2;
    const present = { start: frame - half, stop: frame + half, label: "clip" };
    clip.show(frame === undefined ? [] : [present], from, to);
    person.show(bouts, from, to);
    decoder.show(recording.decoder, from, to);
    differences.show(wrongBouts, from, to);
  };
  return { element, show };
}

function writeScore(bouts) {
  const counted = bouts.filter((bout) => bout.isCounted);
  const same = counted.filter((bout) => !bout.differs);
  const words = `The same answer in ${same.length} of ${counted.length} bouts`;
  return make("p", { className: "score", textContent: words });
}

/** Say in one line what both answer in a frame, and the decoder in its bout. */
function describeAnswers(recording, bouts, frame) {
  const answer = findStretch(recording.decoder, frame).label;
  const place = `Frame ${writeFrame(frame)}`;
  const bout = findStretch(bouts, frame);
  if (!bout) return `${place}. Person: no bout. Decoder: ${answer}.`;
  const most = `${bout.answer} in ${bout.frames} of ${bout.stop - bout.start} frames`;
  return `${place}. Person: ${bout.label}. Decoder: ${answer}. In this bout: ${most}.`;
}

/** The way in which the fish is shown, and the buttons that change it. */
class View {
  #recording;
  #onChange;
  #place = placeAsInVideo;
  #placeBefore = placeAsInVideo;
  #share = 1; // of the way from the place before to the present one
  #next; // the animation frame that is asked for

  constructor(recording, onChange, signal) {
    this.#recording = recording;
    this.#onChange = onChange;
    signal.addEventListener("abort", () => cancelAnimationFrame(this.#next));
    this.element = makeButtons("Show the fish", []);
    for (const [words, place] of Object.entries(PLACES)) {
      const button = makeButton(words, () => this.#choose(place, button));
      button.ariaPressed = place === this.#place;
      this.element.append(button);
    }
  }

  /** Find out where the fish is drawn in a frame, and what is shown behind it. */
  place(frame) {
    const recording = this.#recording;
    const before = this.#placeBefore(recording, frame);
    const place = placeBetween(before, this.#place(recording, frame), this.#share);
    const isForDecoder = this.#place === showForDecoder && this.#share === 1;
    if (!isForDecoder) return { place, others: [] };
    const others = listClip(recording, frame)
      .filter((_, i) => i % FRAMES_BETWEEN_SHADOWS === 0)
      .map((other) => recording.poseAt(other));
    return { place, others };
  }

  #choose(place, button) {
    for (const other of this.element.querySelectorAll("button")) {
      other.ariaPressed = other === button;
    }
    this.#placeBefore = this.#place;
    this.#place = place;
    const isCalm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const begin = performance.now();
    const step = (now) => {
      this.#share = isCalm ? 1 : Math.min(Math.max(now - begin, 0) / CHANGE_TIME, 1);
      if (this.#share < 1) this.#next = requestAnimationFrame(step);
      this.#onChange();
    };
    cancelAnimationFrame(this.#next);
    step(begin);
  }
}
