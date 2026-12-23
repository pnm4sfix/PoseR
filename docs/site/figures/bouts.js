// The curve of the movement in the test recording, and the bouts that PoseR finds in it
// with the threshold that the reader chooses.

import { make, makeButton, makeGroup, makeSvg } from "../elements.js";
import { Explorer } from "../recording/explorer.js";
import { placeInMiddle } from "../recording/places.js";
import { findStretch, loadRecording, writeFrame } from "../recording/recording.js";
import { makeRow } from "../recording/timeline.js";
import { foldTable } from "../tables.js";

const BOUTS_OF_THE_PAGE = [1, 7, 14, 30]; // their numbers with threshold 2
const FIRST_FRAME = 6401; // in bout 14, which has the highest hill
const THRESHOLDS = { min: 2, max: 31, step: 0.5, value: 10 };
const TOP = 1.12; // of the picture of the curve, in the unit of the curve
const FISH_SIZE = { width: 150, height: 150 };

export const title = "Move the threshold. A hill higher than its purple bar is a bout";

/** Let the reader move the threshold and play the bouts. */
export async function draw(box, signal) {
  const recording = await loadRecording();
  const bouts = recording.hills.map((hill, i) => ({ ...hill, label: `${i + 1}` }));
  let threshold = THRESHOLDS.value;
  const listBouts = () => bouts.filter((bout) => bout.highest >= threshold);

  const explorer = new Explorer(
    recording,
    {
      framesInPart: 1200,
      margin: 30,
      fishSize: FISH_SIZE,
      listBouts,
      makePicture: () => makeHills(recording, bouts, () => threshold),
      placeFish: () => ({ place: placeInMiddle(FISH_SIZE), others: [] }),
      describe: (frame) => describeBout(frame, findStretch(bouts, frame), threshold),
    },
    signal,
  );
  const jumps = BOUTS_OF_THE_PAGE.map((number) => {
    const play = () => explorer.play(bouts[number - 1]);
    return makeButton(number, play, { ariaLabel: `Play bout ${number}` });
  });
  explorer.controls.append(makeGroup("Play a bout of this page", ...jumps));

  const count = make("output");
  const chooser = makeThreshold(count, (value) => {
    threshold = value;
    count.textContent = writeCount(listBouts().length);
    explorer.redraw();
  });
  count.textContent = writeCount(listBouts().length);
  explorer.redraw();
  explorer.goTo(FIRST_FRAME);
  box.classList.add("recording");
  box.append(chooser, explorer.element);
  foldTable(box);
}

/** Make the slider of the threshold, with the number of bouts beside it. */
function makeThreshold(count, onChange) {
  const value = make("strong", { textContent: THRESHOLDS.value });
  const slider = make("input", {
    type: "range",
    id: "threshold-slider",
    ...THRESHOLDS,
  });
  slider.addEventListener("input", () => {
    value.textContent = slider.value;
    onChange(slider.valueAsNumber);
  });
  const name = make("label", { htmlFor: slider.id }, "Threshold ", value);
  return make("div", { className: "threshold" }, name, count, slider);
}

/**
 * Make the picture of the curve: every hill has a bar as high as the threshold, which
 * stands on the foot of the hill. A hill that is as high as its bar is a bout.
 */
function makeHills(recording, bouts, readThreshold) {
  const { curve, every } = recording;
  const points = curve.map((height, i) => `${i * every} ${TOP - height}`);
  const line = makeSvg("path", { d: `M${points.join("L")}` });
  const marks = bouts.map((bout) => {
    const area = makeSvg("rect", {
      x: bout.start,
      width: bout.stop - bout.start,
      height: TOP,
    });
    const bar = makeSvg("line", { x1: bout.top, x2: bout.top });
    // The data hold the threshold of a hill in steps of a half, so its foot can be a
    // little lower than here, by less than three pixels.
    const height = curve[Math.round(bout.top / every)];
    const foot = height - bout.highest * recording.heightOfOne;
    bar.setAttribute("y1", TOP - foot);
    return { bout, area, bar, foot };
  });
  const picture = makeSvg(
    "svg",
    { preserveAspectRatio: "none", "aria-hidden": true },
    ...marks.map(({ area }) => area),
    line,
    ...marks.map(({ bar }) => bar),
  );
  const row = makeRow("numbers");

  const show = (from, to) => {
    const threshold = readThreshold();
    for (const { bout, area, bar, foot } of marks) {
      area.classList.toggle("found", bout.highest >= threshold);
      bar.classList.toggle("found", bout.highest >= threshold);
      bar.setAttribute("y2", TOP - foot - threshold * recording.heightOfOne);
    }
    picture.setAttribute("viewBox", `${from} 0 ${to - from} ${TOP}`);
    const found = bouts.filter((bout) => bout.highest >= threshold);
    row.show(found, from, to);
  };
  const name = make("small", { textContent: "Movement" });
  const element = make("div", { className: "hills" }, name, picture, row.element);
  return { element, show };
}

function writeCount(count) {
  return `${count} ${count === 1 ? "bout" : "bouts"}`;
}

/** Say in one line which bout a frame belongs to, and if the threshold finds it. */
function describeBout(frame, bout, threshold) {
  const place = `Frame ${writeFrame(frame)}`;
  if (!bout) return `${place}. No bout.`;
  const limit = `Bout ${bout.label} is found up to threshold ${bout.highest}`;
  if (bout.highest >= threshold) return `${place}. ${limit}.`;
  return `${place}. ${limit}, so not with ${threshold}.`;
}
