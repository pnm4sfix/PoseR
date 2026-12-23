// Two calves meet and part, a third one stays where it is, and their pieces grow.

import { make, readData, showTile } from "../calves.js";

const SHEET = { file: "follow.webp", columns: 8, rows: 5 };
const TILE = { width: 368, height: 381 };
const SECONDS_PER_MOMENT = 0.4;
const FIRST_MOMENT = 17; // the calves touch, and some pieces have ended
const SVG = "http://www.w3.org/2000/svg";

/**
 * Draw the video, the outlines of three calves on it, and their pieces.
 *
 * Every record is a moment. It holds the piece and the outline of these calves.
 */
export async function draw(box, signal) {
  const moments = await readData("follow");
  const picture = make("div", {
    className: "picture",
    role: "img",
    ariaLabel:
      "Calves from above. Two of them meet and part, a third one stays in its place.",
  });
  const outlines = moments[0].map(() => new Outline());
  const drawing = document.createElementNS(SVG, "svg");
  drawing.setAttribute("viewBox", `0 0 ${TILE.width} ${TILE.height}`);
  drawing.append(...outlines.map((outline) => outline.group));
  picture.append(drawing);
  const bars = makeBars(moments);
  const line = make("p", { className: "says", ariaLive: "polite" });
  const show = (moment) => {
    showTile(picture, SHEET, moment);
    outlines.forEach((outline, row) => {
      const isNew = moment > 0 && startsHere(moments, moment, row);
      outline.show(moments[moment][row], isNew);
    });
    bars.style.setProperty("--now", moment + 1);
    line.textContent = describe(moments, moment);
  };
  const controls = makeControls(moments.length, show, signal);
  box.append(picture, make("div", { className: "side" }, bars, line, controls));
  show(FIRST_MOMENT);
}

/** The outline of one calf, with the number of its piece. */
class Outline {
  constructor() {
    this.group = document.createElementNS(SVG, "g");
    this.shape = document.createElementNS(SVG, "polygon");
    this.circle = document.createElementNS(SVG, "circle");
    this.number = document.createElementNS(SVG, "text");
    this.circle.setAttribute("r", 14);
    this.group.append(this.shape, this.circle, this.number);
  }

  show({ piece, outline }, isNew) {
    const x = average(outline.map((point) => point[0]));
    const y = average(outline.map((point) => point[1]));
    this.shape.setAttribute("points", outline.join(" "));
    this.circle.setAttribute("cx", x);
    this.circle.setAttribute("cy", y);
    this.number.setAttribute("x", x);
    this.number.setAttribute("y", y);
    this.number.textContent = piece;
    this.group.classList.toggle("new", isNew);
  }
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function startsHere(moments, moment, row) {
  return moments[moment][row].piece !== moments[moment - 1]?.[row].piece;
}

/** Make a bar for every piece. The style sheet lets them grow up to the present moment. */
function makeBars(moments) {
  const bars = make("div", { className: "bars", ariaHidden: true });
  bars.style.setProperty("--length", moments.length);
  moments[0].forEach((_, row) => {
    let bar;
    moments.forEach((calves, moment) => {
      if (startsHere(moments, moment, row)) {
        bar = make("i", {}, make("b", {}, String(calves[row].piece)));
        bar.style.setProperty("--start", moment);
        bar.style.setProperty("--row", row);
        bars.append(bar);
      }
      bar.style.setProperty("--end", moment + 1);
    });
  });
  return bars;
}

function describe(moments, moment) {
  if (moment === 0) return "Three pieces begin.";
  const changes = moments[moment].flatMap(({ piece }, row) =>
    startsHere(moments, moment, row)
      ? [`Piece ${moments[moment - 1][row].piece} has ended, piece ${piece} begins.`]
      : [],
  );
  return changes.join(" ") || "No doubt now. All three pieces go on.";
}

function makeControls(count, show, signal) {
  const slider = make("input", { type: "range", max: count - 1, ariaLabel: "Time" });
  const button = make("button", {}, "Play");
  let timer = 0;
  const go = (moment) => {
    slider.value = moment;
    slider.ariaValueText = `${(moment * SECONDS_PER_MOMENT).toFixed(1)} seconds`;
    show(moment);
  };
  const stop = () => {
    clearInterval(timer);
    timer = 0;
    button.textContent = "Play";
  };
  const step = () => {
    if (slider.valueAsNumber === count - 1) stop();
    else go(slider.valueAsNumber + 1);
  };
  button.addEventListener("click", () => {
    if (timer) {
      stop();
      return;
    }
    if (slider.valueAsNumber === count - 1) go(0);
    button.textContent = "Stop";
    timer = setInterval(step, SECONDS_PER_MOMENT * 1000);
  });
  slider.addEventListener("input", () => {
    stop();
    go(slider.valueAsNumber);
  });
  signal.addEventListener("abort", stop);
  slider.value = FIRST_MOMENT;
  return make("div", { className: "controls" }, button, slider);
}
