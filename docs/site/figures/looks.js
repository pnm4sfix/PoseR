// A map of 1,200 cut-outs, before and after the training. Close points look alike to the
// network.

import { CALVES, readData, showTile } from "../calves.js";
import { make, makeChoice, makeToggle } from "../elements.js";

const SHEET = { file: "looks.webp", columns: 40, rows: 30 };
const FIRST_CHOICE = 512;
const MARGIN = 18; // so that no point is cut off at the edge
const TRAVEL_TIME = 1100; // milliseconds
const DIRECTIONS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

export const title = "Click a point. Pictures close together look alike to the network";

/** Draw the map, and beside it the chosen picture with the most similar ones. */
export async function draw(box, signal) {
  const pictures = await readData("looks");
  const state = { chosen: FIRST_CHOICE, isTrained: false, hasNames: true };
  const map = new PictureMap(pictures, state);
  const side = new Side(pictures, state);
  const show = () => {
    map.paint();
    side.show();
  };
  const choose = (place) => {
    state.chosen = place;
    show();
    map.canvas.focus({ preventScroll: true }); // the button of this picture is gone
  };
  map.listen(choose, signal);
  side.listen(choose);
  const training = makeChoice(
    "Network",
    ["Before training", "After training"],
    (place) => {
      state.isTrained = place === 1;
      show();
      map.travel(signal);
    },
  );
  const names = makeToggle("Real names", state.hasNames, (hasNames) => {
    state.hasNames = hasNames;
    show();
  });
  const controls = make("div", { className: "controls" }, training, names);
  box.append(controls, map.canvas, side.element);
  show();
}

function listSimilar(picture, { isTrained }) {
  return isTrained ? picture.alikeAfter : picture.alikeBefore;
}

/** Beside the map: how often the most similar picture is right, and the chosen one. */
class Side {
  constructor(pictures, state) {
    this.pictures = pictures;
    this.state = state;
    this.share = make("strong");
    this.chosen = make("div", { className: "thumbs", ariaLive: "polite" });
    this.similar = make("div", { className: "thumbs" });
    const count = pictures.length.toLocaleString("en");
    this.element = make(
      "div",
      { className: "side" },
      make("p", { ariaLive: "polite" }, this.share),
      make(
        "p",
        {},
        "times, the most similar picture from another piece shows the same calf. " +
          `Only this one is counted here, for ${count} pictures.`,
      ),
      make("h4", {}, "Chosen picture"),
      this.chosen,
      make("h4", {}, "Most similar to it"),
      this.similar,
    );
  }

  listen(choose) {
    this.similar.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (button) choose(Number(button.value));
    });
  }

  show() {
    const { pictures, state } = this;
    const right = pictures.filter(
      (picture) => pictures[listSimilar(picture, state)[0]].calf === picture.calf,
    );
    const share = Math.round((100 * right.length) / pictures.length);
    this.share.textContent = `${share} of 100`;
    const { chosen } = state;
    const similar = listSimilar(pictures[chosen], state);
    this.chosen.replaceChildren(make("div", {}, ...makeThumb(pictures, chosen, state)));
    this.similar.replaceChildren(
      ...similar.map((place) =>
        make("button", { value: place }, ...makeThumb(pictures, place, state)),
      ),
    );
  }
}

function makeThumb(pictures, place, { hasNames }) {
  const { name, colour } = CALVES[pictures[place].calf];
  const label = hasNames ? name : `Picture ${place + 1}`;
  const picture = make("div", {
    className: "thumb",
    role: "img",
    ariaLabel: "Cut-out",
  });
  if (hasNames) picture.style.borderColor = colour;
  showTile(picture, SHEET, place);
  return [picture, make("span", {}, label)];
}

/** The points on a canvas. They travel when the training is switched on or off. */
class PictureMap {
  constructor(pictures, state) {
    this.pictures = pictures;
    this.state = state;
    this.progress = 0; // 0 before the training, 1 after it
    this.canvas = make("canvas", {
      tabIndex: 0,
      role: "application",
      ariaLabel: `Map of ${pictures.length} pictures. The arrow keys choose one.`,
    });
  }

  listen(choose, signal) {
    this.canvas.addEventListener("click", (event) => {
      choose(this.findClosest(event.offsetX, event.offsetY));
    });
    this.canvas.addEventListener("keydown", (event) => {
      if (!DIRECTIONS[event.key]) return;
      event.preventDefault();
      choose(this.findTowards(DIRECTIONS[event.key]));
    });
    const watcher = new ResizeObserver(() => this.fit());
    watcher.observe(this.canvas);
    signal.addEventListener("abort", () => watcher.disconnect());
  }

  /** Use every dot of the screen, also after the window has changed. */
  fit() {
    const { clientWidth, clientHeight } = this.canvas;
    this.width = clientWidth;
    this.height = clientHeight;
    this.canvas.width = clientWidth * devicePixelRatio;
    this.canvas.height = clientHeight * devicePixelRatio;
    this.paint();
  }

  /** Move the points to where the network puts them now. */
  travel(signal) {
    const from = this.progress;
    const to = Number(this.state.isTrained);
    const start = performance.now();
    const isCalm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const step = (now) => {
      if (signal.aborted || to !== Number(this.state.isTrained)) return;
      const time = isCalm ? 1 : Math.min(1, Math.max(0, now - start) / TRAVEL_TIME);
      const share = time * time * (3 - 2 * time); // starts and ends slowly
      this.progress = from + (to - from) * share;
      this.paint();
      if (time < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  locate({ before, after }) {
    const x = before[0] + (after[0] - before[0]) * this.progress;
    const y = before[1] + (after[1] - before[1]) * this.progress;
    return [
      MARGIN + x * (this.width - 2 * MARGIN),
      MARGIN + y * (this.height - 2 * MARGIN),
    ];
  }

  findClosest(x, y) {
    const distances = this.pictures.map((picture) => {
      const [otherX, otherY] = this.locate(picture);
      return Math.hypot(otherX - x, otherY - y);
    });
    return distances.indexOf(Math.min(...distances));
  }

  /** Find the closest picture that lies more in this direction than to its sides. */
  findTowards([right, down]) {
    const [x, y] = this.locate(this.pictures[this.state.chosen]);
    let closest = this.state.chosen;
    let shortest = Infinity;
    this.pictures.forEach((picture, place) => {
      const [otherX, otherY] = this.locate(picture);
      const ahead = (otherX - x) * right + (otherY - y) * down;
      const aside = Math.abs((otherX - x) * down + (otherY - y) * right);
      const distance = Math.hypot(ahead, aside);
      if (ahead > aside && distance < shortest) {
        closest = place;
        shortest = distance;
      }
    });
    return closest;
  }

  paint() {
    if (!this.width) return; // the page has not placed the canvas yet
    const pen = this.canvas.getContext("2d");
    pen.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    pen.clearRect(0, 0, this.width, this.height);
    const ink = getComputedStyle(this.canvas).color;
    const chosen = this.pictures[this.state.chosen];
    for (const picture of this.pictures) this.paintPoint(pen, picture, chosen, ink);
    pen.globalAlpha = 1;
    pen.strokeStyle = ink;
    pen.lineWidth = 1.5;
    const [x, y] = this.locate(chosen);
    for (const place of listSimilar(chosen, this.state)) {
      const [otherX, otherY] = this.locate(this.pictures[place]);
      paintLine(pen, x, y, otherX, otherY);
      paintCircle(pen, otherX, otherY, 7);
      pen.stroke();
    }
    pen.lineWidth = 3;
    paintCircle(pen, x, y, 10);
    pen.stroke();
  }

  /** With names, the points of the chosen calf are larger, so colour is not the only sign. */
  paintPoint(pen, picture, chosen, ink) {
    const { hasNames } = this.state;
    const isSame = hasNames && picture.calf === chosen.calf;
    const size = this.width < 420 ? 2.2 : 3.2;
    pen.globalAlpha = isSame ? 1 : 0.65;
    pen.fillStyle = hasNames ? CALVES[picture.calf].colour : ink;
    paintCircle(pen, ...this.locate(picture), isSame ? size * 1.5 : size);
    pen.fill();
  }
}

function paintLine(pen, x, y, otherX, otherY) {
  pen.beginPath();
  pen.moveTo(x, y);
  pen.lineTo(otherX, otherY);
  pen.stroke();
}

function paintCircle(pen, x, y, radius) {
  pen.beginPath();
  pen.arc(x, y, radius, 0, 2 * Math.PI);
}
