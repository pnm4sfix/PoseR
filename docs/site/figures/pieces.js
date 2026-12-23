// All pieces of the video as bars: without names, with the examples, and with all names.

import { CALVES, make, makeChoice, readData } from "../calves.js";

const MINUTE = 60;
const STAGES = { unnamed: 0, examples: 1, named: 2 };

/** Draw the pieces, and say what is known about the one that is pointed at. */
export async function draw(box) {
  const pieces = await readData("pieces");
  findFreeRows(pieces);
  const plot = new Plot(pieces);
  const count = pieces.filter((piece) => piece.example).length;
  const zoom = make("button", { ariaPressed: false }, "Only the first minute");
  zoom.addEventListener("click", () => {
    zoom.ariaPressed = zoom.ariaPressed !== "true";
    plot.showLength(zoom.ariaPressed === "true" ? MINUTE : plot.wholeLength);
  });
  const stages = makeChoice(
    "Names of the pieces",
    ["Without names", `${count} examples`, "All names"],
    (stage) => plot.showStage(stage),
  );
  box.append(
    make("div", { className: "controls" }, stages, zoom),
    plot.panel,
    plot.line,
  );
}

/** Without names, a piece lies in the first row that is free when it begins. */
function findFreeRows(pieces) {
  const ends = CALVES.map(() => 0);
  for (const piece of pieces) {
    piece.freeRow = ends.findIndex((end) => end <= piece.start);
    ends[piece.freeRow] = piece.end;
  }
}

/** The bars, the names of the rows, the times below them and the line that explains. */
class Plot {
  constructor(pieces) {
    this.pieces = pieces;
    this.wholeLength = Math.max(...pieces.map((piece) => piece.end));
    this.names = make("div", { className: "names" }, ...CALVES.map(() => make("span")));
    this.area = make("div", {
      className: "bars",
      tabIndex: 0,
      role: "application",
      ariaLabel: "Pieces as bars. The arrow keys go from piece to piece.",
    });
    this.axis = make("div", { className: "axis" });
    this.line = make("p", { className: "says", ariaLive: "polite" });
    this.panel = make("div", { className: "panel" }, this.names, this.area, this.axis);
    for (const piece of pieces) {
      piece.bar = make("i");
      piece.bar.style.setProperty("--start", piece.start);
      piece.bar.style.setProperty("--end", piece.end);
      this.area.append(piece.bar);
    }
    this.listen();
    this.showLength(this.wholeLength);
    this.showStage(STAGES.unnamed);
  }

  listen() {
    const point = (event) => this.choose(this.findAt(event));
    this.area.addEventListener("pointermove", point);
    this.area.addEventListener("pointerdown", point);
    this.area.addEventListener("pointerleave", (event) => {
      if (event.pointerType === "mouse") this.choose(null);
    });
    this.area.addEventListener("keydown", (event) => {
      if (!event.key.startsWith("Arrow")) return;
      event.preventDefault();
      this.choose(this.findNext(event.key));
    });
  }

  showStage(stage) {
    this.stage = stage;
    for (const piece of this.pieces) {
      const { bar } = piece;
      const colour = this.isNamed(piece) ? CALVES[piece.name].colour : "";
      bar.style.setProperty("--row", this.findRow(piece));
      bar.style.setProperty("--colour", colour);
      bar.classList.toggle("wrong", this.isNamed(piece) && isWrong(piece));
    }
    [...this.names.children].forEach((name, row) => {
      name.textContent = stage === STAGES.named ? CALVES[row].name : "?";
    });
    this.choose(null);
  }

  showLength(seconds) {
    this.length = seconds;
    this.area.style.setProperty("--length", seconds);
    const isMinute = seconds === MINUTE;
    const last = isMinute ? seconds : seconds / MINUTE;
    const times = [0, 1, 2, 3, 4].map((part) => (last * part) / 4);
    times[4] += isMinute ? " seconds" : " minutes";
    this.axis.replaceChildren(...times.map((time) => make("span", {}, String(time))));
    this.choose(null);
  }

  isNamed(piece) {
    return (
      this.stage === STAGES.named || (this.stage === STAGES.examples && piece.example)
    );
  }

  findRow(piece) {
    return this.stage === STAGES.named ? piece.name : piece.freeRow;
  }

  listRow(row) {
    return this.pieces.filter(
      (piece) => this.findRow(piece) === row && piece.start < this.length,
    );
  }

  /** Find the piece below the pointer. Many are too narrow to be hit, so the closest counts. */
  findAt(event) {
    const { left, top, width, height } = this.area.getBoundingClientRect();
    const row = Math.floor(((event.clientY - top) / height) * CALVES.length);
    const time = ((event.clientX - left) / width) * this.length;
    return findClosest(this.listRow(row), time);
  }

  findNext(key) {
    if (!this.chosen) return this.listRow(0)[0];
    const row = this.findRow(this.chosen);
    if (key === "ArrowUp" || key === "ArrowDown") {
      const other = this.listRow(row + (key === "ArrowUp" ? -1 : 1));
      return findClosest(other, this.chosen.start) ?? this.chosen;
    }
    const pieces = this.listRow(row);
    const place = pieces.indexOf(this.chosen) + (key === "ArrowLeft" ? -1 : 1);
    return pieces[place] ?? this.chosen;
  }

  choose(piece) {
    this.chosen?.bar.classList.remove("chosen");
    this.chosen = piece;
    piece?.bar.classList.add("chosen");
    this.line.textContent = piece ? this.describe(piece) : this.describeStage();
  }

  describe(piece) {
    const time = `From ${writeTime(piece.start)} to ${writeTime(piece.end)}.`;
    if (!this.isNamed(piece)) return `${time} No name yet.`;
    const { name } = CALVES[piece.name];
    if (piece.example) return `${time} ${name}, an example.`;
    const answer = isWrong(piece)
      ? `Wrong, it is ${CALVES[piece.calf].name}.`
      : "Correct.";
    return `${time} ${name} ${piece.sure.toFixed(2)}. ${answer}`;
  }

  describeStage() {
    if (this.stage === STAGES.unnamed) {
      return `${this.pieces.length} pieces. The rows have no meaning yet.`;
    }
    if (this.stage === STAGES.examples) {
      const examples = this.pieces.filter((piece) => piece.example);
      const share = (100 * addLengths(examples)) / addLengths(this.pieces);
      return `${examples.length} pieces have a name. They hold ${Math.round(share)} of 100 pictures.`;
    }
    const wrong = this.pieces.filter(isWrong);
    const end = Math.max(...wrong.map((piece) => piece.end));
    return `Every calf has its own row. ${wrong.length} names are wrong, all before ${writeTime(end)}. They are striped.`;
  }
}

function isWrong(piece) {
  return piece.name !== piece.calf;
}

function addLengths(pieces) {
  return pieces.reduce((sum, piece) => sum + piece.end - piece.start, 0);
}

function findClosest(pieces, time) {
  const measure = ({ start, end }) => Math.max(start - time, time - end, 0);
  let closest = null;
  for (const piece of pieces) {
    if (!closest || measure(piece) < measure(closest)) closest = piece;
  }
  return closest;
}

/** Write 65.2 seconds as 1:05.2. */
function writeTime(seconds) {
  const rest = (seconds % MINUTE).toFixed(1).padStart(4, "0");
  return `${Math.floor(seconds / MINUTE)}:${rest}`;
}
