// What the layers of the network make of three pictures, and the fingerprints at the end.

import { CALVES, readData, showTile } from "../calves.js";
import { make } from "../elements.js";

const STAGES = ["Cut-out", "Stage 1", "Stage 2", "Stage 3"];
const SHEET = { file: "layers.png", columns: STAGES.length, rows: 3 };
const FIRST_NUMBER = 5;

export const title = "How the network turns a picture into a fingerprint";

/** Draw a row for every picture, and mark one bar in all fingerprints. */
export async function draw(box) {
  const pictures = await readData("layers");
  const heads = [...STAGES, `Fingerprint, ${pictures[0].numbers.length} numbers`];
  box.append(...heads.map((words) => make("b", {}, words)));
  const prints = pictures.map(({ numbers }) => makePrint(numbers));
  pictures.forEach((picture, row) => {
    box.append(make("p", {}, describe(picture, row)));
    STAGES.forEach((stage, column) => {
      const tile = make("div", { className: "tile", role: "img", ariaLabel: stage });
      showTile(tile, SHEET, row * STAGES.length + column);
      box.append(tile);
    });
    box.append(prints[row]);
  });
  addSlider(box, pictures, prints);
}

function describe({ calf, similarity }, row) {
  const { name } = CALVES[calf];
  if (row === 0) return name;
  const words = row === 1 ? `${name} again, from another piece` : name;
  return `${words}. Similarity to the first picture: ${similarity.toFixed(2)} (at most 1)`;
}

/** Make a bar for every number. */
function makePrint(numbers) {
  const print = make("div", { className: "print", ariaHidden: true });
  for (const number of numbers) {
    const bar = make("i");
    bar.style.height = `${number * 100}%`;
    print.append(bar);
  }
  return print;
}

function addSlider(box, pictures, prints) {
  const last = pictures[0].numbers.length;
  const slider = make("input", {
    type: "range",
    id: "fingerprint-number",
    min: 1,
    max: last,
    value: FIRST_NUMBER,
  });
  const name = make("label", { htmlFor: slider.id }, "Compare one of the bars");
  const line = make("p", { className: "says", ariaLive: "polite" });
  const show = () => {
    const place = slider.value - 1;
    for (const print of prints) {
      print.querySelector(".chosen")?.classList.remove("chosen");
      print.children[place].classList.add("chosen");
    }
    const values = pictures.map(
      ({ calf, numbers }) => `${CALVES[calf].name} ${numbers[place].toFixed(2)}`,
    );
    line.textContent = `Bar ${slider.value} of ${last}: ${values.join(", ")}`;
  };
  slider.addEventListener("input", show);
  for (const print of prints) {
    print.addEventListener("pointermove", (event) => {
      const { left, width } = print.getBoundingClientRect();
      slider.value = Math.ceil(((event.clientX - left) / width) * last);
      show();
    });
  }
  show();
  box.append(name, slider, line);
}
