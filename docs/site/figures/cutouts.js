// Eight calves as they stand in the video. A slider turns them and takes the floor away.

import { CALVES, makeCutOut, readData } from "../calves.js";
import { make } from "../elements.js";

const SHEET = { file: "cutouts.webp", columns: 4, rows: 2 };

export const title = "Turn the calves and cut them out";

/** Draw the calves and the slider. The style sheet turns them by the share that it sets. */
export async function draw(box) {
  const cutouts = await readData("cutouts");
  const tiles = cutouts.map(({ turn, outline }, place) => {
    const cutOut = makeCutOut(SHEET, place, outline);
    cutOut.style.setProperty("--turn", `${turn}deg`);
    const { name } = CALVES[place];
    const picture = make("div", { className: "picture", role: "img", ariaLabel: name });
    picture.append(cutOut);
    return make("div", {}, picture, make("b", { ariaHidden: true }, name));
  });
  const slider = make("input", {
    type: "range",
    value: 0,
    ariaLabel: "Turn and cut out",
  });
  const show = () => box.style.setProperty("--share", slider.value / 100);
  slider.addEventListener("input", show);
  show();
  box.append(
    make(
      "div",
      { className: "controls" },
      make("span", {}, "As in the video"),
      slider,
      make("span", {}, "Turned and cut out"),
    ),
    make("div", { className: "tiles" }, ...tiles),
  );
  // The picture above shows the same step. On GitHub it stands there alone.
  box.previousElementSibling.remove();
}
