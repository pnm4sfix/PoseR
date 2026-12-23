// Draws the points of the fish and the lines between them.

import { make, makeSvg } from "../elements.js";

/**
 * @typedef {object} Place Where the fish is drawn, and how.
 * @property {number} x Where its middle point is, in pixels of the picture.
 * @property {number} y
 * @property {number} angle How far it is turned around this point, in degrees.
 */

/**
 * Make the picture of the fish.
 *
 * @param {Recording} recording
 * @param {{width: number, height: number}} size What it shows, in pixels of the video.
 */
export function makeFish(recording, { width, height }) {
  const shadows = makeSvg("path", { class: "shadows" });
  const lines = makeSvg("path", { class: "lines" });
  const points = Array.from({ length: recording.bodyPoints }, () =>
    makeSvg("circle", { r: 1.6 }),
  );
  points[recording.center].classList.add("center");
  const body = makeSvg("g", {}, shadows, lines, ...points);
  const picture = makeSvg(
    "svg",
    { viewBox: `0 0 ${width} ${height}`, role: "img" },
    body,
  );
  picture.setAttribute("aria-label", "The fish with its body points");
  const connect = (pose, x, y) =>
    recording.connections
      .map(([one, other]) => [pose[one], pose[other]])
      .map(([a, b]) => `M${a.x - x} ${a.y - y}L${b.x - x} ${b.y - y}`)
      .join("");

  return {
    element: make("div", { className: "fish" }, picture),
    /**
     * @param {{x: number, y: number}[]} pose The points in the present frame.
     * @param {Place} place
     * @param {{x: number, y: number}[][]} others Poses that are shown behind it.
     */
    show(pose, place, others) {
      const { x, y } = pose[recording.center];
      body.setAttribute(
        "transform",
        `translate(${place.x} ${place.y}) rotate(${place.angle})`,
      );
      lines.setAttribute("d", connect(pose, x, y));
      pose.forEach((point, number) => {
        points[number].setAttribute("cx", point.x - x);
        points[number].setAttribute("cy", point.y - y);
      });
      const centers = others.map((other) => other[recording.center]);
      const drawn = others.map((other, i) =>
        connect(other, centers[i].x, centers[i].y),
      );
      shadows.setAttribute("d", drawn.join(""));
    },
  };
}
