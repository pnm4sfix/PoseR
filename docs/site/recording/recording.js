// The published test recording of a zebrafish larva, as docs/site/make_recording.py
// wrote it: the points of the fish, the curve of its movement, and its behaviours.

const FOLDER = new URL("../data/", import.meta.url);

/**
 * @typedef {object} Stretch A part of the recording.
 * @property {number} start The first frame.
 * @property {number} stop The first frame after it.
 * @property {string} label What happens in it.
 */

/**
 * @typedef {object} Hill A bout that PoseR finds with threshold 2.
 * @property {number} start
 * @property {number} stop
 * @property {number} top The frame in which the curve is highest.
 * @property {number} highest The highest threshold with which PoseR still finds it.
 */

/** Load all except the points, which are larger. */
export async function loadRecording() {
  const [facts, curve] = await Promise.all([
    fetchFile("recording.json").then((answer) => answer.json()),
    fetchNumbers("recording-curve.bin"),
  ]);
  return new Recording(facts, curve);
}

async function fetchFile(name) {
  const answer = await fetch(new URL(name, FOLDER));
  if (!answer.ok) throw new Error(`${name} cannot be read (${answer.status}).`);
  return answer;
}

async function fetchNumbers(name) {
  const answer = await fetchFile(name);
  return new Int16Array(await answer.arrayBuffer());
}

export class Recording {
  #facts;
  #points; // x and y of every body point, pose after pose

  constructor(facts, curve) {
    this.#facts = facts;
    this.frames = facts.frames;
    this.framesPerSecond = facts.framesPerSecond;
    this.every = facts.every; // of so many frames, one is kept
    this.curve = Array.from(curve, (steps) => steps / facts.stepsOfCurve);
    this.heightOfOne = facts.heightOfOne; // on the curve, for a threshold of 1
    /** @type {Hill[]} */
    this.hills = facts.hills;
    this.bodyPoints = facts.bodyPoints;
    this.connections = facts.connections;
    this.center = facts.center; // the body point in the middle of the fish
    this.head = facts.head;
    /** @type {Stretch[]} */
    this.person = facts.person;
    /** @type {Stretch[]} */
    this.decoder = facts.decoder;
    this.ignored = facts.ignored; // labels of a person that do not count
    this.clip = facts.clip; // so many frames the decoder gets around every frame
  }

  /** Load the points of all frames. */
  async loadPoints() {
    const poses = Math.ceil(this.frames / this.every);
    const { posesPerFile } = this.#facts;
    const names = Array.from(
      { length: Math.ceil(poses / posesPerFile) },
      (_, number) => `recording-points-${number}.bin`,
    );
    const files = await Promise.all(names.map(fetchNumbers));
    const valuesPerFile = posesPerFile * this.bodyPoints * 2;
    const points = new Int16Array(poses * this.bodyPoints * 2);
    files.forEach((values, number) => points.set(values, number * valuesPerFile));
    this.#points = points;
  }

  /**
   * Find the points of the fish in one frame.
   *
   * Between two frames that were kept, the points are on a line between their places.
   *
   * @returns {{x: number, y: number}[] | null} In pixels of the video. Null as long as
   *   the points are not loaded.
   */
  poseAt(frame) {
    if (!this.#points) return null;
    const last = Math.ceil(this.frames / this.every) - 1;
    const before = Math.min(Math.floor(frame / this.every), last);
    const after = Math.min(before + 1, last);
    const share = frame / this.every - before;
    const read = (place) => {
      const first = this.#points[before * this.bodyPoints * 2 + place];
      const second = this.#points[after * this.bodyPoints * 2 + place];
      return (first + (second - first) * share) / this.#facts.stepsPerPixel;
    };
    return Array.from({ length: this.bodyPoints }, (_, point) => ({
      x: read(point * 2),
      y: read(point * 2 + 1),
    }));
  }
}

/** Write the number of a frame as the pages do: 12,951. */
export function writeFrame(frame) {
  return Math.round(frame).toLocaleString("en");
}

/** Find the stretch that holds a frame. */
export function findStretch(stretches, frame) {
  return stretches.find(({ start, stop }) => start <= frame && frame < stop);
}

/** Find the last stretch that begins before a frame, or the first after it. */
export function findNeighbour(stretches, frame, direction) {
  return direction < 0
    ? stretches.findLast(({ start }) => start < frame)
    : stretches.find(({ start }) => start > frame);
}
