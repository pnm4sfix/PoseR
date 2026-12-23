// The parts that every figure of the recording has: the two strips, the fish, the
// buttons that play a bout, and a line that says what is seen now.

import { make, makeButton, makeGroup } from "../elements.js";
import { makeFish } from "./fish.js";
import { Moment } from "./moment.js";
import { findNeighbour, findStretch } from "./recording.js";
import { makeTimeline } from "./timeline.js";

/**
 * @typedef {object} Subject What one figure shows of the recording.
 * @property {number} framesInPart How long the part is that is shown large.
 * @property {number} margin So many frames are played before and after a bout.
 * @property {{width: number, height: number}} fishSize In pixels of the video.
 * @property {() => Stretch[]} listBouts The bouts that can be played now.
 * @property {() => Picture} makePicture Makes what a strip shows.
 * @property {(frame: number) => {place: Place, others: object[][]}} placeFish
 *   Says where the fish is drawn, and which other poses are shown behind it.
 * @property {(frame: number) => string} describe Says what is seen in a frame.
 */

export class Explorer {
  #recording;
  #subject;
  #moment;
  #timeline;
  #fish;
  #playButton = makeButton("Play", () => this.#playOrStop());
  #line = make("p", { className: "line" });

  /**
   * @param {Recording} recording
   * @param {Subject} subject
   * @param {AbortSignal} signal Fires when the reader leaves the page.
   */
  constructor(recording, subject, signal) {
    this.#recording = recording;
    this.#subject = subject;
    this.#moment = new Moment(
      recording,
      subject.framesInPart,
      () => this.show(),
      signal,
    );
    this.#timeline = makeTimeline(recording, this.#moment, subject.makePicture);
    this.#fish = makeFish(recording, subject.fishSize);
    const player = makeGroup(
      "Bout",
      makeButton("Previous", () => this.#playNeighbour(-1)),
      this.#playButton,
      makeButton("Next", () => this.#playNeighbour(1)),
    );
    player.classList.add("player");
    /** Below the fish. A figure can add its own buttons. */
    this.side = make("div", { className: "side" }, this.#fish.element);
    /** Below the strips. A figure can add its own buttons. */
    this.controls = make("div", { className: "controls" }, player);
    this.element = make(
      "div",
      { className: "explorer" },
      this.#timeline.element,
      this.side,
      this.#line,
      this.controls,
    );
    this.#loadPointsWhenNear(signal);
  }

  /** Go to a frame and put it into the middle. */
  goTo(frame) {
    this.#moment.centerOn(frame);
  }

  /** Play a bout in slow motion. */
  play(bout) {
    this.#moment.play(bout, this.#subject.margin);
  }

  /** Show the present frame. */
  show() {
    const { frame, isPlaying } = this.#moment;
    const words = this.#subject.describe(frame);
    this.#timeline.show(words);
    this.#line.textContent = words;
    this.#playButton.textContent = isPlaying ? "Stop" : "Play";
    const pose = this.#recording.poseAt(frame);
    if (!pose) return;
    const { place, others } = this.#subject.placeFish(frame);
    this.#fish.show(pose, place, others);
  }

  /** Show the present frame after a change of what the strips hold. */
  redraw() {
    this.#timeline.redraw();
    this.show();
  }

  /** The bout that was played last, or the one at the present frame. */
  get #presentBout() {
    const { bout, frame } = this.#moment;
    return bout ?? findStretch(this.#subject.listBouts(), frame);
  }

  #playOrStop() {
    if (this.#moment.isPlaying) this.#moment.stop();
    else if (this.#presentBout) this.play(this.#presentBout);
    else this.#playNeighbour(1);
  }

  #playNeighbour(direction) {
    const frame = this.#presentBout?.start ?? this.#moment.frame;
    const bouts = this.#subject.listBouts();
    // After the last bout comes the first again.
    const bout =
      findNeighbour(bouts, frame, direction) ?? bouts.at(direction < 0 ? -1 : 0);
    if (bout) this.play(bout);
  }

  /** Load the points when the reader comes near. Without them, the fish disappears. */
  #loadPointsWhenNear(signal) {
    const watcher = new IntersectionObserver(
      async ([entry]) => {
        if (!entry.isIntersecting) return;
        watcher.disconnect();
        try {
          await this.#recording.loadPoints();
          this.show();
        } catch (error) {
          console.error(error);
          this.side.remove();
        }
      },
      { rootMargin: "800px" },
    );
    watcher.observe(this.element);
    signal.addEventListener("abort", () => watcher.disconnect());
  }
}
