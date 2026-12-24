// The present frame of a figure, and the part of the recording that is shown large.

const SLOWER = 8; // the fish moves so many times slower than in life

export class Moment {
  frame = 0;
  from = 0; // the first frame of the large part
  isPlaying = false;
  /** The bout that was played, until the reader goes to another frame. */
  bout;
  #recording;
  #onChange;
  #next; // the animation frame that is asked for

  /**
   * @param {Recording} recording
   * @param {number} length How many frames the large part shows.
   * @param {() => void} onChange Called after every change.
   * @param {AbortSignal} signal Ends the film when the reader leaves the page.
   */
  constructor(recording, length, onChange, signal) {
    this.#recording = recording;
    this.length = length;
    this.#onChange = onChange;
    signal.addEventListener("abort", () => cancelAnimationFrame(this.#next));
  }

  /** Go to a frame. The large part stays where it is, as long as the frame is in it. */
  goTo(frame) {
    this.#leaveFilm();
    this.#show(frame);
  }

  /** Go to a frame and put it into the middle of the large part. */
  centerOn(frame) {
    this.#leaveFilm();
    this.#centerPart(frame);
    this.#show(frame);
  }

  /** Play a bout in slow motion, with some frames before and after it. */
  play(bout, margin) {
    const { start, stop } = bout;
    this.#leaveFilm();
    this.bout = bout;
    this.#centerPart((start + stop) / 2);
    const first = Math.max(start - margin, 0);
    const last = Math.min(stop + margin, this.#recording.frames - 1);
    const framesPerMillisecond = this.#recording.framesPerSecond / SLOWER / 1000;
    let begin;
    const step = (now) => {
      begin ??= now;
      const frame = first + (now - begin) * framesPerMillisecond;
      this.isPlaying = frame < last;
      if (this.isPlaying) this.#next = requestAnimationFrame(step);
      this.#show(Math.min(frame, last));
    };
    this.isPlaying = true;
    this.#next = requestAnimationFrame(step);
    this.#show(first);
  }

  /** Stop the film at the present frame. */
  stop() {
    cancelAnimationFrame(this.#next);
    this.isPlaying = false;
    this.#onChange();
  }

  #leaveFilm() {
    cancelAnimationFrame(this.#next);
    this.isPlaying = false;
    this.bout = undefined;
  }

  #show(frame) {
    const { length } = this;
    this.frame = Math.min(Math.max(frame, 0), this.#recording.frames - 1);
    this.from = Math.min(Math.max(this.from, this.frame - length), this.frame);
    this.#onChange();
  }

  #centerPart(frame) {
    const last = this.#recording.frames - 1 - this.length;
    this.from = Math.min(Math.max(frame - this.length / 2, 0), last);
  }
}
