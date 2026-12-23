// Turns every GIF of a page into a film that a reader can stop, move and see step by step.

import { make } from "./elements.js";
import { canReadFrames, loadFrames, readSize } from "./film-frames.js";
import { addStopButton } from "./gifs.js";

/** A film is loaded when it is so near to the window. */
const NEAR = "600px";

/** A film plays while this part of it is visible. */
const VISIBLE_PART = 0.3;

/** After so many seconds in a step, "Step before" shows the same step again. */
const JUST_BEGUN = 1;

/** The slider jumps to a mark that is nearer than this part of the film. */
const NEAR_A_MARK = 0.01;

/** When the browser was busy or the window was hidden, a film goes on by this at most. */
const LONGEST_MOVE = 0.1;

const PARTS = `
  <canvas role="img" tabindex="-1"></canvas>
  <div class="controls">
    <button class="play" aria-label="Play" disabled></button>
    <button class="before" aria-label="Step before" title="Step before" disabled></button>
    <button class="next" aria-label="Next step" title="Next step" disabled></button>
    <div class="time">
      <input type="range" min="0" step="any" value="0" aria-label="Time in the film" disabled>
    </div>
    <span class="now">Loading</span>
    <button class="half" aria-label="Half speed" title="Half speed" aria-pressed="false" disabled>½×</button>
  </div>`;

/**
 * Turn the GIFs of a page into films. Call it as soon as the page is in the document, so
 * that the browser does not load the GIFs a second time.
 *
 * @param {HTMLElement} article
 * @param {AbortSignal} signal Fires when the reader leaves the page.
 */
export function attachFilms(article, signal) {
  const images = article.querySelectorAll('img[src$=".gif"]');
  if (!canReadFrames) {
    for (const image of images) {
      addStopButton(image);
      keepPlace(image, signal).catch(console.error);
    }
    return;
  }
  for (const image of images) {
    const film = new Film(image, signal);
    image.replaceWith(film.box);
    film.start().catch((error) => {
      if (signal.aborted) return;
      console.error(error);
      film.box.replaceWith(image);
    });
  }
}

/** Give a plain GIF its size before it is loaded, so that the text below stays in its place. */
async function keepPlace(image, signal) {
  Object.assign(image, await readSize(image.src, signal));
}

class Film {
  #address;
  #signal;
  #canvas;
  #slider;
  #frames = null;
  #starts = [0]; // when every frame starts, in seconds
  #steps = [0]; // the first frame of every step
  #duration = 0;
  #time = 0;
  #speed = 1;
  #wanted = -1; // the frame that belongs to the time
  #drawn = -1; // the frame that is on the canvas
  #isDrawing = false;
  #isRunning = false;
  #isVisible = false;
  #isHeld = false; // the reader has the slider in the hand
  #wantsToPlay = !matchMedia("(prefers-reduced-motion: reduce)").matches;

  constructor(image, signal) {
    this.#address = image.src;
    this.#signal = signal;
    const properties = { className: "film", role: "group", ariaLabel: "Film" };
    this.box = make("div", { ...properties, innerHTML: PARTS });
    this.#canvas = this.box.querySelector("canvas");
    this.#canvas.ariaLabel = image.alt;
    this.#slider = this.box.querySelector("input");
  }

  /** Reserve the place, wait until the film comes near, load it and let it play. */
  async start() {
    const { width, height } = await readSize(this.#address, this.#signal);
    this.#canvas.width = width;
    this.#canvas.height = height;
    await comesNear(this.box, this.#signal);
    this.#frames = await loadFrames(this.#address, this.#signal, (image) =>
      this.#show(image),
    );
    const { starts, steps, duration } = await this.#frames.survey(this.#signal);
    this.#starts = starts;
    this.#steps = steps;
    this.#duration = duration;
    this.#writeMarks();
    this.#listen();
    this.#goTo(0);
    this.#watch();
  }

  /** Put a mark on the slider where a step begins. */
  #writeMarks() {
    this.#slider.max = this.#duration;
    for (const step of this.#steps) {
      const mark = make("i");
      mark.style.setProperty("--part", this.#starts[step] / this.#duration);
      this.#slider.before(mark);
    }
    const hasSteps = this.#steps.length > 1;
    for (const control of this.box.querySelectorAll("button, input")) {
      control.disabled = false;
      if (control.matches(".before, .next")) control.hidden = !hasSteps;
    }
  }

  #listen() {
    const listen = (selector, event, act) =>
      this.box
        .querySelector(selector)
        .addEventListener(event, act, { signal: this.#signal });
    listen("canvas", "click", () => this.#play(!this.#wantsToPlay));
    listen(".play", "click", () => this.#play(!this.#wantsToPlay));
    listen(".before", "click", () => this.#goToStepBefore());
    listen(".next", "click", () => this.#goToNextStep());
    listen(".half", "click", (event) => {
      this.#speed = this.#speed === 1 ? 0.5 : 1;
      event.currentTarget.ariaPressed = this.#speed === 0.5;
    });
    listen("input", "focus", () => this.#tellTime());
    listen("input", "input", () => {
      this.#goTo(this.#readSlider());
      this.#tellTime();
    });
    // The menu of the right button swallows its release, so it must not hold the film.
    listen("input", "pointerdown", ({ button }) => this.#hold(button === 0));
    listen("input", "pointerup", () => this.#hold(false));
    listen("input", "pointercancel", () => this.#hold(false));
    this.box.addEventListener("keydown", (event) => this.#pressKey(event), {
      signal: this.#signal,
    });
  }

  #pressKey(event) {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "ArrowLeft") this.#goToStepBefore();
    else if (event.key === "ArrowRight") this.#goToNextStep();
    else if (event.key === " " && !event.target.matches("button")) {
      if (!event.repeat) this.#play(!this.#wantsToPlay);
    } else return;
    this.#tellTime();
    event.preventDefault();
  }

  /** Play only what can be seen, and free the memory of the others. */
  #watch() {
    const watcher = new IntersectionObserver(
      ([entry]) => this.#setVisible(entry.intersectionRatio >= VISIBLE_PART),
      { threshold: VISIBLE_PART },
    );
    watcher.observe(this.box);
    this.#signal.addEventListener("abort", () => {
      watcher.disconnect();
      this.#setVisible(false);
    });
  }

  #setVisible(isVisible) {
    this.#isVisible = isVisible;
    if (!isVisible && !this.#isDrawing) this.#frames.close();
    this.#run();
  }

  #hold(isHeld) {
    this.#isHeld = isHeld;
    this.#run();
  }

  #play(wantsToPlay) {
    this.#wantsToPlay = wantsToPlay;
    this.#run();
    this.#writeState();
  }

  #isMoving() {
    return this.#wantsToPlay && this.#isVisible && !this.#isHeld;
  }

  /** Let the time go on until the film is stopped or out of sight. */
  #run() {
    if (this.#isRunning || !this.#isMoving()) return;
    this.#isRunning = true;
    let before = performance.now();
    const move = (now) => {
      this.#isRunning = this.#isMoving();
      if (!this.#isRunning) return;
      const passed = Math.max(0, Math.min((now - before) / 1000, LONGEST_MOVE));
      before = now;
      this.#goTo((this.#time + passed * this.#speed) % this.#duration);
      requestAnimationFrame(move);
    };
    requestAnimationFrame(move);
  }

  #goTo(time) {
    this.#time = time;
    this.#draw(this.#starts.findLastIndex((start) => start <= time));
    this.#writeState();
  }

  /** The number of the present step, counted from 0. */
  #presentStep() {
    return this.#steps.findLastIndex((step) => this.#starts[step] <= this.#time);
  }

  #goToStep(number) {
    this.#goTo(this.#starts[this.#steps[number]]);
  }

  #goToStepBefore() {
    const present = this.#presentStep();
    const inStep = this.#time - this.#starts[this.#steps[present]];
    this.#goToStep(inStep > JUST_BEGUN ? present : Math.max(0, present - 1));
  }

  /** After the last step, the film begins again. */
  #goToNextStep() {
    this.#goToStep((this.#presentStep() + 1) % this.#steps.length);
  }

  /** @returns {number} The time that the reader chose, or that of a mark beside it. */
  #readSlider() {
    const time = Number(this.#slider.value);
    if (!this.#isHeld) return time; // a key moves by less than the reach of a mark
    const marks = this.#steps.map((step) => this.#starts[step]);
    const reach = this.#duration * NEAR_A_MARK;
    return marks.find((mark) => Math.abs(mark - time) < reach) ?? time;
  }

  /** Draw a frame. While one is read, only the last of all new wishes is kept. */
  async #draw(index) {
    this.#wanted = index;
    if (this.#isDrawing) return;
    this.#isDrawing = true;
    while (this.#drawn !== this.#wanted) {
      this.#drawn = this.#wanted;
      this.#show(await this.#frames.read(this.#drawn));
    }
    this.#isDrawing = false;
    if (!this.#isVisible) this.#frames.close();
  }

  #show(image) {
    this.#canvas.getContext("2d").drawImage(image, 0, 0);
    image.close();
  }

  #writeState() {
    const time = writeTime(this.#time);
    this.#slider.value = this.#time;
    this.box.style.setProperty("--part", this.#time / this.#duration);
    this.box.querySelector(".play").ariaLabel = this.#wantsToPlay ? "Pause" : "Play";
    this.box.querySelector(".now").textContent =
      `${time} / ${writeTime(this.#duration)}`;
    // A screen reader would read every change of this aloud while the film plays.
    if (!this.#isMoving()) this.#tellTime();
  }

  /** Tell a screen reader the time. */
  #tellTime() {
    this.#slider.ariaValueText = writeTime(this.#time);
  }
}

/** Wait until a box is near to the window. */
function comesNear(box, signal) {
  return new Promise((done, fail) => {
    const watcher = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        watcher.disconnect();
        done();
      },
      { rootMargin: NEAR },
    );
    watcher.observe(box);
    signal.addEventListener("abort", () => {
      watcher.disconnect();
      fail(signal.reason);
    });
  });
}

function writeTime(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}
