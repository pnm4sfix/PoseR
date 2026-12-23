// Reads the frames of a GIF one by one, and finds the frames at which a new step begins.

/** Every film has a line at its top that says the present step. It is this high. */
const CAPTION_HEIGHT = 52;

/** A new caption changes a wide part of that line. A key that lights up in it, or the
 * pointer that crosses it, changes less than this many pixels from left to right. */
const NARROW = 120;

/** From here on, a pixel looks different. */
const DIFFERENCE = 40;

/** A decoder may hold so many frames, each of them up to 4 MB. */
const MOST_FRAMES_KEPT = 24;

/** Whether this browser can take a GIF apart. If not, the page shows the plain GIF. */
export const canReadFrames =
  "ImageDecoder" in window && (await ImageDecoder.isTypeSupported("image/gif"));

/**
 * Read the size of a GIF from its first bytes, without the rest of the file.
 *
 * @returns {Promise<{width: number, height: number}>}
 */
export async function readSize(address, signal) {
  const answer = await fetch(address, { headers: { Range: "bytes=0-9" }, signal });
  if (!answer.ok) throw new Error(`${address} cannot be read (${answer.status}).`);
  const reader = answer.body.getReader();
  const { value } = await reader.read();
  reader.cancel(); // some servers send the whole file
  const bytes = new DataView(value.buffer, value.byteOffset);
  return { width: bytes.getUint16(6, true), height: bytes.getUint16(8, true) };
}

/**
 * Load a film. Its first frame is there long before the rest of the file.
 *
 * @param {(image: VideoFrame) => void} showFirst Closes the image.
 * @returns {Promise<Frames>}
 */
export async function loadFrames(address, signal, showFirst) {
  const answer = await fetch(address, { signal });
  if (!answer.ok) throw new Error(`${address} cannot be read (${answer.status}).`);
  const [beginning, whole] = answer.body.tee();
  const decoder = new ImageDecoder({ data: beginning, type: "image/gif" });
  const { image } = await decoder.decode();
  decoder.close();
  showFirst(image);
  return new Frames(await new Response(whole).arrayBuffer());
}

/**
 * The frames of one GIF. Only the file stays in memory, because all frames of a film
 * together would need up to 800 MB.
 *
 * A decoder forgets the frames behind it only while it reads all of them in order from
 * the first one. After a jump it keeps every frame. So a jump gets a new decoder, and
 * that one is replaced after some frames.
 */
class Frames {
  #data;
  #decoder = null;
  #first = 0; // the frame at which the present decoder began
  #last = -1; // the frame that it read last

  constructor(data) {
    this.#data = data;
  }

  /**
   * Read one frame. Wait for it before you ask for the next one.
   *
   * @returns {Promise<VideoFrame>} The caller closes it.
   */
  async read(index) {
    const isAhead = index > this.#last && index - this.#last <= MOST_FRAMES_KEPT;
    const beginning = index <= MOST_FRAMES_KEPT ? 0 : index;
    let next = this.#decoder && isAhead ? this.#last + 1 : beginning;
    while (next < index) {
      (await this.#decode(next)).close();
      next += 1;
    }
    return this.#decode(index);
  }

  /** Free the memory. The next frame that is read opens a new decoder. */
  close() {
    this.#decoder?.close();
    this.#decoder = null;
  }

  /**
   * Go through the whole film once.
   *
   * @returns {Promise<{starts: number[], duration: number, steps: number[]}>} When every
   *   frame starts and how long all of them take, in seconds, and the first frames of
   *   the steps.
   */
  async survey(signal) {
    const starts = [];
    const steps = [];
    let duration = 0;
    let before = null;
    const decoder = new ImageDecoder({ data: this.#data, type: "image/gif" });
    await decoder.tracks.ready;
    const { frameCount } = decoder.tracks.selectedTrack;
    for (let index = 0; index < frameCount && !signal.aborted; index++) {
      const { image } = await decoder.decode({ frameIndex: index });
      const caption = await readCaption(image);
      if (!before || isNewCaption(before, caption, image.codedWidth)) steps.push(index);
      before = caption;
      starts.push(duration);
      duration += image.duration / 1e6;
      image.close();
    }
    decoder.close();
    signal.throwIfAborted();
    return { starts, duration, steps };
  }

  async #decode(index) {
    const isJump = index !== this.#last + 1;
    const isFull = this.#first > 0 && index - this.#first >= MOST_FRAMES_KEPT;
    if (!this.#decoder || isJump || isFull) {
      this.close();
      this.#decoder = new ImageDecoder({ data: this.#data, type: "image/gif" });
      this.#first = index;
      await this.#decoder.tracks.ready;
    }
    const { image } = await this.#decoder.decode({ frameIndex: index });
    this.#last = index;
    return image;
  }
}

/**
 * Copy the line at the top of a frame. A canvas could do the same, but then the browser
 * needs 500 MB more for one film.
 *
 * @returns {Promise<Uint8Array>} Four numbers for every pixel. The second one is green,
 *   whatever the order of red and blue is.
 */
async function readCaption(image) {
  const rect = { x: 0, y: 0, width: image.codedWidth, height: CAPTION_HEIGHT };
  const pixels = new Uint8Array(image.allocationSize({ rect }));
  await image.copyTo(pixels, { rect });
  return pixels;
}

function isNewCaption(before, now, width) {
  let left = width;
  let right = 0;
  for (let green = 1; green < now.length; green += 4) {
    if (Math.abs(now[green] - before[green]) < DIFFERENCE) continue;
    const x = ((green - 1) / 4) % width;
    left = Math.min(left, x);
    right = Math.max(right, x);
  }
  return right - left > NARROW;
}
