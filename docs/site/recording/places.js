// Three ways to show the fish: from the video to what the decoder gets.

/** Leave the fish where it is in the video. */
export function placeAsInVideo(recording, frame) {
  const { x, y } = recording.poseAt(frame)[recording.center];
  return { x, y, angle: 0 };
}

/** Move the fish to the middle of the picture. */
export function placeInMiddle({ width, height }) {
  return { x: width / 2, y: height / 2, angle: 0 };
}

/** Move the fish to the middle, and turn it with the clip that the decoder gets. */
export function placeForDecoder(recording, frame, size) {
  const [first] = listClip(recording, frame);
  const pose = recording.poseAt(first);
  const head = pose[recording.head];
  const center = pose[recording.center];
  // In the first frame of the clip, the head points up.
  const angle = (Math.atan2(head.y - center.y, head.x - center.x) * 180) / Math.PI;
  return { ...placeInMiddle(size), angle: -90 - angle };
}

/**
 * List the frames of the clip that the decoder gets for a frame.
 *
 * Before the first and after the last frame of the recording, PoseR runs the film
 * backwards, so that every clip is complete.
 */
export function listClip(recording, frame) {
  const last = recording.frames - 1;
  const start = frame - recording.clip / 2;
  return Array.from({ length: recording.clip }, (_, i) => {
    const place = Math.abs(start + i);
    return place > last ? 2 * last - place : place;
  });
}

/** Find a place on the way from one to another, which begins at 0 and ends at 1. */
export function placeBetween(one, other, share) {
  const between = (a, b) => a + (b - a) * share;
  // The fish turns the shorter way.
  const turn = ((((other.angle - one.angle) % 360) + 540) % 360) - 180;
  return {
    x: between(one.x, other.x),
    y: between(one.y, other.y),
    angle: one.angle + turn * share,
  };
}
